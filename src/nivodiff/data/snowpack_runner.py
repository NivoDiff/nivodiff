"""SLF SNOWPACK 3.7.0 physical snowpack simulation pipeline driven by Open-Meteo reanalysis.

Fetches hourly historical meteorological forcing from the Open-Meteo Archive API for
Alpine massif centers at target elevations, computes physically consistent incoming
longwave radiation (Konzelmann et al., 1994), writes SLF SMET/SNO/INI inputs, runs
SNOWPACK 3.7.0 across flat + 4 virtual 38-deg slopes (N, E, S, W), and builds a fast
indexed CSR archive (`index.parquet` + `profiles_2021_2025.npz`) for millisecond ML access.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests

from nivodiff.data.massifs import PILOT_MASSIFS, STUDY_MASSIFS, MassifConfig, get_massif
from nivodiff.data.snowpack_io import (
    GRAIN_TYPES,
    SnowProfile,
    SnowProfileBatch,
    collate_profiles,
    parse_snowpack_pro,
)

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_HOURLY_VARS = (
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "shortwave_radiation",
    "cloud_cover",
    "surface_pressure",
)

# Default Alpine winter seasons covering 2021-10-01 to 2025-05-31
DEFAULT_WINTERS: Tuple[Tuple[str, str, str], ...] = (
    ("2021-2022", "2021-10-01", "2022-05-31"),
    ("2022-2023", "2022-10-01", "2023-05-31"),
    ("2023-2024", "2023-10-01", "2024-05-31"),
    ("2024-2025", "2024-10-01", "2025-05-31"),
)

# Expanded 9-winter study seasons covering 2016-10-01 to 2025-05-31
STUDY_WINTERS_9Y: Tuple[Tuple[str, str, str], ...] = (
    ("2016-2017", "2016-10-01", "2017-05-31"),
    ("2017-2018", "2017-10-01", "2018-05-31"),
    ("2018-2019", "2018-10-01", "2019-05-31"),
    ("2019-2020", "2019-10-01", "2020-05-31"),
    ("2020-2021", "2020-10-01", "2021-05-31"),
    ("2021-2022", "2021-10-01", "2022-05-31"),
    ("2022-2023", "2022-10-01", "2023-05-31"),
    ("2023-2024", "2023-10-01", "2024-05-31"),
    ("2024-2025", "2024-10-01", "2025-05-31"),
)

DEFAULT_ELEVATIONS_M: Tuple[int, ...] = (2100, 2500)
PRODUCTION_ELEVATIONS_M: Tuple[int, ...] = (2100, 2500, 3000)
EXTENDED_ELEVATIONS_M: Tuple[int, ...] = (1700, 2100, 2500, 3000)
HIGH_BAND_MIN_MASSIF_MAX_M: float = 2850.0


def massif_elevations_m(
    massif_key: str,
    *,
    include_high_band: bool = True,
    include_low_band: bool = False,
) -> Tuple[int, ...]:
    """Return SNOWPACK simulation elevations for a French BRA massif.

    Default production dry-slab ladder (3-band adaptive):
      - Base bands (2100 m, 2500 m) run on all 36 massifs.
      - High alpine band (3000 m) runs adaptively on the 26 massifs with ele_max >= 2850 m,
        avoiding unphysical stations above Prealps / Basque / Corsican summits.
      - Optional low band (1700 m, ``include_low_band=True``) is reserved for future
        wet-snow / spring modeling (dry-slab ablation showed 44% wet profiles at 1700 m).
    """
    bands: List[int] = [1700, 2100, 2500] if include_low_band else [2100, 2500]
    if include_high_band:
        cfg = get_massif(massif_key)
        if float(cfg.ele_max) >= HIGH_BAND_MIN_MASSIF_MAX_M:
            bands.append(3000)
    return tuple(bands)


def nearest_massif_elevation_m(
    massif_key: str,
    site_elev_m: float,
    available: Optional[Sequence[int]] = None,
) -> int:
    """Snap a site elevation to the nearest available SNOWPACK elevation band."""
    bands = tuple(sorted(int(e) for e in (available if available is not None else massif_elevations_m(massif_key))))
    if not bands:
        return 2500
    z = float(site_elev_m)
    return min(bands, key=lambda e: (abs(z - float(e)), -e))


def vertical_band_weights(z_m: np.ndarray, elevs: Sequence[int]) -> np.ndarray:
    """Compute piecewise-linear vertical blending weights across sorted elevation bands.

    Returns an ``(N, K)`` float32 matrix whose rows sum strictly to 1.0, clamped to the
    lowest/highest band outside ``[elevs[0], elevs[-1]]``.
    """
    z = np.asarray(z_m, dtype=np.float64).reshape(-1)
    bands = np.asarray(sorted(int(e) for e in elevs), dtype=np.float64)
    k = len(bands)
    w = np.zeros((len(z), k), dtype=np.float32)
    if k == 0:
        return w
    if k == 1:
        w[:, 0] = 1.0
        return w
    z_clamped = np.clip(z, bands[0], bands[-1])
    hi_idx = np.clip(np.searchsorted(bands, z_clamped, side="right"), 1, k - 1)
    lo_idx = hi_idx - 1
    span = np.maximum(bands[hi_idx] - bands[lo_idx], 1.0)
    alpha = ((z_clamped - bands[lo_idx]) / span).astype(np.float32)
    rows = np.arange(len(z))
    w[rows, lo_idx] = 1.0 - alpha
    w[rows, hi_idx] += alpha
    return w


# Virtual slopes matching SLF SNOWPACK NUMBER_SLOPES = 5 convention:
# suffix "" = flat, "1" = N (0°), "2" = E (90°), "3" = S (180°), "4" = W (270°)
VIRTUAL_SLOPES: Tuple[Tuple[str, str, float, float], ...] = (
    ("", "FLAT", 0.0, 0.0),
    ("1", "N", 38.0, 0.0),
    ("2", "E", 38.0, 90.0),
    ("3", "S", 38.0, 180.0),
    ("4", "W", 38.0, 270.0),
)

STEFAN_BOLTZMANN = 5.670374419e-8  # W m^-2 K^-4

import shutil

# Default SNOWPACK 3.7.0 installation paths relative to repo root (with system PATH fallback)
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]
_BUNDLED_SNOWPACK_BIN = DEFAULT_REPO_ROOT / "tools" / "snowpack" / "usr" / "bin" / "snowpack"
DEFAULT_SNOWPACK_BIN = (
    _BUNDLED_SNOWPACK_BIN
    if _BUNDLED_SNOWPACK_BIN.exists()
    else Path(shutil.which("snowpack") or _BUNDLED_SNOWPACK_BIN)
)
DEFAULT_SNOWPACK_LIB = DEFAULT_REPO_ROOT / "tools" / "snowpack" / "usr" / "lib"


def compute_ilwr_konzelmann(
    ta_k: np.ndarray,
    rh_frac: np.ndarray,
    cloud_frac: np.ndarray,
) -> np.ndarray:
    """Compute incoming longwave radiation (W m^-2) via Konzelmann et al. (1994).

    Parameters
    ----------
    ta_k:
        Air temperature in Kelvin.
    rh_frac:
        Relative humidity fraction in [0, 1].
    cloud_frac:
        Fractional cloud cover in [0, 1].

    Returns
    -------
    np.ndarray
        Incoming longwave radiation ILWR in W m^-2.
    """
    ta_k = np.asarray(ta_k, dtype=np.float64)
    rh = np.clip(np.asarray(rh_frac, dtype=np.float64), 0.01, 1.0)
    cc = np.clip(np.asarray(cloud_frac, dtype=np.float64), 0.0, 1.0)

    tc = ta_k - 273.15
    # Magnus-Tetens saturation vapor pressure (Pa)
    es_pa = 611.2 * np.exp((17.67 * tc) / (tc + 243.5))
    ea_pa = np.maximum(rh * es_pa, 1.0)

    # Clear-sky emissivity (Konzelmann et al. 1994, calibrated for Alpine snow/ice)
    eps_cs = 0.23 + 0.443 * np.power(ea_pa / np.maximum(ta_k, 180.0), 1.0 / 8.0)
    eps_cs = np.clip(eps_cs, 0.45, 0.95)

    # All-sky emissivity combining clear-sky and overcast (eps_oc = 0.963, p = 3)
    eps_oc = 0.963
    c_pow = np.power(cc, 3.0)
    eps_all = eps_cs * (1.0 - c_pow) + eps_oc * c_pow
    eps_all = np.clip(eps_all, 0.45, 0.98)

    ilwr = eps_all * STEFAN_BOLTZMANN * np.power(ta_k, 4.0)
    return np.clip(ilwr, 110.0, 500.0)


def utm_zone_for_lon_lat(lon: float, lat: float) -> str:
    """Return UTM zone string (e.g. '32T') for WGS84 lon/lat."""
    zone_num = int((lon + 180.0) // 6.0) + 1
    bands = "CDEFGHJKLMNPQRSTUVWX"
    idx = int(np.clip((lat + 80.0) // 8.0, 0, len(bands) - 1))
    return f"{zone_num}{bands[idx]}"


def station_id_for(massif_key: str, elevation_m: int) -> str:
    """Build a unique short alphanumeric station ID safe for SNOWPACK virtual slope suffixes."""
    short_map = {
        "aravis": "ARA",
        "belledonne": "BEL",
        "mont_blanc": "MBL",
        "vanoise": "VAN",
        "oisans": "OIS",
        "haute_bigorre": "HBI",
    }
    if massif_key in short_map:
        prefix = short_map[massif_key]
    else:
        cfg = STUDY_MASSIFS.get(massif_key)
        prefix = f"M{cfg.bera_code:02d}" if cfg is not None else massif_key[:3].upper()
    return f"{prefix}{int(elevation_m)}"


def fetch_open_meteo_hourly(
    massif: MassifConfig | str,
    elevation_m: int,
    start_date: str,
    end_date: str,
    cache_dir: Path = DEFAULT_REPO_ROOT / "data" / "raw" / "meteo",
    force_refresh: bool = False,
    timeout: int = 60,
    max_retries: int = 8,
) -> dict:
    """Fetch and cache hourly Open-Meteo Archive JSON for a massif center and elevation."""
    cfg = get_massif(massif) if isinstance(massif, str) else massif
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{cfg.key}_{int(elevation_m)}m_{start_date}_{end_date}.json"

    if cache_path.exists() and not force_refresh:
        with cache_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    params = {
        "latitude": round(cfg.lat_center, 6),
        "longitude": round(cfg.lon_center, 6),
        "elevation": int(elevation_m),
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(OPEN_METEO_HOURLY_VARS),
        "wind_speed_unit": "ms",
        "timezone": "UTC",
    }

    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            resp = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=timeout)
            if resp.status_code == 429:
                wait_s = min(70.0, 15.0 * (attempt + 1))
                print(f"    [Open-Meteo 429] {cfg.key} {elevation_m}m -> sleeping {wait_s:.0f}s...", flush=True)
                time.sleep(wait_s)
                continue
            if resp.status_code >= 500:
                wait_s = min(30.0, 2.0 ** (attempt + 1))
                time.sleep(wait_s)
                continue
            resp.raise_for_status()
            payload = resp.json()
            if "hourly" not in payload or "time" not in payload["hourly"]:
                raise RuntimeError(f"Unexpected Open-Meteo response keys: {list(payload.keys())}")
            tmp_path = cache_path.with_suffix(".json.tmp")
            with tmp_path.open("w", encoding="utf-8") as fh:
                json.dump(payload, fh)
            tmp_path.replace(cache_path)
            time.sleep(0.8)
            return payload
        except Exception as exc:
            last_err = exc
            time.sleep(min(25.0, 2.0 ** attempt))

    raise RuntimeError(
        f"Failed to fetch Open-Meteo forcing for {cfg.key} {elevation_m}m "
        f"({start_date}..{end_date}) after {max_retries} attempts: {last_err}"
    )


def open_meteo_to_dataframe(payload: dict) -> pd.DataFrame:
    """Convert raw Open-Meteo hourly JSON payload into a clean SI-unit DataFrame."""
    hourly = payload["hourly"]
    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(hourly["time"], utc=True),
            "temperature_c": pd.to_numeric(hourly["temperature_2m"], errors="coerce"),
            "rh_pct": pd.to_numeric(hourly["relative_humidity_2m"], errors="coerce"),
            "precip_mm": pd.to_numeric(hourly["precipitation"], errors="coerce"),
            "wind_ms": pd.to_numeric(hourly["wind_speed_10m"], errors="coerce"),
            "wind_dir_deg": pd.to_numeric(hourly["wind_direction_10m"], errors="coerce"),
            "iswr_wm2": pd.to_numeric(hourly["shortwave_radiation"], errors="coerce"),
            "cloud_pct": pd.to_numeric(hourly["cloud_cover"], errors="coerce"),
            "pressure_hpa": pd.to_numeric(hourly["surface_pressure"], errors="coerce"),
        }
    )

    # Interpolate any occasional single-hour missing values safely (with physical fallbacks if an entire column is NaN)
    _col_defaults = {
        "temperature_c": -2.0,
        "rh_pct": 75.0,
        "wind_ms": 2.5,
        "wind_dir_deg": 270.0,
        "cloud_pct": 50.0,
        "pressure_hpa": 780.0,
    }
    for col, dflt in _col_defaults.items():
        if df[col].isna().any():
            df[col] = df[col].interpolate(limit_direction="both").fillna(dflt)
    for col in ("precip_mm", "iswr_wm2"):
        if df[col].isna().any():
            df[col] = df[col].fillna(0.0)

    df["TA"] = df["temperature_c"].to_numpy(dtype=np.float64) + 273.15
    df["RH"] = np.clip(df["rh_pct"].to_numpy(dtype=np.float64) / 100.0, 0.05, 1.0)
    df["VW"] = np.clip(df["wind_ms"].to_numpy(dtype=np.float64), 0.1, 60.0)
    df["DW"] = np.mod(df["wind_dir_deg"].to_numpy(dtype=np.float64), 360.0)
    df["ISWR"] = np.clip(df["iswr_wm2"].to_numpy(dtype=np.float64), 0.0, 1500.0)
    cloud_frac = np.clip(df["cloud_pct"].to_numpy(dtype=np.float64) / 100.0, 0.0, 1.0)
    df["ILWR"] = compute_ilwr_konzelmann(df["TA"].to_numpy(), df["RH"].to_numpy(), cloud_frac)
    df["PSUM"] = np.clip(df["precip_mm"].to_numpy(dtype=np.float64), 0.0, 200.0)
    df["P"] = np.clip(df["pressure_hpa"].to_numpy(dtype=np.float64) * 100.0, 50000.0, 108000.0)
    df["TSG"] = 273.15
    return df


def write_smet_file(
    df: pd.DataFrame,
    out_path: Path,
    station_id: str,
    station_name: str,
    latitude: float,
    longitude: float,
    altitude: float,
) -> Path:
    """Write hourly meteorological DataFrame to SLF SMET 1.1 ASCII format."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fields = ("timestamp", "TA", "RH", "VW", "DW", "ISWR", "ILWR", "PSUM", "P", "TSG")
    header_lines = [
        "SMET 1.1 ASCII",
        "[HEADER]",
        f"station_id       = {station_id}",
        f"station_name     = {station_name}",
        f"latitude         = {latitude:.6f}",
        f"longitude        = {longitude:.6f}",
        f"altitude         = {altitude:.1f}",
        "nodata           = -999",
        "tz               = 0",
        "source           = Open-Meteo Historical Archive (ERA5/IFS) via NivoDiff",
        "fields           = " + " ".join(fields),
        "[DATA]",
    ]

    ts_strs = df["timestamp"].dt.strftime("%Y-%m-%dT%H:%M").tolist()
    ta = df["TA"].to_numpy()
    rh = df["RH"].to_numpy()
    vw = df["VW"].to_numpy()
    dw = df["DW"].to_numpy()
    iswr = df["ISWR"].to_numpy()
    ilwr = df["ILWR"].to_numpy()
    psum = df["PSUM"].to_numpy()
    p = df["P"].to_numpy()
    tsg = df["TSG"].to_numpy()

    data_lines = [
        f"{ts_strs[i]} {ta[i]:7.2f} {rh[i]:6.3f} {vw[i]:6.2f} {dw[i]:6.1f} "
        f"{iswr[i]:7.1f} {ilwr[i]:7.1f} {psum[i]:7.3f} {p[i]:8.1f} {tsg[i]:7.2f}"
        for i in range(len(ts_strs))
    ]

    out_path.write_text("\n".join(header_lines + data_lines) + "\n", encoding="utf-8")
    return out_path


def write_bare_ground_sno_files(
    input_dir: Path,
    station_id: str,
    station_name: str,
    latitude: float,
    longitude: float,
    altitude: float,
    profile_date: str,
    slopes: Sequence[Tuple[str, str, float, float]] = VIRTUAL_SLOPES,
) -> List[Path]:
    """Write bare-ground `.sno` files for flat + virtual slopes (N, E, S, W at 38 deg)."""
    input_dir = Path(input_dir)
    input_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    for suffix, aspect_label, slope_angle, slope_azi in slopes:
        sid = f"{station_id}{suffix}"
        sname = f"{station_name}_{aspect_label}"
        sno_path = input_dir / f"{sid}.sno"
        content = "\n".join(
            [
                "SMET 1.1 ASCII",
                "[HEADER]",
                f"station_id       = {sid}",
                f"station_name     = {sname}",
                f"latitude         = {latitude:.6f}",
                f"longitude        = {longitude:.6f}",
                f"altitude         = {altitude:.1f}",
                "nodata           = -999",
                "tz               = 0",
                "source           = NivoDiff bare-ground initialization",
                f"ProfileDate      = {profile_date}",
                "HS_Last          = 0.0000",
                f"SlopeAngle       = {slope_angle:.1f}",
                f"SlopeAzi         = {slope_azi:.1f}",
                "nSoilLayerData   = 0",
                "nSnowLayerData   = 0",
                "SoilAlbedo       = 0.15",
                "BareSoil_z0      = 0.020",
                "CanopyHeight     = 0.00",
                "CanopyLeafAreaIndex = 0.00",
                "CanopyDirectThroughfall = 1.00",
                "WindScalingFactor = 1.00",
                "ErosionLevel     = 0",
                "TimeCountDeltaHS = 0.000000",
                "fields           = timestamp Layer_Thick T Vol_Frac_I Vol_Frac_W Vol_Frac_V Vol_Frac_S Rho_S Conduc_S HeatCapac_S rg rb dd sp mk mass_hoar ne CDot metamo",
                "[DATA]",
                "",
            ]
        )
        sno_path.write_text(content, encoding="utf-8")
        written.append(sno_path)

    return written


def write_snowpack_ini(
    ini_path: Path,
    input_dir: Path,
    output_dir: Path,
    station_id: str,
    experiment: str,
    utm_zone: str,
    number_slopes: int = 5,
    atmospheric_stability: str = "MO_MICHLMAYR",
    snow_redistribution: bool = True,
    calculation_step_length: float = 15.0,
    height_new_elem: float = 0.02,
) -> Path:
    """Write a valid SLF SNOWPACK 3.7.0 `.ini` configuration file."""
    ini_path = Path(ini_path)
    ini_path.parent.mkdir(parents=True, exist_ok=True)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    accum_sec = int(round(calculation_step_length * 60.0))

    ini_text = f"""[General]
BUFFER_SIZE = 370
BUFF_BEFORE = 1.5

[Input]
COORDSYS = UTM
COORDPARAM = {utm_zone}
TIME_ZONE = 0

METEO = SMET
METEOPATH = {input_dir.resolve()}
STATION1 = {station_id}.smet

SNOW = SMET
SNOWPATH = {input_dir.resolve()}
SNOWFILE1 = {station_id}

[Output]
COORDSYS = UTM
COORDPARAM = {utm_zone}
TIME_ZONE = 0

METEO = SMET
METEOPATH = {output_dir.resolve()}
SNOW = SMET
SNOW_WRITE = FALSE
EXPERIMENT = {experiment}

TS_WRITE = FALSE
HAZ_WRITE = FALSE
PROF_WRITE = TRUE
PROF_FORMAT = PRO
AGGREGATE_PRF = FALSE
PROF_START = 6.0
PROF_DAYS_BETWEEN = 1.0

[Snowpack]
CALCULATION_STEP_LENGTH = {calculation_step_length:.1f}
ROUGHNESS_LENGTH = 0.002
HEIGHT_OF_METEO_VALUES = 2.0
HEIGHT_OF_WIND_VALUE = 10.0
ENFORCE_MEASURED_SNOW_HEIGHTS = FALSE
SW_MODE = INCOMING
ATMOSPHERIC_STABILITY = {atmospheric_stability}
CANOPY = FALSE
MEAS_TSS = FALSE
CHANGE_BC = FALSE
SNP_SOIL = FALSE
SOIL_FLUX = FALSE
GEO_HEAT = 0.06

[SnowpackAdvanced]
ASSUME_RESPONSIBILITY = AGREE
ADJUST_HEIGHT_OF_METEO_VALUES = FALSE
ADJUST_HEIGHT_OF_WIND_VALUE = FALSE
MEAS_INCOMING_LONGWAVE = TRUE
NUMBER_SLOPES = {number_slopes}
PERP_TO_SLOPE = FALSE
ALLOW_ADAPTIVE_TIMESTEPPING = TRUE
HEIGHT_NEW_ELEM = {height_new_elem:.3f}
MINIMUM_L_ELEMENT = 0.005
COMBINE_ELEMENTS = TRUE
REDUCE_N_ELEMENTS = TRUE
THRESH_RAIN = 1.2
SNOW_EROSION = TRUE
SNOW_REDISTRIBUTION = {"TRUE" if snow_redistribution and number_slopes > 1 else "FALSE"}
HN_DENSITY = PARAMETERIZED
HN_DENSITY_MODEL = ZWART
ALBEDO_PARAMETERIZATION = LEHNING_2
DETECT_GRASS = FALSE
FIXED_POSITIONS = 0.25 0.5 1.0 -0.25 -0.10

[Filters]
PSUM::filter1 = min
PSUM::arg1::soft = TRUE
PSUM::arg1::min = 0.0

TA::filter1 = min_max
TA::arg1::min = 220
TA::arg1::max = 320

RH::filter1 = min_max
RH::arg1::min = 0.01
RH::arg1::max = 1.2
RH::filter2 = min_max
RH::arg2::soft = TRUE
RH::arg2::min = 0.05
RH::arg2::max = 1.0

ISWR::filter1 = min_max
ISWR::arg1::min = -10
ISWR::arg1::max = 1500
ISWR::filter2 = min_max
ISWR::arg2::soft = TRUE
ISWR::arg2::min = 0
ISWR::arg2::max = 1500

ILWR::filter1 = min_max
ILWR::arg1::min = 100
ILWR::arg1::max = 600

VW::filter1 = min_max
VW::arg1::min = -2
VW::arg1::max = 70
VW::filter2 = min_max
VW::arg2::soft = TRUE
VW::arg2::min = 0.1
VW::arg2::max = 50.0

[Interpolations1D]
WINDOW_SIZE = 86400

PSUM::resample = accumulate
PSUM::accumulate::period = {accum_sec}

VW::resample = nearest
VW::nearest::extrapolate = TRUE

DW::resample = nearest
DW::nearest::extrapolate = TRUE

[Generators]
PSUM_PH::generator1 = PRECSPLITTING
PSUM_PH::arg1::type = THRESH
PSUM_PH::arg1::snow = 274.35
"""
    ini_path.write_text(ini_text, encoding="utf-8")
    return ini_path


@dataclass
class SimulationResult:
    """Outcome of one (massif, elevation, season) SNOWPACK 3.7.0 run."""

    massif: str
    elevation_m: int
    season: str
    station_id: str
    pro_files: Dict[str, Path]  # aspect ("FLAT", "N", "E", "S", "W") -> .pro path
    returncode: int
    duration_s: float
    stdout: str
    stderr: str


def run_snowpack_season(
    massif_key: str,
    elevation_m: int,
    season_label: str,
    start_date: str,
    end_date: str,
    meteo_df: pd.DataFrame,
    work_root: Path = DEFAULT_REPO_ROOT / "data" / "processed" / "snowpack" / "runs",
    snowpack_bin: Path = DEFAULT_SNOWPACK_BIN,
    snowpack_lib: Path = DEFAULT_SNOWPACK_LIB,
    atmospheric_stability: str = "MO_MICHLMAYR",
    snow_redistribution: bool = True,
    calculation_step_length: float = 15.0,
    height_new_elem: float = 0.02,
) -> SimulationResult:
    """Prepare SMET/SNO/INI and execute SNOWPACK 3.7.0 for one station-winter."""
    cfg = get_massif(massif_key)
    sid = station_id_for(cfg.key, elevation_m)
    season_slug = season_label.replace("-", "_")
    run_dir = Path(work_root) / f"{cfg.key}_{int(elevation_m)}m_{season_slug}"
    input_dir = run_dir / "input"
    output_dir = run_dir / "output"
    ini_path = run_dir / f"{sid}_{season_slug}.ini"

    # Slice hourly forcing with 24h pre-start buffer so PSUM::resample=accumulate has prior data
    t_profile = pd.Timestamp(f"{start_date}T00:00:00Z")
    t0_buf = t_profile - pd.Timedelta(days=1)
    t1 = pd.Timestamp(f"{end_date}T23:00:00Z")
    sub = meteo_df[(meteo_df["timestamp"] >= t0_buf) & (meteo_df["timestamp"] <= t1)].reset_index(drop=True)
    if len(sub) < 48:
        raise ValueError(
            f"Insufficient forcing rows ({len(sub)}) for {cfg.key} {elevation_m}m {season_label}"
        )

    # Ensure ProfileDate is strictly after the first SMET timestamp (at least 2h after)
    min_profile_ts = sub["timestamp"].iloc[0] + pd.Timedelta(hours=2)
    actual_profile_ts = max(t_profile, min_profile_ts)
    profile_date = actual_profile_ts.strftime("%Y-%m-%dT%H:%M")
    end_arg = sub["timestamp"].iloc[-1].strftime("%Y-%m-%dT%H:%M")
    utm_zone = utm_zone_for_lon_lat(cfg.lon_center, cfg.lat_center)
    station_name = f"{cfg.name}_{int(elevation_m)}m"

    write_smet_file(
        df=sub,
        out_path=input_dir / f"{sid}.smet",
        station_id=sid,
        station_name=station_name,
        latitude=cfg.lat_center,
        longitude=cfg.lon_center,
        altitude=float(elevation_m),
    )
    write_bare_ground_sno_files(
        input_dir=input_dir,
        station_id=sid,
        station_name=station_name,
        latitude=cfg.lat_center,
        longitude=cfg.lon_center,
        altitude=float(elevation_m),
        profile_date=profile_date,
    )
    experiment = f"s{season_slug}"
    write_snowpack_ini(
        ini_path=ini_path,
        input_dir=input_dir,
        output_dir=output_dir,
        station_id=sid,
        experiment=experiment,
        utm_zone=utm_zone,
        number_slopes=len(VIRTUAL_SLOPES),
        atmospheric_stability=atmospheric_stability,
        snow_redistribution=snow_redistribution,
        calculation_step_length=calculation_step_length,
        height_new_elem=height_new_elem,
    )

    env = os.environ.copy()
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    lib_str = str(Path(snowpack_lib).resolve())
    env["LD_LIBRARY_PATH"] = f"{lib_str}:{existing_ld}" if existing_ld else lib_str

    cmd = [str(Path(snowpack_bin).resolve()), "-c", str(ini_path.resolve()), "-e", end_arg]
    t_start = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(run_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    duration_s = time.perf_counter() - t_start

    if proc.returncode != 0:
        raise RuntimeError(
            f"SNOWPACK failed (rc={proc.returncode}) for {cfg.key} {elevation_m}m {season_label}:\n"
            f"CMD: {' '.join(cmd)}\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )

    pro_files: Dict[str, Path] = {}
    for suffix, aspect_label, _, _ in VIRTUAL_SLOPES:
        candidate = output_dir / f"{sid}{suffix}_{experiment}.pro"
        if not candidate.exists():
            # Fallback glob in case SNOWPACK omits experiment suffix
            matches = sorted(output_dir.glob(f"{sid}{suffix}_*.pro"))
            if not matches:
                raise FileNotFoundError(
                    f"Expected SNOWPACK .pro output not found for slope {aspect_label} in {output_dir}"
                )
            candidate = matches[0]
        pro_files[aspect_label] = candidate

    return SimulationResult(
        massif=cfg.key,
        elevation_m=int(elevation_m),
        season=season_label,
        station_id=sid,
        pro_files=pro_files,
        returncode=proc.returncode,
        duration_s=duration_s,
        stdout=proc.stdout,
        stderr=proc.stderr,
    )


def load_existing_snowpack_run(
    massif_key: str,
    elevation_m: int,
    season_label: str,
    search_roots: Sequence[Path],
    min_pro_bytes: int = 1000,
) -> Optional[SimulationResult]:
    """Return a SimulationResult if all 5 virtual-slope .pro outputs already exist."""
    cfg = get_massif(massif_key)
    sid = station_id_for(cfg.key, elevation_m)
    season_slug = season_label.replace("-", "_")
    experiment = f"s{season_slug}"

    for root in search_roots:
        output_dir = Path(root) / f"{cfg.key}_{int(elevation_m)}m_{season_slug}" / "output"
        if not output_dir.is_dir():
            continue
        pro_files: Dict[str, Path] = {}
        complete = True
        for suffix, aspect_label, _, _ in VIRTUAL_SLOPES:
            candidate = output_dir / f"{sid}{suffix}_{experiment}.pro"
            if not candidate.exists():
                matches = sorted(output_dir.glob(f"{sid}{suffix}_*.pro"))
                candidate = matches[0] if matches else candidate
            if not candidate.is_file() or candidate.stat().st_size < min_pro_bytes:
                complete = False
                break
            pro_files[aspect_label] = candidate
        if complete:
            return SimulationResult(
                massif=cfg.key,
                elevation_m=int(elevation_m),
                season=season_label,
                station_id=sid,
                pro_files=pro_files,
                returncode=0,
                duration_s=0.0,
                stdout="",
                stderr="",
            )
    return None


def _parse_pro_timestamp_to_iso_date(ts_str: Optional[str]) -> str:
    """Convert SNOWPACK `.pro` timestamp ('DD.MM.YYYY HH:MM:SS' or ISO) to 'YYYY-MM-DD'."""
    if not ts_str:
        return ""
    s = ts_str.strip()
    if "." in s and len(s) >= 10:
        # DD.MM.YYYY HH:MM:SS
        date_part = s.split()[0]
        d, m, y = date_part.split(".")
        return f"{y}-{m}-{d}"
    return s[:10]


def build_snowpack_archive(
    sim_results: Sequence[SimulationResult],
    out_dir: Path = DEFAULT_REPO_ROOT / "data" / "processed" / "snowpack",
    npz_name: str = "profiles_2021_2025.npz",
    index_name: str = "index.parquet",
) -> Tuple[pd.DataFrame, Path, Path]:
    """Parse all `.pro` outputs and pack into a fast CSR `.npz` + `index.parquet`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / npz_name
    index_path = out_dir / index_name

    records: List[dict] = []
    offsets: List[int] = [0]
    thickness_chunks: List[np.ndarray] = []
    density_chunks: List[np.ndarray] = []
    temp_chunks: List[np.ndarray] = []
    gsize_chunks: List[np.ndarray] = []
    gtype_chunks: List[np.ndarray] = []
    lwc_chunks: List[np.ndarray] = []

    cursor = 0
    seen_keys: set[Tuple[str, int, str, str]] = set()

    for res in sim_results:
        for aspect, pro_path in res.pro_files.items():
            profiles = parse_snowpack_pro(pro_path)
            for prof in profiles:
                date_str = _parse_pro_timestamp_to_iso_date(prof.timestamp)
                key = (res.massif, res.elevation_m, aspect, date_str)
                if key in seen_keys:
                    continue
                seen_keys.add(key)

                n = prof.num_layers
                h = prof.thickness
                rho = prof.density
                temp = prof.temperature
                gs = prof.grain_size
                gt = prof.grain_type
                lwc = prof.lwc

                depth_m = float(np.sum(h))
                swe = float(np.sum(h * rho))
                mean_rho = swe / max(depth_m, 1e-6)
                pwl_mask = (gt == 3) | (gt == 4) | (gt == 5)
                pwl_thick = float(np.sum(h[pwl_mask])) if np.any(pwl_mask) else 0.0

                profile_idx = len(records)
                records.append(
                    {
                        "profile_idx": profile_idx,
                        "massif": res.massif,
                        "elevation_m": int(res.elevation_m),
                        "aspect": aspect,
                        "date": date_str,
                        "timestamp": prof.timestamp or "",
                        "season": res.season,
                        "station_id": res.station_id,
                        "num_layers": int(n),
                        "snow_depth_m": depth_m,
                        "swe_kg_m2": swe,
                        "mean_density": mean_rho,
                        "max_density": float(np.max(rho)),
                        "min_temp_k": float(np.min(temp)),
                        "surface_temp_k": float(temp[0]),
                        "mean_lwc": float(np.sum(h * lwc) / max(depth_m, 1e-6)),
                        "has_pwl": bool(np.any(pwl_mask)),
                        "has_fc": bool(np.any(gt == 3)),
                        "has_dh": bool(np.any(gt == 4)),
                        "has_sh": bool(np.any(gt == 5)),
                        "has_mf": bool(np.any(gt == 6)),
                        "pwl_thickness_m": pwl_thick,
                        "pro_path": str(pro_path.resolve()),
                    }
                )

                thickness_chunks.append(h.astype(np.float32, copy=False))
                density_chunks.append(rho.astype(np.float32, copy=False))
                temp_chunks.append(temp.astype(np.float32, copy=False))
                gsize_chunks.append(gs.astype(np.float32, copy=False))
                gtype_chunks.append(gt.astype(np.int8, copy=False))
                lwc_chunks.append(lwc.astype(np.float32, copy=False))
                cursor += n
                offsets.append(cursor)

    if not records:
        raise RuntimeError("No snow profiles were parsed from SNOWPACK .pro outputs.")

    index_df = pd.DataFrame(records)
    index_df = index_df.sort_values(
        ["massif", "elevation_m", "aspect", "date"], kind="mergesort"
    ).reset_index(drop=True)

    # Note: keep original profile_idx pointing to CSR slot in npz
    np.savez(
        npz_path,
        offsets=np.asarray(offsets, dtype=np.int64),
        thickness=np.concatenate(thickness_chunks),
        density=np.concatenate(density_chunks),
        temperature=np.concatenate(temp_chunks),
        grain_size=np.concatenate(gsize_chunks),
        grain_type=np.concatenate(gtype_chunks),
        lwc=np.concatenate(lwc_chunks),
    )
    index_df.to_parquet(index_path, index=False)
    return index_df, index_path, npz_path


class SnowpackArchive:
    """Millisecond random-access loader for packed SNOWPACK daily profiles."""

    def __init__(
        self,
        archive_dir: Path = DEFAULT_REPO_ROOT / "data" / "processed" / "snowpack",
        index_name: str = "index.parquet",
        npz_name: Optional[str] = None,
    ) -> None:
        self.archive_dir = Path(archive_dir)
        self.index_path = self.archive_dir / index_name
        if npz_name is not None:
            self.npz_path = self.archive_dir / npz_name
        else:
            default_npz = self.archive_dir / "profiles_2021_2025.npz"
            if default_npz.exists():
                self.npz_path = default_npz
            else:
                candidates = sorted(self.archive_dir.glob("profiles_*.npz"))
                if not candidates:
                    candidates = sorted(self.archive_dir.glob("*.npz"))
                if not candidates:
                    raise FileNotFoundError(
                        f"No SNOWPACK profile .npz archive found in {self.archive_dir}"
                    )
                self.npz_path = candidates[-1]
        self.index = pd.read_parquet(self.index_path)

        with np.load(self.npz_path) as data:
            self._offsets = data["offsets"]
            self._thickness = data["thickness"]
            self._density = data["density"]
            self._temperature = data["temperature"]
            self._grain_size = data["grain_size"]
            self._grain_type = data["grain_type"]
            self._lwc = data["lwc"]

        # Fast dict lookup: (massif, elevation_m, aspect, date) -> (profile_idx, timestamp)
        self._lookup: Dict[Tuple[str, int, str, str], Tuple[int, str]] = {}
        for row in self.index.itertuples(index=False):
            self._lookup[(str(row.massif), int(row.elevation_m), str(row.aspect), str(row.date))] = (
                int(row.profile_idx),
                str(row.timestamp),
            )

    def __len__(self) -> int:
        return len(self.index)

    def _slice_profile(self, profile_idx: int, timestamp: str, meta: Optional[dict] = None) -> SnowProfile:
        a = int(self._offsets[profile_idx])
        b = int(self._offsets[profile_idx + 1])
        return SnowProfile(
            thickness=self._thickness[a:b].copy(),
            density=self._density[a:b].copy(),
            temperature=self._temperature[a:b].copy(),
            grain_size=self._grain_size[a:b].copy(),
            grain_type=self._grain_type[a:b].astype(np.int64),
            lwc=self._lwc[a:b].copy(),
            timestamp=timestamp,
            metadata=meta,
        )

    def get_profile(
        self,
        massif: str,
        elevation_m: int,
        aspect: str,
        date: str,
    ) -> Optional[SnowProfile]:
        """Return the top-to-bottom SnowProfile for (massif, elevation_m, aspect, YYYY-MM-DD)."""
        key = (massif.lower().replace("-", "_"), int(elevation_m), aspect.upper(), str(date)[:10])
        hit = self._lookup.get(key)
        if hit is None:
            return None
        pidx, ts = hit
        return self._slice_profile(
            pidx,
            ts,
            meta={"massif": key[0], "elevation_m": key[1], "aspect": key[2], "date": key[3]},
        )

    def get_profiles_batch(
        self,
        keys: Iterable[Tuple[str, int, str, str]],
    ) -> Tuple[SnowProfileBatch, List[Tuple[str, int, str, str]]]:
        """Load and collate a list of (massif, elevation_m, aspect, date) keys."""
        found_profiles: List[SnowProfile] = []
        found_keys: List[Tuple[str, int, str, str]] = []
        for k in keys:
            prof = self.get_profile(*k)
            if prof is not None:
                found_profiles.append(prof)
                found_keys.append(k)
        return collate_profiles(found_profiles), found_keys


def summarize_archive(archive: SnowpackArchive) -> dict:
    """Compute sanity statistics (snow depths, densities, grain-type distribution, PWL %)."""
    df = archive.index
    gt = archive._grain_type
    h = archive._thickness
    total_h = float(np.sum(h))
    grain_thickness_share = {
        name: float(np.sum(h[gt == code]) / max(total_h, 1e-9))
        for code, name in GRAIN_TYPES.items()
    }
    grain_layer_share = {
        name: float(np.mean(gt == code))
        for code, name in GRAIN_TYPES.items()
    }

    max_depth_by_station = (
        df.groupby(["massif", "elevation_m", "season"])["snow_depth_m"]
        .max()
        .reset_index()
    )

    by_massif: Dict[str, dict] = {}
    for massif_name, grp in df.groupby("massif", sort=True):
        by_massif[str(massif_name)] = {
            "num_profiles": int(len(grp)),
            "num_seasons": int(grp["season"].nunique()),
            "mean_layers_per_profile": float(grp["num_layers"].mean()),
            "median_snow_depth_m": float(grp["snow_depth_m"].median()),
            "mean_snow_depth_m": float(grp["snow_depth_m"].mean()),
            "max_snow_depth_m": float(grp["snow_depth_m"].max()),
            "pct_profiles_with_pwl": float(100.0 * grp["has_pwl"].mean()),
            "pct_profiles_with_fc": float(100.0 * grp["has_fc"].mean()),
            "pct_profiles_with_dh": float(100.0 * grp["has_dh"].mean()),
            "pct_profiles_with_sh": float(100.0 * grp["has_sh"].mean()),
            "pct_profiles_with_mf": float(100.0 * grp["has_mf"].mean()),
        }

    return {
        "num_profiles": int(len(df)),
        "num_station_slopes": int(df.groupby(["massif", "elevation_m", "aspect"]).ngroups),
        "total_layers": int(len(h)),
        "mean_layers_per_profile": float(df["num_layers"].mean()),
        "max_snow_depth_m": float(df["snow_depth_m"].max()),
        "median_snow_depth_m": float(df["snow_depth_m"].median()),
        "density_p05_p50_p95": [
            float(np.percentile(archive._density, 5)),
            float(np.percentile(archive._density, 50)),
            float(np.percentile(archive._density, 95)),
        ],
        "pct_profiles_with_pwl": float(100.0 * df["has_pwl"].mean()),
        "pct_profiles_with_fc": float(100.0 * df["has_fc"].mean()),
        "pct_profiles_with_dh": float(100.0 * df["has_dh"].mean()),
        "pct_profiles_with_sh": float(100.0 * df["has_sh"].mean()),
        "pct_profiles_with_mf": float(100.0 * df["has_mf"].mean()),
        "grain_thickness_share_pct": {k: round(100.0 * v, 2) for k, v in grain_thickness_share.items()},
        "grain_layer_share_pct": {k: round(100.0 * v, 2) for k, v in grain_layer_share.items()},
        "by_massif": by_massif,
        "max_depth_by_station_season": max_depth_by_station.to_dict(orient="records"),
    }
