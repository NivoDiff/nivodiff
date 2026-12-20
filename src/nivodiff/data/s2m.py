"""AERIS S2M (SAFRAN-SURFEX/ISBA-Crocus-MEPRA) NetCDF reader & SNOWPACK bridge.

Supports S2M reanalysis v2020.2 / v2024.1 (Vernay et al., 2022, ESSD 14:1707-1733,
DOI: 10.25326/37, CC BY 4.0) across all 36 official French BRA massifs:
  - 23 French Alps massifs   (massif_num 1..23)
  -  2 Corsica massifs       (massif_num 40..41)
  - 11 Pyrenees + Andorra    (massif_num 64..74)

Provides:
  1. ``discover_s2m_files``: locates ``FORCING_*.nc`` (SAFRAN hourly) and ``PRO_*.nc``
     (Crocus daily 06:00 UTC + official MEPRA stability indices) under a directory.
  2. ``extract_safran_hourly`` / ``safran_hourly_to_daily_features``: converts SAFRAN
     hourly NetCDF fields directly into SLF SNOWPACK SMET DataFrames (preserving
     native SAFRAN ``LWdown``, ``Snowf``, ``Rainf``, ``DIR_SWdown+SCA_SWdown``) and
     daily meteorological feature tables drop-in compatible with NivoDiff.
  3. ``extract_s2m_pro_for_outings``: fast vectorized extraction of official Météo-France
     MEPRA indices (``ACC_LEV``, ``NAT_LEV``, ``DEP_HIG``, ``DEP_MOD``, ``AVA_TYP``)
     and Crocus snowpack diagnostics (``DSN_T_ISBA``, ``WSN_T_ISBA``, ``SD_*DY_ISBA``,
     ``SWE_*DY_ISBA``, ``RAMSOND_ISBA``, ``WET_TH_ISBA``, ``REFRZTH_ISBA``, etc.)
     at full 300 m × 8-aspect × 40°/20° S2M resolution.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import netCDF4 as nc
import numpy as np
import pandas as pd

from nivodiff.data.massifs import ALL_FRANCE_MASSIFS
from nivodiff.data.snowpack_runner import compute_ilwr_konzelmann

# Verified 1:1 against official AERIS S2M shapefiles (massifs_{alpes,pyrenees,corse}_2154.dbf)
S2M_MASSIF_NUM_TO_KEY: Dict[int, str] = {
    cfg.bera_code: key for key, cfg in ALL_FRANCE_MASSIFS.items()
}
KEY_TO_S2M_MASSIF_NUM: Dict[str, int] = {
    key: cfg.bera_code for key, cfg in ALL_FRANCE_MASSIFS.items()
}

# Table 7 (MEPRA stability) + Table 4 (Crocus bulk snowpack) + Table 5 (surface fluxes)
MEPRA_VARS: Tuple[str, ...] = (
    "ACC_LEV",
    "NAT_LEV",
    "DEP_HIG",
    "DEP_MOD",
    "AVA_TYP",
)

CROCUS_PRO_VARS: Tuple[str, ...] = (
    "DSN_T_ISBA",
    "WSN_T_ISBA",
    "TS_ISBA",
    "SD_1DY_ISBA",
    "SD_3DY_ISBA",
    "SD_5DY_ISBA",
    "SD_7DY_ISBA",
    "SWE_1DY_ISBA",
    "SWE_3DY_ISBA",
    "SWE_5DY_ISBA",
    "SWE_7DY_ISBA",
    "RAMSOND_ISBA",
    "WET_TH_ISBA",
    "REFRZTH_ISBA",
    "TALB_ISBA",
    "SNOMLT_ISBA",
    "RAINF_ISBA",
)

ALL_PRO_EXTRACT_VARS: Tuple[str, ...] = MEPRA_VARS + CROCUS_PRO_VARS


@dataclass(frozen=True)
class S2MFileInventory:
    """Categorized S2M NetCDF files discovered on disk."""

    forcing_flat: Tuple[Path, ...]
    forcing_allslopes: Tuple[Path, ...]
    pro_flat: Tuple[Path, ...]
    pro_allslopes: Tuple[Path, ...]


def _read_var_1d(ds: nc.Dataset, names: Sequence[str], default_val: float = np.nan) -> Optional[np.ndarray]:
    """Read the first matching 1D geometry variable as a float64 numpy array."""
    for name in names:
        if name in ds.variables:
            raw = ds.variables[name][:]
            if np.ma.isMaskedArray(raw):
                arr = np.ma.filled(raw.astype(np.float64), default_val)
            else:
                arr = np.asarray(raw, dtype=np.float64)
            return arr.reshape(-1)
    return None


def _decode_time_utc(ds: nc.Dataset, var_name: str = "time") -> pd.DatetimeIndex:
    """Decode CF-compliant NetCDF time axis into a UTC pandas DatetimeIndex."""
    tvar = ds.variables[var_name]
    units = getattr(tvar, "units", None)
    calendar = getattr(tvar, "calendar", "standard")
    raw = tvar[:]
    if np.ma.isMaskedArray(raw):
        raw = raw.compressed()
    if units is None:
        raise ValueError(f"NetCDF variable '{var_name}' is missing CF 'units' attribute")
    dates = nc.num2date(raw, units=units, calendar=calendar, only_use_cftime_datetimes=False)
    iso = [
        f"{d.year:04d}-{d.month:02d}-{d.day:02d}T{d.hour:02d}:{d.minute:02d}:{d.second:02d}Z"
        for d in dates
    ]
    return pd.to_datetime(iso, utc=True)


def _classify_nc_file(path: Path) -> Tuple[str, str]:
    """Return (kind, geometry) where kind in {'forcing', 'pro', 'other'} and geometry in {'flat', 'allslopes'}."""
    uname = path.name.upper()
    if "FORCING" in uname:
        kind = "forcing"
    elif uname.startswith("PRO_") or "_PRO_" in uname or "/PRO/" in str(path).upper():
        kind = "pro"
    else:
        kind = "other"

    with nc.Dataset(path, "r") as ds:
        if kind == "other":
            if "Tair" in ds.variables and ("Rainf" in ds.variables or "Snowf" in ds.variables):
                kind = "forcing"
            elif "DSN_T_ISBA" in ds.variables or "ACC_LEV" in ds.variables:
                kind = "pro"
        slopes = _read_var_1d(ds, ("slope", "SLOPE", "UREF_SLOPE"))
        if slopes is not None and np.any(np.isfinite(slopes) & (slopes > 1.0)):
            geom = "allslopes"
        else:
            geom = "flat"
    return kind, geom


def discover_s2m_files(root_dir: Path | str) -> S2MFileInventory:
    """Scan ``root_dir`` recursively for S2M FORCING and PRO NetCDF files."""
    root = Path(root_dir)
    if not root.exists():
        return S2MFileInventory((), (), (), ())

    f_flat: List[Path] = []
    f_all: List[Path] = []
    p_flat: List[Path] = []
    p_all: List[Path] = []

    for path in sorted(root.rglob("*.nc")):
        try:
            kind, geom = _classify_nc_file(path)
        except Exception:
            continue
        if kind == "forcing":
            (f_all if geom == "allslopes" else f_flat).append(path)
        elif kind == "pro":
            (p_all if geom == "allslopes" else p_flat).append(path)

    return S2MFileInventory(
        forcing_flat=tuple(f_flat),
        forcing_allslopes=tuple(f_all),
        pro_flat=tuple(p_flat),
        pro_allslopes=tuple(p_all),
    )


def _qair_to_rh_pct(qair: np.ndarray, ta_k: np.ndarray, psurf_pa: np.ndarray) -> np.ndarray:
    """Convert specific humidity [kg/kg] to relative humidity [%]."""
    tc = ta_k - 273.15
    es_pa = 611.2 * np.exp((17.67 * tc) / np.maximum(tc + 243.5, 1.0))
    e_pa = (qair * psurf_pa) / np.maximum(0.622 + 0.378 * qair, 1e-6)
    return np.clip(100.0 * e_pa / np.maximum(es_pa, 1.0), 5.0, 100.0)


def _select_point_index(
    massif_arr: np.ndarray,
    zs_arr: np.ndarray,
    slope_arr: Optional[np.ndarray],
    aspect_arr: Optional[np.ndarray],
    massif_num: int,
    target_elev_m: float,
    target_slope: float = 0.0,
    target_aspect_deg: Optional[float] = None,
) -> Optional[Tuple[int, float]]:
    """Find the best matching Number_of_points index and actual elevation ZS."""
    mask = np.isfinite(massif_arr) & (np.rint(massif_arr).astype(int) == int(massif_num))
    if not np.any(mask):
        return None

    if slope_arr is not None:
        smask = mask & np.isfinite(slope_arr) & (np.abs(slope_arr - target_slope) <= 1.0)
        if np.any(smask):
            mask = smask

    if target_aspect_deg is not None and target_slope > 1.0 and aspect_arr is not None:
        # Snap requested azimuth to nearest 45-deg S2M aspect (0, 45, ..., 315)
        snapped_asp = float(int(round(target_aspect_deg / 45.0) * 45) % 360)
        valid_asp = mask & np.isfinite(aspect_arr) & (aspect_arr >= -0.5)
        if np.any(valid_asp):
            asp_norm = np.mod(np.rint(aspect_arr), 360.0)
            amask = valid_asp & (asp_norm == snapped_asp)
            if np.any(amask):
                mask = amask

    idxs = np.flatnonzero(mask)
    if len(idxs) == 0:
        return None
    dz = np.abs(zs_arr[idxs] - float(target_elev_m))
    best_i = int(idxs[int(np.argmin(dz))])
    return best_i, float(zs_arr[best_i])


def extract_safran_hourly(
    forcing_paths: Sequence[Path | str],
    massif_key: str,
    target_elev_m: float,
    *,
    target_slope: float = 0.0,
    target_aspect_deg: Optional[float] = None,
) -> Tuple[pd.DataFrame, float]:
    """Extract concatenated hourly SAFRAN forcing for one massif & elevation band.

    Returns
    -------
    (df, actual_zs_m)
        ``df`` has both SMET-ready columns (``timestamp, TA, RH, VW, DW, ISWR, ILWR,
        PSUM, P, TSG``) and native SAFRAN diagnostics (``temperature_c, rh_pct,
        rain_mm, snow_mm, precip_mm, wind_ms, wind_dir_deg, cloud_pct,
        iso_zero_m, rain_snow_limit_m``).
    """
    if massif_key not in KEY_TO_S2M_MASSIF_NUM:
        raise KeyError(f"Unknown massif key: {massif_key}")
    mnum = KEY_TO_S2M_MASSIF_NUM[massif_key]

    chunks: List[pd.DataFrame] = []
    actual_zs: Optional[float] = None

    for path in sorted(Path(p) for p in forcing_paths):
        with nc.Dataset(path, "r") as ds:
            m_arr = _read_var_1d(ds, ("massif_number", "massif_num"))
            zs_arr = _read_var_1d(ds, ("ZS", "zs"))
            if m_arr is None or zs_arr is None:
                continue
            s_arr = _read_var_1d(ds, ("slope", "SLOPE"))
            a_arr = _read_var_1d(ds, ("aspect", "ASPECT"))
            sel = _select_point_index(
                m_arr, zs_arr, s_arr, a_arr, mnum, target_elev_m, target_slope, target_aspect_deg
            )
            if sel is None:
                continue
            pt_idx, pt_zs = sel
            actual_zs = pt_zs

            ts = _decode_time_utc(ds, "time")
            n_t = len(ts)

            def _col(names: Sequence[str], default: float) -> np.ndarray:
                for vn in names:
                    if vn in ds.variables:
                        v = ds.variables[vn]
                        raw = v[:, pt_idx] if v.ndim == 2 else v[:]
                        if np.ma.isMaskedArray(raw):
                            arr = np.ma.filled(raw.astype(np.float64), np.nan)
                        else:
                            arr = np.asarray(raw, dtype=np.float64)
                        return arr.reshape(n_t)
                return np.full(n_t, default, dtype=np.float64)

            ta_k = _col(("Tair",), 271.15)
            psurf = _col(("PSurf",), 78000.0)
            if "HUMREL" in ds.variables:
                rh_pct = _col(("HUMREL",), 75.0)
            elif "Qair" in ds.variables:
                rh_pct = _qair_to_rh_pct(_col(("Qair",), 0.003), ta_k, psurf)
            else:
                rh_pct = np.full(n_t, 75.0, dtype=np.float64)

            # SAFRAN fluxes are kg m^-2 s^-1 == mm s^-1 -> multiply by 3600 for mm/h
            rain_mm = np.clip(_col(("Rainf",), 0.0) * 3600.0, 0.0, 200.0)
            snow_mm = np.clip(_col(("Snowf",), 0.0) * 3600.0, 0.0, 200.0)
            precip_mm = np.clip(rain_mm + snow_mm, 0.0, 200.0)

            wind_ms = _col(("Wind",), 2.5)
            wind_dir = _col(("Wind_DIR",), 270.0)
            dir_sw = np.clip(_col(("DIR_SWdown",), 0.0), 0.0, 1500.0)
            sca_sw = np.clip(_col(("SCA_SWdown",), 0.0), 0.0, 1500.0)
            iswr = np.clip(dir_sw + sca_sw, 0.0, 1500.0)
            neb = np.clip(_col(("NEB",), 0.5), 0.0, 1.0)
            if "LWdown" in ds.variables:
                ilwr = np.clip(_col(("LWdown",), np.nan), 110.0, 500.0)
                if np.any(~np.isfinite(ilwr)):
                    fallback = compute_ilwr_konzelmann(ta_k, np.clip(rh_pct / 100.0, 0.05, 1.0), neb)
                    ilwr = np.where(np.isfinite(ilwr), ilwr, fallback)
            else:
                ilwr = compute_ilwr_konzelmann(ta_k, np.clip(rh_pct / 100.0, 0.05, 1.0), neb)

            iso_zero = _col(("isoZeroAltitude",), np.nan)
            rain_snow_lim = _col(("rainSnowLimit",), np.nan)

            chunk = pd.DataFrame(
                {
                    "timestamp": ts,
                    "temperature_c": ta_k - 273.15,
                    "rh_pct": rh_pct,
                    "rain_mm": rain_mm,
                    "snow_mm": snow_mm,
                    "precip_mm": precip_mm,
                    "wind_ms": wind_ms,
                    "wind_dir_deg": wind_dir,
                    "iswr_wm2": iswr,
                    "ilwr_wm2": ilwr,
                    "cloud_pct": neb * 100.0,
                    "pressure_pa": psurf,
                    "iso_zero_m": iso_zero,
                    "rain_snow_limit_m": rain_snow_lim,
                }
            )
            chunks.append(chunk)

    if not chunks or actual_zs is None:
        raise FileNotFoundError(
            f"No SAFRAN FORCING data found for massif={massif_key} (num={mnum}) "
            f"elev={target_elev_m}m across {len(forcing_paths)} files."
        )

    df = pd.concat(chunks, ignore_index=True)
    df = df.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)

    # Clean occasional NaNs identically to snowpack_runner.open_meteo_to_dataframe
    defaults = {
        "temperature_c": -2.0,
        "rh_pct": 75.0,
        "wind_ms": 2.5,
        "wind_dir_deg": 270.0,
        "cloud_pct": 50.0,
        "pressure_pa": 78000.0,
        "ilwr_wm2": 260.0,
    }
    for col, dflt in defaults.items():
        if df[col].isna().any():
            df[col] = df[col].interpolate(limit_direction="both").fillna(dflt)
    for col in ("rain_mm", "snow_mm", "precip_mm", "iswr_wm2"):
        if df[col].isna().any():
            df[col] = df[col].fillna(0.0)

    # Exact SLF SNOWPACK SMET columns
    df["TA"] = df["temperature_c"].to_numpy(dtype=np.float64) + 273.15
    df["RH"] = np.clip(df["rh_pct"].to_numpy(dtype=np.float64) / 100.0, 0.05, 1.0)
    df["VW"] = np.clip(df["wind_ms"].to_numpy(dtype=np.float64), 0.1, 60.0)
    df["DW"] = np.mod(df["wind_dir_deg"].to_numpy(dtype=np.float64), 360.0)
    df["ISWR"] = np.clip(df["iswr_wm2"].to_numpy(dtype=np.float64), 0.0, 1500.0)
    df["ILWR"] = np.clip(df["ilwr_wm2"].to_numpy(dtype=np.float64), 110.0, 500.0)
    df["PSUM"] = np.clip(df["precip_mm"].to_numpy(dtype=np.float64), 0.0, 200.0)
    df["P"] = np.clip(df["pressure_pa"].to_numpy(dtype=np.float64), 50000.0, 108000.0)
    df["TSG"] = 273.15
    return df, actual_zs


def safran_hourly_to_daily_features(
    hourly_df: pd.DataFrame,
    massif_key: str,
    sim_elev: int,
    actual_zs_m: float,
) -> pd.DataFrame:
    """Aggregate hourly SAFRAN DataFrame into daily NivoDiff meteorological features.

    Drop-in compatible with ``load_meteo_daily_features`` from
    ``scripts/run_study_benchmark_9y.py``, while using SAFRAN's native solid
    precipitation ``Snowf`` instead of a 1 degC temperature threshold.
    """
    vw = hourly_df["VW"].to_numpy(dtype=np.float64)
    dw_rad = np.deg2rad(hourly_df["DW"].to_numpy(dtype=np.float64))
    w_flux = np.power(np.clip(vw, 0.0, None), 3.0)

    tmp = pd.DataFrame(
        {
            "date": pd.to_datetime(hourly_df["timestamp"]).dt.tz_localize(None).dt.normalize(),
            "ta": hourly_df["temperature_c"].to_numpy(dtype=np.float32),
            "precip": hourly_df["precip_mm"].to_numpy(dtype=np.float32),
            "snow_mm": hourly_df["snow_mm"].to_numpy(dtype=np.float32),
            "rain_mm": hourly_df["rain_mm"].to_numpy(dtype=np.float32),
            "vw": vw.astype(np.float32),
            "ux_flux": (w_flux * np.sin(dw_rad)).astype(np.float32),
            "uy_flux": (w_flux * np.cos(dw_rad)).astype(np.float32),
            "iso_zero_m": hourly_df["iso_zero_m"].to_numpy(dtype=np.float32),
            "rain_snow_limit_m": hourly_df["rain_snow_limit_m"].to_numpy(dtype=np.float32),
        }
    )

    daily = (
        tmp.groupby("date", as_index=False)
        .agg(
            ta24_mean=("ta", "mean"),
            ta24_max=("ta", "max"),
            snow24_mm=("snow_mm", "sum"),
            rain24_mm=("rain_mm", "sum"),
            precip24_mm=("precip", "sum"),
            vw24_mean=("vw", "mean"),
            vw24_max=("vw", "max"),
            ux_day=("ux_flux", "sum"),
            uy_day=("uy_flux", "sum"),
            iso_zero_24m=("iso_zero_m", "mean"),
            rain_snow_lim_24m=("rain_snow_limit_m", "mean"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )

    daily["snow72_mm"] = daily["snow24_mm"].rolling(3, min_periods=1).sum()
    daily["snow7d_mm"] = daily["snow24_mm"].rolling(7, min_periods=1).sum()
    daily["vw72_max"] = daily["vw24_max"].rolling(3, min_periods=1).max()
    daily["vw72_mean"] = daily["vw24_mean"].rolling(3, min_periods=1).mean()
    daily["wind_drift_idx"] = daily["snow72_mm"] * daily["vw72_mean"] / 10.0

    ux72 = daily["ux_day"].rolling(3, min_periods=1).sum()
    uy72 = daily["uy_day"].rolling(3, min_periods=1).sum()
    daily["wind72_dir_from_deg"] = (np.degrees(np.arctan2(ux72, uy72)) + 360.0) % 360.0
    daily["massif"] = massif_key
    daily["sim_elev"] = int(sim_elev)
    daily["safran_zs_m"] = float(actual_zs_m)
    return daily


def extract_s2m_pro_for_outings(
    pro_paths: Sequence[Path | str],
    outings_df: pd.DataFrame,
    *,
    vars_to_extract: Sequence[str] = ALL_PRO_EXTRACT_VARS,
    target_slope: float = 40.0,
    elev_col: str = "elevation_max",
    fallback_elev_col: str = "dem_elevation_m",
    aspect_col: str = "eff_aspect_deg",
    date_col: str = "event_date",
) -> pd.DataFrame:
    """Extract official S2M Crocus + MEPRA diagnostics aligned to field outings.

    Matches each outing by:
      - exact ``massif_num`` (1..23, 40..41, 64..74)
      - nearest available 300 m ``ZS`` elevation band in that massif
      - nearest 45° S2M aspect (0, 45, 90, 135, 180, 225, 270, 315)
      - ``slope == target_slope`` (default 40°, where MEPRA ``ACC_LEV`` / ``NAT_LEV`` are defined)
      - exact 06:00 UTC calendar date

    Also computes ``s2m_ACC_LEV_max_aspect`` and ``s2m_NAT_LEV_max_aspect`` across all
    8 aspects at the matched ``(massif_num, ZS, slope=40°)`` band.
    """
    n = len(outings_df)
    out_data: Dict[str, np.ndarray] = {
        f"s2m_{v}": np.full(n, np.nan, dtype=np.float32) for v in vars_to_extract
    }
    out_data["s2m_ACC_LEV_max_aspect"] = np.full(n, np.nan, dtype=np.float32)
    out_data["s2m_NAT_LEV_max_aspect"] = np.full(n, np.nan, dtype=np.float32)
    out_data["s2m_zs_m"] = np.full(n, np.nan, dtype=np.float32)
    out_data["s2m_aspect_deg"] = np.full(n, np.nan, dtype=np.float32)
    out_data["s2m_matched"] = np.zeros(n, dtype=bool)

    if n == 0 or not pro_paths:
        return pd.DataFrame(out_data, index=outings_df.index)

    massif_nums = np.array(
        [KEY_TO_S2M_MASSIF_NUM.get(str(m), -1) for m in outings_df["massif"]],
        dtype=np.int32,
    )
    if elev_col in outings_df.columns:
        elevs = pd.to_numeric(outings_df[elev_col], errors="coerce")
        if fallback_elev_col in outings_df.columns:
            elevs = elevs.fillna(pd.to_numeric(outings_df[fallback_elev_col], errors="coerce"))
        elev_arr = elevs.fillna(2100.0).to_numpy(dtype=np.float64)
    else:
        elev_arr = np.full(n, 2100.0, dtype=np.float64)

    if aspect_col in outings_df.columns:
        asp_arr = pd.to_numeric(outings_df[aspect_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    else:
        asp_arr = np.zeros(n, dtype=np.float64)
    asp_snapped = (np.rint(asp_arr / 45.0).astype(int) * 45) % 360

    dates_ymd = pd.to_datetime(outings_df[date_col]).dt.strftime("%Y-%m-%d").to_numpy()

    for path in sorted(Path(p) for p in pro_paths):
        with nc.Dataset(path, "r") as ds:
            m_arr = _read_var_1d(ds, ("massif_num", "massif_number"))
            zs_arr = _read_var_1d(ds, ("ZS", "zs"))
            if m_arr is None or zs_arr is None:
                continue
            s_arr = _read_var_1d(ds, ("slope", "SLOPE"))
            a_arr = _read_var_1d(ds, ("aspect", "ASPECT"))
            ts = _decode_time_utc(ds, "time")
            date_to_tidx = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(ts)}

            # Map (massif_num, zs, asp) -> point index AND (massif_num, zs) -> list of all-aspect indices
            slope_ok = (
                np.isfinite(s_arr) & (np.abs(s_arr - target_slope) <= 1.0)
                if s_arr is not None
                else np.ones(len(m_arr), dtype=bool)
            )
            if not np.any(slope_ok):
                slope_ok = np.ones(len(m_arr), dtype=bool)

            massif_to_zs: Dict[int, np.ndarray] = {}
            pt_lookup: Dict[Tuple[int, int, int], int] = {}
            band_pts: Dict[Tuple[int, int], List[int]] = {}

            for pt_i in np.flatnonzero(slope_ok & np.isfinite(m_arr) & np.isfinite(zs_arr)):
                mn = int(round(float(m_arr[pt_i])))
                z = int(round(float(zs_arr[pt_i])))
                band_pts.setdefault((mn, z), []).append(int(pt_i))
                if a_arr is not None and np.isfinite(a_arr[pt_i]) and a_arr[pt_i] >= -0.5:
                    asp = int(round(float(a_arr[pt_i]))) % 360
                else:
                    asp = -1
                pt_lookup[(mn, z, asp)] = int(pt_i)

            for mn, z in band_pts:
                massif_to_zs.setdefault(mn, []).append(z)
            massif_to_zs = {mn: np.array(sorted(set(zs)), dtype=np.int32) for mn, zs in massif_to_zs.items()}

            # Identify outings falling in this file's date range & massif set
            row_matches: List[Tuple[int, int, int, int, int]] = []  # (row_i, t_idx, pt_idx, z_sel, asp_sel)
            for row_i in range(n):
                if out_data["s2m_matched"][row_i]:
                    continue
                t_idx = date_to_tidx.get(dates_ymd[row_i])
                if t_idx is None:
                    continue
                mn = int(massif_nums[row_i])
                zs_avail = massif_to_zs.get(mn)
                if zs_avail is None or len(zs_avail) == 0:
                    continue
                z_sel = int(zs_avail[int(np.argmin(np.abs(zs_avail - elev_arr[row_i])))])
                asp_req = int(asp_snapped[row_i])
                pt_idx = pt_lookup.get((mn, z_sel, asp_req))
                asp_sel = asp_req
                if pt_idx is None:
                    # Fallback for flat files or missing aspect
                    pt_idx = pt_lookup.get((mn, z_sel, -1))
                    if pt_idx is None:
                        cands = band_pts.get((mn, z_sel), [])
                        if not cands:
                            continue
                        pt_idx = cands[0]
                    asp_sel = -1
                row_matches.append((row_i, t_idx, pt_idx, z_sel, asp_sel))

            if not row_matches:
                continue

            # Load only needed variables once per annual file (fast vectorized indexing)
            t_indices = np.array([m[1] for m in row_matches], dtype=np.int64)
            pt_indices = np.array([m[2] for m in row_matches], dtype=np.int64)
            row_indices = np.array([m[0] for m in row_matches], dtype=np.int64)

            for vname in vars_to_extract:
                if vname not in ds.variables:
                    continue
                raw = ds.variables[vname][:]
                arr = np.ma.filled(raw.astype(np.float32), np.nan) if np.ma.isMaskedArray(raw) else np.asarray(raw, dtype=np.float32)
                # Some SURFEX/MEPRA outputs (NAT_LEV, AVA_TYP) have shape (time, Number_of_Patches=1, Number_of_points)
                if arr.ndim == 3 and arr.shape[1] == 1:
                    arr = arr[:, 0, :]
                if arr.ndim == 2:
                    # Clean SURFEX fill values (1e20 / -9999) and MEPRA bare-ground sentinel codes:
                    # ACC_LEV=4 and NAT_LEV=6 encode 0 m snowpack (no snow / undefined) in S2M v2024.1
                    clean = np.where((np.abs(arr) > 1e10) | (arr < -900.0), np.nan, arr)
                    if vname == "ACC_LEV":
                        clean = np.where((clean >= 3.5) | (clean <= 0.0), np.nan, clean)
                    elif vname == "NAT_LEV":
                        clean = np.where(clean >= 5.5, np.nan, clean)

                    vals = clean[t_indices, pt_indices]
                    out_data[f"s2m_{vname}"][row_indices] = vals

                    if vname in ("ACC_LEV", "NAT_LEV"):
                        max_key = f"s2m_{vname}_max_aspect"
                        for row_i, t_idx, _, z_sel, _ in row_matches:
                            mn = int(massif_nums[row_i])
                            pts = band_pts.get((mn, z_sel), [])
                            if pts:
                                band_vals = clean[t_idx, pts]
                                if np.any(np.isfinite(band_vals)):
                                    out_data[max_key][row_i] = float(np.nanmax(band_vals))

            for row_i, _, _, z_sel, asp_sel in row_matches:
                out_data["s2m_zs_m"][row_i] = float(z_sel)
                out_data["s2m_aspect_deg"][row_i] = float(asp_sel)
                out_data["s2m_matched"][row_i] = True

    return pd.DataFrame(out_data, index=outings_df.index)
