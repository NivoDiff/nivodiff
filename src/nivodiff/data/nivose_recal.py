"""Causal ERA5-Seamless / AROME + Météo-France Nivôse snowpack recalibration pipeline (NivoDiff v5).

Scientific design (zero future leakage, train <-> live identical):
  - Fetches Open-Meteo `era5_seamless` (ERA5-Land 9 km + ERA5 atmosphere, 1950..J-5) for historical
    winters and `meteofrance_arome_france` (2.5 km) for live/recent validation.
  - Downloads and caches official Météo-France hourly Nivôse archives (`BASE/HOR`: 2010-2019,
    previous-2020-2024, latest-2025-2026) with strictly causal ultrasonic snow-depth despiking.
  - Recalibrates forcing causally (using ONLY observations strictly prior to each day/hour):
      1. Causal temperature bias dT(t): 24h trailing mean of (T_nivose - T_model), shifted by 1h
         and clamped to [-4.0, +4.0] °C, transferred to target massif elevations via moist-adiabatic
         lapse rate (-6.0 °C/km).
      2. Causal precipitation multiplier k_p(d): Pass 1 runs SNOWPACK at the Nivôse station
         elevation z_niv with dT-corrected ERA5/AROME to obtain baseline daily HS_sim0(d).
         For each day d, using strictly past days <= d-1, computes a Bayesian-regularized causal
         ratio k_p(d) = clip((HS_obs(d-1) + h0) / (HS_sim0(d-1) + h0), 0.35, 2.40) smoothed with
         a 7-day trailing rolling median, then applies k_p(d) + orographic elevation scaling to
         target massif elevations (e.g., z_niv, 1800 m, 2100 m, 2500 m) for Pass 2 SNOWPACK.
"""

from __future__ import annotations

from dataclasses import dataclass
import gzip
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

from nivodiff.data.snowpack_io import parse_snowpack_pro
from nivodiff.data.snowpack_runner import (
    DEFAULT_REPO_ROOT,
    OPEN_METEO_ARCHIVE_URL,
    OPEN_METEO_HOURLY_VARS,
    VIRTUAL_SLOPES,
    open_meteo_to_dataframe,
    run_snowpack_season,
)

OPEN_METEO_HIST_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
MF_HOR_BASE_URL = "https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR"

DEFAULT_NIVOSE_CACHE_DIR = DEFAULT_REPO_ROOT / "data" / "raw" / "nivose_hor"
DEFAULT_ERA5_CACHE_DIR = DEFAULT_REPO_ROOT / "data" / "raw" / "era5_seamless_v5"
DEFAULT_AROME_CACHE_DIR = DEFAULT_REPO_ROOT / "data" / "raw" / "arome_v5"


@dataclass(frozen=True)
class NivoseStation:
    """Official Météo-France automatic Nivôse station metadata."""

    station_id: str
    dept: str
    name: str
    lat: float
    lon: float
    alt_m: float


# All 27 active Météo-France automatic Nivôse stations (verified Dec 2026 in BASE/HOR)
NIVOSE_STATIONS: Dict[str, NivoseStation] = {
    "04096401": NivoseStation("04096401", "04", "RESTEFOND-NIVOSE", 44.3400, 6.8000, 2550.0),
    "05077402": NivoseStation("05077402", "05", "COL AGNEL-NIVOSE", 44.6887, 6.9762, 2627.0),
    "05079402": NivoseStation("05079402", "05", "GALIBIER-NIVOSE", 45.0568, 6.3772, 2559.0),
    "05063402": NivoseStation("05063402", "05", "LA MEIJE-NIVOSE", 45.0123, 6.2652, 3093.0),
    "05096404": NivoseStation("05096404", "05", "ORCIERES-NIVOSE", 44.7190, 6.3337, 2280.0),
    "05044400": NivoseStation("05044400", "05", "PARPAILLON-NIVOSE", 44.4953, 6.6363, 2545.0),
    "06153400": NivoseStation("06153400", "06", "MILLEFONTS-NIVOSE", 44.1183, 7.1920, 2430.0),
    "09285400": NivoseStation("09285400", "09", "PORT D'AULA-NIVOSE", 42.7700, 1.1143, 2140.0),
    "20341400": NivoseStation("20341400", "20", "MANICCIA-NIVOSE", 42.2083, 9.0485, 2379.0),
    "20007402": NivoseStation("20007402", "20", "SPONDE-NIVOSE", 42.3243, 8.8817, 1971.0),
    "38005402": NivoseStation("38005402", "38", "AIGLETON-NIVOSE", 45.2310, 6.0382, 2240.0),
    "38472403": NivoseStation("38472403", "38", "COL DE PORTE-NIVOSE", 45.2950, 5.7653, 1325.0),
    "38187400": NivoseStation("38187400", "38", "LE GUA-NIVOSE", 45.0150, 5.5887, 1646.0),
    "38375402": NivoseStation("38375402", "38", "LES ECRINS-NIVOSE", 44.9368, 6.3462, 2970.0),
    "38395403": NivoseStation("38395403", "38", "ST HILAIRE-NIVOSE", 45.3138, 5.8635, 1756.0),
    "64330400": NivoseStation("64330400", "64", "SOUM COUY-NIVOSE", 42.9617, -0.7213, 2142.0),
    "65413400": NivoseStation("65413400", "65", "LAC D'ARDIDEN-NIVOSE", 42.8482, -0.0660, 2445.0),
    "66204400": NivoseStation("66204400", "66", "CANIGOU-NIVOSE", 42.5367, 2.4650, 2160.0),
    "66067402": NivoseStation("66067402", "66", "PUIGMAL-NIVOSE", 42.3807, 2.0953, 2461.0),
    "73139401": NivoseStation("73139401", "73", "ALLANT-NIVOSE", 45.6638, 6.2118, 1684.0),
    "73071403": NivoseStation("73071403", "73", "BELLECOTE-NIVOSE", 45.4890, 6.7712, 2992.0),
    "73040402": NivoseStation("73040402", "73", "BONNEVAL-NIVOSE", 45.3517, 7.0512, 2741.0),
    "73093001": NivoseStation("73093001", "73", "GRANDE PAREI-NIVOSE", 45.6147, 6.6475, 2260.0),
    "73296406": NivoseStation("73296406", "73", "LE CHEVRIL-NIVOSE", 45.4997, 6.9553, 2559.0),
    "73306401": NivoseStation("73306401", "73", "LES ROCHILLES-NIVOSE", 45.0850, 6.4690, 2444.0),
    "74056405": NivoseStation("74056405", "74", "AIGUILLES ROUGES-NIVOSE", 45.9863, 6.8968, 2365.0),
    "74056421": NivoseStation("74056421", "74", "COUVERCLE-NIVOSE", 45.9097, 6.9588, 2758.0),
}

# Curated primary Nivôse station assignment for all 36 official French BRA massifs
# (direct in-massif station where available, otherwise closest synoptic-regime neighbor).
MASSIF_TO_NIVOSE: Dict[str, str] = {
    # Alpes du Nord
    "chablais": "74056405",          # Aiguilles Rouges (neighbor)
    "aravis": "73093001",            # Grande Parei (neighbor)
    "mont_blanc": "74056405",        # Aiguilles Rouges (in-massif, 2365 m)
    "bauges": "73139401",            # Allant (in-massif, 1684 m)
    "beaufortain": "73093001",       # Grande Parei (in-massif, 2260 m)
    "haute_tarentaise": "73296406",  # Le Chevril (in-massif, 2559 m)
    "chartreuse": "38395403",        # St Hilaire (in-massif, 1756 m)
    "belledonne": "38005402",        # Aigleton (in-massif, 2240 m)
    "maurienne": "73306401",         # Les Rochilles (border, 2444 m)
    "vanoise": "73071403",           # Bellecôte (in-massif, 2992 m)
    "haute_maurienne": "73040402",   # Bonneval (in-massif, 2741 m)
    "grandes_rousses": "05079402",   # Galibier (border, 2559 m)
    "thabor": "73306401",            # Les Rochilles (in-massif, 2444 m)
    "vercors": "38187400",           # Le Gua (in-massif, 1646 m)
    "oisans": "38375402",            # Les Écrins (in-massif, 2970 m)
    # Alpes du Sud
    "pelvoux": "38375402",           # Les Écrins (border, 2970 m)
    "queyras": "05077402",           # Col Agnel (in-massif, 2627 m)
    "devoluy": "05096404",           # Orcières (neighbor, 2280 m)
    "champsaur": "05096404",         # Orcières (in-massif, 2280 m)
    "embrunais_parpaillon": "05044400",  # Parpaillon (in-massif, 2545 m)
    "ubaye": "04096401",             # Restefond (in-massif, 2550 m)
    "haut_var_haut_verdon": "04096401",  # Restefond (neighbor, 2550 m)
    "mercantour": "06153400",        # Millefonts (in-massif, 2430 m)
    # Pyrénées & Andorre
    "pays_basque": "64330400",       # Soum Couy (neighbor, 2142 m)
    "aspe_ossau": "64330400",        # Soum Couy (in-massif, 2142 m)
    "haute_bigorre": "65413400",     # Lac d'Ardiden (in-massif, 2445 m)
    "aure_louron": "65413400",       # Lac d'Ardiden (neighbor, 2445 m)
    "luchonnais": "09285400",        # Port d'Aula (neighbor, 2140 m)
    "couserans": "09285400",         # Port d'Aula (in-massif, 2140 m)
    "haute_ariege": "09285400",      # Port d'Aula (neighbor, 2140 m)
    "andorre": "66067402",           # Puigmal (neighbor, 2461 m)
    "orlu_st_barthelemy": "66067402",  # Puigmal (neighbor, 2461 m)
    "capcir_puymorens": "66067402",  # Puigmal (in-massif, 2461 m)
    "cerdagne_canigou": "66204400",  # Canigou (in-massif, 2160 m)
    # Corse
    "cinto_rotondo": "20341400",     # Maniccia (in-massif, 2379 m)
    "renoso_incudine": "20341400",   # Maniccia (neighbor, 2379 m)
}


def _mf_hor_archive_filenames(dept: str, start_year: int, end_year: int) -> List[str]:
    """Return Météo-France BASE/HOR gzipped CSV filenames overlapping [start_year, end_year]."""
    files: List[str] = []
    if start_year <= 2019:
        files.append(f"H_{dept}_2010-2019.csv.gz")
    if start_year <= 2024 and end_year >= 2020:
        files.append(f"H_{dept}_previous-2020-2024.csv.gz")
    if end_year >= 2025:
        files.append(f"H_{dept}_latest-2025-2026.csv.gz")
    return files


def _download_file(url: str, dest: Path, timeout: int = 90) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "NivoDiff-research/1.0"})
    data = urllib.request.urlopen(req, timeout=timeout).read()
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return dest


def despike_nivose_causal(df: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal QC & despiking of hourly Nivôse observations (ZERO future lookahead).

    - Rejects out-of-range HS (< 0 or > 6 m), T (< -45 or > 35 °C), RH (< 2 or > 100 %), VW (< 0 or > 65 m/s).
    - Removes single-hour ultrasonic HS spikes (> 25 cm jump from trailing 5h median).
    - Produces `hs_clean_m` via trailing 5h median (causal) and `hs_daily_m` at 06:00 UTC.
    """
    out = df.copy()
    if len(out) == 0:
        out["hs_clean_m"] = pd.Series(dtype=float)
        return out

    hs = pd.to_numeric(out["hs_m"], errors="coerce")
    hs = hs.where((hs >= 0.0) & (hs <= 6.0))
    # Trailing (strictly causal) 5h median shifted by 1h to detect isolated ultrasonic spikes
    prev_med = hs.rolling(5, min_periods=1, center=False).median().shift(1)
    spike = prev_med.notna() & hs.notna() & ((hs - prev_med).abs() > 0.25)
    # Only discard spikes that don't persist in the next observation? NO — strictly causal:
    # allow real heavy snowfalls (+5..15 cm/h) while blocking >25 cm/h ultrasonic glitches.
    hs_qc = hs.mask(spike)
    # Forward-fill short gaps (up to 12h) strictly causally, then trailing 5h median
    out["hs_clean_m"] = (
        hs_qc.ffill(limit=12).rolling(5, min_periods=1, center=False).median().clip(lower=0.0)
    )
    out["t_c"] = pd.to_numeric(out["t_c"], errors="coerce").where(lambda s: (s >= -45.0) & (s <= 35.0))
    out["rh_pct"] = pd.to_numeric(out["rh_pct"], errors="coerce").where(lambda s: (s >= 2.0) & (s <= 100.0))
    out["ff_ms"] = pd.to_numeric(out["ff_ms"], errors="coerce").where(lambda s: (s >= 0.0) & (s <= 65.0))
    out["dd_deg"] = pd.to_numeric(out["dd_deg"], errors="coerce") % 360.0
    return out


def fetch_nivose_history(
    station_id: str,
    start_date: str,
    end_date: str,
    cache_dir: Path = DEFAULT_NIVOSE_CACHE_DIR,
) -> pd.DataFrame:
    """Download, extract, and causally QC hourly Nivôse data for [start_date, end_date]."""
    st = NIVOSE_STATIONS[station_id]
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    y0, y1 = int(start_date[:4]), int(end_date[:4])
    parsed_cache = cache_dir / f"station_{station_id}_{start_date}_{end_date}.parquet"
    if parsed_cache.exists():
        return pd.read_parquet(parsed_cache)

    start_tok = start_date.replace("-", "") + "00"
    end_tok = end_date.replace("-", "") + "23"
    sid_bytes = (station_id + ";").encode("ascii")

    rows: List[dict] = []
    for fname in _mf_hor_archive_filenames(st.dept, y0, y1):
        gz_path = _download_file(f"{MF_HOR_BASE_URL}/{fname}", cache_dir / fname)
        with gzip.open(gz_path, "rb") as gz:
            header = gz.readline().decode("utf-8", errors="replace").strip().split(";")
            idx = {c: i for i, c in enumerate(header)}
            i_d = idx["AAAAMMJJHH"]
            i_nt, i_qnt = idx.get("NEIGETOT", -1), idx.get("QNEIGETOT", -1)
            i_t, i_u = idx.get("T", -1), idx.get("U", -1)
            i_ff, i_dd = idx.get("FF", -1), idx.get("DD", -1)
            for bline in gz:
                if not bline.startswith(sid_bytes):
                    continue
                parts = bline.decode("utf-8", errors="replace").strip().split(";")
                d = parts[i_d]
                if d < start_tok or d > end_tok:
                    continue

                def pf(k: int) -> float:
                    if k < 0 or k >= len(parts) or not parts[k]:
                        return math.nan
                    try:
                        return float(parts[k])
                    except ValueError:
                        return math.nan

                qnt = parts[i_qnt] if (0 <= i_qnt < len(parts)) else ""
                nt = pf(i_nt)
                if qnt == "2" or (math.isfinite(nt) and (nt < 0.0 or nt > 600.0)):
                    nt = math.nan
                rows.append(
                    {
                        "timestamp": pd.Timestamp(f"{d[:4]}-{d[4:6]}-{d[6:8]}T{d[8:10]}:00:00Z"),
                        "hs_m": nt / 100.0 if math.isfinite(nt) else math.nan,
                        "t_c": pf(i_t),
                        "rh_pct": pf(i_u),
                        "ff_ms": pf(i_ff),
                        "dd_deg": pf(i_dd),
                    }
                )

    if not rows:
        df = pd.DataFrame(columns=["timestamp", "hs_m", "t_c", "rh_pct", "ff_ms", "dd_deg", "hs_clean_m"])
    else:
        df = pd.DataFrame(rows).sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
        df = despike_nivose_causal(df)
    df.to_parquet(parsed_cache, index=False)
    return df


def prefetch_all_nivose_histories(
    station_ids: Sequence[str],
    start_date: str,
    end_date: str,
    cache_dir: Path = DEFAULT_NIVOSE_CACHE_DIR,
) -> Dict[str, pd.DataFrame]:
    """Extract hourly Nivôse histories for multiple stations in a single pass per department archive."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, pd.DataFrame] = {}
    missing_by_dept: Dict[str, List[str]] = {}

    for sid in sorted(set(station_ids)):
        st = NIVOSE_STATIONS[sid]
        parsed_cache = cache_dir / f"station_{sid}_{start_date}_{end_date}.parquet"
        if parsed_cache.exists():
            results[sid] = pd.read_parquet(parsed_cache)
        else:
            missing_by_dept.setdefault(st.dept, []).append(sid)

    if not missing_by_dept:
        return results

    y0, y1 = int(start_date[:4]), int(end_date[:4])
    start_tok = start_date.replace("-", "") + "00"
    end_tok = end_date.replace("-", "") + "23"

    for dept, sids in sorted(missing_by_dept.items()):
        sid_set = set(sids)
        sid_bytes_tuple = tuple((s + ";").encode("ascii") for s in sids)
        rows_by_sid: Dict[str, List[dict]] = {s: [] for s in sids}
        for fname in _mf_hor_archive_filenames(dept, y0, y1):
            gz_path = _download_file(f"{MF_HOR_BASE_URL}/{fname}", cache_dir / fname, timeout=120)
            with gzip.open(gz_path, "rb") as gz:
                header = gz.readline().decode("utf-8", errors="replace").strip().split(";")
                idx = {c: i for i, c in enumerate(header)}
                i_p = idx.get("NUM_POSTE", 0)
                i_d = idx["AAAAMMJJHH"]
                i_nt, i_qnt = idx.get("NEIGETOT", -1), idx.get("QNEIGETOT", -1)
                i_t, i_u = idx.get("T", -1), idx.get("U", -1)
                i_ff, i_dd = idx.get("FF", -1), idx.get("DD", -1)
                for bline in gz:
                    if not bline.startswith(sid_bytes_tuple):
                        continue
                    parts = bline.decode("utf-8", errors="replace").strip().split(";")
                    sid = parts[i_p]
                    if sid not in sid_set:
                        continue
                    d = parts[i_d]
                    if d < start_tok or d > end_tok:
                        continue

                    def pf(k: int) -> float:
                        if k < 0 or k >= len(parts) or not parts[k]:
                            return math.nan
                        try:
                            return float(parts[k])
                        except ValueError:
                            return math.nan

                    qnt = parts[i_qnt] if (0 <= i_qnt < len(parts)) else ""
                    nt = pf(i_nt)
                    if qnt == "2" or (math.isfinite(nt) and (nt < 0.0 or nt > 600.0)):
                        nt = math.nan
                    rows_by_sid[sid].append(
                        {
                            "timestamp": pd.Timestamp(f"{d[:4]}-{d[4:6]}-{d[6:8]}T{d[8:10]}:00:00Z"),
                            "hs_m": nt / 100.0 if math.isfinite(nt) else math.nan,
                            "t_c": pf(i_t),
                            "rh_pct": pf(i_u),
                            "ff_ms": pf(i_ff),
                            "dd_deg": pf(i_dd),
                        }
                    )

        for sid in sids:
            rows = rows_by_sid[sid]
            if not rows:
                df = pd.DataFrame(columns=["timestamp", "hs_m", "t_c", "rh_pct", "ff_ms", "dd_deg", "hs_clean_m"])
            else:
                df = pd.DataFrame(rows).sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
                df = despike_nivose_causal(df)
            parsed_cache = cache_dir / f"station_{sid}_{start_date}_{end_date}.parquet"
            df.to_parquet(parsed_cache, index=False)
            results[sid] = df
    return results


def fetch_open_meteo_forcing(
    source: str,
    tag: str,
    lat: float,
    lon: float,
    elevation_m: float,
    start_date: str,
    end_date: str,
    cache_dir: Optional[Path] = None,
    max_retries: int = 6,
) -> pd.DataFrame:
    """Fetch & cache hourly Open-Meteo `era5_seamless` or `arome` forcing as a clean SI DataFrame."""
    if source == "era5_seamless":
        base_url = OPEN_METEO_ARCHIVE_URL
        model = "era5_seamless"
        cdir = Path(cache_dir or DEFAULT_ERA5_CACHE_DIR)
    elif source == "arome":
        base_url = OPEN_METEO_HIST_FORECAST_URL
        model = "meteofrance_arome_france"
        cdir = Path(cache_dir or DEFAULT_AROME_CACHE_DIR)
    else:
        raise ValueError(f"Unsupported Open-Meteo source: {source}")

    cdir.mkdir(parents=True, exist_ok=True)
    # Include 1-day spinup before start_date so SNOWPACK PSUM accumulate always has prior hours
    t0_buf = (pd.Timestamp(start_date) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    cache_path = cdir / f"{source}_{tag}_{int(round(elevation_m))}m_{t0_buf}_{end_date}.json"

    if cache_path.exists() and cache_path.stat().st_size > 5000:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        vars_str = ",".join(OPEN_METEO_HOURLY_VARS)
        url = (
            f"{base_url}?latitude={lat:.5f}&longitude={lon:.5f}&elevation={int(round(elevation_m))}"
            f"&start_date={t0_buf}&end_date={end_date}&hourly={vars_str}"
            f"&models={model}&wind_speed_unit=ms&timezone=UTC"
        )
        last_err: Optional[Exception] = None
        payload = None
        for attempt in range(max_retries):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "NivoDiff-research/1.0"})
                raw = urllib.request.urlopen(req, timeout=60).read().decode("utf-8")
                payload = json.loads(raw)
                if "hourly" not in payload or "time" not in payload["hourly"]:
                    raise RuntimeError(f"Unexpected Open-Meteo payload keys: {list(payload.keys())}")
                tmp = cache_path.with_suffix(".json.tmp")
                tmp.write_text(raw, encoding="utf-8")
                tmp.replace(cache_path)
                time.sleep(0.5)
                break
            except urllib.error.HTTPError as exc:
                last_err = exc
                wait_s = min(70.0, 15.0 * (attempt + 1)) if exc.code == 429 else min(25.0, 3.0 * (attempt + 1))
                time.sleep(wait_s)
            except Exception as exc:
                last_err = exc
                time.sleep(min(25.0, 3.0 * (attempt + 1)))
        if payload is None:
            raise RuntimeError(f"Failed Open-Meteo fetch ({source} {tag}): {last_err}")

    return open_meteo_to_dataframe(payload)


def apply_causal_temperature_recal(
    meteo_df: pd.DataFrame,
    nivose_df: pd.DataFrame,
    max_abs_dt_c: float = 4.0,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Compute strictly causal 24h trailing temperature bias dT(t) = T_nivose - T_model (shifted 1h).

    Updates both `temperature_c` and SNOWPACK SMET columns (`TA` and `ILWR`).
    Returns (recalibrated_meteo_df, hourly_dt_series).
    """
    from nivodiff.data.snowpack_runner import compute_ilwr_konzelmann

    out = meteo_df.copy()
    if len(nivose_df) == 0 or "t_c" not in nivose_df.columns:
        return out, pd.Series(0.0, index=out.index)

    merged = out[["timestamp", "temperature_c"]].merge(
        nivose_df[["timestamp", "t_c"]], on="timestamp", how="left"
    )
    diff = merged["t_c"] - merged["temperature_c"]
    # Strictly causal: trailing 24h mean shifted by 1 hour; decay gracefully to 0 when sensor offline > 48h
    dt_causal = diff.rolling(24, min_periods=3, center=False).mean().shift(1)
    dt_causal = dt_causal.ffill(limit=48).fillna(0.0).clip(-max_abs_dt_c, max_abs_dt_c)
    out["temperature_c"] = out["temperature_c"].to_numpy(dtype=np.float64) + dt_causal.to_numpy(dtype=np.float64)
    out["TA"] = out["temperature_c"].to_numpy(dtype=np.float64) + 273.15
    if "RH" in out.columns and "cloud_pct" in out.columns:
        cloud_frac = np.clip(out["cloud_pct"].to_numpy(dtype=np.float64) / 100.0, 0.0, 1.0)
        out["ILWR"] = compute_ilwr_konzelmann(out["TA"].to_numpy(dtype=np.float64), out["RH"].to_numpy(dtype=np.float64), cloud_frac)
    return out, dt_causal


def compute_causal_precip_factor(
    hs_obs_daily: pd.Series,
    hs_sim0_daily: pd.Series,
    h0_m: float = 0.20,
    k_min: float = 0.35,
    k_max: float = 2.40,
    smooth_days: int = 7,
) -> pd.Series:
    """Compute strictly causal daily precipitation multiplier k_p(d) using ONLY days <= d-1.

    Parameters
    ----------
    hs_obs_daily : Series indexed by date (UTC YYYY-MM-DD), observed Nivôse HS in meters at 06:00 UTC.
    hs_sim0_daily : Series indexed by date (UTC YYYY-MM-DD), uncalibrated Pass-1 SNOWPACK FLAT HS in meters.
    h0_m : Bayesian regularization prior in meters (anchors early-season shallow pack near k_p = 1.0).
    """
    dates = hs_sim0_daily.index.union(hs_obs_daily.index).sort_values()
    obs = hs_obs_daily.reindex(dates)
    sim = hs_sim0_daily.reindex(dates).fillna(0.0)

    # Raw ratio on each day where observed HS is valid and meaningful (> 5 cm)
    valid = obs.notna() & ((obs >= 0.05) | (sim >= 0.05))
    raw_k = pd.Series(np.nan, index=dates, dtype=float)
    raw_k.loc[valid] = ((obs.loc[valid] + h0_m) / (sim.loc[valid] + h0_m)).clip(k_min, k_max)

    # Strictly causal: shift by 1 day so day d ONLY sees observations up to day d-1!
    # Smooth with trailing 7-day rolling median to filter wind-drift oscillation, ffill short sensor outages.
    k_causal = (
        raw_k.shift(1)
        .rolling(smooth_days, min_periods=1, center=False)
        .median()
        .ffill(limit=14)
        .fillna(1.0)
        .clip(k_min, k_max)
    )
    return k_causal


def pro_timestamp_to_ymd(ts: str) -> str:
    """Convert SNOWPACK .pro timestamp ('DD.MM.YYYY HH:MM:SS' or ISO) to 'YYYY-MM-DD'."""
    s = str(ts).strip()
    if len(s) >= 10 and s[2] == "." and s[5] == ".":
        return f"{s[6:10]}-{s[3:5]}-{s[0:2]}"
    return s[:10]


def extract_daily_flat_hs(pro_flat_path: Path) -> pd.Series:
    """Parse SNOWPACK FLAT .pro file and return daily snow height (meters) indexed by YYYY-MM-DD."""
    profs = parse_snowpack_pro(pro_flat_path)
    vals: Dict[str, float] = {}
    for p in profs:
        day = pro_timestamp_to_ymd(p.timestamp)
        vals[day] = float(p.thickness.sum()) if p.num_layers > 0 else 0.0
    return pd.Series(vals, dtype=float).sort_index()


def build_daily_obs_hs(nivose_df: pd.DataFrame) -> pd.Series:
    """Extract daily 06:00 UTC causal snow depth (meters) from QC'd hourly Nivôse DataFrame."""
    if len(nivose_df) == 0:
        return pd.Series(dtype=float)
    sub = nivose_df.copy()
    sub["date"] = sub["timestamp"].dt.strftime("%Y-%m-%d")
    sub["hour"] = sub["timestamp"].dt.hour
    # Prefer 05:00-06:00 UTC reading (matches SNOWPACK 06:00 UTC profile and live morning obs)
    morning = sub[sub["hour"].isin([5, 6])].groupby("date")["hs_clean_m"].last()
    fallback = sub.groupby("date")["hs_clean_m"].median()
    combined = morning.combine_first(fallback).sort_index()
    return combined


def apply_precip_factor_hourly(meteo_df: pd.DataFrame, k_daily: pd.Series) -> pd.DataFrame:
    """Multiply hourly precipitation (both `precip_mm` and SMET `PSUM`) by causal daily factor k_p(day)."""
    out = meteo_df.copy()
    day_keys = out["timestamp"].dt.strftime("%Y-%m-%d")
    k_vals = day_keys.map(k_daily).fillna(1.0).to_numpy(dtype=np.float64)
    p_scaled = np.clip(out["precip_mm"].to_numpy(dtype=np.float64) * k_vals, 0.0, 200.0)
    out["precip_mm"] = p_scaled
    out["PSUM"] = p_scaled
    return out


def apply_nivose_wind_recal_hourly(
    meteo_df: pd.DataFrame,
    nivose_df: pd.DataFrame,
    rime_hours: int = 12,
    prior_a: float = 2.10,
    prior_b: float = 1.15,
    prior_n: float = 240.0,
) -> pd.DataFrame:
    """Replace crushed ERA5-Land 10m wind with strictly causal QC'd Nivôse wind + causal power-law fallback.

    Rules (100% strictly causal — day d only ever uses observations up to timestamp t / day d-1):
      1. Nivôse ``ff_ms`` is flagged invalid if NaN, < 0, > 40 m/s, or >= ``rime_hours`` consecutive
         exact 0.0 m/s readings (rimed/frozen cup anemometer, detected strictly causally up to hour t).
      2. For invalid/missing/rimed hours, fall back to a strictly causal log-moment power law
         ``VW_pl = a(d) * VW_era^b(d)`` fitted ONLY on valid hours from days ``<= d - 1``
         with Bayesian shrinkage toward alpine prior ``(prior_a, prior_b)``.
      3. Updates BOTH ``VW`` (SNOWPACK SMET column) and ``wind_speed_ms`` if present.
    """
    out = meteo_df.copy()
    vw_era = out["VW"].to_numpy(dtype=np.float64) if "VW" in out.columns else out["wind_speed_ms"].to_numpy(dtype=np.float64)
    vw_era_safe = np.clip(np.where(np.isfinite(vw_era), vw_era, 1.5), 0.05, 40.0)

    if len(nivose_df) == 0 or "ff_ms" not in nivose_df.columns:
        vw_out = np.clip(prior_a * np.power(vw_era_safe, prior_b), 0.0, 25.0)
        out["VW"] = vw_out
        if "wind_speed_ms" in out.columns:
            out["wind_speed_ms"] = vw_out
        return out

    merged = out[["timestamp"]].merge(nivose_df[["timestamp", "ff_ms"]], on="timestamp", how="left")
    ff = merged["ff_ms"].to_numpy(dtype=np.float64)

    # Strictly causal anti-riming detector: only checks consecutive 0.0 m/s run ending at current hour t
    valid = np.isfinite(ff) & (ff >= 0.0) & (ff <= 40.0)
    run_zero = 0
    for i in range(len(ff)):
        if valid[i] and ff[i] == 0.0:
            run_zero += 1
            if run_zero >= rime_hours:
                valid[i] = False
        else:
            run_zero = 0

    # Strictly causal expanding daily log-moment matching (using days <= d-1 only)
    day_keys = out["timestamp"].dt.strftime("%Y-%m-%d").to_numpy()
    fit_ok = valid & (ff > 0.2) & (vw_era_safe > 0.2)
    le_all = np.where(fit_ok, np.log(vw_era_safe), 0.0)
    ln_all = np.where(fit_ok, np.log(np.maximum(ff, 0.05)), 0.0)

    # Aggregate sufficient statistics per calendar day, then shift(1) + cumsum for strict causality
    daily = pd.DataFrame(
        {
            "day": day_keys,
            "n": fit_ok.astype(np.float64),
            "se": le_all,
            "se2": np.where(fit_ok, le_all * le_all, 0.0),
            "sn": ln_all,
            "sn2": np.where(fit_ok, ln_all * ln_all, 0.0),
        }
    ).groupby("day", sort=True).sum()

    cum = daily.cumsum().shift(1).fillna(0.0)
    n_c = cum["n"].to_numpy(dtype=np.float64)
    w_obs = n_c / (n_c + float(prior_n))

    mean_e = np.divide(cum["se"].to_numpy(), np.maximum(n_c, 1.0))
    mean_n = np.divide(cum["sn"].to_numpy(), np.maximum(n_c, 1.0))
    var_e = np.maximum(np.divide(cum["se2"].to_numpy(), np.maximum(n_c, 1.0)) - mean_e * mean_e, 1e-4)
    var_n = np.maximum(np.divide(cum["sn2"].to_numpy(), np.maximum(n_c, 1.0)) - mean_n * mean_n, 1e-4)

    b_emp = np.clip(np.sqrt(var_n / var_e), 0.70, 2.00)
    b_day = w_obs * b_emp + (1.0 - w_obs) * float(prior_b)
    a_emp = np.clip(np.exp(mean_n - b_emp * mean_e), 0.50, 5.00)
    a_day = w_obs * a_emp + (1.0 - w_obs) * float(prior_a)

    day_to_a = dict(zip(cum.index, a_day))
    day_to_b = dict(zip(cum.index, b_day))
    a_hr = np.array([day_to_a.get(d, prior_a) for d in day_keys], dtype=np.float64)
    b_hr = np.array([day_to_b.get(d, prior_b) for d in day_keys], dtype=np.float64)

    vw_pl = np.clip(a_hr * np.power(vw_era_safe, b_hr), 0.0, 25.0)
    vw_out = np.where(valid, np.clip(ff, 0.0, 25.0), vw_pl)

    out["VW"] = vw_out
    if "wind_speed_ms" in out.columns:
        out["wind_speed_ms"] = vw_out
    return out


def transfer_forcing_to_elevation(
    meteo_at_nivose: pd.DataFrame,
    z_niv_m: float,
    z_target_m: float,
    lapse_c_per_km: float = -6.0,
    orog_precip_per_km: float = 0.25,
    orog_wind_per_km: float = 0.0,
) -> pd.DataFrame:
    """Physically scale recalibrated station forcing (including SMET TA/ILWR/PSUM/P/VW) to a target elevation."""
    from nivodiff.data.snowpack_runner import compute_ilwr_konzelmann

    out = meteo_at_nivose.copy()
    dz_km = (float(z_target_m) - float(z_niv_m)) / 1000.0
    if abs(dz_km) < 1e-4:
        return out
    out["temperature_c"] = out["temperature_c"].to_numpy(dtype=np.float64) + lapse_c_per_km * dz_km
    out["TA"] = out["temperature_c"].to_numpy(dtype=np.float64) + 273.15
    if "RH" in out.columns and "cloud_pct" in out.columns:
        cloud_frac = np.clip(out["cloud_pct"].to_numpy(dtype=np.float64) / 100.0, 0.0, 1.0)
        out["ILWR"] = compute_ilwr_konzelmann(out["TA"].to_numpy(dtype=np.float64), out["RH"].to_numpy(dtype=np.float64), cloud_frac)
    out["pressure_hpa"] = out["pressure_hpa"].to_numpy(dtype=np.float64) * math.exp(-dz_km / 8.0)
    out["P"] = np.clip(out["pressure_hpa"].to_numpy(dtype=np.float64) * 100.0, 50000.0, 108000.0)
    p_scale = float(np.clip(1.0 + orog_precip_per_km * dz_km, 0.55, 1.65))
    p_scaled = np.clip(out["precip_mm"].to_numpy(dtype=np.float64) * p_scale, 0.0, 200.0)
    out["precip_mm"] = p_scaled
    out["PSUM"] = p_scaled
    if abs(orog_wind_per_km) > 1e-6 and "VW" in out.columns:
        w_scale = float(np.clip(1.0 + orog_wind_per_km * dz_km, 0.85, 1.25))
        vw_scaled = np.clip(out["VW"].to_numpy(dtype=np.float64) * w_scale, 0.0, 25.0)
        out["VW"] = vw_scaled
        if "wind_speed_ms" in out.columns:
            out["wind_speed_ms"] = vw_scaled
    return out


def _run_or_load_snowpack(
    massif_key: str,
    elevation_m: int,
    season_label: str,
    start_date: str,
    end_date: str,
    meteo_df: pd.DataFrame,
    work_root: Path,
):
    from nivodiff.data.snowpack_runner import load_existing_snowpack_run

    existing = load_existing_snowpack_run(
        massif_key=massif_key,
        elevation_m=elevation_m,
        season_label=season_label,
        search_roots=[work_root],
    )
    if existing is not None and "FLAT" in existing.pro_files and "N" in existing.pro_files:
        return existing
    return run_snowpack_season(
        massif_key=massif_key,
        elevation_m=elevation_m,
        season_label=season_label,
        start_date=start_date,
        end_date=end_date,
        meteo_df=meteo_df,
        work_root=work_root,
        calculation_step_length=30.0,
        height_new_elem=0.03,
    )


def run_snowpack_flat_only(
    station_id: str,
    station_name: str,
    lat: float,
    lon: float,
    elevation_m: float,
    season_label: str,
    start_date: str,
    end_date: str,
    meteo_df: pd.DataFrame,
    work_root: Path,
) -> Path:
    """Fast NUMBER_SLOPES=1 (FLAT only) SNOWPACK 3.7.0 run (~5x faster) for Pass-1 causal k_p(d)."""
    import os
    import subprocess
    from nivodiff.data.snowpack_runner import (
        DEFAULT_SNOWPACK_BIN,
        DEFAULT_SNOWPACK_LIB,
        utm_zone_for_lon_lat,
        write_bare_ground_sno_files,
        write_smet_file,
        write_snowpack_ini,
    )

    season_slug = season_label.replace("-", "_")
    sid = f"N{station_id[-4:]}"
    run_dir = Path(work_root) / f"flat_{station_id}_{int(round(elevation_m))}m_{season_slug}"
    in_dir = run_dir / "input"
    out_dir = run_dir / "output"
    experiment = f"p1_{season_slug}"
    pro_flat = out_dir / f"{sid}_{experiment}.pro"
    if pro_flat.exists() and pro_flat.stat().st_size > 1000:
        return pro_flat

    t_profile = pd.Timestamp(f"{start_date}T00:00:00Z")
    t0_buf = t_profile - pd.Timedelta(days=1)
    t1 = pd.Timestamp(f"{end_date}T23:00:00Z")
    sub = meteo_df[(meteo_df["timestamp"] >= t0_buf) & (meteo_df["timestamp"] <= t1)].reset_index(drop=True)
    if len(sub) < 48:
        raise ValueError(f"Insufficient forcing rows ({len(sub)}) for flat Pass-1 {station_id} {season_label}")

    min_profile_ts = sub["timestamp"].iloc[0] + pd.Timedelta(hours=2)
    profile_date = max(t_profile, min_profile_ts).strftime("%Y-%m-%dT%H:%M")
    end_arg = sub["timestamp"].iloc[-1].strftime("%Y-%m-%dT%H:%M")
    utm = utm_zone_for_lon_lat(lon, lat)

    write_smet_file(sub, in_dir / f"{sid}.smet", sid, station_name, lat, lon, float(elevation_m))
    write_bare_ground_sno_files(in_dir, sid, station_name, lat, lon, float(elevation_m), profile_date, VIRTUAL_SLOPES[:1])
    ini_path = write_snowpack_ini(
        ini_path=run_dir / f"{sid}_{season_slug}.ini",
        input_dir=in_dir,
        output_dir=out_dir,
        station_id=sid,
        experiment=experiment,
        utm_zone=utm,
        number_slopes=1,
        snow_redistribution=False,
        calculation_step_length=30.0,
        height_new_elem=0.03,
    )
    env = os.environ.copy()
    ld = env.get("LD_LIBRARY_PATH", "")
    lib_str = str(Path(DEFAULT_SNOWPACK_LIB).resolve())
    env["LD_LIBRARY_PATH"] = f"{lib_str}:{ld}" if ld else lib_str
    proc = subprocess.run(
        [str(Path(DEFAULT_SNOWPACK_BIN).resolve()), "-c", str(ini_path.resolve()), "-e", end_arg],
        cwd=str(run_dir),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Pass-1 FLAT SNOWPACK failed ({proc.returncode}): {(proc.stderr or proc.stdout)[-800:]}")
    if not pro_flat.exists():
        matches = sorted(out_dir.glob(f"{sid}_*.pro"))
        if matches:
            return matches[0]
        raise FileNotFoundError(f"Missing flat .pro output in {out_dir}")
    return pro_flat


def run_causal_recalibrated_station_winter(
    massif_key: str,
    station_id: str,
    season_label: str,
    start_date: str,
    end_date: str,
    meteo_raw_df: pd.DataFrame,
    nivose_df: pd.DataFrame,
    work_root: Path,
    tag_prefix: str = "era5",
) -> dict:
    """Run two-pass strictly causal recalibration at the Nivôse station elevation.

    Returns dict with Pass-1 (uncalibrated), Pass-2 (causal recalibrated), daily HS series,
    mean k_p, mean dT, and daily HS MAE/RMSE/Bias vs observed Nivôse.
    """
    st = NIVOSE_STATIONS[station_id]
    alt_int = int(round(st.alt_m))
    obs_daily = build_daily_obs_hs(nivose_df)

    # Pass 1: raw baseline at exact Nivôse elevation
    meteo_dt, dt_series = apply_causal_temperature_recal(meteo_raw_df, nivose_df)
    res_raw = _run_or_load_snowpack(
        massif_key=massif_key,
        elevation_m=alt_int,
        season_label=f"{tag_prefix}_raw_{season_label}",
        start_date=start_date,
        end_date=end_date,
        meteo_df=meteo_raw_df,
        work_root=work_root,
    )
    hs_raw_daily = extract_daily_flat_hs(res_raw.pro_files["FLAT"])

    # Pass 1b: baseline with causal dT for cleaner k_p estimation
    res_dt = _run_or_load_snowpack(
        massif_key=massif_key,
        elevation_m=alt_int,
        season_label=f"{tag_prefix}_dt_{season_label}",
        start_date=start_date,
        end_date=end_date,
        meteo_df=meteo_dt,
        work_root=work_root,
    )
    hs_dt_daily = extract_daily_flat_hs(res_dt.pro_files["FLAT"])

    # Strictly causal precipitation multiplier k_p(d) from days <= d-1
    k_daily = compute_causal_precip_factor(obs_daily, hs_dt_daily)
    meteo_cal = apply_precip_factor_hourly(meteo_dt, k_daily)

    # Pass 2: Full causal recalibrated SNOWPACK run (dT + k_p)
    res_cal = _run_or_load_snowpack(
        massif_key=massif_key,
        elevation_m=alt_int,
        season_label=f"{tag_prefix}_cal_{season_label}",
        start_date=start_date,
        end_date=end_date,
        meteo_df=meteo_cal,
        work_root=work_root,
    )
    hs_cal_daily = extract_daily_flat_hs(res_cal.pro_files["FLAT"])

    # Evaluate daily HS accuracy on Dec 1 -> Apr 30 (core winter season, obs present)
    dec1 = f"{int(start_date[:4])}-12-01"
    apr30 = f"{int(end_date[:4])}-04-30"

    def _hs_metrics(sim_s: pd.Series) -> dict:
        idx = obs_daily.index.intersection(sim_s.index)
        idx = idx[(idx >= dec1) & (idx <= apr30)]
        o = obs_daily.loc[idx].dropna()
        s = sim_s.reindex(o.index).dropna()
        o = o.reindex(s.index)
        if len(o) < 10:
            return {"n_days": int(len(o)), "mae_cm": math.nan, "rmse_cm": math.nan, "bias_cm": math.nan, "r": math.nan}
        diff_cm = (s.to_numpy() - o.to_numpy()) * 100.0
        r = float(np.corrcoef(o.to_numpy(), s.to_numpy())[0, 1]) if np.std(o) > 1e-4 and np.std(s) > 1e-4 else math.nan
        return {
            "n_days": int(len(o)),
            "mae_cm": float(np.mean(np.abs(diff_cm))),
            "rmse_cm": float(np.sqrt(np.mean(diff_cm ** 2))),
            "bias_cm": float(np.mean(diff_cm)),
            "r": r,
            "mean_obs_cm": float(np.mean(o.to_numpy()) * 100.0),
            "mean_sim_cm": float(np.mean(s.to_numpy()) * 100.0),
        }

    return {
        "massif": massif_key,
        "station_id": station_id,
        "station_name": st.name,
        "alt_m": st.alt_m,
        "season": season_label,
        "mean_dt_c": float(dt_series.mean()),
        "mean_k_p": float(k_daily.loc[(k_daily.index >= dec1) & (k_daily.index <= apr30)].mean()),
        "metrics_raw": _hs_metrics(hs_raw_daily),
        "metrics_dt": _hs_metrics(hs_dt_daily),
        "metrics_cal": _hs_metrics(hs_cal_daily),
        "pro_files_raw": res_raw.pro_files,
        "pro_files_cal": res_cal.pro_files,
        "hs_obs_daily": obs_daily,
        "hs_raw_daily": hs_raw_daily,
        "hs_cal_daily": hs_cal_daily,
        "k_daily": k_daily,
    }
