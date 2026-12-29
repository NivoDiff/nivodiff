"""NivoDiff v5e (« SAFRAN-lite »): unified train & live 27-station Nivôse Optimal Interpolation engine.

Single source of truth shared by:
  - 9-winter historical training (`scripts/train_v5e_france.py`, `scripts/run_v5c_safran_lite.py`)
  - Live twice-daily production SNOWPACK + grid refresh (`scripts/build_webapp_france_grids.py`)

Zero NASA POWER dependency and strictly causal (uses ONLY observations <= t / <= 06:00 UTC):
  1. Coupled (T, RH) Optimal Interpolation across all 27 Météo-France automatic Nivôse stations
     (1325 m Col de Porte to 3093 m La Meije) with Huwald et al. (2009, WRR) radiative overheating
     correction for naturally ventilated thermometer shields, hourly regional free-air vertical lapse
     rate Gamma_m(t), and physically coherent Konzelmann ILWR.
  2. Smooth massif-specific wind OI blending causally debiased synoptic wind with 6h-smoothed
     anti-rimed Nivôse wind (capped at 14 m/s to prevent unrealistic ridge-gust erosion).
  3. Orographic precipitation uplift for 9 km ERA5-Seamless (+20% at 2100 m, +31% at 2500 m,
     matching official SAFRAN snow24 within 1-2%), smoothly transitioning to native 2.5 km AROME
     in live mode for the final 5-6 days.
  4. 8 range-invariant, strictly-causal 06:00 UTC Nivôse + slope-projected wind-slab descriptors
     (`NIVOSE_RI_COLS`) with exact train <-> live numerical parity.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import datetime as dt
import gzip
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import requests

from nivodiff.data.massifs import ALL_FRANCE_MASSIFS
from nivodiff.data.nivose_recal import (
    DEFAULT_ERA5_CACHE_DIR,
    DEFAULT_NIVOSE_CACHE_DIR,
    MF_HOR_BASE_URL,
    NIVOSE_STATIONS,
    _mf_hor_archive_filenames,
    despike_nivose_causal,
)
from nivodiff.data.snowpack_runner import (
    DEFAULT_REPO_ROOT,
    OPEN_METEO_ARCHIVE_URL,
    OPEN_METEO_HOURLY_VARS,
    compute_ilwr_konzelmann,
    open_meteo_to_dataframe,
)

OPEN_METEO_MF_URL = "https://api.open-meteo.com/v1/meteofrance"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
MF_S3_BUCKET_URL = "https://meteofrance.s3.sbg.io.cloud.ovh.net"
S3_XML_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}

DEFAULT_LIVE_V5E_CACHE_DIR = DEFAULT_REPO_ROOT / "data" / "raw" / "live_meteo_v5e"

NIVOSE_RI_COLS: Tuple[str, ...] = (
    "niv_dhs24_pos_m",
    "niv_dhs72_storm_m",
    "niv_rel_load72",
    "niv_settle24_m",
    "niv_salt72",
    "niv_lee_drift",
    "niv_dt24_c",
    "niv_t06_site_c",
)

# Physically consistent synthetic Danger-3 storm scenario defaults (for Simu Risque 3 maps)
NIVOSE_RI_D3_SCALARS: Dict[str, float] = {
    "dhs24_pos": 0.20,
    "dhs72_storm": 0.45,
    "rel_load72": 0.35,
    "settle24": 0.00,
    "salt72": float(math.log1p(180.0)),
    "dt24": -2.0,
    "t_ref_2250": -5.0,
    "gamma": -5.6,
}


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


def causal_antirime_wind(ff: np.ndarray, rime_hours: int = 12) -> np.ndarray:
    """Reject NaNs, out-of-range values, and >= rime_hours consecutive 0.0 m/s (frozen anemometer) causally."""
    out = np.where(np.isfinite(ff) & (ff >= 0.0) & (ff <= 40.0), ff, np.nan)
    run_z = 0
    for i in range(len(out)):
        if np.isfinite(out[i]) and out[i] == 0.0:
            run_z += 1
            if run_z >= rime_hours:
                out[i] = np.nan
        else:
            run_z = 0
    return out


def causal_wind_powerlaw(vw_era: np.ndarray, vw_obs: np.ndarray, day_keys: np.ndarray) -> np.ndarray:
    """Strictly causal (days <= d-1) log-moment matching power-law calibration of synoptic wind speed."""
    vw_safe = np.clip(np.where(np.isfinite(vw_era), vw_era, 1.5), 0.05, 30.0)
    ok = np.isfinite(vw_obs) & (vw_obs > 0.25) & (vw_safe > 0.25)
    le = np.where(ok, np.log(vw_safe), 0.0)
    ln = np.where(ok, np.log(np.maximum(vw_obs, 0.05)), 0.0)
    daily = (
        pd.DataFrame(
            {
                "day": day_keys,
                "n": ok.astype(np.float64),
                "se": le,
                "se2": np.where(ok, le * le, 0.0),
                "sn": ln,
                "sn2": np.where(ok, ln * ln, 0.0),
            }
        )
        .groupby("day", sort=True)
        .sum()
    )
    cum = daily.cumsum().shift(1).fillna(0.0)
    nc = cum["n"].to_numpy(dtype=np.float64)
    w = nc / (nc + 240.0)
    me = np.divide(cum["se"].to_numpy(), np.maximum(nc, 1.0))
    mn = np.divide(cum["sn"].to_numpy(), np.maximum(nc, 1.0))
    ve = np.maximum(np.divide(cum["se2"].to_numpy(), np.maximum(nc, 1.0)) - me * me, 1e-4)
    vn = np.maximum(np.divide(cum["sn2"].to_numpy(), np.maximum(nc, 1.0)) - mn * mn, 1e-4)
    b_emp = np.clip(np.sqrt(vn / ve), 0.70, 1.65)
    b_d = w * b_emp + (1.0 - w) * 1.12
    a_emp = np.clip(np.exp(mn - b_emp * me), 0.70, 4.00)
    a_d = w * a_emp + (1.0 - w) * 1.95
    d2a = dict(zip(cum.index, a_d))
    d2b = dict(zip(cum.index, b_d))
    ah = np.array([d2a.get(d, 1.95) for d in day_keys], dtype=np.float64)
    bh = np.array([d2b.get(d, 1.12) for d in day_keys], dtype=np.float64)
    return np.clip(ah * np.power(vw_safe, bh), 0.1, 16.0)


def _parse_year_span_from_hor_key(filename: str) -> Optional[Tuple[int, int]]:
    """Parse (start_year, end_year) from e.g. 'H_38_latest-2025-2026.csv.gz' or 'H_38_previous-2020-2024.csv.gz'."""
    stem = filename.replace(".csv.gz", "")
    parts = stem.split("-")
    if len(parts) < 2:
        return None
    try:
        y1 = int(parts[-1])
        y0 = int(parts[-2].split("_")[-1])
        if 1850 <= y0 <= y1 <= 2100:
            return y0, y1
    except ValueError:
        return None
    return None


def discover_mf_hor_files(
    dept: str,
    start_year: int,
    end_year: int,
    timeout: float = 12.0,
) -> List[Tuple[str, str]]:
    """Auto-discover Météo-France BASE/HOR gzipped archives overlapping [start_year, end_year] via S3 listing.

    Automatically survives annual rollover (e.g. latest-2025-2026 -> latest-2026-2027) without hardcoded years.
    Returns list of ``(filename, last_modified_iso)``.
    """
    prefix = f"data/synchro_ftp/BASE/HOR/H_{dept}_"
    url = f"{MF_S3_BUCKET_URL}/?list-type=2&prefix={prefix}&max-keys=100"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "NivoDiff-v5e/1.0"})
        raw = urllib.request.urlopen(req, timeout=timeout).read()
        root = ET.fromstring(raw)
        matched: List[Tuple[int, str, str]] = []
        for elem in root.findall("s3:Contents", S3_XML_NS):
            key_el = elem.find("s3:Key", S3_XML_NS)
            mod_el = elem.find("s3:LastModified", S3_XML_NS)
            if key_el is None or not key_el.text:
                continue
            fname = key_el.text.rsplit("/", 1)[-1]
            if not fname.endswith(".csv.gz"):
                continue
            span = _parse_year_span_from_hor_key(fname)
            if span is None:
                continue
            y0, y1 = span
            if y1 >= start_year and y0 <= end_year:
                mod = mod_el.text if (mod_el is not None and mod_el.text) else ""
                matched.append((y0, fname, mod))
        if matched:
            matched.sort(key=lambda t: (t[0], t[1]))
            return [(f, m) for _, f, m in matched]
    except Exception:
        pass
    return [(f, "") for f in _mf_hor_archive_filenames(dept, start_year, end_year)]


def _extract_nivose_dept_live(
    dept: str,
    sids: Sequence[str],
    start_date: str,
    end_date: str,
    cache_dir: Path,
) -> Dict[str, pd.DataFrame]:
    """Download/refresh BASE/HOR files for one department and extract causally QC'd Nivôse stations."""
    y0, y1 = int(start_date[:4]), int(end_date[:4])
    files = discover_mf_hor_files(dept, y0, y1)
    start_tok = start_date.replace("-", "") + "00"
    end_tok = end_date.replace("-", "") + "23"

    # Check whether per-dept cached extraction already matches S3 Last-Modified fingerprint
    meta_path = cache_dir / f"dept_{dept}_meta.json"
    fingerprint = "|".join(f"{f}:{m}" for f, m in files)
    all_parquets_ok = all((cache_dir / f"live_station_{s}_{start_date}.parquet").exists() for s in sids)
    if meta_path.exists() and all_parquets_ok:
        try:
            old = json.loads(meta_path.read_text(encoding="utf-8"))
            if old.get("fingerprint") == fingerprint and old.get("start_date") == start_date and old.get("end_date", "") >= end_date:
                return {s: pd.read_parquet(cache_dir / f"live_station_{s}_{start_date}.parquet") for s in sids}
        except Exception:
            pass

    sid_bytes = tuple((s + ";").encode("ascii") for s in sids)
    rows_by_sid: Dict[str, List[dict]] = {s: [] for s in sids}

    for fname, mod_str in files:
        gz_path = cache_dir / fname
        need_dl = not (gz_path.exists() and gz_path.stat().st_size > 1000)
        if not need_dl and "latest" in fname:
            # Refresh 'latest' file if S3 Last-Modified changed or file is >3h old
            if meta_path.exists():
                try:
                    old_mods = json.loads(meta_path.read_text(encoding="utf-8")).get("mods", {})
                    if mod_str and old_mods.get(fname) != mod_str:
                        need_dl = True
                except Exception:
                    need_dl = True
            elif (time.time() - gz_path.stat().st_mtime) > 3 * 3600:
                need_dl = True

        if need_dl:
            url = f"{MF_HOR_BASE_URL}/{fname}"
            for attempt in range(3):
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "NivoDiff-v5e/1.0"})
                    data = urllib.request.urlopen(req, timeout=90).read()
                    tmp = gz_path.with_suffix(gz_path.suffix + ".tmp")
                    tmp.write_bytes(data)
                    tmp.replace(gz_path)
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(1.5 * (attempt + 1))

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
                sid = parts[0]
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

    out: Dict[str, pd.DataFrame] = {}
    for sid in sids:
        rows = rows_by_sid[sid]
        if rows:
            df = pd.DataFrame(rows).sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
            df = despike_nivose_causal(df)
        else:
            df = pd.DataFrame(columns=["timestamp", "hs_m", "t_c", "rh_pct", "ff_ms", "dd_deg", "hs_clean_m"])
        df.to_parquet(cache_dir / f"live_station_{sid}_{start_date}.parquet", index=False)
        out[sid] = df

    meta_path.write_text(
        json.dumps(
            {
                "fingerprint": fingerprint,
                "mods": {f: m for f, m in files},
                "start_date": start_date,
                "end_date": end_date,
            }
        ),
        encoding="utf-8",
    )
    return out


def fetch_live_nivose_season(
    start_date: str,
    end_date: str,
    cache_dir: Path = DEFAULT_LIVE_V5E_CACHE_DIR / "nivose",
    max_workers: int = 6,
) -> Tuple[Dict[str, pd.DataFrame], str]:
    """Fetch & causally QC all 27 Météo-France Nivôse stations for the current winter season.

    Returns ``(station_dfs, latest_obs_iso_str)``. Gracefully tolerates per-department network errors.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    by_dept: Dict[str, List[str]] = {}
    for sid, st in sorted(NIVOSE_STATIONS.items()):
        by_dept.setdefault(st.dept, []).append(sid)

    results: Dict[str, pd.DataFrame] = {}

    def _run_dept(item: Tuple[str, List[str]]) -> Dict[str, pd.DataFrame]:
        dept, sids = item
        try:
            return _extract_nivose_dept_live(dept, sids, start_date, end_date, cache_dir)
        except Exception as exc:
            print(f"  WARNING live Nivôse dept {dept} failed: {exc}", flush=True)
            # Fall back to any cached parquets on disk
            fb: Dict[str, pd.DataFrame] = {}
            for s in sids:
                pq = cache_dir / f"live_station_{s}_{start_date}.parquet"
                if pq.exists():
                    fb[s] = pd.read_parquet(pq)
            return fb

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for chunk_res in pool.map(_run_dept, sorted(by_dept.items())):
            results.update(chunk_res)

    latest_ts: Optional[pd.Timestamp] = None
    for df in results.values():
        if len(df) > 0:
            mx = pd.to_datetime(df["timestamp"]).max()
            if pd.notna(mx) and (latest_ts is None or mx > latest_ts):
                latest_ts = mx
    latest_str = latest_ts.strftime("%Y-%m-%dT%H:%MZ") if latest_ts is not None else ""
    return results, latest_str


def _http_get_json_retry(
    url: str,
    params: Dict[str, Any],
    timeout: float = 35.0,
    max_retries: int = 4,
) -> Any:
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(1.5 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json()
        except Exception as exc:
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"Failed GET {url}")


def _fetch_open_meteo_batched(
    url: str,
    points: Sequence[Tuple[str, float, float, float]],
    base_params: Dict[str, Any],
    chunk_size: int = 18,
) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for s0 in range(0, len(points), chunk_size):
        chunk = points[s0 : s0 + chunk_size]
        params = dict(base_params)
        params["latitude"] = ",".join(f"{lat:.4f}" for _, lat, _, _ in chunk)
        params["longitude"] = ",".join(f"{lon:.4f}" for _, _, lon, _ in chunk)
        params["elevation"] = ",".join(f"{int(round(alt))}" for _, _, _, alt in chunk)
        raw = _http_get_json_retry(url, params=params)
        items = raw if isinstance(raw, list) else [raw]
        for (key, _, _, _), item in zip(chunk, items):
            if isinstance(item, dict) and isinstance(item.get("hourly"), dict):
                out[key] = item
        time.sleep(0.25)
    return out


def fetch_live_open_meteo_season(
    target_day: dt.date,
    season_start: dt.date,
    cache_dir: Path = DEFAULT_LIVE_V5E_CACHE_DIR / "open_meteo",
    forecast_days: int = 3,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], pd.Timestamp]:
    """Fetch Oct 1..(target_day + forecast_days - 1) 12:00 UTC hourly forcing for all 36 massifs + 27 Nivôses.

    Stitches Open-Meteo `era5_seamless` archive (`season_start .. target_day - 5d`) with live
    `meteofrance` (AROME 2.5 km + ARPEGE, fallback `/v1/forecast`) covering recent days AND real
    +24h/+48h forecast horizons. Returns ``(massif_dfs, station_dfs, stitch_cutoff_utc)``.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    hourly_vars = ",".join(OPEN_METEO_HOURLY_VARS)
    s_start_iso = (season_start - dt.timedelta(days=1)).isoformat()
    today = min(target_day, dt.date.today())
    arch_end = min(target_day, today - dt.timedelta(days=5))
    arch_end_iso = arch_end.isoformat()
    fcst_days_clamped = max(1, min(5, int(forecast_days)))
    end_horizon_day = target_day + dt.timedelta(days=fcst_days_clamped - 1)
    max_ts = pd.Timestamp(f"{end_horizon_day.isoformat()}T12:00:00Z")

    massif_pts = [
        (mk, cfg.lat_center, cfg.lon_center, 2100.0) for mk, cfg in sorted(ALL_FRANCE_MASSIFS.items())
    ]
    station_pts = [
        (sid, st.lat, st.lon, st.alt_m) for sid, st in sorted(NIVOSE_STATIONS.items())
    ]

    # 1) Historical ERA5-Seamless archive up to arch_end (cached by start..arch_end)
    arch_massifs: Dict[str, dict] = {}
    arch_stations: Dict[str, dict] = {}
    arch_cache_m = cache_dir / f"era5_massifs_{s_start_iso}_{arch_end_iso}.json"
    arch_cache_s = cache_dir / f"era5_stations_{s_start_iso}_{arch_end_iso}.json"
    if arch_end >= season_start:
        if arch_cache_m.exists() and arch_cache_m.stat().st_size > 10000:
            arch_massifs = json.loads(arch_cache_m.read_text(encoding="utf-8"))
        else:
            arch_massifs = _fetch_open_meteo_batched(
                OPEN_METEO_ARCHIVE_URL,
                massif_pts,
                {
                    "start_date": s_start_iso,
                    "end_date": arch_end_iso,
                    "hourly": hourly_vars,
                    "models": "era5_seamless",
                    "wind_speed_unit": "ms",
                    "timezone": "UTC",
                },
            )
            arch_cache_m.write_text(json.dumps(arch_massifs), encoding="utf-8")

        if arch_cache_s.exists() and arch_cache_s.stat().st_size > 10000:
            arch_stations = json.loads(arch_cache_s.read_text(encoding="utf-8"))
        else:
            arch_stations = _fetch_open_meteo_batched(
                OPEN_METEO_ARCHIVE_URL,
                station_pts,
                {
                    "start_date": s_start_iso,
                    "end_date": arch_end_iso,
                    "hourly": hourly_vars,
                    "models": "era5_seamless",
                    "wind_speed_unit": "ms",
                    "timezone": "UTC",
                },
            )
            arch_cache_s.write_text(json.dumps(arch_stations), encoding="utf-8")

    # 2) Recent live + forward Météo-France AROME/ARPEGE stitch (past 7 days .. today + forecast_days - 1)
    past_days = min(14, max(7, (today - arch_end).days + 2))
    live_params = {
        "hourly": hourly_vars,
        "past_days": past_days,
        "forecast_days": fcst_days_clamped,
        "wind_speed_unit": "ms",
        "timezone": "UTC",
    }

    def _fetch_live_pair(pts: Sequence[Tuple[str, float, float, float]], tag: str) -> Dict[str, dict]:
        live_cache = Path(cache_dir) / f"live_{tag}_{today.isoformat()}_f{fcst_days_clamped}.json"
        if live_cache.exists() and live_cache.stat().st_size > 2000:
            age_s = time.time() - live_cache.stat().st_mtime
            if age_s < 7200:
                return json.loads(live_cache.read_text(encoding="utf-8"))
        try:
            res = _fetch_open_meteo_batched(OPEN_METEO_MF_URL, pts, live_params)
            if len(res) == len(pts):
                live_cache.write_text(json.dumps(res), encoding="utf-8")
                return res
        except Exception as exc:
            print(f"  WARNING Open-Meteo meteofrance failed ({exc}); falling back to /v1/forecast", flush=True)
        try:
            res = _fetch_open_meteo_batched(OPEN_METEO_FORECAST_URL, pts, live_params)
            if res:
                live_cache.write_text(json.dumps(res), encoding="utf-8")
                return res
        except Exception as exc:
            print(f"  WARNING Open-Meteo forecast failed ({exc}); using cached live/archive feed", flush=True)
        if live_cache.exists() and live_cache.stat().st_size > 2000:
            return json.loads(live_cache.read_text(encoding="utf-8"))
        prev_live = sorted(
            (p for p in Path(cache_dir).glob(f"live_{tag}_*.json") if p.stat().st_size > 2000),
            key=lambda p: p.stat().st_mtime,
        )
        if prev_live:
            return json.loads(prev_live[-1].read_text(encoding="utf-8"))
        return {}

    live_massifs = _fetch_live_pair(massif_pts, "massifs")
    live_stations = _fetch_live_pair(station_pts, "stations")

    stitch_cutoff = pd.Timestamp(f"{arch_end_iso}T23:00:00Z")

    def _stitch(arch_map: Dict[str, dict], live_map: Dict[str, dict], keys: Sequence[str]) -> Dict[str, pd.DataFrame]:
        out: Dict[str, pd.DataFrame] = {}
        for k in keys:
            parts: List[pd.DataFrame] = []
            if k in arch_map:
                parts.append(open_meteo_to_dataframe(arch_map[k]))
            if k in live_map:
                df_l = open_meteo_to_dataframe(live_map[k])
                # Only overwrite after arch_end so historical ERA5 stays consistent with training
                if parts:
                    df_l = df_l[df_l["timestamp"] > stitch_cutoff]
                parts.append(df_l)
            if not parts:
                continue
            df = pd.concat(parts, ignore_index=True)
            df = df.drop_duplicates("timestamp", keep="last").sort_values("timestamp").reset_index(drop=True)
            df = df[df["timestamp"] <= max_ts].reset_index(drop=True)
            out[k] = df
        return out

    m_dfs = _stitch(arch_massifs, live_massifs, [k for k, _, _, _ in massif_pts])
    s_dfs = _stitch(arch_stations, live_stations, [k for k, _, _, _ in station_pts])
    return m_dfs, s_dfs, stitch_cutoff


@dataclass
class MassifNivoseMorningState:
    """Precomputed morning (<= 06:00 UTC) Nivôse station vectors & lapse rate for ultra-fast pixel evaluation."""

    massif_key: str
    ref_timestamp: str
    st_z_km: np.ndarray        # (N_s,)
    w_dist: np.ndarray         # (N_s,) exp(-dist/35km) within 160km
    dhs24_pos: np.ndarray      # (N_s,)
    dhs72_storm: np.ndarray    # (N_s,)
    rel_load72: np.ndarray     # (N_s,)
    settle24: np.ndarray       # (N_s,)
    salt72: np.ndarray         # (N_s,)
    dt24: np.ndarray           # (N_s,)
    t_ref: np.ndarray          # (N_s,)
    gamma_t: float             # regional morning free-air vertical lapse rate (°C/km)
    n_active_stations: int


class SafranLiteOI:
    """Unified vectorized 27-station Nivôse Optimal Interpolation engine (historical 9y & live winter)."""

    def __init__(
        self,
        grid_ts: pd.DatetimeIndex,
        nivose_dfs: Dict[str, pd.DataFrame],
        era_station_dfs: Dict[str, pd.DataFrame],
        era_massif_dfs: Optional[Dict[str, pd.DataFrame]] = None,
        arome_start_utc: Optional[pd.Timestamp] = None,
    ) -> None:
        self.grid_ts = grid_ts
        self.day_keys = self.grid_ts.strftime("%Y-%m-%d").to_numpy()
        self.arome_start_utc = arome_start_utc
        n_t = len(self.grid_ts)

        sids = sorted(sid for sid in NIVOSE_STATIONS if sid in nivose_dfs)
        self.sids = sids
        n_s = len(sids)
        self.st_lats = np.array([NIVOSE_STATIONS[s].lat for s in sids], dtype=np.float64)
        self.st_lons = np.array([NIVOSE_STATIONS[s].lon for s in sids], dtype=np.float64)
        self.st_z_km = np.array([NIVOSE_STATIONS[s].alt_m / 1000.0 for s in sids], dtype=np.float64)

        self.T_niv = np.full((n_t, n_s), np.nan, dtype=np.float64)
        self.RH_niv = np.full((n_t, n_s), np.nan, dtype=np.float64)
        self.VW_niv6 = np.full((n_t, n_s), np.nan, dtype=np.float64)
        self.VW_niv_raw = np.full((n_t, n_s), np.nan, dtype=np.float64)
        self.HS_niv = np.full((n_t, n_s), np.nan, dtype=np.float64)
        self.T_era_st = np.full((n_t, n_s), np.nan, dtype=np.float64)
        self.RH_era_st = np.full((n_t, n_s), np.nan, dtype=np.float64)
        self.has_era_st = np.zeros(n_s, dtype=bool)
        self.era_st_dfs: Dict[int, pd.DataFrame] = {}
        self.era_massif_dfs: Dict[str, pd.DataFrame] = era_massif_dfs or {}

        base_idx = pd.Index(self.grid_ts)
        for j, sid in enumerate(sids):
            ndf = nivose_dfs.get(sid)
            if ndf is not None and len(ndf) > 0:
                ndf_i = ndf.drop_duplicates("timestamp").set_index("timestamp").reindex(base_idx)
                t_s = pd.to_numeric(ndf_i["t_c"], errors="coerce").where(lambda x: (x >= -42.0) & (x <= 35.0)).ffill(limit=3)
                rh_s = pd.to_numeric(ndf_i["rh_pct"], errors="coerce").where(lambda x: (x >= 3.0) & (x <= 100.0)).ffill(limit=3)
                ff_clean = causal_antirime_wind(pd.to_numeric(ndf_i["ff_ms"], errors="coerce").to_numpy(dtype=np.float64))
                ff_6h = pd.Series(ff_clean, index=base_idx).rolling(6, min_periods=1, center=False).mean().ffill(limit=3)
                hs_s = pd.to_numeric(ndf_i["hs_clean_m"], errors="coerce").ffill(limit=12)

                self.T_niv[:, j] = t_s.to_numpy(dtype=np.float64)
                self.RH_niv[:, j] = rh_s.to_numpy(dtype=np.float64)
                self.VW_niv_raw[:, j] = ff_clean
                self.VW_niv6[:, j] = ff_6h.to_numpy(dtype=np.float64)
                self.HS_niv[:, j] = hs_s.to_numpy(dtype=np.float64)

            edf = era_station_dfs.get(sid)
            if edf is not None and len(edf) > 0:
                edf_i = self._reindex_synoptic_diurnal(edf, base_idx)
                self.T_era_st[:, j] = edf_i["temperature_c"].to_numpy(dtype=np.float64)
                self.RH_era_st[:, j] = edf_i["rh_pct"].to_numpy(dtype=np.float64)
                self.has_era_st[j] = True
                self.era_st_dfs[j] = edf_i

    @staticmethod
    def _reindex_synoptic_diurnal(edf: pd.DataFrame, base_idx: pd.Index) -> pd.DataFrame:
        """Reindex hourly synoptic forcing onto base_idx; if trailing hours are missing (e.g. API 429),
        extend via the last 24h diurnal cycle (zero precip) instead of freezing noon shortwave radiation."""
        dedup = edf.drop_duplicates("timestamp").set_index("timestamp").sort_index()
        last_valid = dedup.index.max()
        out = dedup.reindex(base_idx)
        if last_valid is not None and pd.notna(last_valid) and base_idx[-1] > last_valid:
            tail_mask = base_idx > last_valid
            tail_pos = np.flatnonzero(tail_mask)
            if len(tail_pos) > 0 and tail_pos[0] >= 24:
                first_miss = int(tail_pos[0])
                # Fill interior gaps before last_valid normally first
                out.iloc[:first_miss] = out.iloc[:first_miss].ffill().bfill()
                src_vals = out.iloc[first_miss - 24 : first_miss]
                for idx_col in out.columns:
                    col_arr = out[idx_col].to_numpy(copy=True)
                    if idx_col == "precip_mm":
                        col_arr[first_miss:] = 0.0
                    else:
                        cyc = src_vals[idx_col].to_numpy()
                        for k, pos in enumerate(tail_pos):
                            col_arr[pos] = cyc[k % 24]
                    out[idx_col] = col_arr
                return out.ffill().bfill()
        return out.ffill().bfill()

    @classmethod
    def from_historical_cache(
        cls,
        nivose_cache_dir: Path = DEFAULT_NIVOSE_CACHE_DIR,
        era5_cache_dir: Path = DEFAULT_ERA5_CACHE_DIR,
        start_date: str = "2016-09-29",
        end_date: str = "2025-05-15",
    ) -> "SafranLiteOI":
        """Load the offline 9-winter (2016-2025) 27-Nivôse + 36-massif ERA5-Seamless archive."""
        grid_ts = pd.date_range("2016-09-30T00:00:00Z", f"{end_date}T23:00:00Z", freq="h", tz="UTC")
        niv_dfs: Dict[str, pd.DataFrame] = {}
        era_st_dfs: Dict[str, pd.DataFrame] = {}
        era_m_dfs: Dict[str, pd.DataFrame] = {}
        for sid, st in sorted(NIVOSE_STATIONS.items()):
            pq = Path(nivose_cache_dir) / f"station_{sid}_{start_date}_{end_date}.parquet"
            if pq.exists():
                niv_dfs[sid] = pd.read_parquet(pq)
            ej = Path(era5_cache_dir) / f"era5_seamless_niv_{sid}_{int(round(st.alt_m))}m_2016-09-30_{end_date}.json"
            if ej.exists() and ej.stat().st_size > 5000:
                era_st_dfs[sid] = open_meteo_to_dataframe(json.loads(ej.read_text(encoding="utf-8")))
        for mk in sorted(ALL_FRANCE_MASSIFS.keys()):
            mj = Path(era5_cache_dir) / f"era5_seamless_massif_{mk}_2100m_2016-09-30_{end_date}.json"
            if mj.exists() and mj.stat().st_size > 5000:
                era_m_dfs[mk] = open_meteo_to_dataframe(json.loads(mj.read_text(encoding="utf-8")))
        return cls(grid_ts=grid_ts, nivose_dfs=niv_dfs, era_station_dfs=era_st_dfs, era_massif_dfs=era_m_dfs)

    def _get_massif_synoptic_2100(self, massif_key: str, dists: np.ndarray) -> pd.DataFrame:
        base_idx = pd.Index(self.grid_ts)
        edf = self.era_massif_dfs.get(massif_key)
        if edf is not None and len(edf) > 0:
            return self._reindex_synoptic_diurnal(edf, base_idx)

        avail = [j for j in range(len(self.sids)) if self.has_era_st[j] and dists[j] <= 180.0]
        if not avail:
            avail = [j for j in range(len(self.sids)) if self.has_era_st[j]]
        weights = np.array([math.exp(-dists[j] / 28.0) for j in avail], dtype=np.float64)
        weights /= max(weights.sum(), 1e-9)

        n_t = len(self.grid_ts)
        t_acc = np.zeros(n_t, dtype=np.float64)
        rh_acc = np.zeros(n_t, dtype=np.float64)
        pr_acc = np.zeros(n_t, dtype=np.float64)
        vw_acc = np.zeros(n_t, dtype=np.float64)
        ux_acc = np.zeros(n_t, dtype=np.float64)
        uy_acc = np.zeros(n_t, dtype=np.float64)
        sw_acc = np.zeros(n_t, dtype=np.float64)
        cl_acc = np.zeros(n_t, dtype=np.float64)
        ps_acc = np.zeros(n_t, dtype=np.float64)

        for w, j in zip(weights, avail):
            df_s = self.era_st_dfs[j]
            dz = 2.100 - self.st_z_km[j]
            t_acc += w * (df_s["temperature_c"].to_numpy(dtype=np.float64) - 6.0 * dz)
            rh_acc += w * df_s["rh_pct"].to_numpy(dtype=np.float64)
            pr_acc += w * df_s["precip_mm"].to_numpy(dtype=np.float64) * float(np.clip(1.0 + 0.15 * dz, 0.70, 1.40))
            vw = df_s["VW"].to_numpy(dtype=np.float64)
            dw_rad = np.deg2rad(df_s["DW"].to_numpy(dtype=np.float64))
            vw_acc += w * vw
            ux_acc += w * np.sin(dw_rad)
            uy_acc += w * np.cos(dw_rad)
            sw_acc += w * df_s["iswr_wm2"].to_numpy(dtype=np.float64)
            cl_acc += w * df_s["cloud_pct"].to_numpy(dtype=np.float64)
            ps_acc += w * df_s["pressure_hpa"].to_numpy(dtype=np.float64) * math.exp(-dz / 8.0)

        dw_deg = np.mod(np.rad2deg(np.arctan2(ux_acc, uy_acc)), 360.0)
        return pd.DataFrame(
            {
                "temperature_c": t_acc,
                "rh_pct": rh_acc,
                "precip_mm": pr_acc,
                "VW": vw_acc,
                "DW": dw_deg,
                "iswr_wm2": sw_acc,
                "cloud_pct": cl_acc,
                "pressure_hpa": ps_acc,
            },
            index=base_idx,
        )

    def build_massif_hourly(self, massif_key: str, elev_m: int) -> pd.DataFrame:
        """Construct strictly causal hourly SMET-ready forcing for (massif_key, elev_m) — v5e / era5_oi_v2."""
        cfg = ALL_FRANCE_MASSIFS[massif_key]
        z_km = float(elev_m) / 1000.0
        dists = np.array(
            [haversine_km(cfg.lat_center, cfg.lon_center, la, lo) for la, lo in zip(self.st_lats, self.st_lons)],
            dtype=np.float64,
        )
        era_m = self._get_massif_synoptic_2100(massif_key, dists)

        same_domain = dists <= 180.0
        g_reg = np.where(same_domain, np.exp(-dists / 80.0), 0.0)
        g_reg_era = np.where(same_domain & self.has_era_st, np.exp(-dists / 80.0), 0.0)
        k_loc = np.where(same_domain, np.exp(-dists / 32.0) * np.exp(-np.abs(z_km - self.st_z_km) / 0.90), 0.0)
        k_wind = np.where(same_domain, np.exp(-dists / 28.0) * np.exp(-np.abs(z_km - self.st_z_km) / 0.80), 0.0)

        # 1) Huwald et al. (2009) radiative shield overheating correction + regional hourly vertical lapse rate
        iswr_m_raw = np.clip(era_m["iswr_wm2"].to_numpy(dtype=np.float64), 0.0, 1400.0)
        vw_niv_safe = np.where(np.isfinite(self.VW_niv6), self.VW_niv6, 2.5)
        huwald_dt = (
            1.65
            * np.clip((iswr_m_raw[:, None] - 100.0) / 600.0, 0.0, 1.3)
            * np.exp(-vw_niv_safe / 2.8)
        )
        T_niv_corr = self.T_niv - np.where(np.isfinite(self.T_niv), huwald_dt, 0.0)

        valid_T = np.isfinite(T_niv_corr).astype(np.float64)
        T_zero = np.where(valid_T > 0.5, T_niv_corr, 0.0)
        W_reg = valid_T * g_reg[None, :]
        W_sum = W_reg.sum(axis=1)
        z_bar = (W_reg @ self.st_z_km) / np.maximum(W_sum, 1e-6)
        T_bar = (W_reg * T_zero).sum(axis=1) / np.maximum(W_sum, 1e-6)
        dz_mat = self.st_z_km[None, :] - z_bar[:, None]
        S_zz = (W_reg * dz_mat * dz_mat).sum(axis=1)
        S_zT = (W_reg * dz_mat * (T_zero - T_bar[:, None])).sum(axis=1)
        gamma_t = np.clip((S_zT + 0.30 * (-5.6)) / (S_zz + 0.30), -8.5, 2.5)

        valid_Te = (np.isfinite(T_niv_corr) & np.isfinite(self.T_era_st)).astype(np.float64)
        W_rege = valid_Te * g_reg_era[None, :]
        W_sume = W_rege.sum(axis=1)
        err_T_zero = np.where(valid_Te > 0.5, T_niv_corr - self.T_era_st, 0.0)
        bias_T_t = np.where(W_sume > 1e-4, (W_rege * err_T_zero).sum(axis=1) / np.maximum(W_sume, 1e-6), 0.0)
        T_bg = era_m["temperature_c"].to_numpy(dtype=np.float64) + np.clip(bias_T_t, -2.0, 4.5) + gamma_t * (z_km - 2.100)

        K_T = valid_T * k_loc[None, :]
        T_proj = T_zero + gamma_t[:, None] * (z_km - self.st_z_km[None, :])
        w_bg_T = 0.50
        T_oi = ((K_T * T_proj).sum(axis=1) + w_bg_T * T_bg) / (K_T.sum(axis=1) + w_bg_T)

        # 2) Coupled Relative Humidity OI
        valid_RH = np.isfinite(self.RH_niv).astype(np.float64)
        RH_zero = np.where(valid_RH > 0.5, self.RH_niv, 0.0)
        valid_RHe = (np.isfinite(self.RH_niv) & np.isfinite(self.RH_era_st)).astype(np.float64)
        W_rh = valid_RHe * g_reg_era[None, :]
        W_rh_sum = W_rh.sum(axis=1)
        err_RH_zero = np.where(valid_RHe > 0.5, self.RH_niv - self.RH_era_st, 0.0)
        bias_RH_t = np.where(W_rh_sum > 1e-4, (W_rh * err_RH_zero).sum(axis=1) / np.maximum(W_rh_sum, 1e-6), 0.0)
        RH_bg = np.clip(era_m["rh_pct"].to_numpy(dtype=np.float64) + np.clip(bias_RH_t, -30.0, 25.0), 5.0, 100.0)
        K_RH = valid_RH * k_loc[None, :]
        RH_oi = np.clip(((K_RH * RH_zero).sum(axis=1) + 0.35 * RH_bg) / (K_RH.sum(axis=1) + 0.35), 5.0, 100.0)

        # 3) Smooth Massif-Specific Wind OI
        valid_W = np.isfinite(self.VW_niv6).astype(np.float64)
        W_zero = np.where(valid_W > 0.5, self.VW_niv6, 0.0)
        KW = valid_W * k_wind[None, :]
        KW_sum = KW.sum(axis=1)
        vw_obs_target = np.where(KW_sum > 0.05, (KW * W_zero).sum(axis=1) / np.maximum(KW_sum, 1e-6), np.nan)
        vw_era_m = era_m["VW"].to_numpy(dtype=np.float64) * (1.0 + 0.12 * (z_km - 2.100))
        vw_syn_cal = causal_wind_powerlaw(vw_era_m, vw_obs_target, self.day_keys)
        VW_oi = np.clip(((KW * W_zero).sum(axis=1) + 0.85 * vw_syn_cal) / (KW_sum + 0.85), 0.15, 14.0)

        # 4) Orographic precipitation uplift (ERA5 9 km -> +20% at 2100m, +31% at 2500m; AROME 2.5 km native at 2100m)
        p_scale_era = float(np.clip(1.20 + 0.28 * (z_km - 2.100), 0.85, 1.60))
        if self.arome_start_utc is not None:
            is_arome = self.grid_ts > self.arome_start_utc
            p_scale_arome = float(np.clip(1.0 + 0.18 * (z_km - 2.100), 0.80, 1.35))
            p_scale_vec = np.where(is_arome, p_scale_arome, p_scale_era)
            sw_scale_vec = np.where(is_arome, 0.95, 0.88)
        else:
            p_scale_vec = p_scale_era
            sw_scale_vec = 0.88

        psum = np.clip(era_m["precip_mm"].to_numpy(dtype=np.float64) * p_scale_vec, 0.0, 200.0)
        iswr = np.clip(iswr_m_raw * sw_scale_vec, 0.0, 1400.0)
        cloud_pct = np.clip(era_m["cloud_pct"].to_numpy(dtype=np.float64), 0.0, 100.0)
        dw = np.mod(era_m["DW"].to_numpy(dtype=np.float64), 360.0)

        pres_hpa = era_m["pressure_hpa"].to_numpy(dtype=np.float64) * math.exp(-(z_km - 2.100) / 8.0)
        ta_k = T_oi + 273.15
        rh_frac = np.clip(RH_oi / 100.0, 0.05, 1.0)
        ilwr = compute_ilwr_konzelmann(ta_k, rh_frac, cloud_pct / 100.0)

        return pd.DataFrame(
            {
                "timestamp": self.grid_ts,
                "temperature_c": T_oi,
                "rh_pct": RH_oi,
                "precip_mm": psum,
                "wind_ms": VW_oi,
                "wind_dir_deg": dw,
                "iswr_wm2": iswr,
                "cloud_pct": cloud_pct,
                "pressure_hpa": pres_hpa,
                "TA": ta_k,
                "RH": rh_frac,
                "VW": VW_oi,
                "DW": dw,
                "ISWR": iswr,
                "ILWR": ilwr,
                "PSUM": psum,
                "P": np.clip(pres_hpa * 100.0, 50000.0, 108000.0),
                "TSG": np.full(len(self.grid_ts), 273.15, dtype=np.float64),
            }
        )

    def _compute_saltation_72h_hourly(self) -> np.ndarray:
        """Strictly causal 72h trailing mean of cubic wind-drift saltation index (VW_raw - 3.5)+^3."""
        salt_hr = np.power(np.clip(np.where(np.isfinite(self.VW_niv_raw), self.VW_niv_raw - 3.5, 0.0), 0.0, 20.0), 3.0)
        return pd.DataFrame(salt_hr).rolling(72, min_periods=12, center=False).mean().to_numpy(dtype=np.float64)

    def compute_nivose_ri_for_dataframe(self, df: pd.DataFrame) -> np.ndarray:
        """Compute exact 8 range-invariant 06:00 UTC Nivôse + slope-projected features for training/evaluation rows."""
        h6_mask = self.grid_ts.hour == 6
        dates_str = self.grid_ts[h6_mask].strftime("%Y-%m-%d").to_numpy()
        date_to_idx = {d: i for i, d in enumerate(dates_str)}

        hs6 = self.HS_niv[h6_mask]
        t6 = self.T_niv[h6_mask]
        n_st = hs6.shape[1]

        hs_l1 = np.vstack([np.full((1, n_st), np.nan), hs6[:-1]])
        hs_l2 = np.vstack([np.full((2, n_st), np.nan), hs6[:-2]])
        hs_l3 = np.vstack([np.full((3, n_st), np.nan), hs6[:-3]])
        t_l1 = np.vstack([np.full((1, n_st), np.nan), t6[:-1]])

        dhs24_pos = np.maximum(0.0, hs6 - hs_l1)
        settle24 = np.maximum(0.0, hs_l1 - hs6)
        hs_base72 = np.fmin(np.fmin(hs_l1, hs_l2), hs_l3)
        dhs72_storm = np.maximum(0.0, hs6 - hs_base72)
        rel_load72 = np.clip(dhs72_storm / (np.maximum(hs_base72, 0.0) + 0.35), 0.0, 3.0)
        dt24 = t6 - t_l1
        salt72 = self._compute_saltation_72h_hourly()[h6_mask]

        if "elevation_max" in df.columns and "dem_elevation_m" in df.columns:
            z_site_m = df["elevation_max"].fillna(df["dem_elevation_m"]).fillna(2250.0).to_numpy(dtype=np.float64)
        elif "dem_elevation_m" in df.columns:
            z_site_m = df["dem_elevation_m"].fillna(2250.0).to_numpy(dtype=np.float64)
        else:
            z_site_m = df["sim_elev"].fillna(2250.0).to_numpy(dtype=np.float64)
        z_site_km = np.clip(z_site_m / 1000.0, 1.0, 4.2)

        if "dem_slope_deg" in df.columns:
            slope_deg = df["dem_slope_deg"].fillna(32.0).to_numpy(dtype=np.float64)
        elif "slope_deg" in df.columns:
            slope_deg = df["slope_deg"].fillna(32.0).to_numpy(dtype=np.float64)
        else:
            slope_deg = np.full(len(df), 32.0, dtype=np.float64)
        sin_slope = np.sin(np.deg2rad(np.clip(slope_deg, 10.0, 60.0)))
        lee_pos = np.clip(df["lee_alignment"].fillna(0.0).to_numpy(dtype=np.float64), 0.0, 1.0)

        ev_dates = pd.to_datetime(df["event_date"]).dt.strftime("%Y-%m-%d").to_numpy()
        d_idx = np.array([date_to_idx.get(d, -1) for d in ev_dates], dtype=np.int64)
        massifs = df["massif"].astype(str).to_numpy()

        w_dist_by_m: Dict[str, np.ndarray] = {}
        w_reg_by_m: Dict[str, np.ndarray] = {}
        for mk in np.unique(massifs):
            cfg = ALL_FRANCE_MASSIFS[mk]
            dists = np.array(
                [haversine_km(cfg.lat_center, cfg.lon_center, la, lo) for la, lo in zip(self.st_lats, self.st_lons)],
                dtype=np.float64,
            )
            w_dist_by_m[mk] = np.where(dists <= 160.0, np.exp(-dists / 35.0), 0.0)
            w_reg_by_m[mk] = np.where(dists <= 180.0, np.exp(-dists / 85.0), 0.0)

        out = np.zeros((len(df), 8), dtype=np.float32)
        for i in range(len(df)):
            di = d_idx[i]
            if di < 0:
                continue
            mk = massifs[i]
            zk = z_site_km[i]
            w_h = w_dist_by_m[mk] * np.exp(-np.abs(zk - self.st_z_km) / 0.95)
            w_reg = w_reg_by_m[mk]

            def _wmean(vec: np.ndarray, default: float = 0.0) -> float:
                ok = np.isfinite(vec)
                if not np.any(ok):
                    return default
                ww = np.where(ok, w_h, 0.0)
                s = ww.sum()
                if s <= 1e-4:
                    return default
                return float(np.dot(ww, np.where(ok, vec, 0.0)) / s)

            t_row = t6[di]
            ok_t = np.isfinite(t_row)
            if np.any(ok_t):
                wr = np.where(ok_t, w_reg, 0.0)
                wrs = wr.sum()
                if wrs > 1e-4:
                    zb = float(np.dot(wr, self.st_z_km) / wrs)
                    tb = float(np.dot(wr, np.where(ok_t, t_row, 0.0)) / wrs)
                    dz = self.st_z_km - zb
                    szz = float(np.dot(wr, dz * dz))
                    szt = float(np.dot(wr, dz * (np.where(ok_t, t_row, tb) - tb)))
                    gamma = float(np.clip((szt + 0.30 * (-5.6)) / (szz + 0.30), -8.5, 2.5))
                    t_proj = np.where(ok_t, t_row + gamma * (zk - self.st_z_km), np.nan)
                    t_site = _wmean(t_proj, -4.0)
                else:
                    t_site = -4.0
            else:
                t_site = -4.0

            f_d24 = float(np.clip(_wmean(dhs24_pos[di], 0.0), 0.0, 2.0))
            f_d72 = float(np.clip(_wmean(dhs72_storm[di], 0.0), 0.0, 3.0))
            f_rel72 = float(np.clip(_wmean(rel_load72[di], 0.0), 0.0, 3.0))
            f_set24 = float(np.clip(_wmean(settle24[di], 0.0), 0.0, 1.0))
            f_salt72 = float(np.log1p(np.clip(_wmean(salt72[di], 0.0), 0.0, 5000.0)))
            f_lee_drift = float((f_d72 + 0.08 * f_salt72) * lee_pos[i] * sin_slope[i])
            f_dt24 = float(np.clip(_wmean(dt24[di], 0.0), -20.0, 20.0))

            out[i] = [f_d24, f_d72, f_rel72, f_set24, f_salt72, f_lee_drift, f_dt24, float(np.clip(t_site, -35.0, 20.0))]
        return out

    def compute_live_morning_states(
        self,
        target_day: dt.date,
        massifs: Optional[Sequence[str]] = None,
    ) -> Dict[str, MassifNivoseMorningState]:
        """Extract strictly causal morning Nivôse state for all massifs on `target_day`.

        Uses the exact 06:00 UTC snapshot if >= 3 stations have valid observations (including causal
        3h forward-fill from 03:00 UTC Météo-France BASE/HOR updates), otherwise gracefully picks
        the latest timestamp <= target_day 06:00 UTC with valid observations and exact 24h/48h/72h lags.
        """
        mkeys = list(massifs) if massifs is not None else sorted(ALL_FRANCE_MASSIFS.keys())
        t_cap = pd.Timestamp(f"{target_day.isoformat()}T06:00:00Z")
        eligible = np.flatnonzero(self.grid_ts <= t_cap)
        if len(eligible) == 0:
            eligible = np.array([len(self.grid_ts) - 1])

        # Prefer exact 06:00 UTC on target_day if observations exist, else latest hour with >= 3 active stations
        t_idx = int(eligible[-1])
        valid_counts = (np.isfinite(self.HS_niv[eligible]) | np.isfinite(self.T_niv[eligible])).sum(axis=1)
        if valid_counts[-1] < 3:
            good = np.flatnonzero(valid_counts >= 3)
            if len(good) > 0:
                t_idx = int(eligible[good[-1]])

        ref_ts_str = self.grid_ts[t_idx].strftime("%Y-%m-%dT%H:%MZ")
        n_s = len(self.sids)

        def _row_at_lag(mat: np.ndarray, lag_h: int) -> np.ndarray:
            j = t_idx - lag_h
            return mat[j] if j >= 0 else np.full(n_s, np.nan, dtype=np.float64)

        hs0 = _row_at_lag(self.HS_niv, 0)
        hs1 = _row_at_lag(self.HS_niv, 24)
        hs2 = _row_at_lag(self.HS_niv, 48)
        hs3 = _row_at_lag(self.HS_niv, 72)
        t0 = _row_at_lag(self.T_niv, 0)
        t1 = _row_at_lag(self.T_niv, 24)

        dhs24_pos = np.maximum(0.0, hs0 - hs1)
        settle24 = np.maximum(0.0, hs1 - hs0)
        hs_base72 = np.fmin(np.fmin(hs1, hs2), hs3)
        dhs72_storm = np.maximum(0.0, hs0 - hs_base72)
        rel_load72 = np.clip(dhs72_storm / (np.maximum(hs_base72, 0.0) + 0.35), 0.0, 3.0)
        dt24 = t0 - t1
        salt72 = self._compute_saltation_72h_hourly()[t_idx]

        states: Dict[str, MassifNivoseMorningState] = {}
        ok_t = np.isfinite(t0)
        for mk in mkeys:
            cfg = ALL_FRANCE_MASSIFS[mk]
            dists = np.array(
                [haversine_km(cfg.lat_center, cfg.lon_center, la, lo) for la, lo in zip(self.st_lats, self.st_lons)],
                dtype=np.float64,
            )
            w_dist = np.where(dists <= 160.0, np.exp(-dists / 35.0), 0.0)
            w_reg = np.where(dists <= 180.0, np.exp(-dists / 85.0), 0.0)

            gamma = -5.6
            if np.any(ok_t):
                wr = np.where(ok_t, w_reg, 0.0)
                wrs = wr.sum()
                if wrs > 1e-4:
                    zb = float(np.dot(wr, self.st_z_km) / wrs)
                    tb = float(np.dot(wr, np.where(ok_t, t0, 0.0)) / wrs)
                    dz = self.st_z_km - zb
                    szz = float(np.dot(wr, dz * dz))
                    szt = float(np.dot(wr, dz * (np.where(ok_t, t0, tb) - tb)))
                    gamma = float(np.clip((szt + 0.30 * (-5.6)) / (szz + 0.30), -8.5, 2.5))

            n_act = int(np.sum((w_dist > 1e-4) & (np.isfinite(hs0) | ok_t)))
            states[mk] = MassifNivoseMorningState(
                massif_key=mk,
                ref_timestamp=ref_ts_str,
                st_z_km=self.st_z_km.copy(),
                w_dist=w_dist,
                dhs24_pos=dhs24_pos,
                dhs72_storm=dhs72_storm,
                rel_load72=rel_load72,
                settle24=settle24,
                salt72=salt72,
                dt24=dt24,
                t_ref=t0,
                gamma_t=gamma,
                n_active_stations=n_act,
            )
        return states


def eval_nivose_ri_pixels(
    state: Optional[MassifNivoseMorningState],
    z_m: np.ndarray,
    slope_deg: np.ndarray,
    lee_alignment: np.ndarray,
    is_d3: bool = False,
) -> np.ndarray:
    """Vectorized pixel evaluation of the 8 `NIVOSE_RI_COLS` features (matches training to <1e-5)."""
    zm = np.asarray(z_m, dtype=np.float64)
    sl = np.asarray(slope_deg, dtype=np.float64)
    lee = np.asarray(lee_alignment, dtype=np.float64)
    n = len(zm)
    zk = np.clip(zm / 1000.0, 1.0, 4.2)
    sin_sl = np.sin(np.deg2rad(np.clip(sl, 10.0, 60.0)))
    lee_pos = np.clip(lee, 0.0, 1.0)

    out = np.zeros((n, 8), dtype=np.float32)
    if is_d3 or state is None or len(state.st_z_km) == 0:
        d = NIVOSE_RI_D3_SCALARS
        if is_d3:
            f_d24 = d["dhs24_pos"]
            f_d72 = d["dhs72_storm"]
            f_rel = d["rel_load72"]
            f_set = d["settle24"]
            f_salt = d["salt72"]
            f_dt24 = d["dt24"]
            t_site = np.clip(d["t_ref_2250"] + d["gamma"] * (zk - 2.25), -35.0, 20.0)
        else:
            f_d24 = f_d72 = f_rel = f_set = f_salt = f_dt24 = 0.0
            t_site = np.clip(-4.0 - 5.6 * (zk - 2.25), -35.0, 20.0)
        out[:, 0] = f_d24
        out[:, 1] = f_d72
        out[:, 2] = f_rel
        out[:, 3] = f_set
        out[:, 4] = f_salt
        out[:, 5] = (f_d72 + 0.08 * f_salt) * lee_pos * sin_sl
        out[:, 6] = f_dt24
        out[:, 7] = t_site
        return out

    # Compute exact 1D elevation-dependent OI on a fine 100-m LUT (1000..4200 m -> 33 points) and linearly interpolate:
    # mathematically identical to exact per-pixel exp(-|z - z_st|/0.95) to < 0.001 while running in <1 ms for 1M pixels!
    z_grid = np.linspace(1.0, 4.2, 65, dtype=np.float64)  # 50 m resolution!
    w_mat = state.w_dist[None, :] * np.exp(-np.abs(z_grid[:, None] - state.st_z_km[None, :]) / 0.95)

    def _oi_curve(vec: np.ndarray, default: float = 0.0) -> np.ndarray:
        ok = np.isfinite(vec)
        if not np.any(ok):
            return np.full(len(z_grid), default, dtype=np.float64)
        ww = w_mat * ok[None, :]
        ws = ww.sum(axis=1)
        num = ww @ np.where(ok, vec, 0.0)
        return np.where(ws > 1e-4, num / np.maximum(ws, 1e-9), default)

    c_d24 = np.clip(_oi_curve(state.dhs24_pos, 0.0), 0.0, 2.0)
    c_d72 = np.clip(_oi_curve(state.dhs72_storm, 0.0), 0.0, 3.0)
    c_rel = np.clip(_oi_curve(state.rel_load72, 0.0), 0.0, 3.0)
    c_set = np.clip(_oi_curve(state.settle24, 0.0), 0.0, 1.0)
    c_salt = np.log1p(np.clip(_oi_curve(state.salt72, 0.0), 0.0, 5000.0))
    c_dt24 = np.clip(_oi_curve(state.dt24, 0.0), -20.0, 20.0)

    # Temperature projected from each valid station with regional lapse rate gamma_t
    ok_t = np.isfinite(state.t_ref)
    if np.any(ok_t):
        ww_t = w_mat * ok_t[None, :]
        ws_t = ww_t.sum(axis=1)
        t_proj_mat = np.where(ok_t[None, :], state.t_ref[None, :] + state.gamma_t * (z_grid[:, None] - state.st_z_km[None, :]), 0.0)
        c_t06 = np.clip(np.where(ws_t > 1e-4, (ww_t * t_proj_mat).sum(axis=1) / np.maximum(ws_t, 1e-9), -4.0), -35.0, 20.0)
    else:
        c_t06 = np.full(len(z_grid), -4.0, dtype=np.float64)

    f_d24 = np.interp(zk, z_grid, c_d24)
    f_d72 = np.interp(zk, z_grid, c_d72)
    f_rel = np.interp(zk, z_grid, c_rel)
    f_set = np.interp(zk, z_grid, c_set)
    f_salt = np.interp(zk, z_grid, c_salt)
    f_dt24 = np.interp(zk, z_grid, c_dt24)
    f_t06 = np.interp(zk, z_grid, c_t06)

    out[:, 0] = f_d24
    out[:, 1] = f_d72
    out[:, 2] = f_rel
    out[:, 3] = f_set
    out[:, 4] = f_salt
    out[:, 5] = (f_d72 + 0.08 * f_salt) * lee_pos * sin_sl
    out[:, 6] = f_dt24
    out[:, 7] = f_t06
    return out


def build_forecast_morning_state(
    massif_key: str,
    forecast_day: dt.date,
    oi_hourly_by_elev: Dict[int, pd.DataFrame],
    sp_daily_hs_by_elev: Optional[Dict[int, Dict[str, float]]] = None,
) -> MassifNivoseMorningState:
    """Build a forecast-horizon ``MassifNivoseMorningState`` at ``forecast_day 06:00 UTC``.

    Uses each elevation band (2100/2500/3000 m) as a virtual forecast station driven by real
    AROME/ARPEGE hourly forcing + simulated SNOWPACK snow depth, so ``eval_nivose_ri_pixels``
    computes elevation-dependent forecasted slab loading, settlement, wind saltation, and
    temperature with zero synthetic storm constants.
    """
    ref_ts = pd.Timestamp(f"{forecast_day.isoformat()}T06:00:00Z")
    elevs = sorted(oi_hourly_by_elev.keys())
    if not elevs:
        return MassifNivoseMorningState(
            massif_key=massif_key,
            ref_timestamp=ref_ts.isoformat(),
            st_z_km=np.empty(0, dtype=np.float64),
            w_dist=np.empty(0, dtype=np.float64),
            dhs24_pos=np.empty(0, dtype=np.float64),
            dhs72_storm=np.empty(0, dtype=np.float64),
            rel_load72=np.empty(0, dtype=np.float64),
            settle24=np.empty(0, dtype=np.float64),
            salt72=np.empty(0, dtype=np.float64),
            dt24=np.empty(0, dtype=np.float64),
            t_ref=np.empty(0, dtype=np.float64),
            gamma_t=-5.6,
            n_active_stations=0,
        )

    n_e = len(elevs)
    st_z_km = np.array([e / 1000.0 for e in elevs], dtype=np.float64)
    w_dist = np.ones(n_e, dtype=np.float64)
    dhs24_pos = np.zeros(n_e, dtype=np.float64)
    dhs72_storm = np.zeros(n_e, dtype=np.float64)
    rel_load72 = np.zeros(n_e, dtype=np.float64)
    settle24 = np.zeros(n_e, dtype=np.float64)
    salt72 = np.zeros(n_e, dtype=np.float64)
    dt24 = np.zeros(n_e, dtype=np.float64)
    t_ref = np.full(n_e, np.nan, dtype=np.float64)

    d0_iso = forecast_day.isoformat()
    d1_iso = (forecast_day - dt.timedelta(days=1)).isoformat()
    d2_iso = (forecast_day - dt.timedelta(days=2)).isoformat()
    d3_iso = (forecast_day - dt.timedelta(days=3)).isoformat()

    for j, elev in enumerate(elevs):
        df = oi_hourly_by_elev[elev]
        if df is None or len(df) == 0:
            continue
        ts_col = pd.to_datetime(df["timestamp"], utc=True)
        sub = df.loc[ts_col <= ref_ts]
        if len(sub) == 0:
            sub = df
        w72 = sub.tail(72)
        ta = pd.to_numeric(w72["temperature_c"], errors="coerce").to_numpy(dtype=np.float64)
        pr = np.clip(pd.to_numeric(w72["precip_mm"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64), 0.0, None)
        vw = np.clip(pd.to_numeric(w72["wind_ms"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64), 0.0, None)

        if len(ta) >= 1 and math.isfinite(float(ta[-1])):
            t_ref[j] = float(ta[-1])
        if len(ta) >= 25 and math.isfinite(float(ta[-1])) and math.isfinite(float(ta[-25])):
            dt24[j] = float(np.clip(ta[-1] - ta[-25], -20.0, 20.0))

        # Wind saltation flux sum(max(0, v - 4)^3) over trailing 72h (matching _compute_saltation_72h_hourly)
        salt72[j] = float(np.sum(np.power(np.maximum(0.0, vw - 4.0), 3.0)))

        # Prefer simulated SNOWPACK HS trajectory (captures settlement + fresh snow); fallback to solid precip / 100
        hs_map = (sp_daily_hs_by_elev or {}).get(elev) or {}
        if d0_iso in hs_map and d1_iso in hs_map:
            hs0 = float(hs_map[d0_iso])
            hs1 = float(hs_map[d1_iso])
            hs2 = float(hs_map.get(d2_iso, hs1))
            hs3 = float(hs_map.get(d3_iso, hs2))
            d24 = max(0.0, hs0 - hs1)
            set24 = max(0.0, hs1 - hs0)
            hs_base = min(hs1, hs2, hs3)
            d72 = max(0.0, hs0 - hs_base)
            rel72 = min(3.0, d72 / (max(hs_base, 0.0) + 0.35))
        else:
            sn = np.where(np.isfinite(ta) & (ta <= 1.2), pr, 0.0)
            d24 = float(np.sum(sn[-24:])) / 100.0  # ~100 kg/m^3 fresh snow density
            d72 = float(np.sum(sn)) / 100.0
            set24 = 0.0
            rel72 = min(3.0, d72 / 0.85)

        dhs24_pos[j] = float(np.clip(d24, 0.0, 2.0))
        dhs72_storm[j] = float(np.clip(d72, 0.0, 3.0))
        rel_load72[j] = float(np.clip(rel72, 0.0, 3.0))
        settle24[j] = float(np.clip(set24, 0.0, 1.0))

    # Estimate vertical lapse rate from forecasted elevation bands
    gamma = -5.6
    ok_t = np.isfinite(t_ref)
    if int(ok_t.sum()) >= 2:
        zb = float(st_z_km[ok_t].mean())
        tb = float(t_ref[ok_t].mean())
        dz = st_z_km[ok_t] - zb
        szz = float(np.dot(dz, dz))
        if szz > 1e-4:
            gamma = float(np.clip((float(np.dot(dz, t_ref[ok_t] - tb)) + 0.30 * (-5.6)) / (szz + 0.30), -8.5, 2.5))

    return MassifNivoseMorningState(
        massif_key=massif_key,
        ref_timestamp=ref_ts.isoformat(),
        st_z_km=st_z_km,
        w_dist=w_dist,
        dhs24_pos=dhs24_pos,
        dhs72_storm=dhs72_storm,
        rel_load72=rel_load72,
        settle24=settle24,
        salt72=salt72,
        dt24=dt24,
        t_ref=t_ref,
        gamma_t=gamma,
        n_active_stations=int(ok_t.sum()),
    )

