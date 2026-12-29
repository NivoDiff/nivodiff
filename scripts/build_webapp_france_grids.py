"""Generate high-resolution All-France 3-region binary grids (Alps, Pyrenees+Andorra, Corsica)
covering ALL 36 official Météo-France BRA massifs for the live Cloud Run web app.

Outputs under ``webapp/data/``:
  - ``alpes_grid.bin``     (23 Alpine massifs, ~145 m, ~35 MB)
  - ``pyrenees_grid.bin``  (11 Pyrenees + Andorra massifs, ~145 m, ~18 MB)
  - ``corse_grid.bin``     (2 Corsica massifs, ~118 m, ~3.8 MB)
  - ``france_meta.json``   (36 massif baselines, 3 region descriptors, national calibration stats)
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import date, timedelta
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import tifffile
import torch

from nivodiff.data.bera import fetch_bera_day, parse_bera_xml
from nivodiff.data.bera_text import (
    build_live_bera_text7_for_pixels,
    compute_bera_trend_from_history_map,
    fetch_live_bera_history_from_api,
    parse_bera_text_signals,
)
from nivodiff.data.snowpack_dynamics import (
    SNOWPACK_DYNAMICS_ALL_COLS,
    load_latest_live_dynamics,
    select_dynamics_cols,
)
from nivodiff.data.massif_polygons import rasterize_massif_grid
from nivodiff.data.massifs import ALL_FRANCE_MASSIFS, ASPECTS_8
from nivodiff.data.native_stability import (
    compute_ski_penetration_from_profile,
    load_latest_live_kinematics,
    load_latest_live_stability,
)
from nivodiff.data.safran_lite import (
    MassifNivoseMorningState,
    SafranLiteOI,
    build_forecast_morning_state,
    eval_nivose_ri_pixels,
    fetch_live_nivose_season,
    fetch_live_open_meteo_season,
)
from nivodiff.data.snowpack_dynamics import parse_pro_daily_summaries
from nivodiff.data.snowpack_io import SnowProfile, collate_profiles
from nivodiff.data.snowpack_runner import (
    OPEN_METEO_HOURLY_VARS,
    massif_elevations_m,
    nearest_massif_elevation_m,
    open_meteo_to_dataframe,
    run_snowpack_season,
    vertical_band_weights,
)
from nivodiff.data.terrain import azimuth_to_aspect_8, compute_lee_alignment, compute_runout_alpha_grid
from nivodiff.live.forecaster import (
    ASPECT_TO_4,
    load_hybrid_live_bundle,
)
from nivodiff.live.terrain_map import _load_latest_live_profiles
from nivodiff.models.hybrid import (
    compute_analytical_fracture_features,
    extract_snowpack_summary_features,
)
from nivodiff.physics.anticrack import compute_weac_mixed_mode_features
from nivodiff.physics.voellmy_runout import compute_voellmy_runout_from_cop30
from scripts.build_alpine_risk_maps import add_storm_slab
from scripts.download_france_terrain import FRANCE_REGIONS, tile_filename

ROOT = Path(__file__).resolve().parents[1]
COP30_DIR = ROOT / "data" / "raw" / "terrain" / "cop30"
TERRAIN_DIR = ROOT / "data" / "raw" / "terrain"
LIVE_SP_DIR = ROOT / "data" / "processed" / "live_snowpack"
LIVE_SP_V5E_DIR = ROOT / "data" / "processed" / "live_snowpack_v5e"
LIVE_V5E_METEO_DIR = ROOT / "data" / "raw" / "live_meteo_v5e"
OUT_DIR = ROOT / "webapp" / "data"

ALL_MASSIF_KEYS: List[str] = list(ALL_FRANCE_MASSIFS.keys())

REGION_MASSIFS: Dict[str, List[str]] = {
    "alpes": [k for k, m in ALL_FRANCE_MASSIFS.items() if m.mountain in ("Alpes du Nord", "Alpes du Sud")],
    "pyrenees": [k for k, m in ALL_FRANCE_MASSIFS.items() if m.mountain == "Pyrénées"],
    "corse": [k for k, m in ALL_FRANCE_MASSIFS.items() if m.mountain == "Corse"],
}


def load_cop30_bbox_any(
    lat_min: float, lat_max: float, lon_min: float, lon_max: float
) -> Tuple[np.ndarray, float, float]:
    """Assemble exact 30m Copernicus GLO-30 DEM mosaic supporting both E and W longitudes."""
    lat_tiles = list(range(int(math.floor(lat_min)), int(math.floor(lat_max)) + 1))
    lon_tiles = list(range(int(math.floor(lon_min)), int(math.floor(lon_max)) + 1))

    rows_blocks = []
    for lt in sorted(lat_tiles, reverse=True):
        cols_blocks = []
        for ln in sorted(lon_tiles):
            p = COP30_DIR / tile_filename(lt, ln)
            if p.exists():
                arr = np.asarray(tifffile.imread(p), dtype=np.float32)
            else:
                arr = np.zeros((3600, 3600), dtype=np.float32)
            cols_blocks.append(arr)
        rows_blocks.append(np.hstack(cols_blocks))
    mosaic = np.vstack(rows_blocks)

    top_lat = max(lat_tiles) + 1.0
    left_lon = float(min(lon_tiles))
    ppd = 3600.0

    r0 = max(0, int(round((top_lat - lat_max) * ppd)))
    r1 = min(mosaic.shape[0], int(round((top_lat - lat_min) * ppd)))
    c0 = max(0, int(round((lon_min - left_lon) * ppd)))
    c1 = min(mosaic.shape[1], int(round((lon_max - left_lon) * ppd)))
    crop = mosaic[r0:r1, c0:c1]

    lat_mid = 0.5 * (lat_min + lat_max)
    dy_m = 111_320.0 / ppd
    dx_m = 111_320.0 * math.cos(math.radians(lat_mid)) / ppd
    return crop, dy_m, dx_m


def _bilinear_resize(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    h, w = arr.shape
    ry = np.linspace(0, h - 1, out_h)
    cx = np.linspace(0, w - 1, out_w)
    r0 = np.floor(ry).astype(int)
    r1 = np.minimum(h - 1, r0 + 1)
    c0 = np.floor(cx).astype(int)
    c1 = np.minimum(w - 1, c0 + 1)
    fr = (ry - r0)[:, None]
    fc = (cx - c0)[None, :]
    return (
        arr[np.ix_(r0, c0)] * (1 - fr) * (1 - fc)
        + arr[np.ix_(r1, c0)] * fr * (1 - fc)
        + arr[np.ix_(r0, c1)] * (1 - fr) * fc
        + arr[np.ix_(r1, c1)] * fr * fc
    ).astype(np.float32)


_GEO_LOC_TOKENS = {"N", "S", "E", "W", "NORD", "SUD", "EST", "OUEST"}


def _bra_entry_from_record(rec: Any, fallback_date: str = "") -> Dict[str, Any]:
    alt = int(rec.altitude_limit) if (rec.altitude_limit is not None and int(rec.altitude_limit) > 0) else None
    r1_init = rec.risque_1
    ev1 = getattr(rec, "evol_1", None)
    r2_init = rec.risque_2
    ev2 = getattr(rec, "evol_2", None)
    r1_peak = max(r1_init, ev1) if (r1_init is not None and ev1 is not None) else (r1_init if r1_init is not None else ev1)
    r2_peak = max(r2_init, ev2) if (r2_init is not None and ev2 is not None) else (r2_init if r2_init is not None else ev2)
    loc1 = (rec.loc_1 or "").strip()
    loc2 = (rec.loc_2 or "").strip()
    geo_split = (alt is None) and (r2_peak is not None) and (loc1.upper() in _GEO_LOC_TOKENS or loc2.upper() in _GEO_LOC_TOKENS)
    if alt is not None:
        r1 = int(r1_peak or rec.risque_maxi or 2)
        r2 = int(r2_peak or rec.risque_maxi or r1)
        rmax = int(rec.risque_maxi or max(r1, r2))
    elif geo_split:
        r1 = int(r1_peak or rec.risque_maxi or 2)
        r2 = int(r2_peak)
        rmax = int(rec.risque_maxi or max(r1, r2))
    else:
        rmax = int(rec.risque_maxi or r1_peak or 2)
        r1 = rmax
        r2 = rmax
    return {
        "r1": r1,
        "r2": r2,
        "rmax": rmax,
        "r_j2": getattr(rec, "risque_j2", None),
        "r1_init": r1_init,
        "evol1": ev1,
        "r2_init": r2_init,
        "evol2": ev2,
        "alt": alt,
        "loc1": loc1,
        "loc2": loc2,
        "date": (rec.date_bulletin or "")[:10] or fallback_date,
        "date_validite": rec.date_validite or "",
        "aspects": sorted([a for a, v in rec.aspects.items() if v]) or list(ASPECTS_8),
        "snowline_n": int(rec.limite_neige_nord or 0),
        "snowline_s": int(rec.limite_neige_sud or 0),
        "accidentel": rec.texte_accidentel or "",
        "naturel": rec.texte_naturel or "",
        "stabilite": rec.texte_stabilite or "",
        "sat1": rec.sat_1,
        "sat2": rec.sat_2,
    }


def fetch_latest_bra_all36(target_day: date) -> Dict[str, Dict[str, Any]]:
    """Fetch most recent official BRA XML for all 36 French massifs.

    Tries Météo-France's official live XML feed first (api.meteofrance.com/files/mountain/bulletins/BRA<id>.xml,
    zero-key, real-time ~16:00 Paris) with a 14-day freshness guard, then falls back to data.gouv.fr archive.
    """
    cache_dir = ROOT / "data" / "raw" / "bera"
    remaining = set(ALL_MASSIF_KEYS)
    found: Dict[str, Dict[str, Any]] = {}
    min_valid_str = (target_day - timedelta(days=14)).isoformat()

    # 1) Official live Météo-France XML feed (zero-key, real-time)
    sess = requests.Session()
    sess.headers.update({"User-Agent": "nivodiff-france-builder/1.0"})
    for mk in sorted(remaining):
        cfg = ALL_FRANCE_MASSIFS[mk]
        url = f"https://api.meteofrance.com/files/mountain/bulletins/BRA{cfg.bera_code:02d}.xml"
        try:
            r = sess.get(url, timeout=8.0)
            if r.status_code != 200:
                continue
            rec = parse_bera_xml(r.content)
            valid_ymd = (rec.date_validite or "")[:10]
            if not valid_ymd or valid_ymd < min_valid_str:
                continue
            found[mk] = _bra_entry_from_record(rec)
            remaining.remove(mk)
        except Exception:
            continue

    # 2) Fallback to data.gouv.fr archive only if live feed missed massifs broadly
    if len(found) < 10:
        for delta in range(0, 8):
            if not remaining:
                break
            d = target_day - timedelta(days=delta)
            try:
                paths = fetch_bera_day(d, massif_names=sorted(remaining), cache_dir=cache_dir, timeout=20.0)
            except Exception:
                continue
            for p in paths:
                try:
                    rec = parse_bera_xml(p.read_bytes())
                    mk = rec.massif_key
                    if mk in remaining:
                        found[mk] = _bra_entry_from_record(rec, fallback_date=d.isoformat())
                        remaining.remove(mk)
                except Exception:
                    continue

    print(f"  Latest live BRA fetched for {len(found)}/36 massifs (missing={sorted(remaining)})", flush=True)
    return found


def fetch_live_arome_all36(use_snapshot_fallback: bool = True) -> Dict[str, Dict[str, float]]:
    """Fetch 72h live AROME/ARPEGE wind & snowfall summary for all 36 massifs (2 batched calls)."""
    from datetime import datetime, timezone

    out: Dict[str, Dict[str, float]] = {}
    url_base = "https://api.open-meteo.com/v1/meteofrance"
    now_utc = datetime.now(timezone.utc)
    t_min = (now_utc - timedelta(hours=72)).strftime("%Y-%m-%dT%H:%M")
    t_max = (now_utc + timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M")

    def _clean_arr(vals: Optional[list], idxs: List[int], default: float) -> np.ndarray:
        if not vals or not idxs:
            return np.asarray([default], dtype=np.float64)
        out_v = []
        for idx in idxs:
            v = vals[idx] if idx < len(vals) else None
            if v is None:
                out_v.append(default)
            else:
                fv = float(v)
                out_v.append(fv if math.isfinite(fv) else default)
        return np.asarray(out_v, dtype=np.float64)

    def _opt_arr(vals: Optional[list], idxs: List[int]) -> List[Optional[float]]:
        if not vals or not idxs:
            return [None] * len(idxs)
        out_v: List[Optional[float]] = []
        for idx in idxs:
            v = vals[idx] if idx < len(vals) else None
            if v is None:
                out_v.append(None)
            else:
                fv = float(v)
                out_v.append(fv if math.isfinite(fv) else None)
        return out_v

    def _blend_deg(d1: Optional[float], w1: float, d2: Optional[float], w2: float) -> Optional[float]:
        if d1 is None:
            return d2
        if d2 is None:
            return d1
        x = w1 * math.sin(math.radians(d1)) + w2 * math.sin(math.radians(d2))
        y = w1 * math.cos(math.radians(d1)) + w2 * math.cos(math.radians(d2))
        if abs(x) < 1e-9 and abs(y) < 1e-9:
            return d1 % 360.0
        return (math.degrees(math.atan2(x, y)) + 360.0) % 360.0

    def _summarize_band(speeds: List[float], dirs: List[Optional[float]]) -> Tuple[float, float]:
        if not speeds:
            return 0.0, 270.0
        top_k = sorted(speeds, reverse=True)[: min(3, len(speeds))]
        vw_eff = float(sum(top_k) / len(top_k))
        wx_s = wy_s = wx_a = wy_a = 0.0
        for v, d in zip(speeds, dirs):
            if d is None:
                continue
            r = math.radians(d)
            s_r, c_r = math.sin(r), math.cos(r)
            w3 = v ** 3
            wx_a += w3 * s_r
            wy_a += w3 * c_r
            if v > 4.0:
                ws = (v - 4.0) ** 3
                wx_s += ws * s_r
                wy_s += ws * c_r
        if abs(wx_s) > 1e-6 or abs(wy_s) > 1e-6:
            wdir = (math.degrees(math.atan2(wx_s, wy_s)) + 360.0) % 360.0
        elif abs(wx_a) > 1e-6 or abs(wy_a) > 1e-6:
            wdir = (math.degrees(math.atan2(wx_a, wy_a)) + 360.0) % 360.0
        else:
            wdir = 270.0
        return round(vw_eff, 1), round(wdir, 0) % 360.0

    hourly_vars = (
        "temperature_2m,precipitation,snowfall,"
        "wind_speed_10m,wind_direction_10m,wind_gusts_10m,"
        "wind_speed_800hPa,wind_direction_800hPa,"
        "wind_speed_750hPa,wind_direction_750hPa,"
        "wind_speed_700hPa,wind_direction_700hPa"
    )

    for s in range(0, len(ALL_MASSIF_KEYS), 18):
        chunk = ALL_MASSIF_KEYS[s : s + 18]
        lats = ",".join(f"{ALL_FRANCE_MASSIFS[k].lat_center:.4f}" for k in chunk)
        lons = ",".join(f"{ALL_FRANCE_MASSIFS[k].lon_center:.4f}" for k in chunk)
        elevs = ",".join("2500" for _ in chunk)
        raw = None
        last_exc: Optional[Exception] = None
        for attempt in range(3):
            try:
                r = requests.get(
                    url_base,
                    params={
                        "latitude": lats,
                        "longitude": lons,
                        "elevation": elevs,
                        "hourly": hourly_vars,
                        "past_days": 3,
                        "forecast_days": 1,
                        "wind_speed_unit": "ms",
                        "timezone": "UTC",
                    },
                    timeout=25,
                )
                r.raise_for_status()
                raw = r.json()
                break
            except Exception as exc:
                last_exc = exc
                time.sleep(1.5 * (attempt + 1))
        if raw is None:
            print(f"  WARNING live AROME chunk failed after 3 attempts: {last_exc}", flush=True)
            continue
        items = raw if isinstance(raw, list) else [raw]
        for mk, item in zip(chunk, items):
            h = item.get("hourly") or {}
            times = h.get("time") or []
            idxs = [i for i, ts in enumerate(times) if t_min <= str(ts) <= t_max]
            if not idxs:
                n_all = len(h.get("temperature_2m") or [])
                idxs = list(range(max(0, n_all - 72), n_all))
            if len(idxs) > 72:
                idxs = idxs[-72:]
            ta = _clean_arr(h.get("temperature_2m"), idxs, 0.0)
            pr = _clean_arr(h.get("precipitation"), idxs, 0.0)
            sf = _clean_arr(h.get("snowfall"), idxs, 0.0)
            v10_arr = _clean_arr(h.get("wind_speed_10m"), idxs, 0.0)
            d10_arr = _opt_arr(h.get("wind_direction_10m"), idxs)
            g10_arr = _opt_arr(h.get("wind_gusts_10m"), idxs)
            v800_arr = _opt_arr(h.get("wind_speed_800hPa"), idxs)
            d800_arr = _opt_arr(h.get("wind_direction_800hPa"), idxs)
            v750_arr = _opt_arr(h.get("wind_speed_750hPa"), idxs)
            d750_arr = _opt_arr(h.get("wind_direction_750hPa"), idxs)
            v700_arr = _opt_arr(h.get("wind_speed_700hPa"), idxs)
            d700_arr = _opt_arr(h.get("wind_direction_700hPa"), idxs)
            has_pl = any(v is not None for v in v750_arr) or any(v is not None for v in v700_arr)

            v2000_l: List[float] = []
            d2000_l: List[Optional[float]] = []
            v2500_l: List[float] = []
            d2500_l: List[Optional[float]] = []
            v3000_l: List[float] = []
            d3000_l: List[Optional[float]] = []
            gust_max = 0.0
            for j in range(len(idxs)):
                v10 = max(0.0, float(v10_arr[j]))
                g10 = max(v10, float(g10_arr[j])) if g10_arr[j] is not None else v10
                if g10 > gust_max:
                    gust_max = g10
                d10 = d10_arr[j]
                v800, d800 = v800_arr[j], d800_arr[j]
                v750, d750 = v750_arr[j], d750_arr[j]
                v700, d700 = v700_arr[j], d700_arr[j]
                v3000 = max(v10, 0.82 * v700) if v700 is not None else max(v10, 0.68 * g10)
                d3000 = d700 if d700 is not None else (d750 if d750 is not None else d10)
                if v750 is not None:
                    r750 = 0.78 * v750
                    if v700 is not None and v700 > 3.0 and v750 < 0.55 * v700:
                        v2500 = max(r750, max(v10, 0.58 * g10), 0.72 * v3000)
                        d2500 = _blend_deg(d700, 0.7, d750, 0.3)
                    else:
                        v2500 = max(v10, r750)
                        d2500 = d750 if d750 is not None else d3000
                else:
                    v2500 = max(max(v10, 0.58 * g10), 0.78 * v3000)
                    d2500 = d3000
                if v800 is not None:
                    r800 = 0.72 * v800
                    if v2500 > 3.0 and r800 < 0.55 * v2500:
                        v2000 = max(r800, max(v10, 0.50 * g10), 0.58 * v2500)
                        d2000 = _blend_deg(d2500, 0.75, d800 if d800 is not None else d10, 0.25)
                    else:
                        v2000 = max(v10, r800)
                        d2000 = d800 if d800 is not None else d2500
                else:
                    v2000 = max(max(v10, 0.50 * g10), 0.65 * v2500)
                    d2000 = _blend_deg(d2500, 0.7, d10, 0.3)
                v2000_l.append(v2000); d2000_l.append(d2000)
                v2500_l.append(v2500); d2500_l.append(d2500)
                v3000_l.append(v3000); d3000_l.append(d3000)

            vw2000, wd2000 = _summarize_band(v2000_l, d2000_l)
            vw2500, wd2500 = _summarize_band(v2500_l, d2500_l)
            vw3000, wd3000 = _summarize_band(v3000_l, d3000_l)
            # Open-Meteo snowfall is in cm (1 cm fresh snow ≈ 1 mm SWE)
            snow_h = np.where(sf > 0, sf, np.where(ta <= 1.0, pr, 0.0))
            snow24 = float(np.sum(snow_h[-24:]))
            snow72 = float(np.sum(snow_h))
            vw_mean = float(np.mean(v2500_l)) if v2500_l else 0.0
            out[mk] = {
                "snow24_mm": round(snow24, 1),
                "snow72_mm": round(snow72, 1),
                "vw72_mean": round(vw_mean, 1),
                "vw72_max": vw2500,
                "vw_10m": round(float(np.max(v10_arr)) if len(v10_arr) else 0.0, 1),
                "vw_gust": round(gust_max, 1),
                "vw_2000": vw2000,
                "vw_2500": vw2500,
                "vw_3000": vw3000,
                "wind_dir_2000": wd2000,
                "wind_dir_2500": wd2500,
                "wind_dir_3000": wd3000,
                "wind_source": "arome_multilevel" if has_pl else "arome_10m",
                "wind_drift_idx": round(snow72 * vw_mean / 10.0, 2),
                "wind72_dir_from_deg": wd2500,
                "ta24_mean": round(float(np.mean(ta[-24:])), 1),
            }
    if use_snapshot_fallback and len(out) < len(ALL_MASSIF_KEYS):
        snap_path = ROOT / "data" / "raw" / "live_meteo" / "cloudrun_meta_snapshot.json"
        if snap_path.exists():
            try:
                snap = json.loads(snap_path.read_text(encoding="utf-8"))
                by_key = {m["key"]: m for m in snap.get("massifs", []) if isinstance(m, dict) and "key" in m}
                filled = 0
                for mk in ALL_MASSIF_KEYS:
                    if mk in out or mk not in by_key:
                        continue
                    m = by_key[mk]
                    vw_m = float(m.get("vw") or 3.0)
                    sn72 = float(m.get("snow72") or 0.0)
                    wdir = float(m.get("wind_dir") or 270.0)
                    ta24 = -2.0
                    vw_max = round(vw_m * 1.8, 1)
                    sn24 = round(sn72 / 3.0, 1)
                    np_path = ROOT / "data" / "raw" / "live_meteo" / f"{mk}_2500m_live_np.json"
                    if np_path.exists():
                        try:
                            h = json.loads(np_path.read_text(encoding="utf-8"))
                            ta_arr = np.asarray(h.get("temperature_2m") or [], dtype=np.float64)
                            if len(ta_arr) >= 24:
                                ta24 = round(float(np.mean(ta_arr[-24:])), 1)
                            vw_arr = np.asarray(h.get("wind_speed_10m") or [], dtype=np.float64)
                            if len(vw_arr) >= 24:
                                vw_max = round(max(vw_m, float(np.max(vw_arr[-72:]))), 1)
                        except Exception:
                            pass
                    out[mk] = {
                        "snow24_mm": sn24,
                        "snow72_mm": round(sn72, 1),
                        "vw72_mean": round(vw_m, 1),
                        "vw72_max": vw_max,
                        "wind_drift_idx": round(sn72 * vw_m / 10.0, 2),
                        "wind72_dir_from_deg": round(wdir, 0),
                        "ta24_mean": ta24,
                    }
                    filled += 1
                print(f"  Filled {filled} missing massifs from local {snap_path.name}", flush=True)
            except Exception as exc:
                print(f"  WARNING snapshot fallback failed: {exc}", flush=True)
    print(f"  Live 72h AROME available for {len(out)}/36 massifs", flush=True)
    return out


def fetch_recent_open_meteo_all36(past_days: int = 6) -> Dict[str, dict]:
    """Fetch recent hourly meteo (past_days..today) for all 36 massifs in 2 batched Open-Meteo calls."""
    out: Dict[str, dict] = {}
    url_base = "https://api.open-meteo.com/v1/forecast"
    hourly_vars = (
        "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,"
        "wind_direction_10m,shortwave_radiation,cloud_cover,surface_pressure"
    )
    for s in range(0, len(ALL_MASSIF_KEYS), 18):
        chunk = ALL_MASSIF_KEYS[s : s + 18]
        lats = ",".join(f"{ALL_FRANCE_MASSIFS[k].lat_center:.4f}" for k in chunk)
        lons = ",".join(f"{ALL_FRANCE_MASSIFS[k].lon_center:.4f}" for k in chunk)
        try:
            r = requests.get(
                url_base,
                params={
                    "latitude": lats,
                    "longitude": lons,
                    "hourly": hourly_vars,
                    "past_days": past_days,
                    "forecast_days": 1,
                    "wind_speed_unit": "ms",
                    "timezone": "UTC",
                },
                timeout=25,
            )
            r.raise_for_status()
            raw = r.json()
            items = raw if isinstance(raw, list) else [raw]
            for mk, item in zip(chunk, items):
                if isinstance(item, dict) and isinstance(item.get("hourly"), dict):
                    out[mk] = item
        except Exception as exc:
            print(f"  WARNING Open-Meteo recent-stitch chunk failed: {exc}", flush=True)
    print(f"  Recent Open-Meteo hourly stitch available for {len(out)}/36 massifs", flush=True)
    return out


def _latest_pro_date(
    live_sp_dir: Path,
    massif_key: str,
    elevations: Optional[Tuple[int, ...]] = None,
) -> Optional[date]:
    """Return the oldest (bottleneck) latest timestamp date across required elevation .pro files."""
    dates: List[date] = []
    for elev in (elevations if elevations is not None else (2100, 2500)):
        matches = sorted(live_sp_dir.glob(f"{massif_key}_{elev}m_*_live"))
        if not matches:
            return None
        pro_files = sorted((matches[-1] / "output").glob(f"*{elev}1_*.pro"))
        if not pro_files:
            return None
        last_d: Optional[date] = None
        try:
            with pro_files[-1].open("rb") as fh:
                fh.seek(0, 2)
                size = fh.tell()
                fh.seek(max(0, size - 65536))
                tail = fh.read().decode("utf-8", errors="ignore")
            for line in reversed(tail.splitlines()):
                if line.startswith("0500,"):
                    # Format: 0500,DD.MM.YYYY HH:MM:SS
                    dpart = line.split(",")[1].strip().split()[0]
                    dd, mm, yy = dpart.split(".")
                    last_d = date(int(yy), int(mm), int(dd))
                    break
        except Exception:
            return None
        if last_d is None:
            return None
        dates.append(last_d)
    return min(dates) if dates else None


def fetch_live_forecast_forcing(
    massif_key: str,
    elevation_m: int,
    cache_dir: Path,
    target_day: Optional[date] = None,
    om_recent: Optional[dict] = None,
) -> dict:
    """Fetch Oct 1..target_day 06:00 UTC hourly forcing (NASA POWER archive + recent Open-Meteo stitch)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    today = target_day or date.today()
    min_needed_ts = f"{today.isoformat()}T06:00"
    dest = cache_dir / f"{massif_key}_{elevation_m}m_live_np.json"
    if dest.exists() and dest.stat().st_size > 5000:
        try:
            cached = json.loads(dest.read_text(encoding="utf-8"))
            times_c = (cached.get("hourly") or {}).get("time") or []
            if times_c and str(times_c[-1]) >= min_needed_ts:
                return cached
        except Exception:
            pass

    raw_dest = cache_dir / f"{massif_key}_raw_np.json"
    cfg = ALL_FRANCE_MASSIFS[massif_key]
    js = None
    if raw_dest.exists() and raw_dest.stat().st_size > 5000:
        try:
            cand = json.loads(raw_dest.read_text(encoding="utf-8"))
            par_c = cand["properties"]["parameter"]
            valid_c = sorted(k for k in par_c["T2M"] if float(par_c["T2M"][k]) > -900.0)
            min_np_day = (today - timedelta(days=4)).strftime("%Y%m%d")
            if valid_c and valid_c[-1][:8] >= min_np_day:
                js = cand
        except Exception:
            js = None
    if js is None:
        y0 = today.year if today.month >= 10 else today.year - 1
        d_end = (today - timedelta(days=2)).strftime("%Y%m%d")
        r = requests.get(
            "https://power.larc.nasa.gov/api/temporal/hourly/point",
            params={
                "parameters": "T2M,RH2M,PRECTOTCORR,WS10M,WD10M,ALLSKY_SFC_SW_DWN,CLOUD_AMT,PS",
                "community": "RE",
                "longitude": round(cfg.lon_center, 5),
                "latitude": round(cfg.lat_center, 5),
                "start": f"{y0}0930",
                "end": d_end,
                "format": "JSON",
                "time-standard": "UTC",
            },
            timeout=30,
        )
        r.raise_for_status()
        js = r.json()
        raw_dest.write_text(json.dumps(js), encoding="utf-8")

    z_src = float(js["geometry"]["coordinates"][2])
    par = js["properties"]["parameter"]
    keys = sorted(k for k in par["T2M"] if float(par["T2M"][k]) > -900.0)
    dz = float(elevation_m) - z_src
    pr_fac = 1.0 + 0.35 * max(0.0, dz / 1000.0)
    ws_fac = 1.0 + 0.15 * max(0.0, dz / 1000.0)
    ps_fac = 10.0 * math.exp(-dz / 8000.0)

    def _c(name: str, k: str, d: float) -> float:
        v = float(par[name].get(k, -999.0))
        return d if (not math.isfinite(v) or v <= -900.0) else v

    times = [f"{k[0:4]}-{k[4:6]}-{k[6:8]}T{k[8:10]}:00" for k in keys]
    t2m = [round(_c("T2M", k, 0.0) - 0.0060 * dz, 2) for k in keys]
    rh2m = [round(max(5.0, min(100.0, _c("RH2M", k, 70.0))), 1) for k in keys]
    prec = [round(max(0.0, _c("PRECTOTCORR", k, 0.0)) * pr_fac, 3) for k in keys]
    ws10 = [round(max(0.1, _c("WS10M", k, 2.0)) * ws_fac, 2) for k in keys]
    wd10 = [round(_c("WD10M", k, 270.0) % 360.0, 1) for k in keys]
    sw = [round(max(0.0, _c("ALLSKY_SFC_SW_DWN", k, 0.0)), 1) for k in keys]
    cld = [round(max(0.0, min(100.0, _c("CLOUD_AMT", k, 50.0))), 1) for k in keys]
    ps = [round(max(50.0, _c("PS", k, 85.0)) * ps_fac, 1) for k in keys]

    # Stitch recent Open-Meteo hourly observations up to target_day 12:00 UTC (zero 3-day NASA lag)
    if om_recent and isinstance(om_recent.get("hourly"), dict):
        h = om_recent["hourly"]
        om_z = float(om_recent.get("elevation") or z_src)
        dz_om = float(elevation_m) - om_z
        pr_om = 1.0 + 0.35 * max(0.0, dz_om / 1000.0)
        ws_om = 1.0 + 0.15 * max(0.0, dz_om / 1000.0)
        ps_om = math.exp(-dz_om / 8000.0)
        last_np_ts = times[-1] if times else ""
        max_ts = f"{today.isoformat()}T12:00"
        om_times = h.get("time") or []
        om_t = h.get("temperature_2m") or []
        om_rh = h.get("relative_humidity_2m") or []
        om_pr = h.get("precipitation") or []
        om_ws = h.get("wind_speed_10m") or []
        om_wd = h.get("wind_direction_10m") or []
        om_sw = h.get("shortwave_radiation") or []
        om_cl = h.get("cloud_cover") or []
        om_ps = h.get("surface_pressure") or []
        for idx, ts in enumerate(om_times):
            if ts <= last_np_ts or ts > max_ts:
                continue
            tv = om_t[idx] if idx < len(om_t) else None
            if tv is None or not math.isfinite(float(tv)):
                continue
            rhv = om_rh[idx] if idx < len(om_rh) and om_rh[idx] is not None else 70.0
            prv = om_pr[idx] if idx < len(om_pr) and om_pr[idx] is not None else 0.0
            wsv = om_ws[idx] if idx < len(om_ws) and om_ws[idx] is not None else 2.0
            wdv = om_wd[idx] if idx < len(om_wd) and om_wd[idx] is not None else 270.0
            swv = om_sw[idx] if idx < len(om_sw) and om_sw[idx] is not None else 0.0
            clv = om_cl[idx] if idx < len(om_cl) and om_cl[idx] is not None else 50.0
            psv = om_ps[idx] if idx < len(om_ps) and om_ps[idx] is not None else 800.0
            times.append(ts)
            t2m.append(round(float(tv) - 0.0060 * dz_om, 2))
            rh2m.append(round(max(5.0, min(100.0, float(rhv))), 1))
            prec.append(round(max(0.0, float(prv)) * pr_om, 3))
            ws10.append(round(max(0.1, float(wsv)) * ws_om, 2))
            wd10.append(round(float(wdv) % 360.0, 1))
            sw.append(round(max(0.0, float(swv)), 1))
            cld.append(round(max(0.0, min(100.0, float(clv))), 1))
            ps.append(round(max(500.0, float(psv)) * ps_om, 1))

    payload = {
        "latitude": cfg.lat_center,
        "longitude": cfg.lon_center,
        "elevation": float(elevation_m),
        "hourly": {
            "time": times,
            "temperature_2m": t2m,
            "relative_humidity_2m": rh2m,
            "precipitation": prec,
            "wind_speed_10m": ws10,
            "wind_direction_10m": wd10,
            "shortwave_radiation": sw,
            "cloud_cover": cld,
            "surface_pressure": ps,
        },
    }
    dest.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def _run_live_sp_one(args: Tuple[str, int, str, str]) -> Tuple[str, int, bool]:
    mk, elev, start_d, end_d = args
    try:
        dest = ROOT / "data" / "raw" / "live_meteo" / f"{mk}_{elev}m_live_np.json"
        if dest.exists() and dest.stat().st_size > 5000:
            payload = json.loads(dest.read_text(encoding="utf-8"))
        else:
            payload = fetch_live_forecast_forcing(mk, elev, ROOT / "data" / "raw" / "live_meteo")
        df = open_meteo_to_dataframe(payload)
        actual_end = min(end_d, str(df["timestamp"].iloc[-1])[:10])
        run_snowpack_season(
            massif_key=mk,
            elevation_m=elev,
            season_label="2026_2027_live",
            start_date=start_d,
            end_date=actual_end,
            meteo_df=df,
            work_root=LIVE_SP_DIR,
            atmospheric_stability="MO_MICHLMAYR",
            calculation_step_length=30.0,
            height_new_elem=0.03,
        )
        return mk, elev, True
    except Exception as exc:
        print(f"    WARNING live SNOWPACK failed for {mk} {elev}m: {exc}", flush=True)
        return mk, elev, False


def ensure_live_snowpack_all36(target_day: date) -> Tuple[Dict[str, Dict[Tuple[int, str], SnowProfile]], str]:
    """Ensure every French massif has fresh live winter snowpack profiles up to target_day."""
    y0 = target_day.year if target_day.month >= 10 else target_day.year - 1
    start_d = f"{y0}-10-01"
    end_d = target_day.isoformat()
    all_profs: Dict[str, Dict[Tuple[int, str], SnowProfile]] = {}
    stale_jobs: List[Tuple[str, int, str, str]] = []
    stale_massifs: List[str] = []

    for mk in ALL_MASSIF_KEYS:
        pmap = _load_latest_live_profiles(LIVE_SP_DIR, mk)
        pro_d = _latest_pro_date(LIVE_SP_DIR, mk)
        if len(pmap) >= 1 and pro_d is not None and pro_d >= target_day:
            all_profs[mk] = pmap
        else:
            stale_massifs.append(mk)
            for elev in (2100, 2500):
                stale_jobs.append((mk, elev, start_d, end_d))

    if stale_jobs:
        print(
            f"  Refreshing live 2026-2027 SNOWPACK for {len(stale_massifs)}/36 stale/missing massifs "
            f"({len(stale_jobs)} stations -> {end_d})...",
            flush=True,
        )
        om_recent_all = fetch_recent_open_meteo_all36(past_days=6)
        cache_dir = ROOT / "data" / "raw" / "live_meteo"
        with ThreadPoolExecutor(max_workers=6) as ex:
            list(
                ex.map(
                    lambda mk: fetch_live_forecast_forcing(mk, 2100, cache_dir, target_day, om_recent_all.get(mk)),
                    stale_massifs,
                )
            )
        for mk in stale_massifs:
            fetch_live_forecast_forcing(mk, 2500, cache_dir, target_day, om_recent_all.get(mk))
        with ProcessPoolExecutor(max_workers=4) as pool:
            done_sp = 0
            for mk, elev, ok in pool.map(_run_live_sp_one, stale_jobs):
                done_sp += 1
                if done_sp % 18 == 0 or done_sp == len(stale_jobs):
                    print(f"    [live SNOWPACK] {done_sp}/{len(stale_jobs)} done", flush=True)
        for mk in stale_massifs:
            all_profs[mk] = _load_latest_live_profiles(LIVE_SP_DIR, mk)

    # Nearest-massif fallback if any low-elevation/oceanic massif produced 0 snow layers early season
    non_empty = [k for k, p in all_profs.items() if p]
    for mk in ALL_MASSIF_KEYS:
        if not all_profs.get(mk) and non_empty:
            c0 = ALL_FRANCE_MASSIFS[mk]
            nearest = min(
                non_empty,
                key=lambda k2: (ALL_FRANCE_MASSIFS[k2].lat_center - c0.lat_center) ** 2
                + (ALL_FRANCE_MASSIFS[k2].lon_center - c0.lon_center) ** 2,
            )
            all_profs[mk] = all_profs[nearest]
            print(f"  Fallback live profile for snow-free {mk} -> {nearest}", flush=True)

    fresh_dates = [d for mk in ALL_MASSIF_KEYS if (d := _latest_pro_date(LIVE_SP_DIR, mk)) is not None]
    sp_date_str = max(fresh_dates).isoformat() if fresh_dates else target_day.isoformat()
    n_at_target = sum(1 for d in fresh_dates if d >= target_day)
    print(f"  Live SNOWPACK synchronized: {n_at_target}/{len(ALL_MASSIF_KEYS)} massifs at {sp_date_str}", flush=True)
    return all_profs, sp_date_str


def _run_live_sp_v5e_one(args: Tuple[str, int, str, str, str]) -> Tuple[str, int, bool]:
    import shutil

    mk, elev, start_d, end_d, pq_str = args
    try:
        df = pd.read_parquet(pq_str)
        actual_end = min(end_d, str(df["timestamp"].iloc[-1])[:10])
        season_lbl = f"{start_d[:4]}_{int(start_d[:4])+1}_live"
        last_exc: Optional[Exception] = None
        for step_min, stab in ((30.0, "MO_MICHLMAYR"), (15.0, "MO_MICHLMAYR"), (15.0, "NEUTRAL")):
            try:
                run_snowpack_season(
                    massif_key=mk,
                    elevation_m=elev,
                    season_label=season_lbl,
                    start_date=start_d,
                    end_date=actual_end,
                    meteo_df=df,
                    work_root=LIVE_SP_V5E_DIR,
                    atmospheric_stability=stab,
                    calculation_step_length=step_min,
                    height_new_elem=0.03,
                )
                return mk, elev, True
            except RuntimeError as exc:
                last_exc = exc
                rdir = LIVE_SP_V5E_DIR / f"{mk}_{int(elev)}m_{season_lbl}"
                if rdir.exists():
                    shutil.rmtree(rdir, ignore_errors=True)
        raise last_exc or RuntimeError("SNOWPACK v5e failed")
    except Exception as exc:
        print(f"    WARNING live v5e SNOWPACK failed for {mk} {elev}m: {exc}", flush=True)
        return mk, elev, False


def ensure_live_snowpack_v5e_all36(
    target_day: date,
    force_snowpack: bool = False,
    forecast_day: Optional[date] = None,
) -> Tuple[
    Dict[str, Dict[Tuple[int, str], SnowProfile]],
    str,
    Dict[str, MassifNivoseMorningState],
    str,
    int,
    Dict[str, Dict[str, float]],
    Dict[str, Dict[Tuple[int, str], SnowProfile]],
    Dict[str, MassifNivoseMorningState],
    Dict[str, Dict[str, float]],
    str,
]:
    """Ensure all 36 French massifs have fresh v5e SAFRAN-lite live + J+ forecast SNOWPACK profiles.

    100% free of NASA POWER: assimilates all 27 live Météo-France Nivôse stations (`BASE/HOR`) into
    Open-Meteo `era5_seamless` (Oct 1..J-5) + `meteofrance` AROME/ARPEGE (J-6..forecast_day) via
    `SafranLiteOI`, running a single continuous SNOWPACK simulation per `(massif, elev)` through
    `forecast_day 12:00 UTC` so both live (`target_day`) and forecast (`forecast_day`) states come
    from the exact same physical snowpack evolution.
    """
    t0 = time.perf_counter()
    y0 = target_day.year if target_day.month >= 10 else target_day.year - 1
    season_start = date(y0, 10, 1)
    start_d = season_start.isoformat()
    live_end_d = target_day.isoformat()
    fcst_day = forecast_day if (forecast_day is not None and forecast_day > target_day) else (target_day + timedelta(days=2))
    fcst_end_d = fcst_day.isoformat()
    fcst_horizon_days = max(3, (fcst_day - target_day).days + 1)

    print(
        f"  [v5e] Fetching live Météo-France Nivôse obs ({y0}-09-29..{live_end_d}) + "
        f"Open-Meteo ERA5/AROME forecast (->{fcst_end_d})...",
        flush=True,
    )
    niv_dfs, niv_latest_str = fetch_live_nivose_season(
        start_date=f"{y0}-09-29",
        end_date=live_end_d,
        cache_dir=LIVE_V5E_METEO_DIR / "nivose",
    )
    m_dfs, s_dfs, stitch_cutoff = fetch_live_open_meteo_season(
        target_day=target_day,
        season_start=season_start,
        cache_dir=LIVE_V5E_METEO_DIR / "open_meteo",
        forecast_days=fcst_horizon_days,
    )
    n_niv_active = sum(1 for df in niv_dfs.values() if len(df) > 0)
    print(
        f"  [v5e] Synced {n_niv_active}/27 Nivôse stations (latest={niv_latest_str or 'n/a'}) + "
        f"{len(m_dfs)}/36 massif & {len(s_dfs)}/27 station Open-Meteo feeds in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    grid_ts = pd.date_range(
        f"{y0}-09-30T00:00:00Z",
        f"{fcst_end_d}T12:00:00Z",
        freq="h",
        tz="UTC",
    )
    oi = SafranLiteOI(
        grid_ts=grid_ts,
        nivose_dfs=niv_dfs,
        era_station_dfs=s_dfs,
        era_massif_dfs=m_dfs,
        arome_start_utc=stitch_cutoff,
    )
    niv_states = oi.compute_live_morning_states(target_day, ALL_MASSIF_KEYS)

    # 72h weather summaries at live_end_d 12:00 UTC and at fcst_end_d 06:00 UTC
    oi_meteo_fallback: Dict[str, Dict[str, float]] = {}
    fcst_meteo_all: Dict[str, Dict[str, float]] = {}
    oi_hourly_cache: Dict[str, Dict[int, pd.DataFrame]] = {}

    all_profs: Dict[str, Dict[Tuple[int, str], SnowProfile]] = {}
    fcst_profs: Dict[str, Dict[Tuple[int, str], SnowProfile]] = {}
    stale_jobs: List[Tuple[str, int, str, str, str]] = []
    stale_massifs: List[str] = []
    oi_dir = LIVE_V5E_METEO_DIR / "oi_hourly"
    oi_dir.mkdir(parents=True, exist_ok=True)
    LIVE_SP_V5E_DIR.mkdir(parents=True, exist_ok=True)

    live_cutoff_ts = pd.Timestamp(f"{live_end_d}T12:00:00Z")
    fcst_cutoff_ts = pd.Timestamp(f"{fcst_end_d}T06:00:00Z")

    def _summary_72h(df_h: pd.DataFrame, cutoff_ts: Optional[pd.Timestamp] = None) -> Dict[str, float]:
        sub = df_h
        if cutoff_ts is not None and "timestamp" in df_h.columns:
            ts_col = pd.to_datetime(df_h["timestamp"], utc=True)
            s_cut = df_h.loc[ts_col <= cutoff_ts]
            if len(s_cut) >= 24:
                sub = s_cut
        w72 = sub.tail(72)
        ta = w72["temperature_c"].to_numpy(dtype=np.float64)
        pr = w72["precip_mm"].to_numpy(dtype=np.float64)
        vw = w72["wind_ms"].to_numpy(dtype=np.float64)
        wd = w72["wind_dir_deg"].to_numpy(dtype=np.float64)
        sn = np.where(ta <= 1.2, pr, 0.0)
        sn72 = float(sn.sum())
        sn24 = float(sn[-24:].sum())
        vw_m = float(vw.mean())
        w3 = np.power(np.clip(vw, 0.0, None), 3.0)
        rad = np.deg2rad(wd)
        wx, wy = float((w3 * np.sin(rad)).sum()), float((w3 * np.cos(rad)).sum())
        wdir = float((math.degrees(math.atan2(wx, wy)) + 360.0) % 360.0) if (wx or wy) else 270.0
        return {
            "snow24_mm": round(sn24, 1),
            "snow72_mm": round(sn72, 1),
            "vw72_mean": round(vw_m, 1),
            "vw72_max": round(float(vw.max()), 1),
            "wind_drift_idx": round(sn72 * vw_m / 10.0, 2),
            "wind72_dir_from_deg": round(wdir, 0),
            "ta24_mean": round(float(ta[-24:].mean()), 1),
        }

    for mk in ALL_MASSIF_KEYS:
        m_elevs = massif_elevations_m(mk)
        pro_d = None if force_snowpack else _latest_pro_date(LIVE_SP_V5E_DIR, mk, elevations=m_elevs)
        pmap_live = {} if force_snowpack else _load_latest_live_profiles(LIVE_SP_V5E_DIR, mk, elevations=m_elevs, max_date=live_end_d)
        pmap_fcst = {} if force_snowpack else _load_latest_live_profiles(LIVE_SP_V5E_DIR, mk, elevations=m_elevs, max_date=fcst_end_d)
        if (not force_snowpack) and len(pmap_live) >= 1 and len(pmap_fcst) >= 1 and pro_d is not None and pro_d >= fcst_day:
            all_profs[mk] = pmap_live
            fcst_profs[mk] = pmap_fcst
            oi_hourly_cache[mk] = {}
            for elev in m_elevs:
                pq = oi_dir / f"{mk}_{elev}m.parquet"
                df_h = pd.read_parquet(pq) if pq.exists() else oi.build_massif_hourly(mk, elev)
                oi_hourly_cache[mk][elev] = df_h
                if elev == 2500:
                    oi_meteo_fallback[mk] = _summary_72h(df_h, live_cutoff_ts)
                    fcst_meteo_all[mk] = _summary_72h(df_h, fcst_cutoff_ts)
        else:
            stale_massifs.append(mk)
            oi_hourly_cache[mk] = {}
            for elev in m_elevs:
                df_h = oi.build_massif_hourly(mk, elev)
                oi_hourly_cache[mk][elev] = df_h
                pq = oi_dir / f"{mk}_{elev}m.parquet"
                df_h.to_parquet(pq, index=False)
                if elev == 2500:
                    oi_meteo_fallback[mk] = _summary_72h(df_h, live_cutoff_ts)
                    fcst_meteo_all[mk] = _summary_72h(df_h, fcst_cutoff_ts)
                stale_jobs.append((mk, elev, start_d, fcst_end_d, str(pq)))

    if stale_jobs:
        t_sp = time.perf_counter()
        print(
            f"  [v5e] Running SAFRAN-lite 3-band live+forecast SNOWPACK for {len(stale_massifs)}/36 massifs "
            f"({len(stale_jobs)} runs -> {fcst_end_d})...",
            flush=True,
        )
        with ProcessPoolExecutor(max_workers=4) as pool:
            done_sp = 0
            for mk, elev, ok in pool.map(_run_live_sp_v5e_one, stale_jobs):
                done_sp += 1
                if done_sp % 20 == 0 or done_sp == len(stale_jobs):
                    print(
                        f"    [live SNOWPACK v5e] {done_sp}/{len(stale_jobs)} done ({time.perf_counter()-t_sp:.1f}s)",
                        flush=True,
                    )
        for mk in stale_massifs:
            m_elevs = massif_elevations_m(mk)
            all_profs[mk] = _load_latest_live_profiles(LIVE_SP_V5E_DIR, mk, elevations=m_elevs, max_date=live_end_d)
            fcst_profs[mk] = _load_latest_live_profiles(LIVE_SP_V5E_DIR, mk, elevations=m_elevs, max_date=fcst_end_d)

    for label, pdict in (("live", all_profs), ("forecast", fcst_profs)):
        non_empty = [k for k, p in pdict.items() if p]
        for mk in ALL_MASSIF_KEYS:
            if not pdict.get(mk) and non_empty:
                c0 = ALL_FRANCE_MASSIFS[mk]
                nearest = min(
                    non_empty,
                    key=lambda k2: (ALL_FRANCE_MASSIFS[k2].lat_center - c0.lat_center) ** 2
                    + (ALL_FRANCE_MASSIFS[k2].lon_center - c0.lon_center) ** 2,
                )
                pdict[mk] = pdict[nearest]
                print(f"  [v5e] Fallback {label} profile for snow-free {mk} -> {nearest}", flush=True)

    # Build real elevation-dependent forecast Nivôse-equivalent morning states from OI + simulated SNOWPACK HS
    fcst_niv_states: Dict[str, MassifNivoseMorningState] = {}
    keep_hs_dates = {(fcst_day - timedelta(days=k)).isoformat() for k in range(5)}
    for mk in ALL_MASSIF_KEYS:
        m_elevs = massif_elevations_m(mk)
        hs_by_elev: Dict[int, Dict[str, float]] = {}
        for elev in m_elevs:
            matches = sorted(LIVE_SP_V5E_DIR.glob(f"{mk}_{elev}m_*_live"))
            if not matches:
                continue
            pro_files = sorted((matches[-1] / "output").glob(f"*{elev}1_*.pro"))
            if pro_files:
                daily = parse_pro_daily_summaries(pro_files[0], keep_dates=keep_hs_dates)
                hs_by_elev[elev] = {ds: float(tup[3]) for ds, tup in daily.items()}
        fcst_niv_states[mk] = build_forecast_morning_state(
            mk, fcst_day, oi_hourly_cache.get(mk) or {}, sp_daily_hs_by_elev=hs_by_elev
        )

    fresh_dates = [
        d
        for mk in ALL_MASSIF_KEYS
        if (d := _latest_pro_date(LIVE_SP_V5E_DIR, mk, elevations=massif_elevations_m(mk))) is not None
    ]
    sp_date_str = live_end_d
    n_at_fcst = sum(1 for d in fresh_dates if d >= fcst_day)
    print(
        f"  [v5e] Live+Forecast SAFRAN-lite SNOWPACK synchronized: {n_at_fcst}/{len(ALL_MASSIF_KEYS)} massifs "
        f"at live={sp_date_str} / fcst={fcst_end_d} (total {time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    return (
        all_profs,
        sp_date_str,
        niv_states,
        niv_latest_str,
        n_niv_active,
        oi_meteo_fallback,
        fcst_profs,
        fcst_niv_states,
        fcst_meteo_all,
        fcst_end_d,
    )


def build_region_grid(
    region_name: str,
    cfg: Dict[str, Any],
    m_meta: Dict[str, Dict[str, Any]],
    all_profs: Dict[str, Dict[Tuple[int, str], SnowProfile]],
    all_stab: Dict[str, Dict[Tuple[int, str], np.ndarray]],
    bundle: Any,
    force_rebuild: bool = False,
    all_kin: Optional[Dict[str, Dict[Tuple[int, str], np.ndarray]]] = None,
    niv_states: Optional[Dict[str, MassifNivoseMorningState]] = None,
    all_dyn: Optional[Dict[str, Dict[Tuple[int, str], np.ndarray]]] = None,
    fcst_profs: Optional[Dict[str, Dict[Tuple[int, str], SnowProfile]]] = None,
    fcst_stab: Optional[Dict[str, Dict[Tuple[int, str], np.ndarray]]] = None,
    fcst_kin: Optional[Dict[str, Dict[Tuple[int, str], np.ndarray]]] = None,
    fcst_dyn: Optional[Dict[str, Dict[Tuple[int, str], np.ndarray]]] = None,
    fcst_niv_states: Optional[Dict[str, MassifNivoseMorningState]] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    lat_min, lat_max, lon_min, lon_max = cfg["bounds"]
    fy, fx = cfg["fy"], cfg["fx"]
    ny_exp = int(round((lat_max - lat_min) * 3600.0)) // fy
    nx_exp = int(round((lon_max - lon_min) * 3600.0)) // fx
    bin_name = f"{region_name}_grid.bin"
    bin_path = OUT_DIR / bin_name
    if (not force_rebuild) and bin_path.exists() and bin_path.stat().st_size == ny_exp * nx_exp * 12:
        lat_mid = 0.5 * (lat_min + lat_max)
        step_m = 0.5 * (111_320.0 / 3600.0 * fy + 111_320.0 * math.cos(math.radians(lat_mid)) / 3600.0 * fx)
        print(f"  Reusing cached {bin_name} ({ny_exp}x{nx_exp}, {bin_path.stat().st_size/1e6:.2f} MB)", flush=True)
        return {
            "key": region_name,
            "file": bin_name,
            "ny": int(ny_exp),
            "nx": int(nx_exp),
            "stride": 12,
            "bounds": [lat_min, lat_max, lon_min, lon_max],
            "step_m": round(step_m, 1),
        }
    print(f"\n=== Building region '{region_name}' {cfg['bounds']} (pool {fy}x{fx}) ===", flush=True)

    z30, dy_m, dx_m = load_cop30_bbox_any(lat_min, lat_max, lon_min, lon_max)
    z_f64 = z30.astype(np.float64)
    dz_drow, dz_dcol = np.gradient(z_f64, dy_m, dx_m)
    zx, zy = dz_dcol, -dz_drow
    zxx = np.gradient(zx, dx_m, axis=1)
    zyy = -np.gradient(zy, dy_m, axis=0)

    sl30 = np.degrees(np.arctan(np.sqrt(zx * zx + zy * zy))).astype(np.float32)
    asp30 = ((np.degrees(np.arctan2(-zx, -zy)) + 360.0) % 360.0).astype(np.float32)
    curv30 = (-(zxx + zyy)).astype(np.float32)

    ny = z30.shape[0] // fy
    nx = z30.shape[1] // fx
    H_cut, W_cut = ny * fy, nx * fx

    z_blk = z30[:H_cut, :W_cut].reshape(ny, fy, nx, fx)
    sl_blk = sl30[:H_cut, :W_cut].reshape(ny, fy, nx, fx)
    asp_blk = asp30[:H_cut, :W_cut].reshape(ny, fy, nx, fx)
    curv_blk = curv30[:H_cut, :W_cut].reshape(ny, fy, nx, fx)

    z_hi = z_blk.mean(axis=(1, 3)).astype(np.float32)
    tri_hi = z_blk.std(axis=(1, 3)).astype(np.float32)
    sl_hi = sl_blk.mean(axis=(1, 3)).astype(np.float32)
    rad_blk = np.deg2rad(asp_blk)
    asp_hi = ((np.degrees(np.arctan2(np.sin(rad_blk).mean(axis=(1, 3)), np.cos(rad_blk).mean(axis=(1, 3)))) + 360.0) % 360.0).astype(np.float32)
    curv_hi = curv_blk.mean(axis=(1, 3)).astype(np.float32)

    # Real 10m ESA WorldCover forest canopy fraction (0..1)
    wc_path = TERRAIN_DIR / f"worldcover_{region_name}_forest_{ny}x{nx}.npy"
    if wc_path.exists():
        forest_hi = np.load(wc_path).astype(np.float32)
        if forest_hi.shape != (ny, nx):
            forest_hi = _bilinear_resize(forest_hi, ny, nx)
    else:
        forest_hi = np.zeros((ny, nx), dtype=np.float32)

    # Exact official Météo-France / EAWS massif polygon rasterization (255 = outside France BRA!)
    midx_hi = rasterize_massif_grid(
        lat_min=lat_min,
        lat_max=lat_max,
        lon_min=lon_min,
        lon_max=lon_max,
        ny=ny,
        nx=nx,
        massif_keys=ALL_MASSIF_KEYS,
        era="current",
        fill_value=255,
    )
    inside_frac = float((midx_hi < 255).mean())

    # Physical 2D Voellmy-Salm / PCM avalanche runout at ~60 m (cached static terrain+forest layer)
    step_y = dy_m * fy
    step_x = dx_m * fx
    voellmy_cache = TERRAIN_DIR / f"voellmy_runout_{region_name}_{ny}x{nx}.npy"
    if voellmy_cache.exists():
        cached_r = np.load(voellmy_cache)
        if cached_r.shape == (ny, nx):
            runout_score_hi = cached_r.astype(np.float32)
        else:
            runout_score_hi = compute_voellmy_runout_from_cop30(
                z30, dy_m, dx_m, ny, nx, forest_hi, midx_hi
            )
            np.save(voellmy_cache, np.clip(np.rint(runout_score_hi), 0, 100).astype(np.uint8))
    else:
        runout_score_hi = compute_voellmy_runout_from_cop30(
            z30, dy_m, dx_m, ny, nx, forest_hi, midx_hi
        )
        np.save(voellmy_cache, np.clip(np.rint(runout_score_hi), 0, 100).astype(np.uint8))

    # Local TPI & directional Winstral Sx on hi-res grid
    zp = np.pad(z_hi.astype(np.float64), 2, mode="edge")
    tpi_hi = (z_hi - np.mean([zp[dr : dr + ny, dc : dc + nx] for dr in range(5) for dc in range(5)], axis=0)).astype(np.float32)

    reg_mkeys = REGION_MASSIFS[region_name]
    ref_wdir = float(np.mean([m_meta[k]["meteo"]["wind72_dir_from_deg"] for k in reg_mkeys]))
    rows_r = np.arange(ny, dtype=np.float64)[:, None]
    cols_r = np.arange(nx, dtype=np.float64)[None, :]
    sx_secs = []
    for off in (-15.0, 0.0, 15.0):
        az = math.radians((ref_wdir + off) % 360.0)
        dc_u, dr_u = math.sin(az), -math.cos(az)
        max_a = np.full((ny, nx), -45.0, dtype=np.float64)
        for k in range(1, 8):
            dist_m = math.hypot(k * dc_u * step_x, k * dr_u * step_y)
            rr = np.clip(np.rint(rows_r + dr_u * k).astype(int), 0, ny - 1)
            cc = np.clip(np.rint(cols_r + dc_u * k).astype(int), 0, nx - 1)
            ang = np.degrees(np.arctan2(z_hi[rr, cc] - z_hi, max(dist_m, 1.0)))
            max_a = np.maximum(max_a, ang)
        sx_secs.append(max_a)
    sx_hi = np.mean(sx_secs, axis=0).astype(np.float32)

    # Evaluate calibrated national NivoDiff on ~1.2 km coarse grid (only inside French BRA massifs!)
    cy = max(60, min(220, ny // 8))
    cx = max(50, min(260, nx // 8))
    ry_c = np.linspace(0, ny - 1, cy).astype(int)
    cx_c = np.linspace(0, nx - 1, cx).astype(int)
    z_c = z_hi[np.ix_(ry_c, cx_c)].reshape(-1)
    sl_c = sl_hi[np.ix_(ry_c, cx_c)].reshape(-1)
    asp_c = asp_hi[np.ix_(ry_c, cx_c)].reshape(-1)
    curv_c = curv_hi[np.ix_(ry_c, cx_c)].reshape(-1)
    tpi_c = tpi_hi[np.ix_(ry_c, cx_c)].reshape(-1)
    tri_c = tri_hi[np.ix_(ry_c, cx_c)].reshape(-1)
    sx_c = sx_hi[np.ix_(ry_c, cx_c)].reshape(-1)
    midx_c = midx_hi[np.ix_(ry_c, cx_c)].reshape(-1)
    slopes_eff_c = np.clip(0.5 * 38.0 + 0.5 * sl_c, 32.0, 42.0).astype(np.float32)
    n_c = cy * cx
    valid_c = np.flatnonzero(midx_c < len(ALL_MASSIF_KEYS))
    has_real_fcst = bool(fcst_profs) and (getattr(bundle, "b8_gbdt", None) is not None)

    print(
        f"  Grid {ny}x{nx} ({0.5*(step_y+step_x):.0f}m), inside BRA={100*inside_frac:.1f}%, "
        f"forest>=50%={100*(forest_hi>=0.5).mean():.1f}%, voellmy_bra3={100*(runout_score_hi>=45).mean():.1f}%, "
        f"byte7={'fcst-jplus(B8)' if has_real_fcst else 'legacy-d3'}...",
        flush=True,
    )

    d3_nat_shift = np.array([0.3567, 0.3567, 0.3567, 0.3567, 0.1625], dtype=np.float32)
    d3_nat_default = np.array([0.05, 0.70, 0.05, -0.35, 3.65], dtype=np.float32)
    _d3_acc = (
        "Nombreuses plaques à vent et neige fraîche récentes, "
        "un seul skieur peut facilement déclencher au-dessus de 1800 m."
    )
    _d3_nat = "Départs spontanés possibles dans la neige fraîche."
    _d3_stab = (
        "Déclenchements provoqués : nombreuses plaques friables en formation dans la neige récente "
        "au-dessus de 1800 m."
    )
    d3_bera_signals = parse_bera_text_signals(
        texte_accidentel=_d3_acc,
        texte_naturel=_d3_nat,
        texte_stabilite=_d3_stab,
        sat_1=2,
        sat_2=1,
        crit_frac=0.625,
    )
    d3_bera_tfidf = (
        float(bundle.bera_tfidf_scorer.score_bulletin(_d3_acc, _d3_stab))
        if getattr(bundle, "bera_tfidf_scorer", None) is not None
        else 0.0
    )
    d3_bera_trends = np.array([1.0, 1.0, 3.0, 0.5], dtype=np.float32)
    _d3_dyn_map = {
        "sp_d_sk38_1d": 0.4,
        "sp_d_sk38_3d": 0.6,
        "sp_d_sn38_3d": 0.6,
        "sp_d_rc_3d": 0.4,
        "sp_sk38_max_3d": 1.2,
        "sp_d_hs_1d": 0.15,
        "sp_d_hs_3d": 0.35,
        "sp_d_swe_3d": 0.25,
        "sp_d_rho_top30_3d": -35.0,
        "sp_days_since_load": 0.0,
        "sp_tg_mean_7d": 8.0,
        "sp_d_pwl_thick_7d": 0.05,
        "sp_d_lwc_3d": 0.0,
    }
    dyn_cols_bundle = tuple(getattr(bundle, "snowpack_dynamics_cols", ()) or ())
    d3_dyn_vec = np.array([_d3_dyn_map.get(c, 0.0) for c in dyn_cols_bundle], dtype=np.float32)

    def _pick_station(mapping: Dict[Tuple[int, str], Any], se: int, a4: str) -> Any:
        if not mapping:
            return None
        if (se, a4) in mapping:
            return mapping[(se, a4)]
        # Walk nearest available elevations on requested aspect (prefer higher band if low band melted out)
        elevs_avail = sorted({int(e) for (e, _) in mapping.keys()})
        ordered = sorted(elevs_avail, key=lambda e: (0 if e >= se else 1, abs(e - se)))
        for cand_e in ordered:
            if (cand_e, a4) in mapping:
                return mapping[(cand_e, a4)]
        for cand_e in ordered:
            if (cand_e, "N") in mapping:
                return mapping[(cand_e, "N")]
        return next(iter(mapping.values()))

    def _eval_massif_danger_vec(
        mm: Dict[str, Any],
        zm: np.ndarray,
        lat_m: np.ndarray,
        lon_m: np.ndarray,
        lat_mid_override: Optional[float] = None,
        lon_mid_override: Optional[float] = None,
    ) -> np.ndarray:
        alt_v = mm.get("alt")
        r1_v = float(mm["r1"])
        r2_v = float(mm["r2"])
        rmax_v = float(mm["rmax"])
        if alt_v is not None and float(alt_v) > 0 and r1_v != r2_v:
            l1 = str(mm.get("loc1") or "").lower()
            l2 = str(mm.get("loc2") or "").lower()
            if ((">" in l1) or ("dessus" in l1)) and (("<" in l2) or ("dessous" in l2)):
                return np.where(zm >= float(alt_v), r1_v, r2_v).astype(np.float32)
            return np.where(zm < float(alt_v), r1_v, r2_v).astype(np.float32)
        if alt_v is None and r1_v != r2_v:
            l1u = str(mm.get("loc1") or "").strip().upper()
            l2u = str(mm.get("loc2") or "").strip().upper()
            lat_mid_m = lat_mid_override if lat_mid_override is not None else (float(lat_m.mean()) if len(lat_m) else float(mm["lat"]))
            lon_mid_m = lon_mid_override if lon_mid_override is not None else (float(lon_m.mean()) if len(lon_m) else float(mm["lon"]))
            if l1u in {"N", "NORD"} or l2u in {"S", "SUD"}:
                return np.where(lat_m >= lat_mid_m, r1_v, r2_v).astype(np.float32)
            if l1u in {"S", "SUD"} or l2u in {"N", "NORD"}:
                return np.where(lat_m < lat_mid_m, r1_v, r2_v).astype(np.float32)
            if l1u in {"E", "EST"} or l2u in {"W", "OUEST"}:
                return np.where(lon_m >= lon_mid_m, r1_v, r2_v).astype(np.float32)
            if l1u in {"W", "OUEST"} or l2u in {"E", "EST"}:
                return np.where(lon_m < lon_mid_m, r1_v, r2_v).astype(np.float32)
        return np.full(len(zm), rmax_v, dtype=np.float32)

    def _eval_coarse(is_d3: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        use_fcst = bool(is_d3 and has_real_fcst)
        is_legacy_d3 = bool(is_d3 and not use_fcst)
        profs_src = fcst_profs if use_fcst and fcst_profs is not None else all_profs
        stab_src = fcst_stab if use_fcst and fcst_stab is not None else all_stab
        kin_src = fcst_kin if use_fcst and fcst_kin is not None else all_kin
        dyn_src = fcst_dyn if use_fcst and fcst_dyn is not None else all_dyn
        niv_src = fcst_niv_states if use_fcst and fcst_niv_states is not None else niv_states

        p9 = np.full(n_c, 0.088, dtype=np.float32)
        ssk = np.full(n_c, 1.5, dtype=np.float32)
        ac = np.full(n_c, 0.45, dtype=np.float32)
        lat_grid_c = (lat_max - (ry_c[:, None] + 0.5) * (lat_max - lat_min) / ny).repeat(cx, axis=1).reshape(-1)
        lon_grid_c = (lon_min + (cx_c[None, :] + 0.5) * (lon_max - lon_min) / nx).repeat(cy, axis=0).reshape(-1)
        chunk = 2048
        for s0 in range(0, len(valid_c), chunk):
            sub_idx = valid_c[s0 : s0 + chunk]
            ml = len(sub_idx)
            profs_k: List[SnowProfile] = []
            X_tw = np.zeros((ml, 15), dtype=np.float32)
            X_bera = np.zeros((ml, 5), dtype=np.float32)
            X_nat = np.full((ml, 5), np.nan, dtype=np.float32)
            X_kin = np.full((ml, 2), np.nan, dtype=np.float32)
            drift_k = np.zeros(ml, dtype=np.float32)
            sn72_k = np.zeros(ml, dtype=np.float32)
            lee_k = np.zeros(ml, dtype=np.float32)
            for j, i in enumerate(sub_idx):
                mk = ALL_MASSIF_KEYS[int(midx_c[i])]
                mm = m_meta[mk]
                mi = (mm.get("fcst_meteo") or mm["meteo"]) if use_fcst else mm["meteo"]
                zi = float(z_c[i])
                pmap = profs_src[mk]
                avail_e = sorted({int(e) for (e, _) in pmap.keys()}) or [2100, 2500]
                se = nearest_massif_elevation_m(mk, zi, available=avail_e)
                wdir = float(mi["wind72_dir_from_deg"])
                asp8 = azimuth_to_aspect_8(float(asp_c[i]))
                a4 = ASPECT_TO_4[asp8]
                lee_i = compute_lee_alignment(float(asp_c[i]), wdir)
                base_p = _pick_station(pmap, se, a4)
                base_nat = _pick_station(stab_src.get(mk, {}), se, a4)
                base_kin = _pick_station((kin_src or {}).get(mk, {}), se, a4)
                if is_legacy_d3:
                    prof_d3 = add_storm_slab(base_p, lee_i, float(sx_c[i]))
                    profs_k.append(prof_d3)
                    sn24_i, sn72_i, vwmax_i, drift_i, ta_i = 18.0, 42.0, 14.0, 32.0, -5.0
                    d_lvl = 3
                    rmax_lvl = 3
                    in_c = 1 if (lee_i > -0.15 or asp8 in {"N", "NE", "NW"}) else 0
                    if base_nat is not None:
                        nat_arr = np.asarray(base_nat, dtype=np.float32)
                        X_nat[j] = np.where(np.isfinite(nat_arr), nat_arr + d3_nat_shift, d3_nat_default)
                    else:
                        X_nat[j] = d3_nat_default
                    pk_d3 = compute_ski_penetration_from_profile(prof_d3)
                    visc_d3 = (
                        float(np.clip(max(float(base_kin[0]) + 0.55, 1.05), 0.1, 1.8))
                        if (base_kin is not None and np.isfinite(base_kin[0]))
                        else 1.13
                    )
                    X_kin[j] = [visc_d3, pk_d3]
                else:
                    profs_k.append(base_p)
                    sn24_i = float(mi["snow24_mm"])
                    sn72_i = max(float(mi["snow72_mm"]), 0.0)
                    vwmax_i = float(mi["vw72_max"])
                    drift_i = max(float(mi["wind_drift_idx"]), 0.0)
                    ta_i = float(mi["ta24_mean"])
                    d_lvl = float(
                        mm.get("fcst_danger") or mm["rmax"]
                        if use_fcst
                        else _eval_massif_danger_vec(
                            mm,
                            np.array([zi], dtype=np.float32),
                            np.array([lat_grid_c[i]], dtype=np.float32),
                            np.array([lon_grid_c[i]], dtype=np.float32),
                            lat_mid_override=float(mm["lat"]),
                            lon_mid_override=float(mm["lon"]),
                        )[0]
                    )
                    rmax_lvl = float(mm.get("fcst_danger") or mm["rmax"]) if use_fcst else mm["rmax"]
                    in_c = 1 if asp8 in mm["crit"] else 0
                    if base_nat is not None:
                        X_nat[j] = base_nat
                    if base_kin is not None:
                        X_kin[j] = base_kin
                    else:
                        X_kin[j] = [np.nan, compute_ski_penetration_from_profile(base_p)]
                lee_k[j], drift_k[j], sn72_k[j] = lee_i, drift_i, sn72_i
                X_tw[j] = [
                    float(sl_c[i]), float(curv_c[i]), float(tpi_c[i]), float(tri_c[i]), zi,
                    math.cos(math.radians(float(asp_c[i]))), math.sin(math.radians(float(asp_c[i]))),
                    sn24_i, sn72_i, vwmax_i, drift_i, ta_i, lee_i, float(sx_c[i]), drift_i * max(lee_i, 0.0),
                ]
                X_bera[j] = [float(d_lvl), float(in_c), float(d_lvl * in_c), float(rmax_lvl), float(rmax_lvl - d_lvl)]
            X_niv_c = None
            if bool(getattr(bundle, "uses_nivose_ri", False)):
                X_niv_c = np.zeros((ml, 8), dtype=np.float32)
                for j, i in enumerate(sub_idx):
                    mk = ALL_MASSIF_KEYS[int(midx_c[i])]
                    st_m = (niv_src or {}).get(mk)
                    X_niv_c[j] = eval_nivose_ri_pixels(
                        st_m,
                        np.array([z_c[i]], dtype=np.float64),
                        np.array([sl_c[i]], dtype=np.float64),
                        np.array([lee_k[j]], dtype=np.float64),
                        is_d3=is_legacy_d3,
                    )[0]
            X_btxt_c = None
            if (not use_fcst) and bool(getattr(bundle, "uses_bera_text", False)):
                X_btxt_c = np.zeros((ml, 7), dtype=np.float32)
                for j, i in enumerate(sub_idx):
                    mk = ALL_MASSIF_KEYS[int(midx_c[i])]
                    mm = m_meta[mk]
                    sig_j = d3_bera_signals if is_legacy_d3 else mm["bera_signals"]
                    tf_j = d3_bera_tfidf if is_legacy_d3 else float(mm["bera_tfidf"])
                    X_btxt_c[j] = build_live_bera_text7_for_pixels(sig_j, tf_j, np.array([z_c[i]], dtype=np.float32))[0]
            X_btrd_c = None
            if (not use_fcst) and bool(getattr(bundle, "uses_bera_trends", False)):
                X_btrd_c = np.zeros((ml, 4), dtype=np.float32)
                for j, i in enumerate(sub_idx):
                    mk = ALL_MASSIF_KEYS[int(midx_c[i])]
                    X_btrd_c[j] = d3_bera_trends if is_legacy_d3 else m_meta[mk]["bera_trends"]
            X_dyn_c = None
            if bool(getattr(bundle, "uses_snowpack_dynamics", False)) and len(dyn_cols_bundle) > 0:
                X_dyn_c = np.zeros((ml, len(dyn_cols_bundle)), dtype=np.float32)
                for j, i in enumerate(sub_idx):
                    if is_legacy_d3:
                        X_dyn_c[j] = d3_dyn_vec
                    else:
                        mk = ALL_MASSIF_KEYS[int(midx_c[i])]
                        pmap = profs_src[mk]
                        avail_e = sorted({int(e) for (e, _) in pmap.keys()}) or [2100, 2500]
                        se = nearest_massif_elevation_m(mk, float(z_c[i]), available=avail_e)
                        a4 = ASPECT_TO_4[azimuth_to_aspect_8(float(asp_c[i]))]
                        bd = _pick_station((dyn_src or {}).get(mk, {}), se, a4)
                        if bd is not None:
                            X_dyn_c[j] = select_dynamics_cols(bd, dyn_cols_bundle)
            out = bundle.predict_grid(
                profiles=profs_k,
                slopes=slopes_eff_c[sub_idx],
                X_tw_raw=X_tw,
                wind_drift_raw=drift_k,
                lee=lee_k,
                sx=sx_c[sub_idx],
                snow72_raw=sn72_k,
                X_bera_raw=None if use_fcst else X_bera,
                X_native_raw=X_nat,
                X_kin_raw=X_kin,
                X_nivose_raw=X_niv_c,
                X_bera_text_raw=X_btxt_c,
                X_sp_dynamics_raw=X_dyn_c,
                X_bera_trends_raw=X_btrd_c,
            )
            p9[sub_idx] = out["p_b8_emp"] if use_fcst else out["p_b9_emp"]
            trig = out["pred_b4"].trigger
            dom = trig.dominant_layer_idx.detach().cpu().numpy()
            ridx = np.arange(ml)
            ssk[sub_idx] = trig.skier_stability_mean.detach().cpu().numpy()[ridx, dom]
            ac[sub_idx] = trig.critical_crack_length.detach().cpu().numpy()[ridx, dom]
        return (
            _bilinear_resize(p9.reshape(cy, cx), ny, nx),
            _bilinear_resize(ssk.reshape(cy, cx), ny, nx),
            _bilinear_resize(ac.reshape(cy, cx), ny, nx),
        )

    def _trilerp_idx(vals: np.ndarray, grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        f = np.interp(vals, grid, np.arange(len(grid), dtype=np.float32)).astype(np.float32)
        i0 = np.clip(np.floor(f).astype(np.int32), 0, len(grid) - 2)
        return i0, f - i0

    def _trilerp_sample(
        lut: np.ndarray,
        li0: np.ndarray, lt: np.ndarray,
        si0: np.ndarray, st: np.ndarray,
        ki0: np.ndarray, kt: np.ndarray,
    ) -> np.ndarray:
        li1 = li0 + 1
        si1 = si0 + 1
        ki1 = ki0 + 1
        lt1 = lt[:, None]
        st1 = st[:, None]
        kt1 = kt[:, None]
        omt_l = 1.0 - lt1
        omt_s = 1.0 - st1
        omt_k = 1.0 - kt1
        return (
            lut[li0, si0, ki0] * omt_l * omt_s * omt_k
            + lut[li1, si0, ki0] * lt1 * omt_s * omt_k
            + lut[li0, si1, ki0] * omt_l * st1 * omt_k
            + lut[li1, si1, ki0] * lt1 * st1 * omt_k
            + lut[li0, si0, ki1] * omt_l * omt_s * kt1
            + lut[li1, si0, ki1] * lt1 * omt_s * kt1
            + lut[li0, si1, ki1] * omt_l * st1 * kt1
            + lut[li1, si1, ki1] * lt1 * st1 * kt1
        )

    def _eval_full_res(is_d3: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate NivoDiff on 100% of main-grid pixels (~143 m) with zero coarse-grid aliasing.

        Terrain/meteo/BERA features are exact at every pixel. Physics diagnostics depending on
        the 1D SNOWPACK profile and (lee, Sx, slope_eff) are precomputed on a 7x7x5 trilinear
        LUT per virtual station (2100/2500/3000 m x N/E/S/W) and continuously blended across adjacent
        elevations and cardinal aspects (eliminating 1.2 km bilinear facets and 1-deg/1-m snaps).
        When is_d3=True and real forecast profiles are provided, Byte 7 is evaluated with the
        calibrated 0%-BERA B8 head on real forecasted SNOWPACK + AROME/ARPEGE + virtual Nivôse states.
        """
        use_fcst = bool(is_d3 and has_real_fcst)
        is_legacy_d3 = bool(is_d3 and not use_fcst)
        profs_src = fcst_profs if use_fcst and fcst_profs is not None else all_profs
        stab_src = fcst_stab if use_fcst and fcst_stab is not None else all_stab
        kin_src = fcst_kin if use_fcst and fcst_kin is not None else all_kin
        dyn_src = fcst_dyn if use_fcst and fcst_dyn is not None else all_dyn
        niv_src = fcst_niv_states if use_fcst and fcst_niv_states is not None else niv_states

        n_hi = ny * nx
        p9_out = np.full(n_hi, 0.088, dtype=np.float32)
        ssk_out = np.full(n_hi, 1.5, dtype=np.float32)
        ac_out = np.full(n_hi, 0.45, dtype=np.float32)
        midx_flat = midx_hi.reshape(-1)
        inside_mask = midx_flat < len(ALL_MASSIF_KEYS)
        p9_out[inside_mask] = 0.0
        if not is_d3:
            ssk_out[inside_mask] = 0.0
            ac_out[inside_mask] = 0.0

        z_flat = z_hi.reshape(-1)
        sl_flat = sl_hi.reshape(-1)
        asp_flat = asp_hi.reshape(-1)
        curv_flat = curv_hi.reshape(-1)
        tpi_flat = tpi_hi.reshape(-1)
        tri_flat = tri_hi.reshape(-1)
        sx_flat = sx_hi.reshape(-1)

        lee_lut = np.linspace(-1.0, 1.0, 7, dtype=np.float32)
        sx_lut = np.array([-25.0, -12.0, -4.0, 4.0, 12.0, 22.0, 35.0], dtype=np.float32)
        sl_lut = np.linspace(32.0, 42.0, 5, dtype=np.float32)
        nL, nS, nK = len(lee_lut), len(sx_lut), len(sl_lut)
        n_lut = nL * nS * nK
        ll_g, ss_g, kk_g = np.meshgrid(lee_lut, sx_lut, sl_lut, indexing="ij")
        lees_a = ll_g.reshape(-1)
        sxs_a = ss_g.reshape(-1)
        sls_a = kk_g.reshape(-1)

        asp4_names = ("N", "E", "S", "W")
        asp8_list = list(ASPECTS_8)
        uses_nat = bool(getattr(bundle, "uses_native_stability", False))
        uses_kin = bool(getattr(bundle, "uses_surface_kinematics", False))
        uses_weac3 = bool(getattr(bundle, "uses_weac3", False))
        uses_nivose_ri = bool(getattr(bundle, "uses_nivose_ri", False))
        uses_sp_dyn = bool(getattr(bundle, "uses_snowpack_dynamics", False)) and len(dyn_cols_bundle) > 0
        n_dyn = len(dyn_cols_bundle)
        uses_bera_text = bool(getattr(bundle, "uses_bera_text", False))
        uses_bera_trends = bool(getattr(bundle, "uses_bera_trends", False))
        use_richter = bool(getattr(bundle, "uses_richter_in_analytical", False))
        scaler_dim = len(bundle.scaler_mean) if bundle.scaler_mean is not None else 15
        n_features_gbdt = int(getattr(bundle.b9_gbdt, "n_features_in_", 0))
        n_features_b8 = int(getattr(bundle.b8_gbdt, "n_features_in_", 0)) if use_fcst else 0

        t_ev = time.perf_counter()
        n_inside = int(inside_mask.sum())
        n_gbdt_rows = 0
        chunk = 65536
        dlat_cell = (lat_max - lat_min) / float(ny)
        dlon_cell = (lon_max - lon_min) / float(nx)

        for mi, mk in enumerate(ALL_MASSIF_KEYS):
            m_idx = np.flatnonzero(midx_flat == mi)
            if len(m_idx) == 0:
                continue
            mm = m_meta[mk]
            met = (mm.get("fcst_meteo") or mm["meteo"]) if use_fcst else mm["meteo"]
            wdir = float(met["wind72_dir_from_deg"])
            if is_legacy_d3:
                sn24_i, sn72_i, vwmax_i, drift_i, ta_i = 18.0, 42.0, 14.0, 32.0, -5.0
            else:
                sn24_i = float(met["snow24_mm"])
                sn72_i = max(float(met["snow72_mm"]), 0.0)
                vwmax_i = float(met["vw72_max"])
                drift_i = max(float(met["wind_drift_idx"]), 0.0)
                ta_i = float(met["ta24_mean"])

            zm = z_flat[m_idx]
            slm = sl_flat[m_idx]
            aspm = asp_flat[m_idx]
            sxm = sx_flat[m_idx]
            r_m = (m_idx // nx).astype(np.float32)
            c_m = (m_idx % nx).astype(np.float32)
            lat_m = (lat_max - (r_m + 0.5) * dlat_cell).astype(np.float32)
            lon_m = (lon_min + (c_m + 0.5) * dlon_cell).astype(np.float32)
            M = len(m_idx)
            asp_rad = np.radians(aspm)
            leem = (-np.cos(np.radians(aspm - wdir))).astype(np.float32)
            sleffm = np.clip(0.5 * 38.0 + 0.5 * slm, 32.0, 42.0).astype(np.float32)
            asp8_idx = (np.floor(((aspm + 22.5) % 360.0) / 45.0).astype(np.int32)) % 8

            X_tw_m = np.empty((M, 15), dtype=np.float32)
            X_tw_m[:, 0] = slm
            X_tw_m[:, 1] = curv_flat[m_idx]
            X_tw_m[:, 2] = tpi_flat[m_idx]
            X_tw_m[:, 3] = tri_flat[m_idx]
            X_tw_m[:, 4] = zm
            X_tw_m[:, 5] = np.cos(asp_rad)
            X_tw_m[:, 6] = np.sin(asp_rad)
            X_tw_m[:, 7] = sn24_i
            X_tw_m[:, 8] = sn72_i
            X_tw_m[:, 9] = vwmax_i
            X_tw_m[:, 10] = drift_i
            X_tw_m[:, 11] = ta_i
            X_tw_m[:, 12] = leem
            X_tw_m[:, 13] = sxm
            X_tw_m[:, 14] = drift_i * np.maximum(leem, 0.0)

            X_bera_m: Optional[np.ndarray] = None
            if not use_fcst:
                if is_legacy_d3:
                    d_lvl_m = np.full(M, 3.0, dtype=np.float32)
                    rmax_m = np.full(M, 3.0, dtype=np.float32)
                    in_c_m = ((leem > -0.15) | (asp8_idx == 0) | (asp8_idx == 1) | (asp8_idx == 7)).astype(np.float32)
                else:
                    d_lvl_m = _eval_massif_danger_vec(mm, zm, lat_m, lon_m)
                    rmax_m = np.full(M, float(mm["rmax"]), dtype=np.float32)
                    crit_ids = [asp8_list.index(a) for a in mm["crit"] if a in asp8_list]
                    in_c_m = np.isin(asp8_idx, crit_ids).astype(np.float32)

                X_bera_m = np.empty((M, 5), dtype=np.float32)
                X_bera_m[:, 0] = d_lvl_m
                X_bera_m[:, 1] = in_c_m
                X_bera_m[:, 2] = d_lvl_m * in_c_m
                X_bera_m[:, 3] = rmax_m
                X_bera_m[:, 4] = rmax_m - d_lvl_m
                if uses_bera_text:
                    sig_m = d3_bera_signals if is_legacy_d3 else mm["bera_signals"]
                    tf_m = d3_bera_tfidf if is_legacy_d3 else float(mm["bera_tfidf"])
                    X_btxt_m = build_live_bera_text7_for_pixels(sig_m, tf_m, zm)
                    X_bera_m = np.hstack([X_bera_m, X_btxt_m]).astype(np.float32)
                if uses_bera_trends:
                    tr_vec = d3_bera_trends if is_legacy_d3 else mm["bera_trends"]
                    X_btrd_m = np.broadcast_to(tr_vec, (M, 4)).astype(np.float32)
                    X_bera_m = np.hstack([X_bera_m, X_btrd_m]).astype(np.float32)

            X_niv_m = (
                eval_nivose_ri_pixels((niv_src or {}).get(mk), zm, slm, leem, is_d3=is_legacy_d3)
                if uses_nivose_ri
                else None
            )

            li0_m, lt_m = _trilerp_idx(leem, lee_lut)
            si0_m, st_m = _trilerp_idx(sxm, sx_lut)
            ki0_m, kt_m = _trilerp_idx(sleffm, sl_lut)

            q_asp = (aspm % 360.0) / 90.0
            a0 = np.floor(q_asp).astype(np.int32) % 4
            wa1 = (q_asp - np.floor(q_asp)).astype(np.float32)
            a1 = (a0 + 1) % 4

            pmap = profs_src[mk]
            smap = stab_src.get(mk, {})
            kmap = (kin_src or {}).get(mk, {})
            dmap = (dyn_src or {}).get(mk, {})
            drifts_a = np.full(n_lut, drift_i, dtype=np.float32)
            sn72s_a = np.full(n_lut, sn72_i, dtype=np.float32)

            avail_elevs = sorted({int(e) for (e, _) in pmap.keys()}) or [2100, 2500]
            we_mat = vertical_band_weights(zm, avail_elevs)

            for se_i, se in enumerate(avail_elevs):
                we = we_mat[:, se_i]
                for a4_i, a4 in enumerate(asp4_names):
                    wa = np.where(a0 == a4_i, 1.0 - wa1, np.where(a1 == a4_i, wa1, 0.0)).astype(np.float32)
                    w_st = we * wa
                    sel = np.flatnonzero(w_st > 1e-6)
                    if len(sel) == 0:
                        continue

                    base_p = _pick_station(pmap, se, a4)
                    base_nat = _pick_station(smap, se, a4)
                    base_kin = _pick_station(kmap, se, a4)
                    base_dyn = _pick_station(dmap, se, a4) if uses_sp_dyn else None
                    if uses_sp_dyn:
                        if is_legacy_d3:
                            dyn_vec = d3_dyn_vec
                        elif base_dyn is not None:
                            dyn_vec = select_dynamics_cols(base_dyn, dyn_cols_bundle)
                        else:
                            dyn_vec = np.zeros(n_dyn, dtype=np.float32)

                    # Build 7x7x5 physics LUT for this virtual station
                    lut_parts: List[np.ndarray] = []
                    if is_legacy_d3:
                        profs_49: List[SnowProfile] = []
                        xs_49 = []
                        pk_49 = []
                        for lv in lee_lut:
                            for sv in sx_lut:
                                pd3 = add_storm_slab(base_p, float(lv), float(sv))
                                profs_49.append(pd3)
                                xs_49.append(extract_snowpack_summary_features(pd3))
                                pk_49.append(compute_ski_penetration_from_profile(pd3))
                        xs_lut = np.repeat(np.vstack(xs_49).astype(np.float32), nK, axis=0)
                        profs_lut = [p for p in profs_49 for _ in range(nK)]
                        _, xp_lut = compute_analytical_fracture_features(
                            profs_lut, sls_a, drifts_a, lees_a, sxs_a, sn72s_a, use_richter_fwl=use_richter
                        )
                        lut_parts.extend([xs_lut, xp_lut.astype(np.float32)])
                        if uses_weac3:
                            xw_lut = compute_weac_mixed_mode_features(profs_lut, sls_a).astype(np.float32)
                            lut_parts.append(xw_lut)
                        if uses_kin:
                            pk_lut = np.repeat(np.array(pk_49, dtype=np.float32), nK)[:, None]
                            lut_parts.append(pk_lut)
                    else:
                        xs_0 = extract_snowpack_summary_features(base_p).astype(np.float32)
                        profs_lut = [base_p] * n_lut
                        _, xp_lut = compute_analytical_fracture_features(
                            profs_lut, sls_a, drifts_a, lees_a, sxs_a, sn72s_a, use_richter_fwl=use_richter
                        )
                        lut_parts.append(xp_lut.astype(np.float32))
                        if uses_weac3:
                            xw_5 = compute_weac_mixed_mode_features([base_p] * nK, sl_lut).astype(np.float32)
                            xw_lut = np.tile(xw_5, (nL * nS, 1))
                            lut_parts.append(xw_lut)
                        if not is_d3:
                            batch_lut = collate_profiles(profs_lut)
                            with torch.no_grad():
                                pb4 = bundle.b4_model(
                                    batch_lut,
                                    torch.tensor(sls_a, dtype=torch.float32),
                                    terrain_features=torch.zeros((n_lut, scaler_dim), dtype=torch.float32),
                                    wind_drift_raw=torch.tensor(drifts_a, dtype=torch.float32),
                                    lee_alignment=torch.tensor(lees_a, dtype=torch.float32),
                                    winstral_sx_deg=torch.tensor(sxs_a, dtype=torch.float32),
                                    snow72_raw=torch.tensor(sn72s_a, dtype=torch.float32),
                                )
                                trig = pb4.trigger
                                dom = trig.dominant_layer_idx.detach().cpu().numpy()
                                ridx = np.arange(n_lut)
                                ssk_lut = trig.skier_stability_mean.detach().cpu().numpy()[ridx, dom].astype(np.float32)
                                ac_lut = trig.critical_crack_length.detach().cpu().numpy()[ridx, dom].astype(np.float32)
                            lut_parts.extend([ssk_lut[:, None], ac_lut[:, None]])

                    lut = np.hstack(lut_parts).reshape(nL, nS, nK, -1)
                    n_snow = xs_lut.shape[1] if is_legacy_d3 else len(xs_0)
                    n_phys = xp_lut.shape[1]

                    if uses_nat:
                        if is_legacy_d3:
                            if base_nat is not None:
                                nat_arr = np.asarray(base_nat, dtype=np.float32)
                                nat_vec = np.where(np.isfinite(nat_arr), nat_arr + d3_nat_shift, d3_nat_default).astype(np.float32)
                            else:
                                nat_vec = d3_nat_default.copy()
                        else:
                            nat_vec = np.asarray(base_nat, dtype=np.float32) if base_nat is not None else np.full(5, np.nan, dtype=np.float32)
                    if uses_kin:
                        if is_legacy_d3:
                            visc_d3 = (
                                float(np.clip(max(float(base_kin[0]) + 0.55, 1.05), 0.1, 1.8))
                                if (base_kin is not None and np.isfinite(base_kin[0]))
                                else 1.13
                            )
                        else:
                            if base_kin is not None:
                                kin_vec = np.asarray(base_kin, dtype=np.float32)
                            else:
                                kin_vec = np.array([np.nan, compute_ski_penetration_from_profile(base_p)], dtype=np.float32)

                    for s0 in range(0, len(sel), chunk):
                        sc = sel[s0 : s0 + chunk]
                        nc = len(sc)
                        iv = _trilerp_sample(lut, li0_m[sc], lt_m[sc], si0_m[sc], st_m[sc], ki0_m[sc], kt_m[sc])
                        parts: List[np.ndarray] = []
                        if is_legacy_d3:
                            parts.append(iv[:, :n_snow])
                            parts.append(X_tw_m[sc])
                            parts.append(iv[:, n_snow : n_snow + n_phys])
                            off = n_snow + n_phys
                            xw_c = iv[:, off : off + 3] if uses_weac3 else None
                            if uses_weac3:
                                off += 3
                            pk_c = iv[:, off] if uses_kin else None
                        else:
                            parts.append(np.broadcast_to(xs_0, (nc, n_snow)))
                            parts.append(X_tw_m[sc])
                            parts.append(iv[:, :n_phys])
                            off = n_phys
                            xw_c = iv[:, off : off + 3] if uses_weac3 else None
                            if uses_weac3:
                                off += 3
                            if not is_d3:
                                ssk_c = iv[:, off]
                                ac_c = iv[:, off + 1]

                        if uses_nat:
                            parts.append(np.broadcast_to(nat_vec, (nc, 5)))
                        if uses_kin:
                            if is_legacy_d3:
                                parts.append(np.column_stack([np.full(nc, visc_d3, dtype=np.float32), pk_c]))
                            else:
                                parts.append(np.broadcast_to(kin_vec, (nc, 2)))
                        if uses_weac3 and xw_c is not None:
                            parts.append(xw_c)
                        if uses_nivose_ri and X_niv_m is not None:
                            parts.append(X_niv_m[sc])
                        if uses_sp_dyn:
                            parts.append(np.broadcast_to(dyn_vec, (nc, n_dyn)))

                        if use_fcst:
                            X_hyb_c = np.hstack(parts).astype(np.float32)
                            if n_features_b8 > 0 and X_hyb_c.shape[1] != n_features_b8:
                                raise RuntimeError(
                                    f"B8 forecast feature mismatch: got {X_hyb_c.shape[1]}, expected {n_features_b8}"
                                )
                            p_raw = bundle.predict_b8_proba(X_hyb_c)
                            p_cal = bundle.b8_calibrator.predict(p_raw) if bundle.b8_calibrator is not None else p_raw
                        else:
                            n_hyb = sum(p.shape[1] for p in parts)
                            n_need = (n_features_gbdt - n_hyb) if n_features_gbdt > 0 else 5
                            parts.append(X_bera_m[sc, :n_need])
                            X_full_c = np.hstack(parts).astype(np.float32)
                            p_raw = bundle.predict_b9_proba(X_full_c)
                            p_cal = bundle.b9_calibrator.predict(p_raw) if bundle.b9_calibrator is not None else p_raw

                        wc = w_st[sc]
                        g_idx = m_idx[sc]
                        p9_out[g_idx] += (wc * p_cal).astype(np.float32)
                        if not is_d3:
                            ssk_out[g_idx] += (wc * ssk_c).astype(np.float32)
                            ac_out[g_idx] += (wc * ac_c).astype(np.float32)
                        n_gbdt_rows += nc

        mode_lbl = "fcst-jplus" if use_fcst else ("d3" if is_d3 else "live")
        print(
            f"    [full-res {mode_lbl}] {n_inside:,} pixels evaluated ({n_gbdt_rows:,} station-weighted GBDT rows) "
            f"in {time.perf_counter() - t_ev:.1f}s",
            flush=True,
        )
        return p9_out.reshape(ny, nx), ssk_out.reshape(ny, nx), ac_out.reshape(ny, nx)

    use_full_res = (
        getattr(bundle, "b9_gbdt", None) is not None
        and float(getattr(bundle, "b9_weight_b4", 0.0)) == 0.0
    )
    if use_full_res:
        p9_live_hi, ssk_live_hi, ac_live_hi = _eval_full_res(False)
        p9_d3_hi, _, _ = _eval_full_res(True)
    else:
        p9_live_hi, ssk_live_hi, ac_live_hi = _eval_coarse(False)
        p9_d3_hi, _, _ = _eval_coarse(True)

    n_hi = ny * nx
    buf = np.empty((n_hi, 12), dtype=np.uint8)
    z_u16 = np.clip(np.rint(z_hi.reshape(-1)), 0, 65535).astype("<u2")
    buf[:, 0] = (z_u16 & 0xFF).astype(np.uint8)
    buf[:, 1] = ((z_u16 >> 8) & 0xFF).astype(np.uint8)
    buf[:, 2] = np.clip(np.rint(sl_hi.reshape(-1)), 0, 90).astype(np.uint8)
    buf[:, 3] = np.clip(np.rint(asp_hi.reshape(-1) / 2.0), 0, 180).astype(np.uint8)
    buf[:, 4] = np.clip(np.rint(sx_hi.reshape(-1) + 40.0), 0, 80).astype(np.uint8)
    buf[:, 5] = midx_hi.reshape(-1)
    buf[:, 6] = np.clip(np.rint(p9_live_hi.reshape(-1) * 500.0), 0, 255).astype(np.uint8)
    buf[:, 7] = np.clip(np.rint(p9_d3_hi.reshape(-1) * 500.0), 0, 255).astype(np.uint8)
    buf[:, 8] = np.clip(np.rint(ssk_live_hi.reshape(-1) * 50.0), 0, 255).astype(np.uint8)
    buf[:, 9] = np.clip(np.rint(ac_live_hi.reshape(-1) * 100.0), 0, 255).astype(np.uint8)
    buf[:, 10] = np.clip(np.rint(forest_hi.reshape(-1) * 100.0), 0, 100).astype(np.uint8)
    buf[:, 11] = np.clip(np.rint(runout_score_hi.reshape(-1)), 0, 100).astype(np.uint8)

    bin_name = f"{region_name}_grid.bin"
    bin_path = OUT_DIR / bin_name
    bin_path.write_bytes(buf.tobytes())
    print(f"  Saved {bin_path.name} ({bin_path.stat().st_size / 1e6:.2f} MB) in {time.perf_counter()-t0:.1f}s", flush=True)

    return {
        "key": region_name,
        "file": bin_name,
        "ny": int(ny),
        "nx": int(nx),
        "stride": 12,
        "bounds": [lat_min, lat_max, lon_min, lon_max],
        "step_m": round(0.5 * (step_y + step_x), 1),
    }


def update_runout_only() -> None:
    """Recompute ONLY byte 11 (60 m physical Voellmy-Salm runout score [0..100]) in-place across all 3 grids."""
    for rname, rcfg in FRANCE_REGIONS.items():
        t0 = time.perf_counter()
        lat_min, lat_max, lon_min, lon_max = rcfg["bounds"]
        fy, fx = rcfg["fy"], rcfg["fx"]
        bin_path = OUT_DIR / f"{rname}_grid.bin"
        if not bin_path.exists():
            print(f"  SKIP {bin_path.name} (missing)", flush=True)
            continue
        z30, dy_m, dx_m = load_cop30_bbox_any(lat_min, lat_max, lon_min, lon_max)
        ny = z30.shape[0] // fy
        nx = z30.shape[1] // fx

        raw = bytearray(bin_path.read_bytes())
        assert len(raw) == ny * nx * 12, f"Unexpected size for {bin_path.name}: {len(raw)} vs {ny*nx*12}"
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(ny * nx, 12)
        forest_hi = (arr[:, 10].astype(np.float32) / 100.0).reshape(ny, nx)
        midx_hi = arr[:, 5].reshape(ny, nx)
        old_b11 = arr[:, 11].copy()

        new_score_f = compute_voellmy_runout_from_cop30(
            z30, dy_m, dx_m, ny, nx, forest_hi, midx_hi
        )
        new_score_u8 = np.clip(np.rint(new_score_f), 0, 100).astype(np.uint8)
        voellmy_cache = TERRAIN_DIR / f"voellmy_runout_{rname}_{ny}x{nx}.npy"
        np.save(voellmy_cache, new_score_u8)

        arr[:, 11] = new_score_u8.reshape(-1)
        bin_path.write_bytes(bytes(raw))

        inside = arr[:, 5] < 255
        low_slope = inside & (arr[:, 2] < 30) & ((arr[:, 0].astype(int) + 256 * arr[:, 1].astype(int)) >= 1200)
        b2 = 100.0 * (arr[low_slope, 11] >= 70).mean()
        b3 = 100.0 * (arr[low_slope, 11] >= 45).mean()
        b4 = 100.0 * (arr[low_slope, 11] >= 24).mean()
        old_b3 = 100.0 * (old_b11[low_slope] >= 26).mean()
        print(
            f"  [{rname:<8}] {ny}x{nx} Voellmy-Salm 60m | <30° >=1200m: "
            f"BRA2={b2:.1f}% BRA3={b3:.1f}% (old={old_b3:.1f}%) BRA4={b4:.1f}% | {time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    meta_path = OUT_DIR / "france_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["runout_model"] = "voellmy_salm_60m"
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print("  Updated france_meta.json with runout_model=voellmy_salm_60m", flush=True)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Rebuild all regional *_grid.bin even if cached.")
    parser.add_argument(
        "--force-snowpack",
        action="store_true",
        help="Force fresh SNOWPACK simulations for all 36 massifs even if today's profiles already exist.",
    )
    parser.add_argument("--update-runout-only", action="store_true", help="Update only byte 11 (runoutAlpha) in-place across existing regional grids.")
    parser.add_argument("--ckpt", type=Path, default=None, help="Optional explicit path to calibrated .pt checkpoint.")
    args = parser.parse_args()

    if args.update_runout_only:
        update_runout_only()
        return

    t_all = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    target_day = date.today()

    meta_path = OUT_DIR / "france_meta.json"
    prev_meta: Dict[str, Any] = {}
    prev_regions: Dict[str, Dict[str, Any]] = {}
    if meta_path.exists():
        try:
            prev_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            prev_regions = {r["key"]: r for r in prev_meta.get("regions", []) if isinstance(r, dict) and "key" in r}
        except Exception:
            prev_meta = {}
            prev_regions = {}

    if args.ckpt is not None:
        ckpt_path = args.ckpt
        v_tag = (
            "_v5e_3band"
            if "v5e_3band" in ckpt_path.name
            else (
                "_v5e"
                if "v5e" in ckpt_path.name
                else ("_v4" if "v4" in ckpt_path.name else ("_v3" if "v3" in ckpt_path.name else ""))
            )
        )
        calib_path = ROOT / "data" / "processed" / f"empirical_calibration_france{v_tag}_report.json"
        if not calib_path.exists():
            calib_path = ROOT / "models" / f"empirical_calibration_france{v_tag}_report.json"
    else:
        candidates = [
            (
                ROOT / "data" / "processed" / "nivodiff_france_9y_v5e_3band_calibrated.pt",
                ROOT / "data" / "processed" / "empirical_calibration_france_v5e_3band_report.json",
            ),
            (
                ROOT / "models" / "nivodiff_france_9y_v5e_3band_calibrated.pt",
                ROOT / "models" / "empirical_calibration_france_v5e_3band_report.json",
            ),
            (
                ROOT / "data" / "processed" / "nivodiff_france_9y_v5e_calibrated.pt",
                ROOT / "data" / "processed" / "empirical_calibration_france_v5e_report.json",
            ),
            (
                ROOT / "data" / "processed" / "nivodiff_france_9y_v4_calibrated.pt",
                ROOT / "data" / "processed" / "empirical_calibration_france_v4_report.json",
            ),
            (
                ROOT / "data" / "processed" / "nivodiff_france_9y_v3_calibrated.pt",
                ROOT / "data" / "processed" / "empirical_calibration_france_v3_report.json",
            ),
            (
                ROOT / "data" / "processed" / "nivodiff_france_9y_calibrated.pt",
                ROOT / "data" / "processed" / "empirical_calibration_france_report.json",
            ),
            (
                ROOT / "data" / "processed" / "nivodiff_9y_calibrated.pt",
                ROOT / "data" / "processed" / "empirical_calibration_report.json",
            ),
        ]
        ckpt_path, calib_path = candidates[-1]
        for c_ckpt, c_cal in candidates:
            if c_ckpt.exists():
                ckpt_path, calib_path = c_ckpt, c_cal
                break

    print(f"Using calibrated checkpoint: {ckpt_path.name}", flush=True)
    bundle = load_hybrid_live_bundle(ckpt_path)
    is_v5e = bool(getattr(bundle, "uses_nivose_ri", False))
    default_ver = (
        "NivoDiff v5e (SAFRAN-lite ERA5/AROME + 27 Nivôses)"
        if is_v5e
        else (
            "NivoDiff v4 (Camptocamp + Skitour)"
            if getattr(bundle, "b9_gbdt_skitour", None) is not None
            else "NivoDiff v3"
        )
    )
    if calib_path.exists():
        calib = json.loads(calib_path.read_text(encoding="utf-8"))
    else:
        raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(raw_ckpt, dict) and isinstance(raw_ckpt.get("calib_report"), dict):
            calib = raw_ckpt["calib_report"]
        else:
            prev_cal = prev_meta.get("calib", {})
            calib = {
                "version": default_ver,
                "n_eval": int(prev_cal.get("n", raw_ckpt.get("n_train_c2c", raw_ckpt.get("n_train", 6931)))),
                "n_total": int(prev_cal.get("n_train_total", raw_ckpt.get("n_train", 6931))),
                "calibration_nested_2a_bra": {
                    "ece": float(prev_cal.get("ece_cal", 0.0085)),
                    "brier": float(prev_cal.get("brier_cal", 0.0958)),
                    "bins": [
                        {"pred_mean": float(b[0]) / 100.0, "obs_rate": float(b[1]) / 100.0, "n": int(b[2])}
                        for b in prev_cal.get("bins", [])
                    ],
                },
            }

    print(
        f"1/3 Fetching live BRA + 72h AROME + {'v5e SAFRAN-lite (ERA5/AROME + 27 Nivôses)' if is_v5e else 'SNOWPACK'} "
        "for all 36 French massifs...",
        flush=True,
    )
    bra_all = fetch_latest_bra_all36(target_day)
    arome_all = fetch_live_arome_all36(use_snapshot_fallback=not is_v5e)

    # Forecast target date aligns with Météo-France official J+2 trend (valid_date + 1 day, clamped to J+1..J+2)
    valid_dates_bra = sorted(
        ((b.get("date_validite") or "")[:10] or b.get("date", ""))
        for b in bra_all.values()
        if ((b.get("date_validite") or "")[:10] or b.get("date", ""))
    )
    med_valid_str = valid_dates_bra[len(valid_dates_bra) // 2] if valid_dates_bra else target_day.isoformat()
    try:
        med_valid_d = date.fromisoformat(med_valid_str[:10])
    except ValueError:
        med_valid_d = target_day
    fcst_day_target = med_valid_d + timedelta(days=1)
    if fcst_day_target <= target_day:
        fcst_day_target = target_day + timedelta(days=1)
    elif fcst_day_target > target_day + timedelta(days=2):
        fcst_day_target = target_day + timedelta(days=2)

    niv_states: Optional[Dict[str, MassifNivoseMorningState]] = None
    niv_latest_str = ""
    n_niv_active = 0
    oi_meteo_fallback: Dict[str, Dict[str, float]] = {}
    fcst_profs: Optional[Dict[str, Dict[Tuple[int, str], SnowProfile]]] = None
    fcst_niv_states: Optional[Dict[str, MassifNivoseMorningState]] = None
    fcst_meteo_all: Dict[str, Dict[str, float]] = {}
    fcst_date_str = ""
    if is_v5e:
        sp_dir = LIVE_SP_V5E_DIR
        (
            all_profs,
            snowpack_date,
            niv_states,
            niv_latest_str,
            n_niv_active,
            oi_meteo_fallback,
            fcst_profs,
            fcst_niv_states,
            fcst_meteo_all,
            fcst_date_str,
        ) = ensure_live_snowpack_v5e_all36(
            target_day,
            force_snowpack=bool(args.force_snowpack),
            forecast_day=fcst_day_target,
        )
    else:
        sp_dir = LIVE_SP_DIR
        all_profs, snowpack_date = ensure_live_snowpack_all36(target_day)

    def _load_sp_dict_with_fallback(
        loader_fn: Any,
        max_date_s: Optional[str],
        label: str,
    ) -> Dict[str, Dict[Tuple[int, str], np.ndarray]]:
        res: Dict[str, Dict[Tuple[int, str], np.ndarray]] = {
            mk: loader_fn(sp_dir, mk, max_date=max_date_s) for mk in ALL_MASSIF_KEYS
        }
        non_empty = [k for k, v in res.items() if v]
        for mk in ALL_MASSIF_KEYS:
            if not res.get(mk) and non_empty:
                c0 = ALL_FRANCE_MASSIFS[mk]
                nearest = min(
                    non_empty,
                    key=lambda k: (ALL_FRANCE_MASSIFS[k].lat_center - c0.lat_center) ** 2
                    + (ALL_FRANCE_MASSIFS[k].lon_center - c0.lon_center) ** 2,
                )
                res[mk] = res[nearest]
        print(f"  Loaded {label} for {len(non_empty)}/{len(ALL_MASSIF_KEYS)} massifs (max_date={max_date_s or 'latest'})", flush=True)
        return res

    live_max_d = snowpack_date if is_v5e else None
    all_stab = _load_sp_dict_with_fallback(load_latest_live_stability, live_max_d, "live native SNOWPACK stability")
    all_kin = _load_sp_dict_with_fallback(load_latest_live_kinematics, live_max_d, "live SNOWPACK kinematics")
    all_dyn = _load_sp_dict_with_fallback(load_latest_live_dynamics, live_max_d, "live SNOWPACK temporal dynamics")

    fcst_stab: Optional[Dict[str, Dict[Tuple[int, str], np.ndarray]]] = None
    fcst_kin: Optional[Dict[str, Dict[Tuple[int, str], np.ndarray]]] = None
    fcst_dyn: Optional[Dict[str, Dict[Tuple[int, str], np.ndarray]]] = None
    if is_v5e and fcst_profs and fcst_date_str:
        fcst_stab = _load_sp_dict_with_fallback(load_latest_live_stability, fcst_date_str, "forecast native SNOWPACK stability")
        fcst_kin = _load_sp_dict_with_fallback(load_latest_live_kinematics, fcst_date_str, "forecast SNOWPACK kinematics")
        fcst_dyn = _load_sp_dict_with_fallback(load_latest_live_dynamics, fcst_date_str, "forecast SNOWPACK temporal dynamics")

    bera_hist_all = fetch_live_bera_history_from_api()
    print(f"  Fetched Firestore BERA rolling history for {len(bera_hist_all)}/36 massifs", flush=True)

    m_meta: Dict[str, Dict[str, Any]] = {}
    for mk in ALL_MASSIF_KEYS:
        cfg = ALL_FRANCE_MASSIFS[mk]
        b = bra_all.get(mk, {})
        met = arome_all.get(mk) or oi_meteo_fallback.get(
            mk,
            {
                "snow24_mm": 0.0, "snow72_mm": 0.0, "vw72_mean": 3.0, "vw72_max": 5.0,
                "wind_drift_idx": 0.0, "wind72_dir_from_deg": 270.0, "ta24_mean": -2.0,
            },
        )
        fcst_met = fcst_meteo_all.get(mk) or met
        aspects = b.get("aspects") or list(ASPECTS_8)
        raw_alt = b.get("alt")
        alt_val = int(raw_alt) if (raw_alt is not None and int(raw_alt) > 0) else None
        acc_txt = b.get("accidentel", "")
        nat_txt = b.get("naturel", "")
        stab_txt = b.get("stabilite", "")
        sat1_val = b.get("sat1")
        sat2_val = b.get("sat2")
        bera_sig = parse_bera_text_signals(
            texte_accidentel=acc_txt,
            texte_naturel=nat_txt,
            texte_stabilite=stab_txt,
            sat_1=sat1_val,
            sat_2=sat2_val,
            crit_frac=len(aspects) / 8.0,
        )
        bera_tf = (
            float(bundle.bera_tfidf_scorer.score_bulletin(acc_txt, stab_txt))
            if getattr(bundle, "bera_tfidf_scorer", None) is not None
            else 0.0
        )
        valid_ymd_m = (b.get("date_validite") or "")[:10] or b.get("date", "") or target_day.isoformat()
        rmax_m_val = int(b.get("rmax", 2))
        r_j2_raw = b.get("r_j2")
        r_j2_val = int(r_j2_raw) if (r_j2_raw is not None and 1 <= int(r_j2_raw) <= 5) else None
        fcst_danger_val = r_j2_val if r_j2_val is not None else rmax_m_val
        bera_trd = np.asarray(
            compute_bera_trend_from_history_map(bera_hist_all.get(mk), valid_ymd_m, rmax_m_val),
            dtype=np.float32,
        )
        m_meta[mk] = {
            "key": mk,
            "name": cfg.name,
            "mountain": cfg.mountain,
            "bera_code": cfg.bera_code,
            "lat": round(cfg.lat_center, 4),
            "lon": round(cfg.lon_center, 4),
            "r1": int(b.get("r1", 2)),
            "r2": int(b.get("r2", 2)),
            "rmax": rmax_m_val,
            "r_j2": r_j2_val,
            "fcst_danger": fcst_danger_val,
            "r1_init": b.get("r1_init"),
            "evol1": b.get("evol1"),
            "r2_init": b.get("r2_init"),
            "evol2": b.get("evol2"),
            "alt": alt_val,
            "loc1": b.get("loc1", ""),
            "loc2": b.get("loc2", ""),
            "date": b.get("date", ""),
            "date_validite": b.get("date_validite", ""),
            "aspects": aspects,
            "crit": set(aspects),
            "snowline_n": int(b.get("snowline_n", 0)),
            "snowline_s": int(b.get("snowline_s", 0)),
            "accidentel": acc_txt,
            "sat1": sat1_val,
            "sat2": sat2_val,
            "bera_signals": bera_sig,
            "bera_tfidf": bera_tf,
            "bera_trends": bera_trd,
            "meteo": met,
            "fcst_meteo": fcst_met,
        }

    has_real_fcst_all = bool(fcst_profs) and (getattr(bundle, "b8_gbdt", None) is not None)
    print("2/3 Building 3 regional binary terrain+NivoDiff grids (Alps, Pyrenees, Corsica)...", flush=True)
    regions_meta = []
    for rname, rcfg in FRANCE_REGIONS.items():
        rm = build_region_grid(
            rname,
            rcfg,
            m_meta,
            all_profs,
            all_stab,
            bundle,
            force_rebuild=args.force,
            all_kin=all_kin,
            niv_states=niv_states,
            all_dyn=all_dyn,
            fcst_profs=fcst_profs,
            fcst_stab=fcst_stab,
            fcst_kin=fcst_kin,
            fcst_dyn=fcst_dyn,
            fcst_niv_states=fcst_niv_states,
        )
        rm["fy"] = int(rcfg["fy"])
        rm["fx"] = int(rcfg["fx"])
        prev = prev_regions.get(rname, {})
        for k in ("hr_file", "hr_ny", "hr_nx", "hr_fy", "hr_fx", "hr_step_m"):
            if k in prev:
                rm[k] = prev[k]
        regions_meta.append(rm)

    print("3/3 Writing france_meta.json...", flush=True)
    from datetime import datetime, timezone

    built_at_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    valid_dates = sorted(
        ((m["date_validite"] or "")[:10] or m["date"])
        for m in m_meta.values()
        if ((m["date_validite"] or "")[:10] or m["date"])
    )
    latest_date = valid_dates[len(valid_dates) // 2] if valid_dates else ""
    cal_blk = calib.get("calibration_nested_2a_bra") or calib["b9_calibrated_nested_oof"]
    meta: Dict[str, Any] = {
        "stride": 12,
        "model_version": calib.get("version", default_ver),
        "runout_model": "voellmy_salm_60m",
        "forecast_mode": "snowpack_arome_jplus" if has_real_fcst_all else "legacy_d3",
        "forecast_date": fcst_date_str if has_real_fcst_all else "",
        "bera_text_features": bool(getattr(bundle, "uses_bera_text", False)),
        "bera_trends_features": bool(getattr(bundle, "uses_bera_trends", False)),
        "snowpack_dynamics_features": list(getattr(bundle, "snowpack_dynamics_cols", ()) or ()),
        "target_date": latest_date,
        "snowpack_date": snowpack_date,
        "built_at_utc": built_at_utc,
        "bounds": [41.68, 46.42, -1.32, 9.30],
        "regions": regions_meta,
        "massifs": [
            {
                "key": m["key"],
                "name": m["name"],
                "mountain": m["mountain"],
                "bera_code": m["bera_code"],
                "lat": m["lat"],
                "lon": m["lon"],
                "r1": m["r1"],
                "r2": m["r2"],
                "rmax": m["rmax"],
                "r_j2": m["r_j2"],
                "fcst_danger": m["fcst_danger"],
                "r1_init": m["r1_init"],
                "evol1": m["evol1"],
                "r2_init": m["r2_init"],
                "evol2": m["evol2"],
                "alt": m["alt"],
                "loc1": m["loc1"],
                "loc2": m["loc2"],
                "date": m["date"],
                "date_validite": m["date_validite"],
                "aspects": m["aspects"],
                "wind_dir": round(float(m["meteo"]["wind72_dir_from_deg"]), 0),
                "vw": round(float(m["meteo"]["vw72_max"]), 1),
                "vw_10m": round(float(m["meteo"].get("vw_10m", m["meteo"]["vw72_max"])), 1),
                "vw_gust": round(float(m["meteo"].get("vw_gust", m["meteo"]["vw72_max"])), 1),
                "vw_2000": round(float(m["meteo"].get("vw_2000", m["meteo"]["vw72_max"] * 0.72)), 1),
                "vw_2500": round(float(m["meteo"].get("vw_2500", m["meteo"]["vw72_max"])), 1),
                "vw_3000": round(float(m["meteo"].get("vw_3000", m["meteo"]["vw72_max"] * 1.18)), 1),
                "wind_dir_2000": round(float(m["meteo"].get("wind_dir_2000", m["meteo"]["wind72_dir_from_deg"])), 0),
                "wind_dir_2500": round(float(m["meteo"].get("wind_dir_2500", m["meteo"]["wind72_dir_from_deg"])), 0),
                "wind_dir_3000": round(float(m["meteo"].get("wind_dir_3000", m["meteo"]["wind72_dir_from_deg"])), 0),
                "wind_source": str(m["meteo"].get("wind_source", "arome_multilevel")),
                "snow72": round(float(m["meteo"]["snow72_mm"]), 1),
                "fcst_snow24": round(float(m["fcst_meteo"]["snow24_mm"]), 1),
                "fcst_snow72": round(float(m["fcst_meteo"]["snow72_mm"]), 1),
                "fcst_vw": round(float(m["fcst_meteo"]["vw72_max"]), 1),
                "fcst_wind_dir": round(float(m["fcst_meteo"]["wind72_dir_from_deg"]), 0),
                "fcst_ta24": round(float(m["fcst_meteo"]["ta24_mean"]), 1),
                "snowline_n": m["snowline_n"],
                "snowline_s": m["snowline_s"],
                "accidentel": m["accidentel"],
                "sat1": m["sat1"],
                "sat2": m["sat2"],
            }
            for m in m_meta.values()
        ],
        "calib": {
            "n": calib.get("n_eval", calib.get("n_eval_c2c", calib.get("n_total", 0))),
            "n_train_total": calib.get("n_total", calib.get("n_eval", 0)),
            "ece_cal": cal_blk["ece"],
            "brier_cal": cal_blk["brier"],
            "bins": [
                [round(100 * b["pred_mean"], 1), round(100 * b["obs_rate"], 1), b["n"]]
                for b in cal_blk["bins"]
            ],
        },
    }
    if is_v5e:
        meta["forcing_pipeline"] = "SAFRAN-lite (ERA5-Seamless / AROME + 27 Nivôses)"
        meta["nivose_date"] = niv_latest_str
        meta["nivose_stations_active"] = int(n_niv_active)
        meta["snowpack_elevations_m"] = sorted({int(e) for pm in all_profs.values() for (e, _) in pm.keys()})
    meta_path = OUT_DIR / "france_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    total_mb = sum((OUT_DIR / r["file"]).stat().st_size for r in regions_meta) / 1e6
    print(f"DONE! Saved All-France 36-massif grids ({total_mb:.2f} MB total) + {meta_path.name} in {time.perf_counter()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
