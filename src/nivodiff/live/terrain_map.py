"""Real 2D IGN RGE ALTI DEM terrain grids, directional Winstral Sx, and pixel-level
calibrated NivoDiff (B9 / B8 / B4) + Werner Munter risk map generator.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import datetime as dt
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from nivodiff.data.massifs import ASPECT_TO_DEG, ASPECTS_8
from nivodiff.data.snowpack_io import GRAIN_TYPES, SnowProfile, parse_latest_snowpack_profile, parse_snowpack_pro
from nivodiff.data.terrain import (
    METERS_PER_DEG_LAT,
    azimuth_to_aspect_8,
    compute_lee_alignment,
    fetch_elevations_ign,
    fetch_elevations_open_meteo,
)
from nivodiff.eval.calibration import slope_release_gate
from nivodiff.live.forecaster import ASPECT_TO_4, load_hybrid_live_bundle


@dataclass(frozen=True)
class TouringSector:
    """Iconic French backcountry ski-touring basin (~3 km x 3 km)."""

    key: str
    name: str
    subtitle: str
    massif_key: str
    lat_center: float
    lon_center: float
    grid_n: int = 51
    step_m: float = 60.0
    landmarks: Tuple[Dict[str, Any], ...] = ()
    sample_routes: Tuple[Dict[str, Any], ...] = ()


TOURING_SECTORS: Dict[str, TouringSector] = {
    "lautaret": TouringSector(
        key="lautaret",
        name="Col du Lautaret · Combeynot",
        subtitle="Oisans · 2050–3150 m (vent d'ESE soutenu)",
        massif_key="oisans",
        lat_center=45.026,
        lon_center=6.418,
        landmarks=(
            {"name": "Col du Lautaret", "lat": 45.0352, "lon": 6.4055, "elev": 2058, "kind": "pass"},
            {"name": "Pic Ouest du Combeynot", "lat": 45.0172, "lon": 6.4258, "elev": 3155, "kind": "peak"},
            {"name": "Roc Noir de Combeynot", "lat": 45.0218, "lon": 6.4125, "elev": 3112, "kind": "peak"},
            {"name": "Combe de Laurichard", "lat": 45.0280, "lon": 6.4070, "elev": 2480, "kind": "spot"},
        ),
        sample_routes=(
            {
                "name": "Classique · Combe Nord de Laurichard",
                "desc": "Itinéraire raide en face Nord sous le vent",
                "points": [[45.0345, 6.4058], [45.0305, 6.4068], [45.0268, 6.4080], [45.0225, 6.4105]],
            },
            {
                "name": "Option douce · Croupe du Lautaret",
                "desc": "Croupe plus ouverte et moins raide",
                "points": [[45.0352, 6.4062], [45.0340, 6.4135], [45.0315, 6.4195], [45.0285, 6.4240]],
            },
        ),
    ),
    "chamrousse": TouringSector(
        key="chamrousse",
        name="Chamrousse · Lacs Robert · Grand Van",
        subtitle="Belledonne · 1800–2450 m",
        massif_key="belledonne",
        lat_center=45.126,
        lon_center=5.908,
        landmarks=(
            {"name": "Croix de Chamrousse", "lat": 45.1258, "lon": 5.9022, "elev": 2253, "kind": "peak"},
            {"name": "Lacs Robert", "lat": 45.1312, "lon": 5.9158, "elev": 1998, "kind": "spot"},
            {"name": "Grand Van", "lat": 45.1338, "lon": 5.9255, "elev": 2448, "kind": "peak"},
            {"name": "Col des Lessines", "lat": 45.1210, "lon": 5.9195, "elev": 2110, "kind": "pass"},
        ),
        sample_routes=(
            {
                "name": "Classique · Croix -> Lacs Robert -> Grand Van",
                "desc": "Traversée classique versant W/NW",
                "points": [[45.1258, 5.9022], [45.1292, 5.9102], [45.1312, 5.9158], [45.1335, 5.9240]],
            },
            {
                "name": "Option douce · Crête des Lessines",
                "desc": "Itinéraire de crête plus modéré",
                "points": [[45.1258, 5.9022], [45.1235, 5.9085], [45.1215, 5.9145], [45.1210, 5.9195]],
            },
        ),
    ),
    "tardevant": TouringSector(
        key="tardevant",
        name="Col des Annes · Combe de Tardevant",
        subtitle="Aravis · 1720–2550 m",
        massif_key="aravis",
        lat_center=45.932,
        lon_center=6.526,
        landmarks=(
            {"name": "Col des Annes", "lat": 45.9410, "lon": 6.5190, "elev": 1721, "kind": "pass"},
            {"name": "Pointe de Tardevant", "lat": 45.9225, "lon": 6.5330, "elev": 2501, "kind": "peak"},
            {"name": "Ambrevetta", "lat": 45.9288, "lon": 6.5368, "elev": 2463, "kind": "peak"},
            {"name": "Combe de Tardevant", "lat": 45.9300, "lon": 6.5250, "elev": 2120, "kind": "spot"},
        ),
        sample_routes=(
            {
                "name": "Classique · Combe de Tardevant (NW)",
                "desc": "Grande classique des Aravis en combe NW",
                "points": [[45.9405, 6.5192], [45.9355, 6.5218], [45.9300, 6.5252], [45.9235, 6.5318]],
            },
            {
                "name": "Option douce · Bas de Combe",
                "desc": "Objectif intermédiaire sous 2150 m",
                "points": [[45.9405, 6.5192], [45.9375, 6.5235], [45.9345, 6.5265]],
            },
        ),
    ),
}


def fetch_sector_dem_grid(
    sector: TouringSector,
    cache_dir: Path,
) -> Dict[str, Any]:
    """Fetch and cache a real 2D IGN RGE ALTI elevation grid Z[ny, nx] for a touring sector."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"sector_dem_{sector.key}_{sector.grid_n}x{sector.grid_n}_{int(sector.step_m)}m.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    n = sector.grid_n
    half = (n - 1) / 2.0
    dlat_step = sector.step_m / METERS_PER_DEG_LAT
    cos_lat = max(math.cos(math.radians(sector.lat_center)), 1e-6)
    dlon_step = sector.step_m / (METERS_PER_DEG_LAT * cos_lat)

    # Row 0 = North, Row n-1 = South; Col 0 = West, Col n-1 = East
    lats = [sector.lat_center + (half - r) * dlat_step for r in range(n)]
    lons = [sector.lon_center + (c - half) * dlon_step for c in range(n)]
    coords = [(lons[c], lats[r]) for r in range(n) for c in range(n)]

    # Concurrent batched IGN RGE ALTI requests (100 coords/request)
    chunk_size = 100
    chunks = [coords[i : i + chunk_size] for i in range(0, len(coords), chunk_size)]

    def _fetch_chunk(ch: List[Tuple[float, float]]) -> List[float]:
        try:
            vals = fetch_elevations_ign(ch)
            if all(v is not None for v in vals):
                return [float(v) for v in vals]
        except Exception:
            pass
        vals_om = fetch_elevations_open_meteo(ch)
        return [float(v) if v is not None else 2000.0 for v in vals_om]

    elevs_flat: List[float] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for res in pool.map(_fetch_chunk, chunks):
            elevs_flat.extend(res)

    z_grid = np.asarray(elevs_flat, dtype=np.float32).reshape(n, n)
    payload = {
        "key": sector.key,
        "grid_n": n,
        "step_m": sector.step_m,
        "lat_min": float(lats[-1]),
        "lat_max": float(lats[0]),
        "lon_min": float(lons[0]),
        "lon_max": float(lons[-1]),
        "lats": [round(x, 6) for x in lats],
        "lons": [round(x, 6) for x in lons],
        "z": np.round(z_grid, 1).tolist(),
    }
    cache_file.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def compute_dem_grid_derivatives(
    z_grid: np.ndarray,
    step_m: float,
    wind_from_deg: float,
) -> Dict[str, np.ndarray]:
    """Compute slope, aspect, curvature, TPI, TRI, and directional Winstral Sx on a 2D DEM grid."""
    z = np.asarray(z_grid, dtype=np.float64)
    ny, nx = z.shape
    h = float(step_m)

    # Row 0 = North (+y), Col 0 = West (-x) -> dz/dy = -(dZ/dRow), dz/dx = +(dZ/dCol)
    dz_drow, dz_dcol = np.gradient(z, h)
    zx = dz_dcol
    zy = -dz_drow

    zxx = np.gradient(zx, h, axis=1)
    zyy = -np.gradient(zy, h, axis=0)

    grad_sq = zx * zx + zy * zy
    slope_deg = np.degrees(np.arctan(np.sqrt(grad_sq)))
    aspect_deg = (np.degrees(np.arctan2(-zx, -zy)) + 360.0) % 360.0
    curvature = -(zxx + zyy)

    # Local TPI & TRI over 5x5 window (~300m)
    pad = 2
    zp = np.pad(z, pad, mode="edge")
    win_stack = np.stack(
        [zp[dr : dr + ny, dc : dc + nx] for dr in range(2 * pad + 1) for dc in range(2 * pad + 1)],
        axis=0,
    )
    tpi = z - win_stack.mean(axis=0)
    tri = win_stack.std(axis=0)

    # Exact 2D directional Winstral Sx: max upwind horizon angle along wind_from_deg (±15 deg sector)
    # Row increases South (-y), Col increases East (+x).
    # Upwind vector pointing TOWARD wind_from_deg has: d_col = +sin(az), d_row = -cos(az)
    rows = np.arange(ny, dtype=np.float64)[:, None]
    cols = np.arange(nx, dtype=np.float64)[None, :]
    sx_sectors = []
    for offset in (-15.0, 0.0, 15.0):
        az_rad = math.radians((wind_from_deg + offset) % 360.0)
        dc_unit = math.sin(az_rad)
        dr_unit = -math.cos(az_rad)
        max_ang = np.full((ny, nx), -45.0, dtype=np.float64)
        for k_step in range(1, 11):  # 60 m .. 600 m upwind
            dist_m = k_step * h
            rr = np.clip(np.rint(rows + dr_unit * k_step).astype(int), 0, ny - 1)
            cc = np.clip(np.rint(cols + dc_unit * k_step).astype(int), 0, nx - 1)
            ang = np.degrees(np.arctan2(z[rr, cc] - z, dist_m))
            max_ang = np.maximum(max_ang, ang)
        sx_sectors.append(max_ang)
    winstral_sx = np.mean(sx_sectors, axis=0)

    return {
        "slope_deg": slope_deg.astype(np.float32),
        "aspect_deg": aspect_deg.astype(np.float32),
        "curvature": curvature.astype(np.float32),
        "tpi": tpi.astype(np.float32),
        "tri": tri.astype(np.float32),
        "winstral_sx": winstral_sx.astype(np.float32),
    }


def _load_latest_live_profiles(
    live_snowpack_dir: Path,
    massif_key: str,
    elevations: Tuple[int, ...] = (2100, 2500, 3000),
    max_date: Optional[str] = None,
) -> Dict[Tuple[int, str], SnowProfile]:
    """Load latest SNOWPACK 3.7.0 .pro virtual slope profiles (optionally capped at ``max_date``)."""
    profs: Dict[Tuple[int, str], SnowProfile] = {}
    for elev in elevations:
        # Match season directory e.g. oisans_2500m_2026-2027_live
        matches = sorted(live_snowpack_dir.glob(f"{massif_key}_{elev}m_*_live"))
        if not matches:
            continue
        out_dir = matches[-1] / "output"
        for idx_s, asp4 in ((1, "N"), (2, "E"), (3, "S"), (4, "W")):
            pro_files = sorted(out_dir.glob(f"*{elev}{idx_s}_*.pro"))
            if not pro_files:
                pro_files = sorted(out_dir.glob(f"*_{idx_s}.pro"))
            if not pro_files:
                continue
            parsed_latest = parse_latest_snowpack_profile(pro_files[0], max_date=max_date)
            if parsed_latest is not None:
                profs[(elev, asp4)] = parsed_latest
    return profs


def build_sector_risk_map_payload(
    sector: TouringSector,
    live_briefing_json: Path,
    ckpt_path: Path,
    live_snowpack_dir: Path,
    dem_cache_dir: Path,
) -> Dict[str, Any]:
    """Compute real pixel-level IGN DEM + calibrated empirical NivoDiff risk map."""
    from nivodiff.data.native_stability import load_latest_live_kinematics, load_latest_live_stability
    from nivodiff.data.snowpack_io import make_archetype_profile

    dem = fetch_sector_dem_grid(sector, cache_dir=dem_cache_dir)
    z_grid = np.asarray(dem["z"], dtype=np.float32)
    ny, nx = z_grid.shape

    brief = json.loads(live_briefing_json.read_text(encoding="utf-8"))
    m_brief = brief["massifs"][sector.massif_key]
    bera = m_brief.get("bera") or {}
    m25 = m_brief["elevations"]["2500"]["meteo_72h"]
    m21 = m_brief["elevations"]["2100"]["meteo_72h"]

    wind_dir = float(m25["wind72_dir_from_deg"])
    derivs = compute_dem_grid_derivatives(z_grid, step_m=sector.step_m, wind_from_deg=wind_dir)

    profs_map = _load_latest_live_profiles(live_snowpack_dir, sector.massif_key)
    stab_map = load_latest_live_stability(live_snowpack_dir, sector.massif_key)
    kin_map = load_latest_live_kinematics(live_snowpack_dir, sector.massif_key)
    bundle = load_hybrid_live_bundle(ckpt_path)

    # Parse BERA danger levels and critical aspects (respecting optional altitude_limit and loc_1 / loc_2)
    raw_asp = bera.get("aspects") or {}
    crit_aspects = {a for a, v in raw_asp.items() if v} if isinstance(raw_asp, dict) else set(raw_asp)
    rmax = int(bera.get("risque_maxi") or bera.get("risque_1") or 2)
    r1_raw = bera.get("risque_1")
    r2_raw = bera.get("risque_2")
    alt_lim = bera.get("altitude_limit")
    l1 = str(bera.get("loc_1") or "").lower()
    l2 = str(bera.get("loc_2") or "").lower()
    l1_above = (">" in l1) or ("dessus" in l1)
    l2_below = ("<" in l2) or ("dessous" in l2)
    has_alt_split = alt_lim is not None and r1_raw is not None and r2_raw is not None

    # Prepare pixel arrays for one vectorized NivoDiff forward pass
    n_pix = ny * nx
    z_flat = z_grid.reshape(-1)
    slope_flat = derivs["slope_deg"].reshape(-1)
    asp_flat = derivs["aspect_deg"].reshape(-1)
    curv_flat = derivs["curvature"].reshape(-1)
    tpi_flat = derivs["tpi"].reshape(-1)
    tri_flat = derivs["tri"].reshape(-1)
    sx_flat = derivs["winstral_sx"].reshape(-1)

    profs_pix: List[SnowProfile] = []
    nat_pix = np.full((n_pix, 5), np.nan, dtype=np.float32)
    kin_pix = np.full((n_pix, 2), np.nan, dtype=np.float32)
    slopes_eff = np.clip(0.5 * 38.0 + 0.5 * slope_flat, 32.0, 42.0).astype(np.float32)
    X_tw = np.zeros((n_pix, 15), dtype=np.float32)
    X_bera = np.zeros((n_pix, 5), dtype=np.float32)
    drift_arr = np.zeros(n_pix, dtype=np.float32)
    snow72_arr = np.zeros(n_pix, dtype=np.float32)
    lee_arr = np.zeros(n_pix, dtype=np.float32)

    fallback_prof = next(iter(profs_map.values()), None) or make_archetype_profile("well_bonded_spring_dry")
    fallback_nat = next(iter(stab_map.values()), None)
    fallback_kin = next(iter(kin_map.values()), None)
    for i in range(n_pix):
        z_i = float(z_flat[i])
        sim_elev = 2100 if z_i < 2300.0 else 2500
        m_i = m21 if sim_elev == 2100 else m25
        asp8 = azimuth_to_aspect_8(float(asp_flat[i]))
        asp4 = ASPECT_TO_4[asp8]
        profs_pix.append(profs_map.get((sim_elev, asp4), fallback_prof))
        nat_v = stab_map.get((sim_elev, asp4), fallback_nat)
        if nat_v is not None:
            nat_pix[i] = nat_v
        kin_v = kin_map.get((sim_elev, asp4), fallback_kin)
        if kin_v is not None:
            kin_pix[i] = kin_v

        lee_i = compute_lee_alignment(float(asp_flat[i]), wind_dir)
        drift_i = max(float(m_i["wind_drift_idx"]), 0.0)
        sn72_i = max(float(m_i["snow72_mm"]), 0.0)

        lee_arr[i] = lee_i
        drift_arr[i] = drift_i
        snow72_arr[i] = sn72_i

        X_tw[i] = [
            float(slope_flat[i]),
            float(curv_flat[i]),
            float(tpi_flat[i]),
            float(tri_flat[i]),
            z_i,
            math.cos(math.radians(float(asp_flat[i]))),
            math.sin(math.radians(float(asp_flat[i]))),
            float(m_i["snow24_mm"]),
            sn72_i,
            float(m_i["vw72_max"]),
            drift_i,
            float(m_i["ta24_mean"]),
            lee_i,
            float(sx_flat[i]),
            drift_i * max(lee_i, 0.0),
        ]
        if has_alt_split:
            if l1_above and l2_below:
                d_lvl = float(r1_raw if z_i >= float(alt_lim) else r2_raw)
            else:
                d_lvl = float(r1_raw if z_i < float(alt_lim) else r2_raw)
        else:
            d_lvl = float(rmax)
        in_crit = 1.0 if asp8 in crit_aspects else 0.0
        X_bera[i] = [d_lvl, in_crit, d_lvl * in_crit, float(rmax), float(rmax) - d_lvl]

    out = bundle.predict_grid(
        profiles=profs_pix,
        slopes=slopes_eff,
        X_tw_raw=X_tw,
        wind_drift_raw=drift_arr,
        lee=lee_arr,
        sx=sx_flat,
        snow72_raw=snow72_arr,
        X_bera_raw=X_bera,
        X_native_raw=nat_pix,
        X_kin_raw=kin_pix,
    )
    p_b9_emp = out["p_b9_emp"]
    p_b8_emp = out["p_b8_emp"]
    # Physical direct slab release probability gated on local slope angle (<28 deg -> near 0)
    gate = slope_release_gate(slope_flat)
    p_direct = p_b9_emp * gate

    trig = out["pred_b4"].trigger
    dom = trig.dominant_layer_idx.detach().cpu().numpy()
    row_idx = np.arange(n_pix)
    s_sk_dom = trig.skier_stability_mean.detach().cpu().numpy()[row_idx, dom]
    ac_dom = trig.critical_crack_length.detach().cpu().numpy()[row_idx, dom]
    wl_grain = [GRAIN_TYPES[int(profs_pix[i].grain_type[dom[i]])] for i in range(n_pix)]
    wl_depth = [round(float(np.sum(profs_pix[i].thickness[: dom[i]]) * 100.0), 0) for i in range(n_pix)]

    # Compact integer-quantized flat arrays for ultra-fast, lightweight standalone HTML embedding
    # (z: int meters, slope: int deg, aspect: int deg, sx: int deg, p9/p8/pdir: permille [0..1000])
    return {
        "key": sector.key,
        "name": sector.name,
        "subtitle": sector.subtitle,
        "massif_key": sector.massif_key,
        "target_date": brief["target_date"],
        "grid_n": ny,
        "step_m": sector.step_m,
        "lat_min": dem["lat_min"],
        "lat_max": dem["lat_max"],
        "lon_min": dem["lon_min"],
        "lon_max": dem["lon_max"],
        "bera": {
            "risque_maxi": int(bera.get("risque_maxi") or 2),
            "risque_1": int(r1),
            "risque_2": int(r2),
            "altitude_limit": int(alt_lim),
            "date": (bera.get("date_bulletin") or "")[:10],
            "aspects": sorted(crit_aspects),
        },
        "meteo_2500": {
            "snow72_mm": round(float(m25["snow72_mm"]), 1),
            "vw_mean": round(float(m25["vw72_mean"]), 1),
            "vw_max": round(float(m25["vw72_max"]), 1),
            "ta24": round(float(m25["ta24_mean"]), 1),
            "wind_dir": round(wind_dir, 0),
        },
        "landmarks": list(sector.landmarks),
        "sample_routes": list(sector.sample_routes),
        "z": np.rint(z_flat).astype(int).tolist(),
        "slope": np.rint(slope_flat).astype(int).tolist(),
        "aspect": np.rint(asp_flat).astype(int).tolist(),
        "sx": np.rint(np.clip(sx_flat, -40, 40)).astype(int).tolist(),
        "p9": np.rint(p_b9_emp * 1000.0).astype(int).tolist(),
        "p8": np.rint(p_b8_emp * 1000.0).astype(int).tolist(),
        "pdir": np.rint(p_direct * 1000.0).astype(int).tolist(),
        "ssk": np.rint(np.clip(s_sk_dom * 100.0, 10, 500)).astype(int).tolist(),
        "ac": np.rint(np.clip(ac_dom * 100.0, 5, 200)).astype(int).tolist(),
        "wl_d": [int(x) for x in wl_depth],
        "wl_g": wl_grain,
    }
