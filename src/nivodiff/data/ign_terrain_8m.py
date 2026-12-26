"""High-resolution (~8 m) IGN RGE ALTI / LiDAR HD multi-scale avalanche terrain descriptors.

Downloads native EPSG:4326 WGS84G level-13 BIL float32 meta-tiles (512x512 inner pixels + 3-px halo,
identical grid geometry to `webapp/ign_dem.js`) and computes strictly local, range-invariant terrain
descriptors tailored for dry-slab avalanche initiation, wind loading, and terrain traps:

  - `ign_slope_8m`:        Horn 3x3 local slope at ~8 m pitch [deg]
  - `ign_curv_prof_8m`:    Profile curvature on ~24 m smoothed baseline [100 m^-1]
                           (+ = convex rollover / rupture de pente; - = concave foot of slope)
  - `ign_curv_plan_8m`:    Plan (cross-slope) curvature on ~24 m smoothed baseline [100 m^-1]
                           (- = convergent couloir/gully; + = divergent ridge/croupe)
  - `ign_tpi_25m`:         Micro-topographic Position Index (radius ~25 m) [m]
  - `ign_tpi_80m`:         Slope-scale Topographic Position Index (radius ~80 m) [m]
  - `ign_slope_std_25m`:   Local slope roughness (std of 8 m slope in ~25 m radius, orthogonal to mean slope) [deg]
  - `ign_slope_max_30m`:   Maximum steepness within ~30 m radius [deg]
  - `ign_sx_8m`:           High-res IGN 8 m Winstral Sx wind-shelter index (upwind 16..200 m) [deg]
  - `ign_trap_score`:      Geometric terrain-trap confinement score [0..1] (concave couloir/bowl + steep walls)

Designed for zero train/serve skew across:
  1. Historical 9-winter C2C + Skitour training/CV and future Data-Avalanche exact fracture points,
  2. Live regional grid generation, and
  3. Exact mathematical parity with `webapp/ign_dem.js` on Cloud Run.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

EARTH_M_PER_DEG = 111319.49079327358
META_Z = 12
META_NY = 1 << META_Z        # 4096
META_NX = 1 << (META_Z + 1)  # 8192
SPAN_DEG = 180.0 / META_NY
META_SIZE = 512
STEP_DEG = SPAN_DEG / META_SIZE
OUT_PAD = 2
OUT_SIZE = META_SIZE + 2 * OUT_PAD  # 516
RAW_PAD = OUT_PAD + 1               # 3
RAW_SIZE = META_SIZE + 2 * RAW_PAD  # 518

IGN_WMS_BASE = (
    "https://data.geopf.fr/wms-r/wms?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap"
    "&LAYERS=ELEVATION.ELEVATIONGRIDCOVERAGE.HIGHRES&STYLES=&CRS=EPSG:4326"
    f"&WIDTH={RAW_SIZE}&HEIGHT={RAW_SIZE}&FORMAT=image/x-bil;bits=32"
)

IGN_TERRAIN_8M_ALL_COLS: Tuple[str, ...] = (
    "ign_slope_8m",
    "ign_curv_prof_8m",
    "ign_curv_plan_8m",
    "ign_tpi_25m",
    "ign_tpi_80m",
    "ign_slope_std_25m",
    "ign_slope_max_30m",
    "ign_sx_8m",
    "ign_trap_score",
)

# Strictly local micro-relief derivatives (independent of wind direction, precomputable per meta-tile)
IGN_TERRAIN_STATIC_COLS: Tuple[str, ...] = (
    "ign_slope_8m",
    "ign_curv_prof_8m",
    "ign_curv_plan_8m",
    "ign_tpi_25m",
    "ign_tpi_80m",
    "ign_slope_std_25m",
    "ign_slope_max_30m",
    "ign_trap_score",
)


def lat_lon_to_meta_key(lat: float, lon: float) -> Tuple[int, int]:
    my = max(0, min(META_NY - 1, int(math.floor((90.0 - float(lat)) / SPAN_DEG))))
    mx = max(0, min(META_NX - 1, int(math.floor((float(lon) + 180.0) / SPAN_DEG))))
    return mx, my


def meta_tile_bbox_deg(mx: int, my: int) -> Tuple[float, float, float, float]:
    lat_max = 90.0 - my * SPAN_DEG
    lat_min = lat_max - SPAN_DEG
    lon_min = -180.0 + mx * SPAN_DEG
    lon_max = lon_min + SPAN_DEG
    return lat_min, lat_max, lon_min, lon_max


def build_ign_wms_url(mx: int, my: int) -> str:
    lat_min, lat_max, lon_min, lon_max = meta_tile_bbox_deg(mx, my)
    pad_deg = RAW_PAD * STEP_DEG
    return (
        f"{IGN_WMS_BASE}&BBOX="
        f"{lat_min - pad_deg:.10f},{lon_min - pad_deg:.10f},"
        f"{lat_max + pad_deg:.10f},{lon_max + pad_deg:.10f}"
    )


def _box_mean_2d(arr: np.ndarray, radius: int) -> np.ndarray:
    """Fast O(N) NaN-aware 2D box mean via summed-area table (identical to sliding window)."""
    h, w = arr.shape
    valid = np.isfinite(arr)
    vals = np.where(valid, arr, 0.0).astype(np.float64)
    cnts = valid.astype(np.float64)

    # Integral images with 1-pixel zero border
    iv = np.zeros((h + 1, w + 1), dtype=np.float64)
    ic = np.zeros((h + 1, w + 1), dtype=np.float64)
    iv[1:, 1:] = np.cumsum(np.cumsum(vals, axis=0), axis=1)
    ic[1:, 1:] = np.cumsum(np.cumsum(cnts, axis=0), axis=1)

    r0 = np.clip(np.arange(h) - radius, 0, h)
    r1 = np.clip(np.arange(h) + radius + 1, 0, h)
    c0 = np.clip(np.arange(w) - radius, 0, w)
    c1 = np.clip(np.arange(w) + radius + 1, 0, w)

    s_val = iv[r1[:, None], c1[None, :]] - iv[r0[:, None], c1[None, :]] - iv[r1[:, None], c0[None, :]] + iv[r0[:, None], c0[None, :]]
    s_cnt = ic[r1[:, None], c1[None, :]] - ic[r0[:, None], c1[None, :]] - ic[r1[:, None], c0[None, :]] + ic[r0[:, None], c0[None, :]]
    out = np.full((h, w), np.nan, dtype=np.float32)
    ok = s_cnt > 0.5
    out[ok] = (s_val[ok] / s_cnt[ok]).astype(np.float32)
    return out


def _box_max_2d(arr: np.ndarray, radius: int) -> np.ndarray:
    """Fast separable 2D sliding max ignoring NaNs."""
    from scipy.ndimage import maximum_filter

    fill = np.where(np.isfinite(arr), arr, -1e9).astype(np.float32)
    m = maximum_filter(fill, size=2 * radius + 1, mode="nearest")
    return np.where(m > -1e8, m, np.nan).astype(np.float32)


def compute_terrain_trap_score(
    curv_plan: np.ndarray,
    curv_prof: np.ndarray,
    tpi_25m: np.ndarray,
    tpi_80m: np.ndarray,
    slope_max_30m: np.ndarray,
) -> np.ndarray:
    """Purely geometric terrain-trap confinement score in [0, 1].

    High values identify narrow gullies, concave bowls, couloir funnels, and abrupt concave
    transitions bordered by avalanche-steep slopes (>= 28 deg).
    """
    # Convergent cross-slope confinement (negative plan curvature)
    gully = np.clip(-curv_plan / 1.5, 0.0, 1.0)
    # Local hollow / ravine incision at 25 m and 80 m scales
    hollow_25 = np.clip(-tpi_25m / 4.0, 0.0, 1.0)
    hollow_80 = np.clip(-tpi_80m / 12.0, 0.0, 1.0)
    # Concave slope transition / compression trap (negative profile curvature)
    concave_prof = np.clip(-curv_prof / 1.5, 0.0, 1.0)
    # Require steep walls nearby (>= 28 deg within 30 m) so flat valley meadows score 0
    wall_gate = np.clip((slope_max_30m - 26.0) / 10.0, 0.0, 1.0)
    raw = 0.40 * gully + 0.25 * hollow_25 + 0.20 * hollow_80 + 0.15 * concave_prof
    return np.clip(raw * wall_gate, 0.0, 1.0).astype(np.float32)


@dataclass
class IgnMetaTileFields:
    """Precomputed high-res (~8 m) topographic grids on a single IGN meta-tile (518x518 raw grid)."""

    mx: int
    my: int
    lat_max: float
    lon_min: float
    dy_m: float
    dx_m: float
    elev: np.ndarray          # (518, 518) float32 (NaN = nodata)
    slope: np.ndarray         # (518, 518) float32 [deg]
    aspect: np.ndarray        # (518, 518) float32 [deg]
    curv_prof: np.ndarray     # (518, 518) float32 [100 m^-1] (+ convex rollover)
    curv_plan: np.ndarray     # (518, 518) float32 [100 m^-1] (- convergent couloir)
    tpi_25m: np.ndarray       # (518, 518) float32 [m]
    tpi_80m: np.ndarray       # (518, 518) float32 [m]
    slope_std_25m: np.ndarray # (518, 518) float32 [deg]
    slope_max_30m: np.ndarray # (518, 518) float32 [deg]
    trap_score: np.ndarray    # (518, 518) float32 [0..1]


def compute_fields_from_bil(raw_bytes: bytes, mx: int, my: int) -> Optional[IgnMetaTileFields]:
    """Compute all IGN ~8 m topographic fields from a raw 518x518 float32 BIL buffer."""
    expected = RAW_SIZE * RAW_SIZE * 4
    if not raw_bytes or len(raw_bytes) != expected:
        return None
    z_raw = np.frombuffer(raw_bytes, dtype="<f4").reshape(RAW_SIZE, RAW_SIZE).copy()
    valid = np.isfinite(z_raw) & (z_raw > -500.0) & (z_raw < 6000.0)
    if int(valid.sum()) < 100:
        return None
    z = np.where(valid, z_raw, np.nan).astype(np.float32)

    lat_min, lat_max, lon_min, _ = meta_tile_bbox_deg(mx, my)
    lat_mid = 0.5 * (lat_min + lat_max)
    dy_m = float(STEP_DEG * EARTH_M_PER_DEG)
    dx_m = float(dy_m * math.cos(math.radians(lat_mid)))

    # 1) Horn 3x3 slope & aspect (exact match with webapp/ign_dem.js)
    zp = np.pad(z, 1, mode="edge")
    a, b, d = zp[:-2, :-2], zp[:-2, 1:-1], zp[:-2, 2:]
    e, f, g = zp[1:-1, :-2], zp[1:-1, 1:-1], zp[1:-1, 2:]
    h, i, j = zp[2:, :-2], zp[2:, 1:-1], zp[2:, 2:]
    zx = ((d + 2.0 * g + j) - (a + 2.0 * e + h)) / (8.0 * dx_m)
    zy = ((a + 2.0 * b + d) - (h + 2.0 * i + j)) / (8.0 * dy_m)
    slope = np.degrees(np.arctan(np.hypot(zx, zy))).astype(np.float32)
    aspect = (np.degrees(np.arctan2(-zx, -zy)) % 360.0).astype(np.float32)

    # 2) Profile & plan curvature on 3x3 box-smoothed (~24 m) surface (rejects 8 m boulder noise)
    z_sm = _box_mean_2d(z, radius=1)
    zs = np.pad(z_sm, 2, mode="edge")
    # 2-pixel central differences (span ~38 m N-S, ~27 m E-W) -> clean slope-rollover / couloir scale
    hx = 2.0 * dx_m
    hy = 2.0 * dy_m
    zc = zs[2:-2, 2:-2]
    ze = zs[2:-2, 4:]
    zw = zs[2:-2, :-4]
    zn = zs[:-4, 2:-2]
    zs_s = zs[4:, 2:-2]
    zne = zs[:-4, 4:]
    znw = zs[:-4, :-4]
    zse = zs[4:, 4:]
    zsw = zs[4:, :-4]

    fx = (ze - zw) / (2.0 * hx)
    fy = (zn - zs_s) / (2.0 * hy)
    fxx = (ze - 2.0 * zc + zw) / (hx * hx)
    fyy = (zn - 2.0 * zc + zs_s) / (hy * hy)
    # Note: +y is North (decreasing row index), so z_ne = (+x,+y), z_sw = (-x,-y)
    fxy = (zne - znw - zse + zsw) / (4.0 * hx * hy)

    p = fx * fx + fy * fy
    p_safe = np.where(p > 1e-6, p, 1.0)
    c_prof_raw = -100.0 * (fxx * fx * fx + 2.0 * fxy * fx * fy + fyy * fy * fy) / (p_safe * np.power(1.0 + p_safe, 1.5))
    c_plan_raw = -100.0 * (fxx * fy * fy - 2.0 * fxy * fx * fy + fyy * fx * fx) / (p_safe * np.sqrt(1.0 + p_safe))
    curv_prof = np.where(p > 1e-6, np.clip(c_prof_raw, -4.0, 4.0), 0.0).astype(np.float32)
    curv_plan = np.where(p > 1e-6, np.clip(c_plan_raw, -4.0, 4.0), 0.0).astype(np.float32)

    # 3) Multi-scale TPI: micro (~25 m = r=3) & slope-scale (~80 m = r=10)
    tpi_25m = np.clip(z - _box_mean_2d(z, radius=3), -20.0, 20.0).astype(np.float32)
    tpi_80m = np.clip(z - _box_mean_2d(z, radius=10), -50.0, 50.0).astype(np.float32)

    # 4) De-trended local slope roughness (std of 8 m slope in 7x7 window) & 30 m max steepness
    sl_mean = _box_mean_2d(slope, radius=3)
    sl_sq = _box_mean_2d(slope * slope, radius=3)
    slope_std_25m = np.sqrt(np.maximum(0.0, sl_sq - sl_mean * sl_mean)).astype(np.float32)
    slope_max_30m = _box_max_2d(slope, radius=4)

    # 5) Pure geometric terrain-trap confinement score
    trap_score = compute_terrain_trap_score(curv_plan, curv_prof, tpi_25m, tpi_80m, slope_max_30m)

    return IgnMetaTileFields(
        mx=mx,
        my=my,
        lat_max=lat_max,
        lon_min=lon_min,
        dy_m=dy_m,
        dx_m=dx_m,
        elev=z,
        slope=slope,
        aspect=aspect,
        curv_prof=curv_prof,
        curv_plan=curv_plan,
        tpi_25m=tpi_25m,
        tpi_80m=tpi_80m,
        slope_std_25m=slope_std_25m,
        slope_max_30m=slope_max_30m,
        trap_score=trap_score,
    )


def compute_winstral_sx_at_pixel(
    elev: np.ndarray,
    r: float,
    c: float,
    dy_m: float,
    dx_m: float,
    wind_from_deg: float,
    dmax_m: float = 200.0,
) -> float:
    """High-res IGN ~8 m Winstral Sx wind-shelter angle [deg] at floating-point pixel `(r, c)`.

    Positive = sheltered / wind-loading pocket (lee of micro-ridge or cornice);
    Negative = exposed / wind-scoured crest.
    """
    h, w = elev.shape
    r0 = int(round(r))
    c0 = int(round(c))
    if r0 < 0 or r0 >= h or c0 < 0 or c0 >= w:
        return 0.0
    z0 = float(elev[r0, c0])
    if not math.isfinite(z0):
        return 0.0

    # Average maximum upwind horizon angle over 3 rays (wind_dir - 15, wind_dir, wind_dir + 15)
    ray_maxes: List[float] = []
    step_m = 8.0
    n_steps = max(2, int(dmax_m / step_m))
    for d_ang in (-15.0, 0.0, 15.0):
        az = math.radians((float(wind_from_deg) + d_ang) % 360.0)
        # Wind-from azimuth: 0=N (-row), 90=E (+col), 180=S (+row), 270=W (-col)
        dr_per_m = -math.cos(az) / dy_m
        dc_per_m = math.sin(az) / dx_m
        max_ang = -45.0
        any_ok = False
        for k in range(2, n_steps + 1):
            dist = k * step_m
            rr = int(round(r + dr_per_m * dist))
            cc = int(round(c + dc_per_m * dist))
            if rr < 0 or rr >= h or cc < 0 or cc >= w:
                break
            zk = float(elev[rr, cc])
            if not math.isfinite(zk):
                continue
            ang = math.degrees(math.atan2(zk - z0, dist))
            if ang > max_ang:
                max_ang = ang
            any_ok = True
        if any_ok:
            ray_maxes.append(max_ang)
    if not ray_maxes:
        return 0.0
    return float(max(-35.0, min(45.0, sum(ray_maxes) / len(ray_maxes))))


def sample_point_from_fields(
    fields: IgnMetaTileFields,
    lat: float,
    lon: float,
    wind_from_deg: float = 270.0,
) -> Optional[np.ndarray]:
    """Sample the 9-element `IGN_TERRAIN_8M_ALL_COLS` vector at exact `(lat, lon)`."""
    mr = (fields.lat_max - float(lat)) / STEP_DEG - 0.5
    mc = (float(lon) - fields.lon_min) / STEP_DEG - 0.5
    r = mr + RAW_PAD
    c = mc + RAW_PAD
    r0 = int(round(r))
    c0 = int(round(c))
    if r0 < 0 or r0 >= RAW_SIZE or c0 < 0 or c0 >= RAW_SIZE:
        return None
    if not math.isfinite(float(fields.elev[r0, c0])):
        return None

    sx8 = compute_winstral_sx_at_pixel(fields.elev, r, c, fields.dy_m, fields.dx_m, wind_from_deg)
    vec = np.array(
        [
            fields.slope[r0, c0],
            fields.curv_prof[r0, c0],
            fields.curv_plan[r0, c0],
            fields.tpi_25m[r0, c0],
            fields.tpi_80m[r0, c0],
            fields.slope_std_25m[r0, c0],
            fields.slope_max_30m[r0, c0],
            sx8,
            fields.trap_score[r0, c0],
        ],
        dtype=np.float32,
    )
    return np.where(np.isfinite(vec), vec, np.nan).astype(np.float32)


def _make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": "NivoDiff-Research/1.0 (+https://nivodiff.cloud.run)"})
    retry = Retry(
        total=3,
        connect=3,
        read=3,
        status=3,
        status_forcelist=(429, 500, 502, 503, 504),
        backoff_factor=0.5,
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
    s.mount("https://", adapter)
    return s


def extract_ign_8m_for_points(
    lats: Sequence[float],
    lons: Sequence[float],
    wind_dirs: Optional[Sequence[float]] = None,
    tile_cache_dir: Optional[Path] = None,
    max_workers: int = 8,
) -> np.ndarray:
    """Batch-extract `(N, 9)` IGN ~8 m topographic features grouped by meta-tile.

    Optional `tile_cache_dir` caches compressed `.npz` or raw `.bil` tiles only if desired;
    when omitted, tiles are streamed in-memory per meta-tile and discarded immediately after
    sampling all points inside that tile (minimal disk & RAM footprint).
    """
    n = len(lats)
    out = np.full((n, len(IGN_TERRAIN_8M_ALL_COLS)), np.nan, dtype=np.float32)
    if n == 0:
        return out

    wdirs = wind_dirs if wind_dirs is not None else [270.0] * n
    by_tile: Dict[Tuple[int, int], List[int]] = {}
    for i in range(n):
        la, lo = float(lats[i]), float(lons[i])
        if not (math.isfinite(la) and math.isfinite(lo)):
            continue
        if la < 40.5 or la > 47.5 or lo < -2.5 or lo > 10.5:
            continue
        by_tile.setdefault(lat_lon_to_meta_key(la, lo), []).append(i)

    if tile_cache_dir is not None:
        tile_cache_dir.mkdir(parents=True, exist_ok=True)

    sess = _make_session()

    def _process_tile(item: Tuple[Tuple[int, int], List[int]]) -> List[Tuple[int, np.ndarray]]:
        (mx, my), idxs = item
        raw_bytes: Optional[bytes] = None
        cpath = (tile_cache_dir / f"ign_{mx}_{my}.bil") if tile_cache_dir is not None else None
        if cpath is not None and cpath.exists() and cpath.stat().st_size == RAW_SIZE * RAW_SIZE * 4:
            raw_bytes = cpath.read_bytes()
        else:
            try:
                r = sess.get(build_ign_wms_url(mx, my), timeout=20.0)
                if r.ok and len(r.content) == RAW_SIZE * RAW_SIZE * 4:
                    raw_bytes = r.content
                    if cpath is not None:
                        cpath.write_bytes(raw_bytes)
            except Exception:
                return []
        if not raw_bytes:
            return []
        fields = compute_fields_from_bil(raw_bytes, mx, my)
        if fields is None:
            return []
        res: List[Tuple[int, np.ndarray]] = []
        for idx in idxs:
            wd = float(wdirs[idx]) if math.isfinite(float(wdirs[idx])) else 270.0
            vec = sample_point_from_fields(fields, float(lats[idx]), float(lons[idx]), wind_from_deg=wd)
            if vec is not None:
                res.append((idx, vec))
        return res

    items = list(by_tile.items())
    if max_workers > 1 and len(items) > 4:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            for batch_res in ex.map(_process_tile, items):
                for idx, vec in batch_res:
                    out[idx] = vec
    else:
        for item in items:
            for idx, vec in _process_tile(item):
                out[idx] = vec
    return out
