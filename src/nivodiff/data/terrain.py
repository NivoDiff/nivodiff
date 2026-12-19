"""Real DEM terrain derivatives (elevation, slope, aspect, curvature) via IGN RGE ALTI.

Uses a 5-point finite-difference stencil (center + ±30 m N/S/E/W) batched against
the French IGN Géoplateforme RGE ALTI Open API (``ign_rge_alti_wld``), with
graceful fallback to the Open-Meteo Elevation API for border points outside
French RGE ALTI coverage (e.g., Italian/Swiss flanks of Mont-Blanc).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from nivodiff.data.massifs import ASPECTS_8

IGN_ALTI_URL = "https://data.geopf.fr/altimetrie/1.0/calcul/alti/rest/elevation.json"
IGN_DEFAULT_RESOURCE = "ign_rge_alti_wld"
OPEN_METEO_ELEV_URL = "https://api.open-meteo.com/v1/elevation"
USER_AGENT = "nivodiff-open-research/0.1"

METERS_PER_DEG_LAT = 111_320.0
MIN_VALID_ELEV_M = -500.0
MAX_VALID_ELEV_M = 6000.0


def _make_retry_session(retries: int = 4, backoff_factor: float = 0.6) -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    retry = Retry(
        total=retries,
        connect=retries,
        read=retries,
        status=retries,
        status_forcelist=(429, 500, 502, 503, 504),
        backoff_factor=backoff_factor,
        allowed_methods=("GET", "POST"),
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=12, pool_maxsize=12)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _is_valid_elev(val: Any) -> bool:
    if val is None:
        return False
    try:
        z = float(val)
    except (TypeError, ValueError):
        return False
    return math.isfinite(z) and (MIN_VALID_ELEV_M <= z <= MAX_VALID_ELEV_M)


def azimuth_to_aspect_8(azimuth_deg: float) -> str:
    """Convert aspect azimuth in degrees clockwise from North into 8-sector compass label."""
    idx = int(((azimuth_deg % 360.0) + 22.5) // 45.0) % 8
    return ASPECTS_8[idx]


def stencil_coordinates(lon: float, lat: float, step_m: float = 30.0) -> List[Tuple[float, float]]:
    """Return 5-point stencil coordinates [(center), (N), (S), (E), (W)] around (lon, lat)."""
    dlat = step_m / METERS_PER_DEG_LAT
    cos_lat = max(math.cos(math.radians(lat)), 1e-6)
    dlon = step_m / (METERS_PER_DEG_LAT * cos_lat)
    return [
        (lon, lat),
        (lon, lat + dlat),
        (lon, lat - dlat),
        (lon + dlon, lat),
        (lon - dlon, lat),
    ]


@dataclass(frozen=True)
class TerrainFeatures:
    """Local terrain derivatives computed from a 5-point DEM stencil."""

    dem_elevation_m: Optional[float]
    dem_slope_deg: Optional[float]
    dem_aspect_deg: Optional[float]
    dem_aspect_8: Optional[str]
    dem_curvature: Optional[float]
    dem_profile_curvature: Optional[float]
    dem_plan_curvature: Optional[float]
    dem_source: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dem_elevation_m": self.dem_elevation_m,
            "dem_slope_deg": self.dem_slope_deg,
            "dem_aspect_deg": self.dem_aspect_deg,
            "dem_aspect_8": self.dem_aspect_8,
            "dem_curvature": self.dem_curvature,
            "dem_profile_curvature": self.dem_profile_curvature,
            "dem_plan_curvature": self.dem_plan_curvature,
            "dem_source": self.dem_source,
        }


EMPTY_TERRAIN = TerrainFeatures(
    dem_elevation_m=None,
    dem_slope_deg=None,
    dem_aspect_deg=None,
    dem_aspect_8=None,
    dem_curvature=None,
    dem_profile_curvature=None,
    dem_plan_curvature=None,
    dem_source=None,
)


def compute_stencil_terrain(
    z_c: float,
    z_n: float,
    z_s: float,
    z_e: float,
    z_w: float,
    step_m: float = 30.0,
    source: str = "ign_rge_alti",
) -> TerrainFeatures:
    """Compute slope, aspect, and curvature from a 5-point elevation stencil.

    Sign conventions:
    - ``dem_slope_deg`` in [0, 90) degrees.
    - ``dem_aspect_deg`` in [0, 360) degrees clockwise from North (steepest descent direction:
      0° = N, 90° = E, 180° = S, 270° = W).
    - ``dem_curvature`` = ``-(z_xx + z_yy)`` in m⁻¹ (positive = convex crest/roll,
      negative = concave bowl/gully).
    - ``dem_profile_curvature`` and ``dem_plan_curvature`` follow the same positive-convex
      convention (in m⁻¹), computed from the 5-point stencil (z_xy = 0).
    """
    h = float(step_m)
    zx = (z_e - z_w) / (2.0 * h)
    zy = (z_n - z_s) / (2.0 * h)
    zxx = (z_e - 2.0 * z_c + z_w) / (h * h)
    zyy = (z_n - 2.0 * z_c + z_s) / (h * h)

    p = zx * zx + zy * zy
    slope_deg = math.degrees(math.atan(math.sqrt(p)))

    if p > 1e-12:
        # Steepest descent vector is (-zx, -zy); azimuth clockwise from North (+y) is atan2(dx, dy)
        aspect_deg = (math.degrees(math.atan2(-zx, -zy)) + 360.0) % 360.0
        aspect_8 = azimuth_to_aspect_8(aspect_deg)
        profile_curv = -(zxx * zx * zx + zyy * zy * zy) / (p * math.pow(1.0 + p, 1.5))
        plan_curv = -(zxx * zy * zy + zyy * zx * zx) / (p * math.sqrt(1.0 + p))
    else:
        aspect_deg = 0.0
        aspect_8 = "N"
        profile_curv = 0.0
        plan_curv = 0.0

    laplacian_curv = -(zxx + zyy)

    return TerrainFeatures(
        dem_elevation_m=round(float(z_c), 2),
        dem_slope_deg=round(float(slope_deg), 3),
        dem_aspect_deg=round(float(aspect_deg), 2),
        dem_aspect_8=aspect_8,
        dem_curvature=float(laplacian_curv),
        dem_profile_curvature=float(profile_curv),
        dem_plan_curvature=float(plan_curv),
        dem_source=source,
    )


def fetch_elevations_ign(
    coords: Sequence[Tuple[float, float]],
    resource: str = IGN_DEFAULT_RESOURCE,
    timeout: float = 25.0,
    session: Optional[requests.Session] = None,
) -> List[Optional[float]]:
    """Query French IGN Géoplateforme RGE ALTI API for a batch of (lon, lat) pairs."""
    if not coords:
        return []
    sess = session or _make_retry_session()
    lon_str = "|".join(f"{lon:.6f}" for lon, _ in coords)
    lat_str = "|".join(f"{lat:.6f}" for _, lat in coords)
    payload = {
        "lon": lon_str,
        "lat": lat_str,
        "resource": resource,
        "delimiter": "|",
        "zonly": "true",
    }
    resp = sess.post(IGN_ALTI_URL, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    elevs = data.get("elevations", [])
    if len(elevs) != len(coords):
        raise ValueError(f"IGN returned {len(elevs)} elevations for {len(coords)} coordinates")
    return [float(z) if _is_valid_elev(z) else None for z in elevs]


def fetch_elevations_open_meteo(
    coords: Sequence[Tuple[float, float]],
    timeout: float = 25.0,
    session: Optional[requests.Session] = None,
) -> List[Optional[float]]:
    """Fallback elevation query via Open-Meteo Elevation API (max 100 coords per request)."""
    if not coords:
        return []
    sess = session or _make_retry_session()
    lat_str = ",".join(f"{lat:.6f}" for _, lat in coords)
    lon_str = ",".join(f"{lon:.6f}" for lon, _ in coords)
    resp = sess.get(
        OPEN_METEO_ELEV_URL,
        params={"latitude": lat_str, "longitude": lon_str},
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    elevs = data.get("elevation", [])
    if len(elevs) != len(coords):
        raise ValueError(f"Open-Meteo returned {len(elevs)} elevations for {len(coords)} coordinates")
    return [float(z) if _is_valid_elev(z) else None for z in elevs]


def _coord_key(lon: float, lat: float, step_m: float) -> str:
    return f"{lon:.5f},{lat:.5f},{step_m:.1f}"


def fetch_terrain_batch(
    points: Sequence[Tuple[float, float]],
    step_m: float = 30.0,
    ign_batch_points: int = 20,
    sleep_s: float = 0.05,
    cache_path: Optional[Path] = None,
    use_open_meteo_fallback: bool = True,
) -> Dict[str, TerrainFeatures]:
    """Fetch 5-point DEM terrain features for unique (lon, lat) points with disk caching.

    ``ign_batch_points=20`` sends 100 stencil coordinates per IGN POST request.
    """
    cache: Dict[str, Dict[str, Any]] = {}
    if cache_path is not None and cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    results: Dict[str, TerrainFeatures] = {}
    missing: List[Tuple[str, float, float]] = []
    seen_keys: set[str] = set()

    for lon, lat in points:
        if lon is None or lat is None or not (math.isfinite(lon) and math.isfinite(lat)):
            continue
        key = _coord_key(lon, lat, step_m)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        cached = cache.get(key)
        if cached is not None and cached.get("dem_elevation_m") is not None:
            results[key] = TerrainFeatures(**cached)
        else:
            missing.append((key, float(lon), float(lat)))

    if not missing:
        return results

    sess = _make_retry_session()
    fallback_needed: List[Tuple[str, float, float]] = []

    # 1. Primary pass: IGN Géoplateforme RGE ALTI
    for start in range(0, len(missing), ign_batch_points):
        chunk = missing[start : start + ign_batch_points]
        flat_coords: List[Tuple[float, float]] = []
        for _, lon, lat in chunk:
            flat_coords.extend(stencil_coordinates(lon, lat, step_m=step_m))
        try:
            elevs = fetch_elevations_ign(flat_coords, session=sess)
        except Exception:
            fallback_needed.extend(chunk)
            continue

        for idx, (key, lon, lat) in enumerate(chunk):
            z5 = elevs[5 * idx : 5 * idx + 5]
            if all(z is not None for z in z5):
                tf = compute_stencil_terrain(
                    z5[0], z5[1], z5[2], z5[3], z5[4], step_m=step_m, source="ign_rge_alti"
                )
                results[key] = tf
                cache[key] = tf.to_dict()
            else:
                fallback_needed.append((key, lon, lat))

        if sleep_s > 0:
            time.sleep(sleep_s)

    # 2. Fallback pass: Open-Meteo Elevation API (max 100 coords = 20 stencil points per GET)
    if use_open_meteo_fallback and fallback_needed:
        om_batch_points = 18  # 90 coords per GET (<100 limit)
        for start in range(0, len(fallback_needed), om_batch_points):
            chunk = fallback_needed[start : start + om_batch_points]
            flat_coords = []
            for _, lon, lat in chunk:
                flat_coords.extend(stencil_coordinates(lon, lat, step_m=step_m))
            try:
                elevs = fetch_elevations_open_meteo(flat_coords, session=sess)
            except Exception:
                continue

            for idx, (key, lon, lat) in enumerate(chunk):
                z5 = elevs[5 * idx : 5 * idx + 5]
                if all(z is not None for z in z5):
                    tf = compute_stencil_terrain(
                        z5[0], z5[1], z5[2], z5[3], z5[4], step_m=step_m, source="open_meteo"
                    )
                    results[key] = tf
                    cache[key] = tf.to_dict()

            if sleep_s > 0:
                time.sleep(sleep_s)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")

    return results


def enrich_dataframe_with_terrain(
    df: pd.DataFrame,
    lon_col: str = "lon",
    lat_col: str = "lat",
    step_m: float = 30.0,
    cache_path: Optional[Path] = None,
    ign_batch_points: int = 20,
    sleep_s: float = 0.05,
) -> pd.DataFrame:
    """Enrich a DataFrame containing (lon, lat) columns with real DEM terrain features."""
    out = df.copy()
    if out.empty:
        for col in EMPTY_TERRAIN.to_dict():
            out[col] = pd.Series(dtype="object")
        return out

    valid_points: List[Tuple[float, float]] = []
    for lon, lat in zip(out[lon_col], out[lat_col]):
        if pd.notna(lon) and pd.notna(lat):
            valid_points.append((float(lon), float(lat)))

    lookup = fetch_terrain_batch(
        valid_points,
        step_m=step_m,
        ign_batch_points=ign_batch_points,
        sleep_s=sleep_s,
        cache_path=cache_path,
    )

    records: List[Dict[str, Any]] = []
    for lon, lat in zip(out[lon_col], out[lat_col]):
        if pd.notna(lon) and pd.notna(lat):
            key = _coord_key(float(lon), float(lat), step_m)
            tf = lookup.get(key, EMPTY_TERRAIN)
        else:
            tf = EMPTY_TERRAIN
        records.append(tf.to_dict())

    terr_df = pd.DataFrame(records, index=out.index)
    for col in terr_df.columns:
        out[col] = terr_df[col]
    return out


# ---------------------------------------------------------------------------
# Winstral Sx Wind-Shelter Index & Directional Lee-Slope Alignment
# ---------------------------------------------------------------------------

HORIZON_AZIMUTHS_8: Tuple[float, ...] = (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)
HORIZON_RADII_M: Tuple[float, ...] = (100.0, 300.0)


def horizon_ring_coordinates(
    lon: float,
    lat: float,
    radii_m: Sequence[float] = HORIZON_RADII_M,
) -> List[Tuple[float, float]]:
    """Return 1 + 8*len(radii_m) coordinates: center followed by 8 compass azimuths at each radius."""
    cos_lat = max(math.cos(math.radians(lat)), 1e-6)
    coords: List[Tuple[float, float]] = [(lon, lat)]
    for r in radii_m:
        for az_deg in HORIZON_AZIMUTHS_8:
            az = math.radians(az_deg)
            dlat = (r * math.cos(az)) / METERS_PER_DEG_LAT
            dlon = (r * math.sin(az)) / (METERS_PER_DEG_LAT * cos_lat)
            coords.append((lon + dlon, lat + dlat))
    return coords


def compute_horizon_ring_features(
    elevations: Sequence[float],
    radii_m: Sequence[float] = HORIZON_RADII_M,
    source: str = "ign_rge_alti",
) -> Dict[str, Any]:
    """Compute 8-direction upwind horizon angles (deg), TPI (m), and TRI (m) from ring elevations.

    Positive horizon angle H_j > 0 means higher terrain sits in direction j (sheltered if wind
    blows from direction j). Negative H_j < 0 means terrain drops off (exposed ridge/crest).
    """
    n_expected = 1 + 8 * len(radii_m)
    if len(elevations) != n_expected:
        raise ValueError(f"Expected {n_expected} elevations, got {len(elevations)}")

    z_c = float(elevations[0])
    ring_vals = np.asarray(elevations[1:], dtype=np.float64).reshape(len(radii_m), 8)
    angles_deg = np.empty((len(radii_m), 8), dtype=np.float64)
    for ri, r in enumerate(radii_m):
        angles_deg[ri, :] = np.degrees(np.arctan2(ring_vals[ri, :] - z_c, float(r)))

    # Winstral Sx per direction is the maximum elevation angle along the search vector
    horizons = np.max(angles_deg, axis=0)
    diffs = ring_vals - z_c
    tpi_m = float(-np.mean(diffs))  # positive = summit/ridge above surroundings; negative = bowl/gully
    tri_m = float(np.std(diffs))

    rec: Dict[str, Any] = {
        "dem_tpi_m": round(tpi_m, 2),
        "dem_tri_m": round(tri_m, 2),
        "horizon_source": source,
    }
    for asp, ang in zip(ASPECTS_8, horizons):
        rec[f"horizon_{asp}"] = round(float(ang), 3)
    return rec


def compute_winstral_sx(
    horizons_8: Sequence[float],
    wind_from_deg: float,
) -> float:
    """Compute Winstral Sx (deg) along upwind azimuth ``wind_from_deg`` by 3-sector weighted interpolation.

    Follows Winstral et al. (2002): averages the upwind horizon over a ~60 deg upwind window
    centered on ``wind_from_deg``. Positive Sx = wind-sheltered / leeward deposition zone;
    negative Sx = wind-exposed / scoured ridge.
    """
    h = np.asarray(horizons_8, dtype=np.float64)
    if len(h) != 8 or not np.all(np.isfinite(h)):
        return 0.0
    az = float(wind_from_deg) % 360.0
    # Smooth each of the 8 compass sectors over a symmetric ~60 deg upwind window first,
    # then linearly interpolate so Sx(az) is continuous and C^0-smooth across all 45 deg boundaries.
    h_smooth = 0.6 * h + 0.2 * np.roll(h, 1) + 0.2 * np.roll(h, -1)
    f_idx = az / 45.0
    i0 = int(math.floor(f_idx)) % 8
    i1 = (i0 + 1) % 8
    frac = f_idx - math.floor(f_idx)
    return float((1.0 - frac) * h_smooth[i0] + frac * h_smooth[i1])


def compute_lee_alignment(aspect_deg: float, wind_from_deg: float) -> float:
    """Directional leeward alignment in [-1, +1] between slope aspect and wind-from direction.

    Wind blowing *from* ``wind_from_deg`` deposits snow on leeward slopes facing
    ``wind_from_deg + 180 deg``:
      +1.0 = pure leeward slope (maximum wind-slab loading)
       0.0 = cross-loaded slope
      -1.0 = pure windward slope (wind scouring / erosion)
    """
    diff_rad = math.radians(float(aspect_deg) - float(wind_from_deg))
    return float(-math.cos(diff_rad))


def fetch_horizon_ring_batch(
    points: Sequence[Tuple[float, float]],
    radii_m: Sequence[float] = HORIZON_RADII_M,
    ign_batch_points: int = 12,
    sleep_s: float = 0.02,
    cache_path: Optional[Path] = None,
    use_open_meteo_fallback: bool = True,
    max_workers: int = 6,
) -> Dict[str, Dict[str, Any]]:
    """Fetch 8-direction topographic horizon rings (Winstral Sx base) with disk caching."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    cache: Dict[str, Dict[str, Any]] = {}
    if cache_path is not None and cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    pts_per_site = 1 + 8 * len(radii_m)
    radii_tag = "-".join(str(int(r)) for r in radii_m)

    def _hkey(lon: float, lat: float) -> str:
        return f"{lon:.5f},{lat:.5f},{radii_tag}"

    results: Dict[str, Dict[str, Any]] = {}
    missing: List[Tuple[str, float, float]] = []
    seen: set[str] = set()

    for lon, lat in points:
        if lon is None or lat is None or not (math.isfinite(lon) and math.isfinite(lat)):
            continue
        k = _hkey(lon, lat)
        if k in seen:
            continue
        seen.add(k)
        cached = cache.get(k)
        if cached is not None and cached.get("horizon_N") is not None:
            results[k] = cached
        else:
            missing.append((k, float(lon), float(lat)))

    if not missing:
        return results

    chunks = [missing[s : s + ign_batch_points] for s in range(0, len(missing), ign_batch_points)]
    fallback_needed: List[Tuple[str, float, float]] = []

    def _query_ign_chunk(chunk: List[Tuple[str, float, float]]):
        sess = _make_retry_session()
        flat: List[Tuple[float, float]] = []
        for _, lon, lat in chunk:
            flat.extend(horizon_ring_coordinates(lon, lat, radii_m=radii_m))
        try:
            elevs = fetch_elevations_ign(flat, session=sess)
            if sleep_s > 0:
                time.sleep(sleep_s)
            return chunk, elevs
        except Exception:
            return chunk, None

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futs = [pool.submit(_query_ign_chunk, ch) for ch in chunks]
        done_cnt = 0
        for fut in as_completed(futs):
            chunk, elevs = fut.result()
            done_cnt += 1
            if elevs is None:
                fallback_needed.extend(chunk)
            else:
                for idx, (k, lon, lat) in enumerate(chunk):
                    z_ring = elevs[pts_per_site * idx : pts_per_site * (idx + 1)]
                    if all(z is not None for z in z_ring):
                        rec = compute_horizon_ring_features(z_ring, radii_m=radii_m, source="ign_rge_alti")
                        results[k] = rec
                        cache[k] = rec
                    else:
                        fallback_needed.append((k, lon, lat))
            if cache_path is not None and done_cnt % 30 == 0:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")

    if use_open_meteo_fallback and fallback_needed:
        sess = _make_retry_session()
        om_batch_points = max(1, 95 // pts_per_site)
        for start in range(0, len(fallback_needed), om_batch_points):
            chunk = fallback_needed[start : start + om_batch_points]
            flat = []
            for _, lon, lat in chunk:
                flat.extend(horizon_ring_coordinates(lon, lat, radii_m=radii_m))
            try:
                elevs = fetch_elevations_open_meteo(flat, session=sess)
            except Exception:
                continue

            for idx, (k, lon, lat) in enumerate(chunk):
                z_ring = elevs[pts_per_site * idx : pts_per_site * (idx + 1)]
                if all(z is not None for z in z_ring):
                    rec = compute_horizon_ring_features(z_ring, radii_m=radii_m, source="open_meteo")
                    results[k] = rec
                    cache[k] = rec
            if sleep_s > 0:
                time.sleep(sleep_s)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")

    return results


def enrich_dataframe_with_horizons(
    df: pd.DataFrame,
    lon_col: str = "lon",
    lat_col: str = "lat",
    radii_m: Sequence[float] = HORIZON_RADII_M,
    cache_path: Optional[Path] = None,
    ign_batch_points: int = 8,
    sleep_s: float = 0.04,
) -> pd.DataFrame:
    """Enrich a DataFrame with 8-direction horizon angles, TPI, and TRI for Winstral Sx computation."""
    out = df.copy()
    radii_tag = "-".join(str(int(r)) for r in radii_m)
    cols = [f"horizon_{a}" for a in ASPECTS_8] + ["dem_tpi_m", "dem_tri_m", "horizon_source"]
    if out.empty:
        for c in cols:
            out[c] = pd.Series(dtype="object")
        return out

    valid_points = [
        (float(lon), float(lat))
        for lon, lat in zip(out[lon_col], out[lat_col])
        if pd.notna(lon) and pd.notna(lat)
    ]
    lookup = fetch_horizon_ring_batch(
        valid_points,
        radii_m=radii_m,
        ign_batch_points=ign_batch_points,
        sleep_s=sleep_s,
        cache_path=cache_path,
    )
    empty_rec = {c: None for c in cols}
    records = []
    for lon, lat in zip(out[lon_col], out[lat_col]):
        if pd.notna(lon) and pd.notna(lat):
            k = f"{float(lon):.5f},{float(lat):.5f},{radii_tag}"
            records.append(lookup.get(k, empty_rec))
        else:
            records.append(empty_rec)

    h_df = pd.DataFrame(records, index=out.index)
    for c in cols:
        out[c] = h_df[c]
    return out


def compute_runout_alpha_grid(
    z_mean: np.ndarray,
    z_max: np.ndarray,
    sl_max: np.ndarray,
    aspect_deg: np.ndarray,
    forest_frac: np.ndarray,
    step_y_m: float,
    step_x_m: float,
    *,
    max_dist_m: float = 1250.0,
    azimuth_step_deg: int = 15,
    start_slope_min_deg: float = 35.0,
    start_elev_min_m: float = 1200.0,
    start_forest_max: float = 0.45,
    min_dz_m: float = 70.0,
    min_facing_cos: float = 0.65,
    max_drop_m: float = 15.0,
) -> np.ndarray:
    """Compute ridge-blocked, aspect-aligned overhead avalanche runout angle alpha (deg).

    Marches outward from every target cell along uniform azimuths (default 24 rays every 15°)
    up to ``max_dist_m`` using contiguous 2D NumPy slice indexing. A ray is permanently blocked
    as soon as it leaves the grid or drops more than ``max_drop_m`` below the highest elevation
    encountered so far along the ray (preventing runout cones from jumping across ridges,
    counter-slopes, or opposite valley walls, while still allowing convex roll-overs).

    A cell along an unblocked ray qualifies as a starting zone when:
      - ``sl_max >= start_slope_min_deg`` (default 35°)
      - ``z_max >= start_elev_min_m`` (default 1200 m)
      - ``forest_frac < start_forest_max`` (default 0.45)
      - ``z_max - z_mean(target) >= min_dz_m`` (default 70 m)
      - ``cos(aspect_start - downslope_azimuth) >= min_facing_cos`` (default 0.65, ~±49°)

    Returns ``float32`` array of shape ``z_mean.shape`` storing max alpha in degrees.
    """
    z_m = np.asarray(z_mean, dtype=np.float32)
    z_hi = np.asarray(z_max, dtype=np.float32)
    ny, nx = z_m.shape
    is_start = (
        (np.asarray(sl_max, dtype=np.float32) >= start_slope_min_deg)
        & (z_hi >= start_elev_min_m)
        & (np.asarray(forest_frac, dtype=np.float32) < start_forest_max)
    )
    asp_rad = np.deg2rad(np.asarray(aspect_deg, dtype=np.float32))
    asp_sin = np.sin(asp_rad)
    asp_cos = np.cos(asp_rad)

    mean_step = 0.5 * (float(step_y_m) + float(step_x_m))
    max_k = max(5, int(math.ceil(float(max_dist_m) / max(mean_step, 1.0))))
    runout_alpha = np.zeros((ny, nx), dtype=np.float32)

    for az_deg in range(0, 360, int(azimuth_step_deg)):
        az = math.radians(az_deg)
        dc_u = math.sin(az)
        dr_u = -math.cos(az)  # row 0 is North
        down_az = math.radians((az_deg + 180.0) % 360.0)
        ds = math.sin(down_az)
        dc = math.cos(down_az)

        max_z_seen = z_m.copy()
        blocked = np.zeros((ny, nx), dtype=bool)
        seen_offsets: set[tuple[int, int]] = set()

        for k in range(1, max_k + 1):
            dr = int(round(dr_u * k))
            dc_i = int(round(dc_u * k))
            if (dr == 0 and dc_i == 0) or (dr, dc_i) in seen_offsets:
                continue
            seen_offsets.add((dr, dc_i))

            dist_m = math.hypot(dr * float(step_y_m), dc_i * float(step_x_m))
            if dist_m > float(max_dist_m) + 0.5 * mean_step:
                break
            if abs(dr) >= ny or abs(dc_i) >= nx:
                break

            # Target slice (t_*) and upstream source slice (s_*)
            if dr >= 0:
                tr = slice(0, ny - dr)
                sr = slice(dr, ny)
                oob_r = slice(ny - dr, ny)
            else:
                tr = slice(-dr, ny)
                sr = slice(0, ny + dr)
                oob_r = slice(0, -dr)

            if dc_i >= 0:
                tc = slice(0, nx - dc_i)
                sc = slice(dc_i, nx)
                oob_c = slice(nx - dc_i, nx)
            else:
                tc = slice(-dc_i, nx)
                sc = slice(0, nx + dc_i)
                oob_c = slice(0, -dc_i)

            # Mark cells whose ray stepped outside the grid
            if dr != 0:
                blocked[oob_r, :] = True
            if dc_i != 0:
                blocked[:, oob_c] = True

            cur_z = z_m[sr, sc]
            mz = max_z_seen[tr, tc]
            blk = blocked[tr, tc]

            # Block if terrain drops behind an intervening ridge or into a valley
            blk |= cur_z < (mz - float(max_drop_m))
            blocked[tr, tc] = blk

            dz = z_hi[sr, sc] - z_m[tr, tc]
            facing = asp_sin[sr, sc] * ds + asp_cos[sr, sc] * dc
            valid_up = (~blk) & is_start[sr, sc] & (dz >= float(min_dz_m)) & (facing >= float(min_facing_cos))
            if np.any(valid_up):
                ang = np.degrees(np.arctan2(dz, max(dist_m, 1.0))).astype(np.float32)
                out_view = runout_alpha[tr, tc]
                out_view[valid_up] = np.maximum(out_view[valid_up], ang[valid_up])

            # Advance highest crest encountered along each unblocked ray
            np.maximum(mz, cur_z, out=mz)

    return runout_alpha

