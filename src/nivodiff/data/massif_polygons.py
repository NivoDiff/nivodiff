"""Official EAWS / Météo-France 36-massif polygon assignment and rasterization.

Loads ``FR_micro-regions.geojson`` (35 French massifs) and ``AD_micro-regions.geojson``
(Andorra BRA ID 71) to provide:
  - Exact point-in-polygon massif assignment for Camptocamp ski-touring outings
  - Fast rasterio polygon rasterization onto regional elevation grids for the web app
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from matplotlib.path import Path as MplPath
from rasterio.features import rasterize
from rasterio.transform import from_bounds

from nivodiff.data.massifs import ALL_FRANCE_MASSIFS

REPO_ROOT = Path(__file__).resolve().parents[3]
TERRAIN_DIR = REPO_ROOT / "data" / "raw" / "terrain"
BUNDLED_POLYGONS_DIR = Path(__file__).resolve().parent / "polygons"
FR_GEOJSON = (
    TERRAIN_DIR / "FR_micro-regions.geojson"
    if (TERRAIN_DIR / "FR_micro-regions.geojson").exists()
    else BUNDLED_POLYGONS_DIR / "FR_micro-regions.geojson"
)
AD_GEOJSON = (
    TERRAIN_DIR / "AD_micro-regions.geojson"
    if (TERRAIN_DIR / "AD_micro-regions.geojson").exists()
    else BUNDLED_POLYGONS_DIR / "AD_micro-regions.geojson"
)

BERA_ID_TO_KEY: Dict[int, str] = {cfg.bera_code: cfg.key for cfg in ALL_FRANCE_MASSIFS.values()}


def load_massif_geometries(era: str = "current") -> Dict[str, List[Dict]]:
    """Return mapping ``massif_key -> list of GeoJSON geometry dicts`` for all 36 massifs.

    ``era="current"`` selects the active polygons (``end_date is None``, 2026+);
    ``era="historical"`` selects the 2016–2025 boundaries (``end_date == '2026-11-01'``).
    """
    geoms: Dict[str, List[Dict]] = {}
    gj_fr = json.loads(FR_GEOJSON.read_text(encoding="utf-8"))
    for feat in gj_fr["features"]:
        props = feat.get("properties") or {}
        fid = str(props.get("id") or "")
        if not fid.startswith("FR-"):
            continue
        is_current = props.get("end_date") is None
        if era == "current" and not is_current:
            continue
        if era == "historical" and is_current:
            continue
        mid = int(fid.split("-")[1])
        mkey = BERA_ID_TO_KEY.get(mid)
        if mkey:
            geoms.setdefault(mkey, []).append(feat["geometry"])

    if AD_GEOJSON.exists():
        gj_ad = json.loads(AD_GEOJSON.read_text(encoding="utf-8"))
        for feat in gj_ad["features"]:
            geoms.setdefault("andorre", []).append(feat["geometry"])

    return geoms


def _extract_polygon_rings(geom: Dict) -> List[Tuple[np.ndarray, List[np.ndarray]]]:
    """Return list of (exterior_xy, [hole_xy, ...]) arrays for a Polygon or MultiPolygon."""
    gtype = geom.get("type")
    coords = geom.get("coordinates") or []
    polys = [coords] if gtype == "Polygon" else (coords if gtype == "MultiPolygon" else [])
    out: List[Tuple[np.ndarray, List[np.ndarray]]] = []
    for poly in polys:
        if not poly:
            continue
        ext = np.asarray(poly[0], dtype=np.float64)[:, :2]
        holes = [np.asarray(h, dtype=np.float64)[:, :2] for h in poly[1:]]
        out.append((ext, holes))
    return out


def assign_massif_points(
    lons: np.ndarray,
    lats: np.ndarray,
    era: str = "historical",
    max_fallback_km: float = 15.0,
) -> List[Optional[str]]:
    """Assign each (lon, lat) point to its exact Météo-France BRA massif key.

    Points strictly inside an official massif polygon get that massif directly.
    Border-ridge points just outside French borders (e.g., Italian/Swiss Mont-Blanc
    or Spanish Pyrenees) fall back to the nearest massif polygon vertex within
    ``max_fallback_km``; points farther away return ``None``.
    """
    lons_a = np.asarray(lons, dtype=np.float64)
    lats_a = np.asarray(lats, dtype=np.float64)
    n = len(lons_a)
    assigned: List[Optional[str]] = [None] * n
    if n == 0:
        return assigned

    pts = np.column_stack([lons_a, lats_a])
    valid_mask = np.isfinite(lons_a) & np.isfinite(lats_a)
    geoms = load_massif_geometries(era=era)

    # Pre-extract exterior/hole paths and bounding boxes
    poly_entries: List[Tuple[str, float, float, float, float, MplPath, List[MplPath], np.ndarray]] = []
    for mkey, glist in geoms.items():
        for g in glist:
            for ext, holes in _extract_polygon_rings(g):
                x0, y0 = float(ext[:, 0].min()), float(ext[:, 1].min())
                x1, y1 = float(ext[:, 0].max()), float(ext[:, 1].max())
                poly_entries.append(
                    (mkey, x0, y0, x1, y1, MplPath(ext), [MplPath(h) for h in holes], ext)
                )

    unmatched = np.flatnonzero(valid_mask)
    for mkey, x0, y0, x1, y1, ext_path, hole_paths, _ in poly_entries:
        if len(unmatched) == 0:
            break
        cand_mask = (
            (lons_a[unmatched] >= x0)
            & (lons_a[unmatched] <= x1)
            & (lats_a[unmatched] >= y0)
            & (lats_a[unmatched] <= y1)
        )
        cand_idx = unmatched[cand_mask]
        if len(cand_idx) == 0:
            continue
        inside = ext_path.contains_points(pts[cand_idx])
        if np.any(inside) and hole_paths:
            for hp in hole_paths:
                inside &= ~hp.contains_points(pts[cand_idx])
        hit_idx = cand_idx[inside]
        if len(hit_idx) > 0:
            for i in hit_idx:
                assigned[int(i)] = mkey
            unmatched = np.array([i for i in unmatched if assigned[int(i)] is None], dtype=int)

    # Border-ridge fallback: nearest polygon boundary vertex within max_fallback_km
    if len(unmatched) > 0 and max_fallback_km > 0:
        for i in unmatched:
            lon_i, lat_i = float(lons_a[i]), float(lats_a[i])
            cos_lat = math.cos(math.radians(lat_i))
            best_km = max_fallback_km + 1.0
            best_key: Optional[str] = None
            for mkey, x0, y0, x1, y1, _, _, ext in poly_entries:
                # Fast bbox reject (~0.2 deg buffer)
                if lon_i < x0 - 0.35 or lon_i > x1 + 0.35 or lat_i < y0 - 0.25 or lat_i > y1 + 0.25:
                    continue
                dx = (ext[:, 0] - lon_i) * 111.32 * cos_lat
                dy = (ext[:, 1] - lat_i) * 111.32
                dmin = float(np.sqrt(np.min(dx * dx + dy * dy)))
                if dmin < best_km:
                    best_km = dmin
                    best_key = mkey
            if best_key is not None and best_km <= max_fallback_km:
                assigned[int(i)] = best_key

    return assigned


def rasterize_massif_grid(
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    ny: int,
    nx: int,
    massif_keys: Sequence[str],
    era: str = "current",
    fill_value: int = 255,
) -> np.ndarray:
    """Rasterize official massif polygons onto a (ny, nx) uint8 grid of massif indices.

    Pixels outside any listed massif polygon get ``fill_value`` (255).
    """
    geoms = load_massif_geometries(era=era)
    shapes: List[Tuple[Dict, int]] = []
    for idx, mkey in enumerate(massif_keys):
        for g in geoms.get(mkey, []):
            shapes.append((g, idx))

    transform = from_bounds(lon_min, lat_min, lon_max, lat_max, nx, ny)
    grid = rasterize(
        shapes=shapes,
        out_shape=(ny, nx),
        transform=transform,
        fill=fill_value,
        dtype=np.uint8,
        all_touched=True,
    )
    return grid
