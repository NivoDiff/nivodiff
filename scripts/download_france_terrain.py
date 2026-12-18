"""Download all 30m Copernicus GLO-30 DEM tiles and compute 10m ESA WorldCover forest
canopy grids for ALL French mountain regions (Alps, Pyrenees + Andorra, Corsica).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import math
from pathlib import Path
import time
from typing import Dict, List, Tuple

import numpy as np
import rasterio
from rasterio.windows import from_bounds as win_from_bounds
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
COP30_DIR = ROOT / "data" / "raw" / "terrain" / "cop30"
TERRAIN_DIR = ROOT / "data" / "raw" / "terrain"

COP30_URL = (
    "https://copernicus-dem-30m.s3.amazonaws.com/"
    "Copernicus_DSM_COG_10_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM/"
    "Copernicus_DSM_COG_10_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM.tif"
)
WC_URL = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com/"
    "v200/2021/map/ESA_WorldCover_10m_2021_v200_{ns}{lat:02d}{ew}{lon:03d}_Map.tif"
)

# Exact 3-region French mountain bounding boxes (lat_min, lat_max, lon_min, lon_max, fy, fx)
# fy, fx = 30m block-pooling factors -> ~150m Alps/Pyrenees, ~115m Corsica (~55 MB total binary grid!)
FRANCE_REGIONS: Dict[str, Dict] = {
    "alpes": {
        "bounds": (43.86, 46.42, 5.10, 7.74),
        "fy": 5,
        "fx": 6,
    },
    "pyrenees": {
        "bounds": (42.32, 43.18, -1.32, 2.70),
        "fy": 5,
        "fx": 6,
    },
    "corse": {
        "bounds": (41.68, 42.58, 8.76, 9.30),
        "fy": 4,
        "fx": 5,
    },
}


def tile_filename(lat_floor: int, lon_floor: int) -> str:
    ns = "N" if lat_floor >= 0 else "S"
    ew = "E" if lon_floor >= 0 else "W"
    return f"{ns}{abs(lat_floor):02d}_00_{ew}{abs(lon_floor):03d}_00.tif"


def required_cop30_tiles() -> List[Tuple[int, int]]:
    tiles = set()
    for cfg in FRANCE_REGIONS.values():
        lat_min, lat_max, lon_min, lon_max = cfg["bounds"]
        for lt in range(int(math.floor(lat_min)), int(math.floor(lat_max)) + 1):
            for ln in range(int(math.floor(lon_min)), int(math.floor(lon_max)) + 1):
                tiles.add((lt, ln))
    return sorted(tiles)


def download_cop30_tiles(max_workers: int = 6) -> None:
    COP30_DIR.mkdir(parents=True, exist_ok=True)
    tiles = required_cop30_tiles()
    print(f"[1/2] Ensuring {len(tiles)} Copernicus GLO-30 30m DEM tiles in {COP30_DIR}...", flush=True)

    sess = requests.Session()
    sess.mount("https://", HTTPAdapter(max_retries=Retry(total=4, backoff_factor=0.5), pool_maxsize=max_workers))

    def _fetch(pair: Tuple[int, int]) -> str:
        lt, ln = pair
        dest = COP30_DIR / tile_filename(lt, ln)
        if dest.exists() and dest.stat().st_size > 1_000_000:
            return f"cached {dest.name}"
        ns = "N" if lt >= 0 else "S"
        ew = "E" if ln >= 0 else "W"
        url = COP30_URL.format(ns=ns, lat=abs(lt), ew=ew, lon=abs(ln))
        tmp = dest.with_suffix(".tif.part")
        with sess.get(url, stream=True, timeout=60) as r:
            if r.status_code == 404:
                # Ocean-only tile (e.g., sea southwest of Corsica) -> write tiny marker or skip
                return f"404-ocean {dest.name}"
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if chunk:
                        f.write(chunk)
        tmp.rename(dest)
        return f"downloaded {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)"

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_fetch, t) for t in tiles]
        for fut in as_completed(futs):
            print(" ", fut.result(), flush=True)
    print(f"  Copernicus DEM ready in {time.perf_counter() - t0:.1f}s", flush=True)


def build_worldcover_forest_grids() -> None:
    """Stream 10m ESA WorldCover 2021 tree-cover (class 10) directly from AWS COGs into pooled .npy grids."""
    print("[2/2] Extracting 10m ESA WorldCover 2021 forest canopy for Alps, Pyrenees, Corsica...", flush=True)
    t0 = time.perf_counter()

    for rname, cfg in FRANCE_REGIONS.items():
        lat_min, lat_max, lon_min, lon_max = cfg["bounds"]
        fy, fx = cfg["fy"], cfg["fx"]
        # Exact target dimensions matching 30m DEM block pooling
        ny30 = int(round((lat_max - lat_min) * 3600.0))
        nx30 = int(round((lon_max - lon_min) * 3600.0))
        ny = ny30 // fy
        nx = nx30 // fx

        out_path = TERRAIN_DIR / f"worldcover_{rname}_forest_{ny}x{nx}.npy"
        if out_path.exists():
            arr = np.load(out_path)
            if arr.shape == (ny, nx):
                print(f"  cached {out_path.name} (forest>=50%: {100*(arr>=0.5).mean():.1f}%)", flush=True)
                continue

        # Target grid bin edges in lat/lon
        # ESA WorldCover tiles are 3x3 deg aligned to multiples of 3 deg
        wc_lats = sorted({int(math.floor(lat / 3.0) * 3) for lat in (lat_min, lat_max - 1e-6)})
        wc_lons = sorted({int(math.floor(lon / 3.0) * 3) for lon in (lon_min, lon_max - 1e-6)})

        forest_sum = np.zeros((ny, nx), dtype=np.float32)
        forest_cnt = np.zeros((ny, nx), dtype=np.float32)

        for wlat in wc_lats:
            for wlon in wc_lons:
                # Overlap between this 3x3 tile and region bounds
                ov_lat0 = max(lat_min, float(wlat))
                ov_lat1 = min(lat_max, float(wlat + 3))
                ov_lon0 = max(lon_min, float(wlon))
                ov_lon1 = min(lon_max, float(wlon + 3))
                if ov_lat1 <= ov_lat0 or ov_lon1 <= ov_lon0:
                    continue

                ns = "N" if wlat >= 0 else "S"
                ew = "E" if wlon >= 0 else "W"
                url = WC_URL.format(ns=ns, lat=abs(wlat), ew=ew, lon=abs(wlon))

                # Read at overview resolution (~40m-80m) or exact 10m?
                # Wait: reading exact 10m COG windowed into a downsampled buffer via rasterio out_shape
                # uses COG overviews automatically (super fast!) — wait: class 10 is categorical, so
                # nearest/average on class codes would corrupt class 10! Instead read at native 10m
                # in 1-deg strips or download once into /tmp? No, COG native read of our exact bbox
                # at ~40m (or streaming native 10m by 0.5-deg chunks) is fast & exact!
                # Even better: compute exact target slice in (ny, nx) and read 2x oversampled nearest
                # (10m -> ~60m is 6x, so 2x target = ~75m -> 4 sub-samples per cell, super fast over HTTP!).
                r0 = max(0, int(math.floor((lat_max - ov_lat1) / (lat_max - lat_min) * ny)))
                r1 = min(ny, int(math.ceil((lat_max - ov_lat0) / (lat_max - lat_min) * ny)))
                c0 = max(0, int(math.floor((ov_lon0 - lon_min) / (lon_max - lon_min) * nx)))
                c1 = min(nx, int(math.ceil((ov_lon1 - lon_min) / (lon_max - lon_min) * nx)))
                sub_h, sub_w = r1 - r0, c1 - c0
                if sub_h <= 0 or sub_w <= 0:
                    continue

                # Sample 3x3 subpixels per output cell (9 samples per ~140m cell -> ~45m effective sampling)
                # using COG overview level (fast HTTP range reads, ~3-5s per tile!)
                sub_factor = 3
                try:
                    with rasterio.open(f"/vsicurl/{url}") as src:
                        win = win_from_bounds(ov_lon0, ov_lat0, ov_lon1, ov_lat1, transform=src.transform)
                        data = src.read(
                            1,
                            window=win,
                            out_shape=(sub_h * sub_factor, sub_w * sub_factor),
                            resampling=rasterio.enums.Resampling.nearest,
                        )
                    is_tree = (data == 10).astype(np.float32)
                    pooled = is_tree.reshape(sub_h, sub_factor, sub_w, sub_factor).mean(axis=(1, 3))
                    forest_sum[r0:r1, c0:c1] += pooled
                    forest_cnt[r0:r1, c0:c1] += 1.0
                    print(f"    {rname}: read WC {ns}{abs(wlat):02d}{ew}{abs(wlon):03d} -> ({sub_h}x{sub_w})", flush=True)
                except Exception as exc:
                    print(f"    WARNING {rname} WC {ns}{abs(wlat):02d}{ew}{abs(wlon):03d}: {exc}", flush=True)

        forest_frac = np.divide(forest_sum, np.maximum(forest_cnt, 1.0), dtype=np.float32)
        np.save(out_path, forest_frac)
        print(
            f"  Saved {out_path.name} ({forest_frac.shape}, forest>=50%: {100*(forest_frac>=0.5).mean():.1f}%)",
            flush=True,
        )

    print(f"  WorldCover forest grids ready in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    download_cop30_tiles(max_workers=6)
    build_worldcover_forest_grids()
