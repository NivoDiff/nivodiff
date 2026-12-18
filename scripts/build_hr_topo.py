"""Generate ~60 m high-resolution slope & aspect binary grids for all 3 French mountain regions
directly from the cached 30 m Copernicus GLO-30 DEM tiles.

Each region's `<key>_hr.bin` stores interleaved uint8 pairs `(slope_deg, aspect_deg // 2)`
at pooling factor `(fy=2, fx=3)` (~62 m x 65 m), using true mean slope (not p85) and circular
mean aspect to avoid steep cliff bleeding onto adjacent skiable slopes.
Also records exact `fy`/`fx` and `hr_*` metadata in `webapp/data/france_meta.json` so
`server.js` aligns both grids to exact Copernicus GLO-30 PixelIsPoint centers.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time

import numpy as np

from scripts.build_webapp_france_grids import load_cop30_bbox_any
from scripts.download_france_terrain import FRANCE_REGIONS

ROOT = Path(__file__).resolve().parents[1]
WEBAPP_DATA = ROOT / "webapp" / "data"
META_PATH = WEBAPP_DATA / "france_meta.json"

HR_FY = 2
HR_FX = 3
PPD = 3600.0


def build_region_hr(key: str, bounds: tuple[float, float, float, float]) -> dict:
    t0 = time.perf_counter()
    lat_min, lat_max, lon_min, lon_max = bounds
    z30, dy_m, _ = load_cop30_bbox_any(lat_min, lat_max, lon_min, lon_max)
    h, w = z30.shape

    # Latitude-accurate dx per row (Copernicus GLO-30 PixelIsPoint, top_lat = lat_max)
    lats = lat_max - np.arange(h, dtype=np.float32) / np.float32(PPD)
    dx_row = (111_320.0 / PPD) * np.cos(np.deg2rad(lats))[:, None]

    zf = z30.astype(np.float32, copy=False)
    dz_drow = np.gradient(zf, np.float32(dy_m), axis=0)
    dz_dcol = np.gradient(zf, axis=1) / dx_row
    del zf, z30, lats, dx_row

    zx = dz_dcol
    zy = -dz_drow
    sl30 = np.degrees(np.arctan(np.hypot(zx, zy))).astype(np.float32)
    asp30 = ((np.degrees(np.arctan2(-zx, -zy)) + 360.0) % 360.0).astype(np.float32)
    del dz_drow, dz_dcol, zx, zy

    ny_hr = h // HR_FY
    nx_hr = w // HR_FX
    h_cut = ny_hr * HR_FY
    w_cut = nx_hr * HR_FX

    sl_mean = sl30[:h_cut, :w_cut].reshape(ny_hr, HR_FY, nx_hr, HR_FX).mean(axis=(1, 3))
    del sl30

    rad = np.deg2rad(asp30[:h_cut, :w_cut].reshape(ny_hr, HR_FY, nx_hr, HR_FX))
    del asp30
    sin_m = np.sin(rad).mean(axis=(1, 3))
    cos_m = np.cos(rad).mean(axis=(1, 3))
    del rad
    asp_mean = (np.degrees(np.arctan2(sin_m, cos_m)) + 360.0) % 360.0
    del sin_m, cos_m

    out = np.empty((ny_hr, nx_hr, 2), dtype=np.uint8)
    out[:, :, 0] = np.clip(np.rint(sl_mean), 0, 90).astype(np.uint8)
    out[:, :, 1] = (np.rint(asp_mean / 2.0).astype(np.int32) % 180).astype(np.uint8)
    del sl_mean, asp_mean

    fname = f"{key}_hr.bin"
    out_path = WEBAPP_DATA / fname
    out.tofile(out_path)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    lat_mid = 0.5 * (lat_min + lat_max)
    step_y = HR_FY * (111_320.0 / PPD)
    step_x = HR_FX * (111_320.0 / PPD) * math.cos(math.radians(lat_mid))
    step_m = round(math.sqrt(step_y * step_x), 1)
    dt = time.perf_counter() - t0
    print(f"[{key}] {ny_hr}x{nx_hr} ({step_y:.1f}x{step_x:.1f} m, eq {step_m} m) -> {fname} ({size_mb:.1f} MB) in {dt:.1f}s")
    return {
        "hr_file": fname,
        "hr_ny": int(ny_hr),
        "hr_nx": int(nx_hr),
        "hr_fy": HR_FY,
        "hr_fx": HR_FX,
        "hr_step_m": step_m,
    }


def main() -> None:
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    for reg in meta["regions"]:
        key = reg["key"]
        cfg = FRANCE_REGIONS[key]
        reg["fy"] = int(cfg["fy"])
        reg["fx"] = int(cfg["fx"])
        hr_info = build_region_hr(key, tuple(reg["bounds"]))
        reg.update(hr_info)
    META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Updated {META_PATH}")


if __name__ == "__main__":
    main()
