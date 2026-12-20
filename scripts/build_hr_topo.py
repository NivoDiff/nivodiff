"""Generate native ~30 m sparse high-resolution slope & aspect binary grids for all 3 French
mountain regions directly from the cached 30 m Copernicus GLO-30 DEM tiles.

Each region's `<key>_hr.bin` uses the compact ``NDHR`` sparse 16x16 block format:
  - 24-byte little-endian header: magic b"NDHR", uint32 ny, uint32 nx, uint32 block_size (16),
    uint32 n_blocks, uint32 flags (0).
  - int32[n_by * n_bx] block lookup table (-1 for blocks outside all BRA massifs, else slot index).
  - uint8[n_blocks, 16, 16, 2] packed (slope_deg, aspect_deg // 2) pairs.

Storing only blocks overlapping the 36 BRA massifs (+ a 1-block safety halo for 4x4 bicubic
stencils) upgrades terrain resolution from ~63 m to native ~30 m (Copernicus GLO-30 fy=1, fx=1)
while keeping total webapp size comfortably inside Cloud Run Starter Tier limits (< 250 MiB).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import time

import numpy as np

from scripts.build_webapp_france_grids import load_cop30_bbox_any
from scripts.download_france_terrain import FRANCE_REGIONS

ROOT = Path(__file__).resolve().parents[1]
WEBAPP_DATA = ROOT / "webapp" / "data"
META_PATH = WEBAPP_DATA / "france_meta.json"

HR_FY = 1
HR_FX = 1
BLOCK_SIZE = 16
PPD = 3600.0


def _active_block_mask(
    key: str,
    reg_meta: dict,
    ny_hr: int,
    nx_hr: int,
    n_by: int,
    n_bx: int,
) -> np.ndarray:
    """Return boolean (n_by, n_bx) mask of 16x16 HR blocks intersecting any BRA massif (+1-block halo)."""
    grid_path = WEBAPP_DATA / reg_meta.get("file", f"{key}_grid.bin")
    ny_m = int(reg_meta.get("ny", 0))
    nx_m = int(reg_meta.get("nx", 0))
    fy_m = int(reg_meta.get("fy", FRANCE_REGIONS[key]["fy"]))
    fx_m = int(reg_meta.get("fx", FRANCE_REGIONS[key]["fx"]))
    stride = int(reg_meta.get("stride", 12))
    if not grid_path.exists() or ny_m <= 0 or nx_m <= 0:
        return np.ones((n_by, n_bx), dtype=bool)

    raw = np.fromfile(grid_path, dtype=np.uint8)
    if raw.size != ny_m * nx_m * stride:
        return np.ones((n_by, n_bx), dtype=bool)
    inside_m = raw[5::stride].reshape(ny_m, nx_m) < 255
    del raw

    # Map active main-grid pixels directly onto HR block coordinates
    rr, cc = np.nonzero(inside_m)
    if rr.size == 0:
        return np.ones((n_by, n_bx), dtype=bool)
    br0 = np.clip((rr * fy_m) // BLOCK_SIZE, 0, n_by - 1)
    br1 = np.clip(((rr + 1) * fy_m - 1) // BLOCK_SIZE, 0, n_by - 1)
    bc0 = np.clip((cc * fx_m) // BLOCK_SIZE, 0, n_bx - 1)
    bc1 = np.clip(((cc + 1) * fx_m - 1) // BLOCK_SIZE, 0, n_bx - 1)

    mask = np.zeros((n_by, n_bx), dtype=bool)
    mask[br0, bc0] = True
    mask[br0, bc1] = True
    mask[br1, bc0] = True
    mask[br1, bc1] = True

    # 1-block dilation so 4x4 bicubic stencils near any massif edge always stay inside active blocks
    dil = mask.copy()
    dil[1:, :] |= mask[:-1, :]
    dil[:-1, :] |= mask[1:, :]
    dil2 = dil.copy()
    dil2[:, 1:] |= dil[:, :-1]
    dil2[:, :-1] |= dil[:, 1:]
    return dil2


def build_region_hr(key: str, bounds: tuple[float, float, float, float], reg_meta: dict) -> dict:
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
    n_by = (ny_hr + BLOCK_SIZE - 1) // BLOCK_SIZE
    n_bx = (nx_hr + BLOCK_SIZE - 1) // BLOCK_SIZE
    pad_y = n_by * BLOCK_SIZE
    pad_x = n_bx * BLOCK_SIZE

    sl_u8 = np.zeros((pad_y, pad_x), dtype=np.uint8)
    asp_u8 = np.zeros((pad_y, pad_x), dtype=np.uint8)
    sl_u8[:ny_hr, :nx_hr] = np.clip(np.rint(sl30[:ny_hr, :nx_hr]), 0, 90).astype(np.uint8)
    asp_u8[:ny_hr, :nx_hr] = (np.rint(asp30[:ny_hr, :nx_hr] / 2.0).astype(np.int32) % 180).astype(np.uint8)
    del sl30, asp30

    active = _active_block_mask(key, reg_meta, ny_hr, nx_hr, n_by, n_bx)
    ar, ac = np.nonzero(active)
    n_blocks = int(ar.size)

    block_map = np.full((n_by, n_bx), -1, dtype="<i4")
    block_map[ar, ac] = np.arange(n_blocks, dtype="<i4")

    # Reshape into (n_by, n_bx, BLOCK_SIZE, BLOCK_SIZE) and extract only active blocks
    sl_blk = sl_u8.reshape(n_by, BLOCK_SIZE, n_bx, BLOCK_SIZE).transpose(0, 2, 1, 3)[ar, ac]
    asp_blk = asp_u8.reshape(n_by, BLOCK_SIZE, n_bx, BLOCK_SIZE).transpose(0, 2, 1, 3)[ar, ac]
    del sl_u8, asp_u8

    payload = np.empty((n_blocks, BLOCK_SIZE, BLOCK_SIZE, 2), dtype=np.uint8)
    payload[:, :, :, 0] = sl_blk
    payload[:, :, :, 1] = asp_blk
    del sl_blk, asp_blk

    fname = f"{key}_hr.bin"
    out_path = WEBAPP_DATA / fname
    header = struct.pack("<4sIIIII", b"NDHR", int(ny_hr), int(nx_hr), BLOCK_SIZE, n_blocks, 0)
    with out_path.open("wb") as fh:
        fh.write(header)
        fh.write(block_map.tobytes())
        fh.write(payload.tobytes())
    del block_map, payload

    size_mb = out_path.stat().st_size / (1024 * 1024)
    cov_pct = 100.0 * n_blocks / max(1, n_by * n_bx)
    lat_mid = 0.5 * (lat_min + lat_max)
    step_y = HR_FY * (111_320.0 / PPD)
    step_x = HR_FX * (111_320.0 / PPD) * math.cos(math.radians(lat_mid))
    step_m = round(math.sqrt(step_y * step_x), 1)
    dt = time.perf_counter() - t0
    print(
        f"[{key}] {ny_hr}x{nx_hr} ({step_y:.1f}x{step_x:.1f} m, eq {step_m} m, "
        f"active blocks {n_blocks}/{n_by*n_bx} = {cov_pct:.1f}%) -> {fname} ({size_mb:.1f} MB) in {dt:.1f}s",
        flush=True,
    )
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
        hr_info = build_region_hr(key, tuple(reg["bounds"]), reg)
        reg.update(hr_info)
    META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Updated {META_PATH}", flush=True)


if __name__ == "__main__":
    main()
