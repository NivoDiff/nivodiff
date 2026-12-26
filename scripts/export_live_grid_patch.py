"""Export compact, integrity-checked dynamic SNOWPACK grid patches for zero-downtime Cloud Run reload.

Reads ``webapp/data/france_meta.json`` and the 3 regional binary grids (``alpes_grid.bin``,
``pyrenees_grid.bin``, ``corse_grid.bin``), extracts ONLY the 5 dynamic channels that vary
between SNOWPACK/meteo rebuilds (byte offsets ``[4, 6, 7, 8, 9]`` = ``sx``, ``p_live``,
``p_d3``, ``s_sk``, ``ac``) in planar layout ``(5, ny * nx)``, compresses each region with
gzip (~7.6 MB total for all of France instead of ~56 MB raw / ~34 MB full gzip), and writes
``live_patch_manifest.json`` with SHA-256 checksums for both compressed and uncompressed payloads.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "webapp" / "data"
DEFAULT_OUT_DIR = ROOT / "dist" / "live_grids"

SCHEMA_VERSION = 1
DYNAMIC_CHANNELS: Sequence[int] = (4, 6, 7, 8, 9)


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def export_live_grid_patch(
    data_dir: Path = DEFAULT_DATA_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
    compresslevel: int = 6,
) -> Dict[str, Any]:
    """Validate built France grids and export planar dynamic patch assets + manifest."""
    meta_path = data_dir / "france_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    massifs = meta.get("massifs") or []
    if len(massifs) != 36:
        raise ValueError(f"Expected 36 French BRA massifs in france_meta.json, got {len(massifs)}")
    snowpack_date = str(meta.get("snowpack_date") or "").strip()
    if len(snowpack_date) < 10:
        raise ValueError(f"Invalid or missing snowpack_date in france_meta.json: {snowpack_date!r}")

    regions_in = meta.get("regions") or []
    if len(regions_in) < 3:
        raise ValueError(f"Expected 3 regions (alpes, pyrenees, corse), got {len(regions_in)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    built_at_utc = str(meta.get("built_at_utc") or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))

    regions_out: List[Dict[str, Any]] = []
    combined_hasher = hashlib.sha256()
    total_raw = 0
    total_gz = 0

    for reg in regions_in:
        key = str(reg["key"])
        ny = int(reg["ny"])
        nx = int(reg["nx"])
        stride = int(reg.get("stride") or meta.get("stride") or 12)
        if stride != 12:
            raise ValueError(f"Unsupported stride={stride} for region {key!r} (expected 12)")

        bin_path = data_dir / str(reg["file"])
        raw_grid = bin_path.read_bytes()
        expected_bytes = ny * nx * stride
        if len(raw_grid) != expected_bytes:
            raise ValueError(
                f"Region {key!r} grid size mismatch: {len(raw_grid)} bytes != expected {expected_bytes}"
            )

        arr = np.frombuffer(raw_grid, dtype=np.uint8).reshape(ny * nx, stride)
        inside = arr[:, 5] < len(massifs)
        inside_n = int(inside.sum())
        if inside_n < 1000:
            raise ValueError(f"Region {key!r} has too few in-massif pixels ({inside_n})")
        p_live_nonzero = float((arr[inside, 6] > 0).mean())
        p_d3_nonzero = float((arr[inside, 7] > 0).mean())
        if p_live_nonzero < 0.80 or p_d3_nonzero < 0.80:
            raise ValueError(
                f"Region {key!r} failed coverage sanity check: "
                f"p_live>0={p_live_nonzero:.3f}, p_d3>0={p_d3_nonzero:.3f}"
            )

        planar = np.ascontiguousarray(arr[:, list(DYNAMIC_CHANNELS)].T, dtype=np.uint8)
        planar_bytes = planar.tobytes()
        raw_sha = _sha256_hex(planar_bytes)
        gz_bytes = gzip.compress(planar_bytes, compresslevel=compresslevel, mtime=0)
        gz_sha = _sha256_hex(gz_bytes)

        gz_name = f"{key}_dyn.bin.gz"
        (out_dir / gz_name).write_bytes(gz_bytes)

        combined_hasher.update(raw_sha.encode("ascii"))
        total_raw += len(planar_bytes)
        total_gz += len(gz_bytes)

        regions_out.append(
            {
                "key": key,
                "ny": ny,
                "nx": nx,
                "stride": stride,
                "channels": list(DYNAMIC_CHANNELS),
                "file": gz_name,
                "raw_bytes": len(planar_bytes),
                "raw_sha256": raw_sha,
                "gz_bytes": len(gz_bytes),
                "gz_sha256": gz_sha,
            }
        )

    compact_ts = (
        built_at_utc.replace("-", "").replace(":", "").replace("+", "").split(".")[0]
    )
    patch_id = f"{snowpack_date}_{compact_ts}_{combined_hasher.hexdigest()[:8]}"

    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "patch_id": patch_id,
        "built_at_utc": built_at_utc,
        "snowpack_date": snowpack_date,
        "target_date": str(meta.get("target_date") or ""),
        "forecast_mode": str(meta.get("forecast_mode") or ""),
        "forecast_date": str(meta.get("forecast_date") or ""),
        "model_version": str(meta.get("model_version") or ""),
        "forcing_pipeline": str(meta.get("forcing_pipeline") or ""),
        "nivose_date": str(meta.get("nivose_date") or ""),
        "nivose_stations_active": int(meta.get("nivose_stations_active") or 0),
        "snowpack_elevations_m": list(meta.get("snowpack_elevations_m") or []),
        "calib": meta.get("calib") or {},
        "massifs": massifs,
        "regions": regions_out,
    }

    manifest_path = out_dir / "live_patch_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"Exported live grid patch {patch_id} to {out_dir} "
        f"({total_raw/1e6:.2f} MB raw -> {total_gz/1e6:.2f} MB gzip across {len(regions_out)} regions)",
        flush=True,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--compresslevel", type=int, default=6)
    args = parser.parse_args()
    export_live_grid_patch(data_dir=args.data_dir, out_dir=args.out_dir, compresslevel=args.compresslevel)


if __name__ == "__main__":
    main()
