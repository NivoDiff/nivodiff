"""Unit and Python<->Node exact parity tests for IGN ~8 m multi-scale avalanche terrain descriptors."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess

import numpy as np

from nivodiff.data.ign_terrain_8m import (
    EARTH_M_PER_DEG,
    IGN_TERRAIN_8M_ALL_COLS,
    RAW_PAD,
    RAW_SIZE,
    SPAN_DEG,
    STEP_DEG,
    compute_fields_from_bil,
    lat_lon_to_meta_key,
    meta_tile_bbox_deg,
    sample_point_from_fields,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WEBAPP_DIR = REPO_ROOT / "webapp"


def _make_synthetic_bil(mx: int, my: int, elev_fn) -> bytes:
    lat_min, lat_max, lon_min, _ = meta_tile_bbox_deg(mx, my)
    lat_mid = 0.5 * (lat_min + lat_max)
    dy_m = STEP_DEG * EARTH_M_PER_DEG
    dx_m = dy_m * math.cos(math.radians(lat_mid))
    rr = np.arange(RAW_SIZE, dtype=np.float64)[:, None] - (RAW_SIZE / 2.0)
    cc = np.arange(RAW_SIZE, dtype=np.float64)[None, :] - (RAW_SIZE / 2.0)
    y_m = -rr * dy_m  # +y North
    x_m = cc * dx_m   # +x East
    z = np.broadcast_to(np.asarray(elev_fn(x_m, y_m), dtype="<f4"), (RAW_SIZE, RAW_SIZE))
    return np.ascontiguousarray(z, dtype="<f4").tobytes()


def test_ign_8m_python_landforms_gully_rollover_ridge_and_sx() -> None:
    """Verify physically accurate signs for terrain trap couloir, convex rollover, ridge, and Winstral Sx."""
    mx, my = lat_lon_to_meta_key(45.15, 5.95)
    lat_min, lat_max, lon_min, lon_max = meta_tile_bbox_deg(mx, my)
    lat_c = 0.5 * (lat_min + lat_max)
    lon_c = 0.5 * (lon_min + lon_max)
    idx = {c: i for i, c in enumerate(IGN_TERRAIN_8M_ALL_COLS)}

    # 1) Steep convergent V-couloir (terrain trap): rises 0.72*|x| on both flanks, descends south (y) at 32 deg
    bil_gully = _make_synthetic_bil(mx, my, lambda x, y: 2200.0 + 0.62 * y + 0.72 * np.abs(x))
    f_gully = compute_fields_from_bil(bil_gully, mx, my)
    assert f_gully is not None
    v_gully = sample_point_from_fields(f_gully, lat_c, lon_c, wind_from_deg=270.0)
    assert v_gully is not None
    assert v_gully[idx["ign_curv_plan_8m"]] < -0.5, f"Expected convergent couloir curv_plan < -0.5, got {v_gully[idx['ign_curv_plan_8m']]}"
    assert v_gully[idx["ign_tpi_25m"]] < -2.0, f"Expected incised gully tpi_25m < -2 m, got {v_gully[idx['ign_tpi_25m']]}"
    assert v_gully[idx["ign_trap_score"]] > 0.50, f"Expected high terrain trap score > 0.5, got {v_gully[idx['ign_trap_score']]}"
    assert v_gully[idx["ign_sx_8m"]] > 15.0, f"Expected sheltered couloir Sx > 15 deg from West wall, got {v_gully[idx['ign_sx_8m']]}"

    # 2) Convex rollover (rupture de pente): gentle north (+y), steepening downhill south (-y)
    #    Bounded smooth rollover around y=0: z(y) = 2200 + 0.55*y + 30*tanh(y/60) - 0.008*min(y^2, 80^2)
    bil_roll = _make_synthetic_bil(
        mx, my,
        lambda x, y: 2200.0 + 0.35 * y + 25.0 * np.tanh(y / 45.0) - 14.0 * np.exp(-((y - 25.0) / 55.0) ** 2) + 28.0 * np.exp(-(y / 50.0) ** 2),
    )
    f_roll = compute_fields_from_bil(bil_roll, mx, my)
    assert f_roll is not None
    v_roll = sample_point_from_fields(f_roll, lat_c, lon_c, wind_from_deg=0.0)
    assert v_roll is not None
    assert v_roll[idx["ign_curv_prof_8m"]] > 0.5, f"Expected convex rollover curv_prof > 0.5, got {v_roll[idx['ign_curv_prof_8m']]}"
    assert v_roll[idx["ign_trap_score"]] < 0.1, f"Convex rollover must not score as terrain trap, got {v_roll[idx['ign_trap_score']]}"

    # 3) Exposed micro-ridge / croupe (divergent crest): drops off on both sides, wind-exposed
    bil_ridge = _make_synthetic_bil(mx, my, lambda x, y: 2500.0 - 0.55 * np.abs(x) - 0.15 * np.abs(y))
    f_ridge = compute_fields_from_bil(bil_ridge, mx, my)
    assert f_ridge is not None
    v_ridge = sample_point_from_fields(f_ridge, lat_c, lon_c, wind_from_deg=270.0)
    assert v_ridge is not None
    assert v_ridge[idx["ign_tpi_25m"]] > 2.0
    assert v_ridge[idx["ign_sx_8m"]] < -10.0, f"Exposed crest must have negative Sx, got {v_ridge[idx['ign_sx_8m']]}"
    assert v_ridge[idx["ign_trap_score"]] == 0.0


def test_ign_8m_python_node_exact_micro_relief_parity(tmp_path: Path) -> None:
    """Verify Node webapp/ign_dem.js::sampleMicroReliefAtLatLon matches Python ign_terrain_8m.py on identical BIL tiles."""
    mx, my = lat_lon_to_meta_key(45.15, 5.95)
    lat_min, lat_max, lon_min, lon_max = meta_tile_bbox_deg(mx, my)
    # Sample at exact pixel center (mr=256, mc=256) to verify pure formula parity
    lat_c = lat_max - (256 + 0.5) * STEP_DEG
    lon_c = lon_min + (256 + 0.5) * STEP_DEG

    # Realistic bounded couloir + curved slope (< 4500 m, > 500 m across full 5 km tile)
    bil_bytes = _make_synthetic_bil(
        mx, my,
        lambda x, y: 2300.0 + 0.45 * y + 35.0 * (1.0 - np.exp(-((x / 65.0) ** 2))) + 22.0 * np.sin(y / 55.0) + 12.0 * np.cos(x / 40.0),
    )
    bil_path = tmp_path / "synth.bil"
    bil_path.write_bytes(bil_bytes)

    fields = compute_fields_from_bil(bil_bytes, mx, my)
    assert fields is not None
    py_vec = sample_point_from_fields(fields, lat_c, lon_c, wind_from_deg=285.0)
    assert py_vec is not None
    idx = {c: i for i, c in enumerate(IGN_TERRAIN_8M_ALL_COLS)}

    js = f"""
    const fs = require("fs");
    const ign = require("./ign_dem");
    const buf = fs.readFileSync({json.dumps(str(bil_path))});
    const tile = ign.computeHornSlopeAspectFromBil(buf, {mx}, {my}, ign.META_SIZE);
    const out = ign.sampleMicroReliefAtLatLon(tile, {lat_c}, {lon_c}, 285.0);
    console.log(JSON.stringify(out));
    """
    proc = subprocess.run(["node", "-e", js], cwd=str(WEBAPP_DIR), capture_output=True, text=True, timeout=20)
    assert proc.returncode == 0, f"Node error:\n{proc.stdout}\n{proc.stderr}"
    js_out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert js_out is not None

    assert abs(js_out["elev"] - 2312.0) < 5.0
    assert abs(js_out["slope"] - float(py_vec[idx["ign_slope_8m"]])) < 0.6
    assert abs(js_out["curvProf"] - float(py_vec[idx["ign_curv_prof_8m"]])) < 0.05
    assert abs(js_out["curvPlan"] - float(py_vec[idx["ign_curv_plan_8m"]])) < 0.05
    assert abs(js_out["tpi25"] - float(py_vec[idx["ign_tpi_25m"]])) < 0.25
    assert abs(js_out["tpi80"] - float(py_vec[idx["ign_tpi_80m"]])) < 0.4
    assert abs(js_out["slopeStd25"] - float(py_vec[idx["ign_slope_std_25m"]])) < 0.5
    assert abs(js_out["slopeMax30"] - float(py_vec[idx["ign_slope_max_30m"]])) < 0.8
    assert abs(js_out["sx8m"] - float(py_vec[idx["ign_sx_8m"]])) < 0.8
    assert abs(js_out["trapScore"] - float(py_vec[idx["ign_trap_score"]])) < 0.04
