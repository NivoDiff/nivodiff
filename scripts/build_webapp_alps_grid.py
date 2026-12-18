"""Generate high-resolution (~115m) Northern French Alps binary grid (891 x 860 = 766k cells)
from true 30m Copernicus GLO-30 DEM + calibrated multi-massif NivoDiff B9 live & Storm D3 fields
for ultra-fast on-demand Slippy Map tile rendering in the Cloud Run Node.js web app.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from nivodiff.data.massifs import STUDY_MASSIFS
from nivodiff.data.snowpack_io import SnowProfile
from nivodiff.data.terrain import azimuth_to_aspect_8, compute_lee_alignment
from nivodiff.live.forecaster import ASPECT_TO_4, load_hybrid_live_bundle
from nivodiff.live.terrain_map import _load_latest_live_profiles
from scripts.build_alpine_risk_maps import ALPS_MASSIFS, add_storm_slab, load_cop30_bbox

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "webapp" / "data"

BOUNDS = (45.005, 45.995, 5.80, 6.995)  # Belledonne, Oisans/Lautaret, Vanoise, Aravis, Mont-Blanc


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


def main() -> None:
    t0 = time.perf_counter()
    lat_min, lat_max, lon_min, lon_max = BOUNDS
    print("1/4 Loading 30m Copernicus GLO-30 DEM for Northern French Alps...", flush=True)
    z30, dy_m, dx_m = load_cop30_bbox(lat_min, lat_max, lon_min, lon_max)

    # Vectorized 30m terrain derivatives
    z_f64 = z30.astype(np.float64)
    dz_drow, dz_dcol = np.gradient(z_f64, dy_m, dx_m)
    zx, zy = dz_dcol, -dz_drow
    zxx = np.gradient(zx, dx_m, axis=1)
    zyy = -np.gradient(zy, dy_m, axis=0)

    sl30 = np.degrees(np.arctan(np.sqrt(zx * zx + zy * zy))).astype(np.float32)
    asp30 = ((np.degrees(np.arctan2(-zx, -zy)) + 360.0) % 360.0).astype(np.float32)
    curv30 = (-(zxx + zyy)).astype(np.float32)

    # Vectorized block pooling: 4 rows (~123m) x 5 cols (~109m) -> 891 x 860 = 766,260 cells!
    fy, fx = 4, 5
    ny = z30.shape[0] // fy
    nx = z30.shape[1] // fx
    H_cut, W_cut = ny * fy, nx * fx

    z_blk = z30[:H_cut, :W_cut].reshape(ny, fy, nx, fx)
    sl_blk = sl30[:H_cut, :W_cut].reshape(ny, fy, nx, fx)
    asp_blk = asp30[:H_cut, :W_cut].reshape(ny, fy, nx, fx)
    curv_blk = curv30[:H_cut, :W_cut].reshape(ny, fy, nx, fx)

    z_hi = z_blk.mean(axis=(1, 3)).astype(np.float32)
    tri_hi = z_blk.std(axis=(1, 3)).astype(np.float32)
    # 85th-percentile steepness (MSA-style) to capture steep couloirs & convex rollovers cleanly
    sl_hi = np.percentile(sl_blk, 85, axis=(1, 3)).astype(np.float32)
    rad_blk = np.deg2rad(asp_blk)
    asp_hi = ((np.degrees(np.arctan2(np.sin(rad_blk).mean(axis=(1, 3)), np.cos(rad_blk).mean(axis=(1, 3)))) + 360.0) % 360.0).astype(np.float32)
    curv_hi = curv_blk.mean(axis=(1, 3)).astype(np.float32)

    # Upslope avalanche starting-zone / runout exposure (alpha-angle cone from >=32 deg slopes within 700m)
    # Computed on ~115m hi-res grid (6 steps x 16 azimuths) using max 30m starting-zone steepness & peak elev per block
    z_max_hi = z_blk.max(axis=(1, 3)).astype(np.float32)
    sl_max_hi = sl_blk.max(axis=(1, 3)).astype(np.float32)
    is_start_hi = (sl_max_hi >= 32.0) & (z_max_hi >= 1100.0)
    step_y = dy_m * fy
    step_x = dx_m * fx
    runout_alpha_hi = np.zeros((ny, nx), dtype=np.float32)
    rows_r = np.arange(ny, dtype=np.float64)[:, None]
    cols_r = np.arange(nx, dtype=np.float64)[None, :]
    for az_deg in range(0, 360, 22):
        az = math.radians(az_deg)
        dc_u, dr_u = math.sin(az), -math.cos(az)
        for k in range(1, 8):  # ~115m .. ~800m upslope
            dist_m = math.hypot(k * dc_u * step_x, k * dr_u * step_y)
            rr = np.clip(np.rint(rows_r + dr_u * k).astype(int), 0, ny - 1)
            cc = np.clip(np.rint(cols_r + dc_u * k).astype(int), 0, nx - 1)
            dz = z_max_hi[rr, cc] - z_hi
            valid_up = is_start_hi[rr, cc] & (dz >= 25.0)
            if np.any(valid_up):
                ang = np.degrees(np.arctan2(dz, max(dist_m, 1.0))).astype(np.float32)
                runout_alpha_hi = np.where(valid_up & (ang > runout_alpha_hi), ang, runout_alpha_hi)

    # Real 10m ESA WorldCover forest canopy fraction (0..100%)
    wc_path = ROOT / "data" / "raw" / "terrain" / "worldcover_alpes_nord_forest_891x860.npy"
    if wc_path.exists():
        forest_hi = np.load(wc_path).astype(np.float32)
        if forest_hi.shape != (ny, nx):
            forest_hi = _bilinear_resize(forest_hi, ny, nx)
    else:
        forest_hi = np.zeros((ny, nx), dtype=np.float32)

    print(
        f"2/4 Pooled 30m DEM -> {ny}x{nx} ({step_y:.0f}m x {step_x:.0f}m), "
        f"forest>=50%: {100*(forest_hi>=0.5).mean():.1f}%, runout>=22deg: {100*(runout_alpha_hi>=22).mean():.1f}% "
        f"in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    # Local TPI & directional Winstral Sx on hi-res grid
    zp = np.pad(z_hi.astype(np.float64), 2, mode="edge")
    tpi_hi = (z_hi - np.mean([zp[dr : dr + ny, dc : dc + nx] for dr in range(5) for dc in range(5)], axis=0)).astype(np.float32)

    brief = json.loads((ROOT / "data/processed/live_daily_briefing.json").read_text(encoding="utf-8"))
    calib = json.loads((ROOT / "data/processed/empirical_calibration_report.json").read_text(encoding="utf-8"))
    bundle = load_hybrid_live_bundle(ROOT / "data/processed/nivodiff_9y_calibrated.pt")
    all_profs = {m: _load_latest_live_profiles(ROOT / "data/processed/live_snowpack", m) for m in ALPS_MASSIFS}

    # Nearest massif per pixel (Voronoi across 5 Northern Alps massifs)
    lats_hi = np.linspace(lat_max, lat_min, ny)
    lons_hi = np.linspace(lon_min, lon_max, nx)
    lat_2d, lon_2d = np.meshgrid(lats_hi, lons_hi, indexing="ij")
    centers = np.array([[STUDY_MASSIFS[m].lat_center, STUDY_MASSIFS[m].lon_center] for m in ALPS_MASSIFS])
    d2 = (lat_2d[:, :, None] - centers[None, None, :, 0]) ** 2 + ((lon_2d[:, :, None] - centers[None, None, :, 1]) * 0.7) ** 2
    midx_hi = np.argmin(d2, axis=2).astype(np.uint8)

    # Per-massif BERA & meteo
    m_meta = {}
    for mk in ALPS_MASSIFS:
        mb = brief["massifs"][mk]
        b = mb.get("bera") or {}
        raw_asp = b.get("aspects") or {}
        crit = {a for a, v in raw_asp.items() if v} if isinstance(raw_asp, dict) else set(raw_asp)
        m_meta[mk] = {
            "name": STUDY_MASSIFS[mk].name,
            "r1": int(b.get("risque_1") or b.get("risque_maxi") or 2),
            "r2": int(b.get("risque_2") or b.get("risque_maxi") or 2),
            "rmax": int(b.get("risque_maxi") or 2),
            "alt": int(b.get("altitude_limit") or 2000),
            "date": (b.get("date_bulletin") or "")[:10],
            "crit": crit,
            "m21": mb["elevations"]["2100"]["meteo_72h"],
            "m25": mb["elevations"]["2500"]["meteo_72h"],
        }

    # Directional Winstral Sx on hi-res grid using regional mean wind direction (per massif wind applied in B9)
    ref_wdir = float(m_meta["belledonne"]["m25"]["wind72_dir_from_deg"])
    rows_idx = np.arange(ny, dtype=np.float64)[:, None]
    cols_idx = np.arange(nx, dtype=np.float64)[None, :]
    sx_secs = []
    for off in (-15.0, 0.0, 15.0):
        az = math.radians((ref_wdir + off) % 360.0)
        dc_u, dr_u = math.sin(az), -math.cos(az)
        max_a = np.full((ny, nx), -45.0, dtype=np.float64)
        for k in range(1, 9):
            dist_m = math.hypot(k * dc_u * step_x, k * dr_u * step_y)
            rr = np.clip(np.rint(rows_idx + dr_u * k).astype(int), 0, ny - 1)
            cc = np.clip(np.rint(cols_idx + dc_u * k).astype(int), 0, nx - 1)
            ang = np.degrees(np.arctan2(z_hi[rr, cc] - z_hi, max(dist_m, 1.0)))
            max_a = np.maximum(max_a, ang)
        sx_secs.append(max_a)
    sx_hi = np.mean(sx_secs, axis=0).astype(np.float32)

    # 3/4 Compute calibrated NivoDiff B9 (live + storm D3) on 150 x 145 (~700m) grid and upsample smoothly
    cy, cx = 150, 145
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

    print(f"3/4 Running calibrated NivoDiff B9 (live + storm D3) across {n_c} Alpine points...", flush=True)

    def _eval_coarse(is_d3: bool):
        p9 = np.zeros(n_c, dtype=np.float32)
        ssk = np.zeros(n_c, dtype=np.float32)
        ac = np.zeros(n_c, dtype=np.float32)
        chunk = 2048
        for s0 in range(0, n_c, chunk):
            s1 = min(n_c, s0 + chunk)
            ml = s1 - s0
            profs_k: List[SnowProfile] = []
            X_tw = np.zeros((ml, 15), dtype=np.float32)
            X_bera = np.zeros((ml, 3), dtype=np.float32)
            drift_k = np.zeros(ml, dtype=np.float32)
            sn72_k = np.zeros(ml, dtype=np.float32)
            lee_k = np.zeros(ml, dtype=np.float32)
            for j in range(ml):
                i = s0 + j
                mk = ALPS_MASSIFS[int(midx_c[i])]
                mm = m_meta[mk]
                zi = float(z_c[i])
                se = 2100 if zi < 2300.0 else 2500
                mi = mm["m21"] if se == 2100 else mm["m25"]
                wdir = float(mm["m25"]["wind72_dir_from_deg"])
                asp8 = azimuth_to_aspect_8(float(asp_c[i]))
                lee_i = compute_lee_alignment(float(asp_c[i]), wdir)
                pmap = all_profs[mk]
                base_p = pmap.get((se, ASPECT_TO_4[asp8]), next(iter(pmap.values())))
                if is_d3:
                    profs_k.append(add_storm_slab(base_p, lee_i, float(sx_c[i])))
                    sn24_i, sn72_i, vwmax_i, drift_i, ta_i = 18.0, 42.0, 14.0, 32.0, -5.0
                    d_lvl = 3 if zi >= 1800.0 else 2
                    in_c = 1 if (lee_i > -0.15 or asp8 in {"N", "NE", "NW"}) else 0
                else:
                    profs_k.append(base_p)
                    sn24_i = float(mi["snow24_mm"])
                    sn72_i = max(float(mi["snow72_mm"]), 0.0)
                    vwmax_i = float(mi["vw72_max"])
                    drift_i = max(float(mi["wind_drift_idx"]), 0.0)
                    ta_i = float(mi["ta24_mean"])
                    d_lvl = mm["r1"] if zi < mm["alt"] else mm["r2"]
                    in_c = 1 if asp8 in mm["crit"] else 0
                lee_k[j], drift_k[j], sn72_k[j] = lee_i, drift_i, sn72_i
                X_tw[j] = [
                    float(sl_c[i]), float(curv_c[i]), float(tpi_c[i]), float(tri_c[i]), zi,
                    math.cos(math.radians(float(asp_c[i]))), math.sin(math.radians(float(asp_c[i]))),
                    sn24_i, sn72_i, vwmax_i, drift_i, ta_i, lee_i, float(sx_c[i]), drift_i * max(lee_i, 0.0),
                ]
                X_bera[j] = [float(d_lvl), float(in_c), float(d_lvl * in_c)]
            out = bundle.predict_grid(
                profiles=profs_k, slopes=slopes_eff_c[s0:s1], X_tw_raw=X_tw,
                wind_drift_raw=drift_k, lee=lee_k, sx=sx_c[s0:s1], snow72_raw=sn72_k, X_bera_raw=X_bera,
            )
            p9[s0:s1] = out["p_b9_emp"]
            trig = out["pred_b4"].trigger
            dom = trig.dominant_layer_idx.detach().cpu().numpy()
            ridx = np.arange(ml)
            ssk[s0:s1] = trig.skier_stability_mean.detach().cpu().numpy()[ridx, dom]
            ac[s0:s1] = trig.critical_crack_length.detach().cpu().numpy()[ridx, dom]
        return (
            _bilinear_resize(p9.reshape(cy, cx), ny, nx),
            _bilinear_resize(ssk.reshape(cy, cx), ny, nx),
            _bilinear_resize(ac.reshape(cy, cx), ny, nx),
        )

    p9_live_hi, ssk_live_hi, ac_live_hi = _eval_coarse(False)
    p9_d3_hi, ssk_d3_hi, ac_d3_hi = _eval_coarse(True)

    # 4/4 Pack ultra-compact 12-bytes-per-pixel binary buffer (~9.2 MB for ALL Northern French Alps at ~115m!)
    # Record layout per pixel (12 bytes):
    #   [0..1] uint16 LE: z_m (elevation m)
    #   [2]    uint8: slope_msa_deg (0..90, 85th-percentile 30m steepness)
    #   [3]    uint8: aspect_deg / 2 (0..180)
    #   [4]    uint8: sx_deg + 40 (0..80)
    #   [5]    uint8: massif_idx (0..4)
    #   [6]    uint8: p_live * 500
    #   [7]    uint8: p_d3 * 500
    #   [8]    uint8: ssk_live * 50 (clamped)
    #   [9]    uint8: ac_live * 100 (cm)
    #   [10]   uint8: forest_pct (0..100, real 10m ESA WorldCover canopy %)
    #   [11]   uint8: runout_alpha_deg (0..60, max upslope alpha-angle from >=32° starting zones)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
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
    buf[:, 11] = np.clip(np.rint(runout_alpha_hi.reshape(-1)), 0, 60).astype(np.uint8)

    bin_path = OUT_DIR / "alpes_nord_grid.bin"
    bin_path.write_bytes(buf.tobytes())

    base_snowlines = {
        "belledonne": (1400, 1600),
        "aravis": (1100, 1100),
        "mont_blanc": (1200, 1200),
        "vanoise": (1300, 1500),
        "oisans": (1400, 1600),
    }

    meta = {
        "ny": int(ny),
        "nx": int(nx),
        "stride": 12,
        "bounds": [lat_min, lat_max, lon_min, lon_max],
        "step_m": round(0.5 * (step_y + step_x), 1),
        "target_date": brief["target_date"],
        "massifs": [
            {
                "key": mk,
                "name": m_meta[mk]["name"],
                "r1": m_meta[mk]["r1"],
                "r2": m_meta[mk]["r2"],
                "rmax": m_meta[mk]["rmax"],
                "alt": m_meta[mk]["alt"],
                "date": m_meta[mk]["date"],
                "aspects": sorted(m_meta[mk]["crit"]),
                "wind_dir": round(float(m_meta[mk]["m25"]["wind72_dir_from_deg"]), 0),
                "vw": round(float(m_meta[mk]["m25"]["vw72_mean"]), 1),
                "snow72": round(float(m_meta[mk]["m25"]["snow72_mm"]), 1),
                "snowline_n": base_snowlines.get(mk, (1300, 1500))[0],
                "snowline_s": base_snowlines.get(mk, (1300, 1500))[1],
            }
            for mk in ALPS_MASSIFS
        ],
        "calib": {
            "n": calib["n_eval"],
            "ece_cal": calib["b9_calibrated_nested_oof"]["ece"],
            "brier_cal": calib["b9_calibrated_nested_oof"]["brier"],
            "bins": [
                [round(100 * b["pred_mean"], 1), round(100 * b["obs_rate"], 1), b["n"]]
                for b in calib["b9_calibrated_nested_oof"]["bins"]
            ],
        },
    }
    meta_path = OUT_DIR / "alpes_nord_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"4/4 Saved {bin_path} ({bin_path.stat().st_size / 1e6:.2f} MB) + meta in {time.perf_counter()-t0:.1f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
