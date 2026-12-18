"""Build wide-area 30m Copernicus GLO-30 DEM + OpenTopoMap (OSM) + calibrated NivoDiff B9 risk maps
for All of Belledonne (43x33 km), All Northern French Alps (5 massifs, 127x96 km), and a high-res zoom sector.
"""

from __future__ import annotations

import base64
import io
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import requests
import tifffile
from PIL import Image

from nivodiff.data.massifs import STUDY_MASSIFS
from nivodiff.data.snowpack_io import SnowProfile
from nivodiff.data.terrain import azimuth_to_aspect_8, compute_lee_alignment
from nivodiff.eval.calibration import localized_danger_index, munter_residual_risk
from nivodiff.live.forecaster import ASPECT_TO_4, load_hybrid_live_bundle
from nivodiff.live.terrain_map import _load_latest_live_profiles

ROOT = Path(__file__).resolve().parents[1]
COP30_DIR = ROOT / "data/raw/terrain/cop30"
UA = {"User-Agent": "nivodiff-open-research/0.1 (contact: research@nivodiff.org)"}

ALPS_MASSIFS = ("belledonne", "aravis", "mont_blanc", "vanoise", "oisans")


def _load_tile(lat_floor: int, lon_floor: int) -> np.ndarray:
    fname = f"N{lat_floor:02d}_00_E{lon_floor:03d}_00.tif"
    arr = tifffile.imread(COP30_DIR / fname)
    return np.asarray(arr, dtype=np.float32)


def load_cop30_bbox(
    lat_min: float, lat_max: float, lon_min: float, lon_max: float
) -> Tuple[np.ndarray, float, float]:
    """Assemble exact 30m Copernicus GLO-30 DEM mosaic for [lat_min..lat_max, lon_min..lon_max].

    Returns (z_grid [ny, nx], dy_m, dx_m) with row 0 = North, col 0 = West.
    """
    lat_tiles = list(range(int(math.floor(lat_min)), int(math.floor(lat_max)) + 1))
    lon_tiles = list(range(int(math.floor(lon_min)), int(math.floor(lon_max)) + 1))

    # Each Copernicus GLO-30 1-deg tile is 3600x3600 (1 arc-second = 1/3600 deg), North-up
    rows_blocks = []
    for lt in sorted(lat_tiles, reverse=True):  # North to South
        cols_blocks = [_load_tile(lt, ln) for ln in sorted(lon_tiles)]
        rows_blocks.append(np.hstack(cols_blocks))
    mosaic = np.vstack(rows_blocks)

    top_lat = max(lat_tiles) + 1.0
    left_lon = float(min(lon_tiles))
    ppd = 3600.0  # pixels per degree

    r0 = max(0, int(round((top_lat - lat_max) * ppd)))
    r1 = min(mosaic.shape[0], int(round((top_lat - lat_min) * ppd)))
    c0 = max(0, int(round((lon_min - left_lon) * ppd)))
    c1 = min(mosaic.shape[1], int(round((lon_max - left_lon) * ppd)))
    crop = mosaic[r0:r1, c0:c1]

    lat_mid = 0.5 * (lat_min + lat_max)
    dy_m = 111_320.0 / ppd
    dx_m = 111_320.0 * math.cos(math.radians(lat_mid)) / ppd
    return crop, dy_m, dx_m


def compute_30m_derivatives_and_pool(
    z30: np.ndarray,
    dy_m: float,
    dx_m: float,
    out_n: int,
    wind_from_deg: float,
) -> Dict[str, np.ndarray]:
    """Compute true 30m slope, aspect, curvature, and Winstral Sx, then pool to (out_n x out_n).

    Uses 90th-percentile slope pooling within each block so steep 35-45 deg alpine couloirs are
    preserved accurately at massif/Alps scale while flat valleys remain flat.
    """
    z = z30.astype(np.float64)
    dz_drow, dz_dcol = np.gradient(z, dy_m, dx_m)
    zx = dz_dcol
    zy = -dz_drow
    zxx = np.gradient(zx, dx_m, axis=1)
    zyy = -np.gradient(zy, dy_m, axis=0)

    slope30 = np.degrees(np.arctan(np.sqrt(zx * zx + zy * zy))).astype(np.float32)
    aspect30 = ((np.degrees(np.arctan2(-zx, -zy)) + 360.0) % 360.0).astype(np.float32)
    curv30 = (-(zxx + zyy)).astype(np.float32)

    # Block-pool from (ny0, nx0) -> (out_n, out_n)
    ny0, nx0 = z30.shape
    r_edges = np.linspace(0, ny0, out_n + 1, dtype=int)
    c_edges = np.linspace(0, nx0, out_n + 1, dtype=int)

    z_out = np.zeros((out_n, out_n), dtype=np.float32)
    sl_out = np.zeros((out_n, out_n), dtype=np.float32)
    asp_out = np.zeros((out_n, out_n), dtype=np.float32)
    curv_out = np.zeros((out_n, out_n), dtype=np.float32)
    tri_out = np.zeros((out_n, out_n), dtype=np.float32)

    for r in range(out_n):
        r0, r1 = r_edges[r], max(r_edges[r] + 1, r_edges[r + 1])
        for c in range(out_n):
            c0, c1 = c_edges[c], max(c_edges[c] + 1, c_edges[c + 1])
            zb = z30[r0:r1, c0:c1]
            sb = slope30[r0:r1, c0:c1]
            ab = aspect30[r0:r1, c0:c1]
            cb = curv30[r0:r1, c0:c1]

            z_out[r, c] = float(zb.mean())
            tri_out[r, c] = float(zb.std())
            # 75th percentile preserves real 30m steep slopes while keeping valleys & rolling ridges <30 deg
            sl_val = float(np.percentile(sb, 75))
            sl_out[r, c] = sl_val
            # Aspect & curvature weighted toward the steeper half of the cell
            steep_m = sb >= np.percentile(sb, 60)
            rad = np.deg2rad(ab[steep_m])
            asp_out[r, c] = float((np.degrees(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) + 360.0) % 360.0)
            curv_out[r, c] = float(cb[steep_m].mean())

    # TPI & directional Winstral Sx directly on the pooled grid (effective spacing)
    step_y = dy_m * (ny0 / out_n)
    step_x = dx_m * (nx0 / out_n)
    pad = 2
    zp = np.pad(z_out.astype(np.float64), pad, mode="edge")
    win = np.stack([zp[dr : dr + out_n, dc : dc + out_n] for dr in range(5) for dc in range(5)], axis=0)
    tpi_out = (z_out - win.mean(axis=0)).astype(np.float32)

    rows = np.arange(out_n, dtype=np.float64)[:, None]
    cols = np.arange(out_n, dtype=np.float64)[None, :]
    sx_secs = []
    for off in (-15.0, 0.0, 15.0):
        az = math.radians((wind_from_deg + off) % 360.0)
        dc_u, dr_u = math.sin(az), -math.cos(az)
        max_a = np.full((out_n, out_n), -45.0, dtype=np.float64)
        for k in range(1, 9):
            dist_m = math.hypot(k * dc_u * step_x, k * dr_u * step_y)
            rr = np.clip(np.rint(rows + dr_u * k).astype(int), 0, out_n - 1)
            cc = np.clip(np.rint(cols + dc_u * k).astype(int), 0, out_n - 1)
            ang = np.degrees(np.arctan2(z_out[rr, cc] - z_out, max(dist_m, 1.0)))
            max_a = np.maximum(max_a, ang)
        sx_secs.append(max_a)
    sx_out = np.mean(sx_secs, axis=0).astype(np.float32)

    return {
        "z": z_out,
        "slope": sl_out,
        "aspect": asp_out,
        "curvature": curv_out,
        "tpi": tpi_out,
        "tri": tri_out,
        "sx": sx_out,
        "step_m": round(0.5 * (step_x + step_y), 1),
    }


def latlon_to_tile_xy(lat: float, lon: float, z: int) -> Tuple[float, float]:
    lat_r = math.radians(lat)
    n = 2.0 ** z
    xt = (lon + 180.0) / 360.0 * n
    yt = (1.0 - math.log(math.tan(lat_r) + 1.0 / math.cos(lat_r)) / math.pi) / 2.0 * n
    return xt, yt


def fetch_osm_basemap(bounds: Tuple[float, float, float, float], zoom: int, size: int = 960, quality: int = 80) -> str:
    lat_min, lat_max, lon_min, lon_max = bounds
    x0, y0 = latlon_to_tile_xy(lat_max, lon_min, zoom)
    x1, y1 = latlon_to_tile_xy(lat_min, lon_max, zoom)
    tx0, tx1 = int(math.floor(x0)), int(math.floor(x1))
    ty0, ty1 = int(math.floor(y0)), int(math.floor(y1))
    mosaic = Image.new("RGB", ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256), (235, 235, 235))

    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            img_t = None
            for url in (
                f"https://a.tile.opentopomap.org/{zoom}/{tx}/{ty}.png",
                f"https://tile.openstreetmap.org/{zoom}/{tx}/{ty}.png",
            ):
                try:
                    r = requests.get(url, headers=UA, timeout=12)
                    if r.status_code == 200 and len(r.content) > 500:
                        img_t = Image.open(io.BytesIO(r.content)).convert("RGB")
                        break
                except Exception:
                    continue
            if img_t is not None:
                mosaic.paste(img_t, ((tx - tx0) * 256, (ty - ty0) * 256))
            time.sleep(0.12)

    px0, py0 = (x0 - tx0) * 256.0, (y0 - ty0) * 256.0
    px1, py1 = (x1 - tx0) * 256.0, (y1 - ty0) * 256.0
    cropped = mosaic.crop((px0, py0, px1, py1)).resize((size, size), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    cropped.save(buf, format="JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def add_storm_slab(base: SnowProfile, lee: float, sx_deg: float) -> SnowProfile:
    mult = float(np.clip(1.0 + 0.30 * lee + 0.25 * math.tanh(sx_deg / 15.0), 0.50, 1.55))
    h_new = np.array([0.12 * mult, 0.23 * mult], dtype=np.float32)
    rho_slab = float(np.clip(175.0 + 55.0 * max(lee, 0.0) + 35.0 * math.tanh(max(sx_deg, 0.0) / 15.0), 130.0, 260.0))
    return SnowProfile(
        thickness=np.concatenate([h_new, base.thickness]),
        density=np.concatenate([np.array([115.0, rho_slab], dtype=np.float32), base.density]),
        temperature=np.concatenate([np.array([267.5, 268.2], dtype=np.float32), base.temperature]),
        grain_size=np.concatenate([np.array([0.5e-3, 0.4e-3], dtype=np.float32), base.grain_size]),
        grain_type=np.concatenate([np.array([0, 1], dtype=np.int64), base.grain_type]),
        lwc=np.concatenate([np.zeros(2, dtype=np.float32), base.lwc]),
        timestamp=base.timestamp,
    )


def b64_u8(arr: np.ndarray) -> str:
    return base64.b64encode(np.clip(np.rint(arr), 0, 255).astype(np.uint8).tobytes()).decode("ascii")


def b64_u16(arr: np.ndarray) -> str:
    return base64.b64encode(np.clip(np.rint(arr), 0, 65535).astype("<u2").tobytes()).decode("ascii")


def build_region(
    key: str,
    name: str,
    subtitle: str,
    bounds: Tuple[float, float, float, float],
    grid_n: int,
    osm_zoom: int,
    osm_size: int,
    fixed_massif: str | None,
    brief: Dict[str, Any],
    bundle,
    all_profs: Dict[str, Dict[Tuple[int, str], SnowProfile]],
) -> Dict[str, Any]:
    lat_min, lat_max, lon_min, lon_max = bounds
    print(f"Building region '{key}' ({bounds}, grid={grid_n}x{grid_n}, OSM z={osm_zoom})...", flush=True)
    z30, dy_m, dx_m = load_cop30_bbox(lat_min, lat_max, lon_min, lon_max)

    ref_massif = fixed_massif or "belledonne"
    ref_wind_dir = float(brief["massifs"][ref_massif]["elevations"]["2500"]["meteo_72h"]["wind72_dir_from_deg"])
    derivs = compute_30m_derivatives_and_pool(z30, dy_m, dx_m, out_n=grid_n, wind_from_deg=ref_wind_dir)

    z_f = derivs["z"].reshape(-1)
    sl_f = derivs["slope"].reshape(-1)
    asp_f = derivs["aspect"].reshape(-1)
    curv_f = derivs["curvature"].reshape(-1)
    tpi_f = derivs["tpi"].reshape(-1)
    tri_f = derivs["tri"].reshape(-1)
    sx_f = derivs["sx"].reshape(-1)
    n_pix = grid_n * grid_n

    # Assign each pixel to its nearest massif (for multi-massif Northern Alps view!)
    lats_g = np.linspace(lat_max, lat_min, grid_n)
    lons_g = np.linspace(lon_min, lon_max, grid_n)
    lat_2d, lon_2d = np.meshgrid(lats_g, lons_g, indexing="ij")
    lat_f, lon_f = lat_2d.reshape(-1), lon_2d.reshape(-1)

    if fixed_massif is not None:
        m_idx_pix = np.full(n_pix, ALPS_MASSIFS.index(fixed_massif), dtype=np.int32)
    else:
        centers = np.array([[STUDY_MASSIFS[m].lat_center, STUDY_MASSIFS[m].lon_center] for m in ALPS_MASSIFS])
        # Squared distance weighted by cos(lat)
        d2 = (lat_f[:, None] - centers[None, :, 0]) ** 2 + ((lon_f[:, None] - centers[None, :, 1]) * 0.7) ** 2
        m_idx_pix = np.argmin(d2, axis=1).astype(np.int32)

    slopes_eff = np.clip(0.5 * 38.0 + 0.5 * sl_f, 32.0, 42.0).astype(np.float32)

    # Pre-extract per-massif BERA & meteo metadata
    m_meta = {}
    for mk in ALPS_MASSIFS:
        mb = brief["massifs"][mk]
        b = mb.get("bera") or {}
        raw_asp = b.get("aspects") or {}
        crit = {a for a, v in raw_asp.items() if v} if isinstance(raw_asp, dict) else set(raw_asp)
        m_meta[mk] = {
            "r1": int(b.get("risque_1") or b.get("risque_maxi") or 2),
            "r2": int(b.get("risque_2") or b.get("risque_maxi") or 2),
            "rmax": int(b.get("risque_maxi") or 2),
            "alt": int(b.get("altitude_limit") or 2000),
            "date": (b.get("date_bulletin") or "")[:10],
            "crit": crit,
            "m21": mb["elevations"]["2100"]["meteo_72h"],
            "m25": mb["elevations"]["2500"]["meteo_72h"],
        }

    def _run_scenario(is_d3: bool):
        p9_all = np.zeros(n_pix, dtype=np.float32)
        p8_all = np.zeros(n_pix, dtype=np.float32)
        ssk_all = np.zeros(n_pix, dtype=np.float32)
        ac_all = np.zeros(n_pix, dtype=np.float32)
        d_bera_all = np.zeros(n_pix, dtype=np.uint8)
        in_crit_all = np.zeros(n_pix, dtype=np.uint8)

        chunk = 2048
        for s0 in range(0, n_pix, chunk):
            s1 = min(n_pix, s0 + chunk)
            m_len = s1 - s0
            profs_c: List[SnowProfile] = []
            X_tw = np.zeros((m_len, 15), dtype=np.float32)
            X_bera = np.zeros((m_len, 3), dtype=np.float32)
            drift_c = np.zeros(m_len, dtype=np.float32)
            sn72_c = np.zeros(m_len, dtype=np.float32)
            lee_c = np.zeros(m_len, dtype=np.float32)

            for j in range(m_len):
                i = s0 + j
                mk = ALPS_MASSIFS[int(m_idx_pix[i])]
                mm = m_meta[mk]
                zi = float(z_f[i])
                se = 2100 if zi < 2300.0 else 2500
                mi = mm["m21"] if se == 2100 else mm["m25"]
                wdir = float(mm["m25"]["wind72_dir_from_deg"])
                asp8 = azimuth_to_aspect_8(float(asp_f[i]))
                lee_i = compute_lee_alignment(float(asp_f[i]), wdir)
                pmap = all_profs[mk]
                base_p = pmap.get((se, ASPECT_TO_4[asp8]), next(iter(pmap.values())))

                if is_d3:
                    profs_c.append(add_storm_slab(base_p, lee_i, float(sx_f[i])))
                    sn24_i, sn72_i, vwmax_i, drift_i, ta_i = 18.0, 42.0, 14.0, 32.0, -5.0
                    d_lvl = 3 if zi >= 1800.0 else 2
                    in_c = 1 if (lee_i > -0.15 or asp8 in {"N", "NE", "NW"}) else 0
                else:
                    profs_c.append(base_p)
                    sn24_i = float(mi["snow24_mm"])
                    sn72_i = max(float(mi["snow72_mm"]), 0.0)
                    vwmax_i = float(mi["vw72_max"])
                    drift_i = max(float(mi["wind_drift_idx"]), 0.0)
                    ta_i = float(mi["ta24_mean"])
                    d_lvl = mm["r1"] if zi < mm["alt"] else mm["r2"]
                    in_c = 1 if asp8 in mm["crit"] else 0

                d_bera_all[i] = d_lvl
                in_crit_all[i] = in_c
                lee_c[j], drift_c[j], sn72_c[j] = lee_i, drift_i, sn72_i
                X_tw[j] = [
                    float(sl_f[i]), float(curv_f[i]), float(tpi_f[i]), float(tri_f[i]), zi,
                    math.cos(math.radians(float(asp_f[i]))), math.sin(math.radians(float(asp_f[i]))),
                    sn24_i, sn72_i, vwmax_i, drift_i, ta_i, lee_i, float(sx_f[i]), drift_i * max(lee_i, 0.0),
                ]
                X_bera[j] = [float(d_lvl), float(in_c), float(d_lvl * in_c)]

            out = bundle.predict_grid(
                profiles=profs_c, slopes=slopes_eff[s0:s1], X_tw_raw=X_tw,
                wind_drift_raw=drift_c, lee=lee_c, sx=sx_f[s0:s1], snow72_raw=sn72_c, X_bera_raw=X_bera,
            )
            p9_all[s0:s1] = out["p_b9_emp"]
            p8_all[s0:s1] = out["p_b8_emp"]
            trig = out["pred_b4"].trigger
            dom = trig.dominant_layer_idx.detach().cpu().numpy()
            ridx = np.arange(m_len)
            ssk_all[s0:s1] = trig.skier_stability_mean.detach().cpu().numpy()[ridx, dom]
            ac_all[s0:s1] = trig.critical_crack_length.detach().cpu().numpy()[ridx, dom]

        return p9_all, p8_all, ssk_all, ac_all, d_bera_all, in_crit_all

    p9_l, p8_l, ssk_l, ac_l, db_l, ic_l = _run_scenario(False)
    p9_3, p8_3, ssk_3, ac_3, db_3, ic_3 = _run_scenario(True)

    # Pack (d_bera << 1) | in_crit into 1 compact byte per pixel (works seamlessly for multi-massif Alps!)
    bera_bits_live = (db_l << 1) | ic_l
    bera_bits_d3 = (db_3 << 1) | ic_3

    osm_uri = fetch_osm_basemap(bounds, zoom=osm_zoom, size=osm_size, quality=80)

    steep = sl_f >= 30
    print(
        f"  -> {key}: {grid_n}x{grid_n} (step {derivs['step_m']}m), slopes>=30°={100*steep.mean():.1f}%, "
        f"LIVE B9={100*p9_l[steep].min():.1f}..{100*p9_l[steep].max():.1f}% | "
        f"D3 B9={100*p9_3[steep].min():.1f}..{100*p9_3[steep].max():.1f}% | OSM={len(osm_uri)/1024:.0f} KB",
        flush=True,
    )

    ref_m = m_meta[ref_massif]
    return {
        "key": key,
        "name": name,
        "subtitle": subtitle,
        "n": grid_n,
        "step_m": derivs["step_m"],
        "bounds": [lat_min, lat_max, lon_min, lon_max],
        "multi_massif": fixed_massif is None,
        "bera": {
            "risque": ref_m["rmax"],
            "date": ref_m["date"],
            "label": "Multi-massifs (BERA 2–3)" if fixed_massif is None else f"Risque {ref_m['rmax']}/5",
        },
        "meteo": {
            "snow72": round(float(ref_m["m25"]["snow72_mm"]), 1),
            "vw": round(float(ref_m["m25"]["vw72_mean"]), 1),
            "wind_dir": round(ref_wind_dir, 0),
        },
        "osm_bg": osm_uri,
        "b64": {
            "z": b64_u16(z_f),
            "sl": b64_u8(sl_f),
            "asp2": b64_u8(asp_f / 2.0),
            "sx40": b64_u8(np.clip(sx_f, -40, 40) + 40.0),
            "midx": b64_u8(m_idx_pix),
            "blive": b64_u8(bera_bits_live),
            "bd3": b64_u8(bera_bits_d3),
            "p9_live": b64_u8(p9_l * 500.0),
            "ssk_live": b64_u8(ssk_l * 50.0),
            "ac_live": b64_u8(ac_l * 100.0),
            "p9_d3": b64_u8(p9_3 * 500.0),
            "ssk_d3": b64_u8(ssk_3 * 50.0),
            "ac_d3": b64_u8(ac_3 * 100.0),
        },
    }


def main() -> None:
    brief = json.loads((ROOT / "data/processed/live_daily_briefing.json").read_text(encoding="utf-8"))
    calib = json.loads((ROOT / "data/processed/empirical_calibration_report.json").read_text(encoding="utf-8"))
    bundle = load_hybrid_live_bundle(ROOT / "data/processed/nivodiff_9y_calibrated.pt")
    all_profs = {m: _load_latest_live_profiles(ROOT / "data/processed/live_snowpack", m) for m in ALPS_MASSIFS}

    regions = {}
    # 1. Tout Belledonne (43 km x 33 km, Chamrousse -> Grand Pic -> Sept-Laux -> Glandon -> Allevard)
    regions["belledonne_all"] = build_region(
        key="belledonne_all",
        name="Tout Belledonne (43 × 33 km)",
        subtitle="Chamrousse · Grand Pic · Sept-Laux · Glandon · Allevard",
        bounds=(45.05, 45.44, 5.84, 6.26),
        grid_n=116,
        osm_zoom=12,
        osm_size=840,
        fixed_massif="belledonne",
        brief=brief,
        bundle=bundle,
        all_profs=all_profs,
    )
    # 2. Toutes les Alpes du Nord (5 massifs: Belledonne, Oisans, Vanoise, Aravis, Mont-Blanc)
    regions["alpes_nord"] = build_region(
        key="alpes_nord",
        name="Toutes les Alpes du Nord (5 massifs)",
        subtitle="Belledonne · Oisans/Lautaret · Vanoise · Aravis · Mont-Blanc",
        bounds=(45.005, 45.995, 5.80, 6.995),
        grid_n=120,
        osm_zoom=10,
        osm_size=840,
        fixed_massif=None,
        brief=brief,
        bundle=bundle,
        all_profs=all_profs,
    )
    # 3. Zoom Haute Résolution · Belledonne Centre (Grand Colon / Croix de Belledonne / Pra / Chamrousse)
    regions["belledonne_zoom"] = build_region(
        key="belledonne_zoom",
        name="Zoom Belledonne Centre (12 × 12 km)",
        subtitle="Chamrousse · Lacs Robert · Grand Colon · Croix de Belledonne",
        bounds=(45.10, 45.21, 5.88, 6.03),
        grid_n=96,
        osm_zoom=13,
        osm_size=820,
        fixed_massif="belledonne",
        brief=brief,
        bundle=bundle,
        all_profs=all_profs,
    )

    out_payload = {
        "massif_names": [STUDY_MASSIFS[m].name for m in ALPS_MASSIFS],
        "sectors": regions,
        "calib": {
            "n": calib["n_eval"],
            "base": calib["base_rate"],
            "ece_cal": calib["b9_calibrated_nested_oof"]["ece"],
            "brier_cal": calib["b9_calibrated_nested_oof"]["brier"],
            "bins": [
                [round(100 * b["pred_mean"], 1), round(100 * b["obs_rate"], 1), b["n"]]
                for b in calib["b9_calibrated_nested_oof"]["bins"]
            ],
        },
    }
    out_path = ROOT / "data/processed/alpine_maps_compact.json"
    out_path.write_text(json.dumps(out_payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
