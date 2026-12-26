"""Live daily backcountry skier forecaster: Open-Meteo (AROME/ERA5) + SNOWPACK 3.7.0 + NivoDiff + BERA."""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import torch

from nivodiff.data.bera import BeraRecord, list_archive_entries, parse_bera_xml
from nivodiff.data.massifs import ASPECT_TO_DEG, ASPECTS_8, STUDY_MASSIFS
from nivodiff.data.snowpack_io import GRAIN_TYPES, SnowProfile, collate_profiles, parse_snowpack_pro
from nivodiff.data.snowpack_runner import (
    OPEN_METEO_HOURLY_VARS,
    compute_ilwr_konzelmann,
    run_snowpack_season,
)
from nivodiff.data.terrain import compute_lee_alignment
from nivodiff.models.fracture_net import DiffFractureSlabModel

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_METEOFRANCE_URL = "https://api.open-meteo.com/v1/meteofrance"
BRA_ARCHIVE_BASE = "https://files.data.gouv.fr/meteofrance/data/BULLETIN/BRA"

ASPECT_TO_4: Dict[str, str] = {
    "N": "N",
    "NE": "N",
    "NW": "N",
    "E": "E",
    "SE": "S",
    "S": "S",
    "SW": "S",
    "W": "W",
}


_HTTP_LOCK = __import__("threading").Lock()


def _get_json_with_retry(url: str, params: Dict[str, Any], max_retries: int = 5) -> Dict[str, Any]:
    import time

    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            with _HTTP_LOCK:
                time.sleep(0.35)
                resp = requests.get(url, params=params, timeout=30)
            if resp.status_code == 429 or resp.status_code >= 500:
                time.sleep(2.0 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException as exc:
            last_err = exc
            time.sleep(2.0 * (attempt + 1))
    if last_err is not None:
        raise last_err
    raise RuntimeError(f"Failed GET {url}")


def fetch_live_season_meteo(
    massif_key: str,
    elevation_m: int,
    target_date: dt.date,
    season_start: Optional[dt.date] = None,
) -> pd.DataFrame:
    """Stitch Open-Meteo Historical Archive (Oct 1 .. T-5d) with Météo-France AROME/ARPEGE live feed."""
    m = STUDY_MASSIFS[massif_key]
    if season_start is None:
        start_yr = target_date.year if target_date.month >= 9 else target_date.year - 1
        season_start = dt.date(start_yr, 10, 1)

    # Archive lags ~5 days behind today; overlap ensures seamless stitching
    today = dt.date.today()
    archive_end = min(target_date, today - dt.timedelta(days=5))
    frames: List[pd.DataFrame] = []

    from nivodiff.data.snowpack_runner import open_meteo_to_dataframe

    if archive_end >= season_start and (target_date <= today - dt.timedelta(days=5) or (today - season_start).days > 90):
        arch_json = _get_json_with_retry(
            OPEN_METEO_ARCHIVE_URL,
            params={
                "latitude": m.lat_center,
                "longitude": m.lon_center,
                "elevation": elevation_m,
                "start_date": season_start.isoformat(),
                "end_date": archive_end.isoformat(),
                "hourly": ",".join(OPEN_METEO_HOURLY_VARS),
                "wind_speed_unit": "ms",
                "timezone": "UTC",
            },
        )
        frames.append(open_meteo_to_dataframe(arch_json))

    # Append live Météo-France AROME/ARPEGE feed only when target_date overlaps the recent 92-day live window
    if target_date > today - dt.timedelta(days=5) or not frames:
        days_back = min(92, max(10, (today - max(season_start, archive_end)).days + 2))
        live_json = _get_json_with_retry(
            OPEN_METEO_METEOFRANCE_URL,
            params={
                "latitude": m.lat_center,
                "longitude": m.lon_center,
                "elevation": elevation_m,
                "hourly": ",".join(OPEN_METEO_HOURLY_VARS),
                "past_days": days_back,
                "forecast_days": 3,
                "wind_speed_unit": "ms",
                "timezone": "UTC",
            },
        )
        frames.append(open_meteo_to_dataframe(live_json))

    df_all = pd.concat(frames, ignore_index=True)
    df_all = df_all.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True)
    df_all = df_all[df_all["timestamp"] >= pd.Timestamp(season_start.isoformat(), tz="UTC") - pd.Timedelta(days=1)].reset_index(drop=True)
    df_all = df_all.ffill().bfill()
    return df_all


def fetch_latest_bera_for_massif(massif_key: str, target_date: dt.date, max_lookback_days: int = 5) -> Optional[BeraRecord]:
    """Fetch the most recent Météo-France BERA XML for massif_key up to target_date."""
    from nivodiff.data.bera import _extract_xml_massif_token, canonical_massif

    m = STUDY_MASSIFS[massif_key]
    # 1) When querying near today, try Météo-France's official real-time XML feed first
    if abs((dt.date.today() - target_date).days) <= 1:
        live_url = f"https://api.meteofrance.com/files/mountain/bulletins/BRA{m.bera_code:02d}.xml"
        try:
            resp = requests.get(live_url, timeout=10)
            if resp.status_code == 200:
                rec = parse_bera_xml(resp.content)
                valid_ymd = (rec.date_validite or "")[:10]
                if valid_ymd and valid_ymd >= (target_date - dt.timedelta(days=14)).isoformat():
                    return rec
        except Exception:
            pass

    # 2) Exact canonical-token lookup in data.gouv.fr archive (no substring collision, picks latest intraday XML)
    for delta in range(max_lookback_days + 1):
        d = target_date - dt.timedelta(days=delta)
        url_dir = f"{BRA_ARCHIVE_BASE}/{d.year:04d}/{d.month:02d}/{d.day:02d}/xml/"
        try:
            entries = list_archive_entries(url_dir, timeout=10.0)
        except Exception:
            continue
        matched: List[Tuple[str, str]] = []
        for ent in entries:
            decoded = requests.utils.unquote(ent)
            if not decoded.lower().endswith(".xml"):
                continue
            fname = decoded.rsplit("/", 1)[-1]
            tok = _extract_xml_massif_token(fname)
            cand_key, _ = canonical_massif(-1, tok)
            if cand_key == massif_key:
                matched.append((fname, ent))
        if matched:
            matched.sort(key=lambda pair: pair[0], reverse=True)
            for _, best_ent in matched:
                full_url = f"https://files.data.gouv.fr{best_ent}" if best_ent.startswith("/") else f"{url_dir}{best_ent}"
                try:
                    resp = requests.get(full_url, timeout=15)
                    resp.raise_for_status()
                    return parse_bera_xml(resp.content)
                except Exception:
                    continue
    return None


def compute_recent_meteo_summary(df_meteo: pd.DataFrame, target_date: dt.date) -> Dict[str, float]:
    """Compute 24h/72h snow, temperature, wind speed, and U^3 dominant wind direction up to target_date."""
    ts_col = "timestamp" if "timestamp" in df_meteo.columns else "time"
    ta_col = "temperature_c" if "temperature_c" in df_meteo.columns else "TA"
    p_col = "precip_mm" if "precip_mm" in df_meteo.columns else "PSUM"
    vw_col = "wind_ms" if "wind_ms" in df_meteo.columns else "VW"
    dw_col = "wind_dir_deg" if "wind_dir_deg" in df_meteo.columns else "DW"

    t_end = pd.Timestamp(target_date.isoformat(), tz="UTC") + pd.Timedelta(hours=12)
    t_72 = t_end - pd.Timedelta(hours=72)
    t_24 = t_end - pd.Timedelta(hours=24)

    w72 = df_meteo[(df_meteo[ts_col] > t_72) & (df_meteo[ts_col] <= t_end)]
    w24 = df_meteo[(df_meteo[ts_col] > t_24) & (df_meteo[ts_col] <= t_end)]
    if w72.empty:
        w72 = df_meteo.tail(72)
    if w24.empty:
        w24 = df_meteo.tail(24)

    ta_c_24 = w24[ta_col].to_numpy() - (273.15 if ta_col == "TA" else 0.0)
    ta_c_72 = w72[ta_col].to_numpy() - (273.15 if ta_col == "TA" else 0.0)
    snow24 = float(np.where(ta_c_24 <= 1.0, w24[p_col].to_numpy(), 0.0).sum())
    snow72 = float(np.where(ta_c_72 <= 1.0, w72[p_col].to_numpy(), 0.0).sum())
    vw72_mean = float(w72[vw_col].mean())
    vw72_max = float(w72[vw_col].max())
    ta24_mean = float(ta_c_24.mean())

    vw_arr = np.clip(w72[vw_col].to_numpy(), 0.0, None)
    dw_rad = np.deg2rad(w72[dw_col].to_numpy())
    flux = np.power(vw_arr, 3.0)
    ux = float((flux * np.sin(dw_rad)).sum())
    uy = float((flux * np.cos(dw_rad)).sum())
    wind_dir_from_deg = (math.degrees(math.atan2(ux, uy)) + 360.0) % 360.0

    return {
        "snow24_mm": round(snow24, 1),
        "snow72_mm": round(snow72, 1),
        "vw72_mean": round(vw72_mean, 1),
        "vw72_max": round(vw72_max, 1),
        "ta24_mean": round(ta24_mean, 1),
        "wind_drift_idx": round(snow72 * vw72_mean / 10.0, 2),
        "wind72_dir_from_deg": round(wind_dir_from_deg, 1),
    }


def load_hybrid_live_bundle(ckpt_path: Path):
    """Load a calibrated NivoDiff (v2/v3/v4) HybridLiveBundle and its empirical Platt calibrators."""
    from nivodiff.eval.calibration import PlattCalibrator
    from nivodiff.models.hybrid import HybridLiveBundle

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = DiffFractureSlabModel(
        terrain_dim=int(ckpt["terrain_dim"]),
        n_quadrature=int(ckpt.get("n_quadrature", 5)),
        base_sigma=0.25,
        learnable_constitutive=True,
        learn_terrain_variability=bool(ckpt.get("learn_terrain_variability", True)),
        use_wind_slab=True,
        use_overburden_sintering=bool(ckpt.get("use_overburden_sintering", True)),
        use_richter_fwl=bool(ckpt.get("use_richter_fwl", False)),
        use_ski_penetration=bool(ckpt.get("use_ski_penetration", False)),
        use_depth_window=bool(ckpt.get("use_depth_window", False)),
        learn_cohesion_gate=bool(ckpt.get("learn_cohesion_gate", False)),
        hidden_dim=int(ckpt.get("hidden_dim", 24)),
        max_abs_log_delta=float(ckpt.get("max_abs_log_delta", 1.2)),
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    from nivodiff.data.bera_text import BeraTfidfScorer

    b8_cal = PlattCalibrator.from_dict(ckpt["b8_calibrator"]) if ckpt.get("b8_calibrator") else None
    b9_cal = PlattCalibrator.from_dict(ckpt["b9_calibrator"]) if ckpt.get("b9_calibrator") else None
    bera_tfidf = (
        BeraTfidfScorer.from_dict(ckpt["bera_tfidf_scorer"])
        if isinstance(ckpt.get("bera_tfidf_scorer"), dict)
        else None
    )
    w8_st = ckpt.get("b8_weight_skitour")
    w9_st = ckpt.get("b9_weight_skitour")
    pr_c2c = ckpt.get("prior_logit_c2c")
    pr_st = ckpt.get("prior_logit_skitour")
    return HybridLiveBundle(
        b4_model=model,
        scaler_mean=np.asarray(ckpt["scaler_mean"], dtype=np.float32),
        scaler_scale=np.asarray(ckpt["scaler_scale"], dtype=np.float32),
        b8_gbdt=ckpt.get("b8_gbdt"),
        b9_gbdt=ckpt.get("b9_gbdt"),
        b8_gbdt_skitour=ckpt.get("b8_gbdt_skitour"),
        b9_gbdt_skitour=ckpt.get("b9_gbdt_skitour"),
        b8_weight_skitour=0.0 if w8_st is None else float(w8_st),
        b9_weight_skitour=0.0 if w9_st is None else float(w9_st),
        prior_logit_c2c=-2.0708 if pr_c2c is None else float(pr_c2c),
        prior_logit_skitour=-3.5418 if pr_st is None else float(pr_st),
        uses_native_stability=bool(ckpt.get("uses_native_stability", False)),
        uses_surface_kinematics=bool(ckpt.get("uses_surface_kinematics", False)),
        uses_weac3=bool(ckpt.get("uses_weac3", False)),
        uses_nivose_ri=bool(ckpt.get("uses_nivose_ri", False)),
        uses_richter_in_analytical=bool(ckpt.get("uses_richter_in_analytical", False)),
        uses_snowpack_dynamics=bool(ckpt.get("uses_snowpack_dynamics", False)),
        snowpack_dynamics_cols=tuple(ckpt.get("snowpack_dynamics_cols") or ()),
        uses_bera_text=bool(ckpt.get("uses_bera_text", False)),
        uses_bera_trends=bool(ckpt.get("uses_bera_trends", False)),
        bera_text_cols=tuple(ckpt.get("bera_text_cols") or ()),
        bera_tfidf_scorer=bera_tfidf,
        b1_scaler=ckpt.get("b1_scaler"),
        b1_logreg=ckpt.get("b1_logreg"),
        b8_calibrator=b8_cal,
        b9_calibrator=b9_cal,
        b8_weight_b4=float(ckpt.get("b8_weight_b4", 0.30)),
        b9_weight_bera=float(ckpt.get("b9_weight_bera", 0.50)),
        b9_weight_b4=float(ckpt.get("b9_weight_b4", 0.0)),
    )


def load_calibrated_model(ckpt_path: Path) -> Tuple[DiffFractureSlabModel, np.ndarray, np.ndarray]:
    """Load the 9-winter calibrated DiffFractureSlabModel and terrain feature scaler."""
    bundle = load_hybrid_live_bundle(ckpt_path)
    return bundle.b4_model, bundle.scaler_mean, bundle.scaler_scale


def generate_live_massif_briefing(
    massif_key: str,
    target_date: dt.date,
    ckpt_path: Path,
    work_root: Path,
    elevations: Tuple[int, ...] = (2100, 2500),
) -> Dict[str, Any]:
    """Run live SNOWPACK 3.7.0 + NivoDiff v4 / B8 Hybrid / B9 BERA+Hybrid for one massif on target_date."""
    m = STUDY_MASSIFS[massif_key]
    bundle = load_hybrid_live_bundle(ckpt_path)

    start_yr = target_date.year if target_date.month >= 9 else target_date.year - 1
    season_start = dt.date(start_yr, 10, 1)
    sim_end = target_date + dt.timedelta(days=1)

    bera = fetch_latest_bera_for_massif(massif_key, target_date)

    elev_blocks: Dict[str, Any] = {}
    for elev in elevations:
        df_meteo = fetch_live_season_meteo(massif_key, elev, target_date, season_start=season_start)
        meteo_sum = compute_recent_meteo_summary(df_meteo, target_date)

        # Run SLF SNOWPACK 3.7.0 up to target_date + 1d
        res = run_snowpack_season(
            massif_key=massif_key,
            elevation_m=elev,
            season_label=f"{start_yr}-{start_yr+1}_live",
            start_date=season_start.isoformat(),
            end_date=sim_end.isoformat(),
            meteo_df=df_meteo,
            work_root=work_root,
        )

        # Parse 4 virtual slopes (N, E, S, W at 38 deg) for latest snow-covered profile <= target_date
        from nivodiff.data.native_stability import parse_latest_pro_kinematics, parse_latest_pro_stability
        from nivodiff.data.snowpack_io import parse_latest_snowpack_profile

        slope_profiles: Dict[str, SnowProfile] = {}
        slope_nat: Dict[str, np.ndarray] = {}
        slope_kin: Dict[str, np.ndarray] = {}
        target_ymd = target_date.isoformat()
        for asp_4, pro_path in res.pro_files.items():
            if asp_4 == "FLAT":
                continue
            latest_p = parse_latest_snowpack_profile(pro_path, max_date=target_ymd)
            if latest_p is not None:
                slope_profiles[asp_4] = latest_p
                slope_nat[asp_4] = parse_latest_pro_stability(pro_path)
                slope_kin[asp_4] = parse_latest_pro_kinematics(pro_path)

        # Build stratigraphy payload for interactive visualization (top-to-bottom layers)
        stratigraphy: Dict[str, Any] = {}
        for asp_4, prof in slope_profiles.items():
            layers = []
            depth_top = 0.0
            for j in range(prof.num_layers):
                h_cm = float(prof.thickness[j]) * 100.0
                layers.append(
                    {
                        "z_top_cm": round(depth_top, 1),
                        "h_cm": round(h_cm, 1),
                        "rho": round(float(prof.density[j]), 0),
                        "temp_c": round(float(prof.temperature[j]) - 273.15, 1),
                        "grain": GRAIN_TYPES[int(prof.grain_type[j])],
                        "grain_mm": round(float(prof.grain_size[j]) * 1000.0, 2),
                        "lwc_pct": round(float(prof.lwc[j]) * 100.0, 2),
                    }
                )
                depth_top += h_cm
            stratigraphy[asp_4] = {
                "total_depth_cm": round(prof.total_depth * 100.0, 1),
                "timestamp": prof.timestamp,
                "layers": layers,
            }

        # Evaluate calibrated NivoDiff across 8 aspects x 3 slopes x 3 shelter regimes
        grid_rows: List[Dict[str, Any]] = []
        profs_eval: List[SnowProfile] = []
        nat_eval: List[np.ndarray] = []
        kin_eval: List[np.ndarray] = []
        slopes_eval: List[float] = []
        tw_eval: List[List[float]] = []
        bera_eval: List[List[float]] = []
        drift_eval: List[float] = []
        snow72_eval: List[float] = []
        lee_eval: List[float] = []
        sx_eval: List[float] = []
        meta_eval: List[Tuple[str, float, str, float]] = []

        shelter_regimes = [("exposed", -12.0), ("neutral", 0.0), ("sheltered", 15.0)]
        slope_angles = [32.0, 38.0, 42.0]
        default_nat = next(iter(slope_nat.values()), np.full(5, np.nan, dtype=np.float32))
        default_kin = next(iter(slope_kin.values()), np.full(2, np.nan, dtype=np.float32))

        for asp8 in ASPECTS_8:
            asp4 = ASPECT_TO_4[asp8]
            prof = slope_profiles.get(asp4) or next(iter(slope_profiles.values()), None)
            if prof is None:
                continue
            nat_v = slope_nat.get(asp4, default_nat)
            kin_v = slope_kin.get(asp4, default_kin)
            asp_deg = ASPECT_TO_DEG[asp8]
            lee = compute_lee_alignment(asp_deg, meteo_sum["wind72_dir_from_deg"])
            if bera is not None:
                d_val, crit_flag = bera.danger_at(elev, asp8)
                bera_danger_elev = float(d_val if d_val is not None else (bera.risque_maxi or 2))
                bera_rmax = float(bera.risque_maxi or bera_danger_elev)
                in_crit = 1.0 if crit_flag else 0.0
            else:
                bera_danger_elev = 2.0
                bera_rmax = 2.0
                in_crit = 0.0
            for s_deg in slope_angles:
                for sh_name, sx_deg in shelter_regimes:
                    profs_eval.append(prof)
                    nat_eval.append(nat_v)
                    kin_eval.append(kin_v)
                    slopes_eval.append(s_deg)
                    drift_val = max(meteo_sum["wind_drift_idx"], 0.0)
                    snow72_val = max(meteo_sum["snow72_mm"], 0.0)
                    tw_vec = [
                        s_deg,
                        0.0 if sh_name == "neutral" else (-0.015 if sh_name == "sheltered" else 0.015),
                        -12.0 if sh_name == "sheltered" else (12.0 if sh_name == "exposed" else 0.0),
                        25.0,
                        float(elev),
                        math.cos(math.radians(asp_deg)),
                        math.sin(math.radians(asp_deg)),
                        meteo_sum["snow24_mm"],
                        snow72_val,
                        meteo_sum["vw72_max"],
                        drift_val,
                        meteo_sum["ta24_mean"],
                        lee,
                        sx_deg,
                        drift_val * max(lee, 0.0),
                    ]
                    tw_eval.append(tw_vec)
                    bera_eval.append([
                        bera_danger_elev,
                        in_crit,
                        bera_danger_elev * in_crit,
                        bera_rmax,
                        bera_rmax - bera_danger_elev,
                    ])
                    drift_eval.append(drift_val)
                    snow72_eval.append(snow72_val)
                    lee_eval.append(lee)
                    sx_eval.append(sx_deg)
                    meta_eval.append((asp8, s_deg, sh_name, sx_deg))

        if profs_eval:
            out_grid = bundle.predict_grid(
                profiles=profs_eval,
                slopes=np.asarray(slopes_eval, dtype=np.float32),
                X_tw_raw=np.asarray(tw_eval, dtype=np.float32),
                wind_drift_raw=np.asarray(drift_eval, dtype=np.float32),
                lee=np.asarray(lee_eval, dtype=np.float32),
                sx=np.asarray(sx_eval, dtype=np.float32),
                snow72_raw=np.asarray(snow72_eval, dtype=np.float32),
                X_bera_raw=np.asarray(bera_eval, dtype=np.float32) if bera is not None else None,
                X_native_raw=np.asarray(nat_eval, dtype=np.float32),
                X_kin_raw=np.asarray(kin_eval, dtype=np.float32),
            )
            pred = out_grid["pred_b4"]
            p_b4 = out_grid["p_b4"]
            p_b8 = out_grid["p_b8_emp"]
            p_b9 = out_grid["p_b9_emp"]
            p_b1 = out_grid["p_b1"]
            trig = pred.trigger
            dom = trig.dominant_layer_idx
            for i, (asp8, s_deg, sh_name, sx_deg) in enumerate(meta_eval):
                k = int(dom[i].item())
                prof_i = profs_eval[i]
                z_wl_cm = float(np.sum(prof_i.thickness[:k]) * 100.0)
                wl_grain = GRAIN_TYPES[int(prof_i.grain_type[k])]
                grid_rows.append(
                    {
                        "aspect": asp8,
                        "slope_deg": s_deg,
                        "shelter": sh_name,
                        "sx_deg": sx_deg,
                        "p_slab": round(float(p_b4[i]), 4),
                        "p_b4": round(float(p_b4[i]), 4),
                        "p_b8": round(float(p_b8[i]), 4),
                        "p_b9": round(float(p_b9[i]), 4),
                        "p_b1": round(float(p_b1[i]), 4) if p_b1 is not None else None,
                        "p_skier": round(float(trig.p_skier_slab[i].item()), 4),
                        "p_nat": round(float(trig.p_natural_slab[i].item()), 4),
                        "p_init_ambient": round(float(trig.p_init_mean_depth[i, k].item()), 4),
                        "p_init_thin": round(float(trig.p_init_layer[i, k].item()), 4),
                        "p_prop": round(float(trig.p_prop_layer[i, k].item()), 4),
                        "s_sk": round(float(trig.skier_stability_mean[i, k].item()), 2),
                        "a_c_m": round(float(trig.critical_crack_length[i, k].item()), 3),
                        "wl_grain": wl_grain,
                        "wl_depth_cm": round(z_wl_cm, 1),
                        "lee_factor": round(float(pred.wind_slab.lee_factor[i].item()), 2),
                        "wind_drho": round(float(pred.wind_slab.mean_surface_delta_rho[i].item()), 1),
                    }
                )

        elev_blocks[str(elev)] = {
            "meteo_72h": meteo_sum,
            "stratigraphy": stratigraphy,
            "grid": grid_rows,
        }

    bera_payload: Optional[Dict[str, Any]] = None
    if bera is not None:
        bera_payload = {
            "date_bulletin": bera.date_bulletin,
            "date_validite": bera.date_validite,
            "risque_maxi": bera.risque_maxi,
            "risque_1": bera.risque_1,
            "risque_2": bera.risque_2,
            "altitude_limit": bera.altitude_limit,
            "loc_1": bera.loc_1,
            "loc_2": bera.loc_2,
            "sat_1": bera.sat_1,
            "sat_2": bera.sat_2,
            "aspects": bera.aspects,
            "texte_accidentel": bera.texte_accidentel,
            "texte_naturel": bera.texte_naturel,
        }

    return {
        "massif": massif_key,
        "name": m.name,
        "mountain": m.mountain,
        "target_date": target_date.isoformat(),
        "bera": bera_payload,
        "elevations": elev_blocks,
    }
