#!/usr/bin/env python3
"""Unified, leak-free evaluation & CV augmentation benchmark for localized avalanche incidents.

Works identically for:
  1. **Camptocamp Sérac** (`--source serac`): harvests/loads public xreports across all 36 French massifs.
  2. **Data-Avalanche.org** (`--source data_avalanche --input <path>`): ingests an authorized
     CSV / JSON / GeoJSON / Parquet export with automatic French/English column & Lambert-93 handling.

Performs four rigorous, zero-leakage analyses on the 9-winter French study window (2016–2025):
  1. Strict spatio-temporal deduplication against Camptocamp (n=6,931) & Skitour (n=14,638) outings.
  2. Crown terrain fidelity check: reported release slope vs Copernicus 30 m stencil vs IGN ~8 m RGE ALTI.
  3. Zero-shot localized-incident benchmark: evaluates the frozen deployed 3-band NivoDiff model
     (0% BERA & +BERA) vs Structured BERA when separating strictly unseen dry-snow incidents (y=1)
     from exposure-controlled confirmed RAS ski outings (C2C RAS & Skitour RAS) with paired bootstrap CIs.
  4. Leak-free 9-winter LOSO & 7-Region Spatial CV augmentation test: checks whether adding
     strictly training-fold localized dry-snow incidents improves C2C & Skitour Task B AUROC / FoM@80.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from nivodiff.data.avalanche_events import (
    deduplicate_events_against_outings,
    harvest_serac_avalanche_events,
    load_data_avalanche_export,
)
from nivodiff.data.bera import BeraRecord
from nivodiff.data.bera_text import (
    BERA_TEXT_SCALAR_COLS,
    BERA_TOP6_TEXT_COLS,
    BeraTfidfScorer,
    build_bera_enriched_table,
    extract_bera_text_features_for_df,
    get_bera_stop_words,
)
from nivodiff.data.ign_terrain_8m import IGN_TERRAIN_8M_ALL_COLS, extract_ign_8m_for_points
from nivodiff.data.massifs import ALL_FRANCE_MASSIFS, ASPECT_TO_DEG, ASPECTS_8
from nivodiff.data.safran_lite import SafranLiteOI
from nivodiff.data.snowpack_dynamics import SNOWPACK_DYNAMICS_PROD_COLS, extract_snowpack_dynamics_matrix, select_dynamics_cols
from nivodiff.data.snowpack_runner import SnowpackArchive, nearest_massif_elevation_m
from nivodiff.data.terrain import (
    azimuth_to_aspect_8,
    enrich_dataframe_with_horizons,
    enrich_dataframe_with_terrain,
)
from nivodiff.eval.calibration import PlattCalibrator
from nivodiff.eval.pareto import compute_pareto_frontier, leave_one_season_out
from nivodiff.live.forecaster import ASPECT_TO_4
from nivodiff.models.hybrid import _blend_centered_log_odds
from scripts.eval_v5_era5_nivose import _align_df_to_v5_archive, _build_56_features, _build_sp_lookup
from scripts.run_france_benchmark_9y import PROC_DIR, make_geographic_cluster_splits
from scripts.run_study_benchmark_9y import paired_bootstrap_ci
from scripts.train_v3_france import _make_v3_gbdt_0pct
from scripts.train_v4_france import WEIGHT_SKITOUR, _logit_scalar, _run_two_head_cv
from scripts.train_v5e_france import (
    V5_4B_ARCHIVE_DIR,
    _aspect_deg_from_df,
    _bera_docs_for_df,
    _elev_from_df,
    _extract_or_load_sp_dynamics,
    _run_two_head_cv_with_tfidf,
)

RAW_DIR = ROOT / "data" / "raw"
CKPT_PATH = ROOT / "models" / "nivodiff_france_9y_v5e_3band_calibrated.pt"


def _attach_bera_fields(df: pd.DataFrame, bera_raw: pd.DataFrame) -> pd.DataFrame:
    """Attach site-specific BERA danger & critical aspect matching BeraRecord.danger_at."""
    out = df.copy()
    lookup: Dict[Tuple[str, str], BeraRecord] = {}
    for r in bera_raw.itertuples(index=False):
        aspects = {a: bool(getattr(r, f"aspect_{a}", False)) for a in ASPECTS_8}
        rec = BeraRecord(
            massif_id=int(r.massif_id) if pd.notna(r.massif_id) else 0,
            massif_name=str(r.massif_name),
            date_bulletin=str(r.date_bulletin),
            date_validite=str(r.date_validite),
            risque_maxi=int(r.risque_maxi) if pd.notna(r.risque_maxi) and int(r.risque_maxi) > 0 else None,
            risque_1=int(r.risque_1) if pd.notna(r.risque_1) and int(r.risque_1) > 0 else None,
            risque_2=int(r.risque_2) if pd.notna(r.risque_2) and int(r.risque_2) > 0 else None,
            altitude_limit=int(r.altitude_limit) if pd.notna(r.altitude_limit) and float(r.altitude_limit) > 0 else None,
            loc_1=str(r.loc_1 or ""),
            loc_2=str(r.loc_2 or ""),
            risque_j2=int(r.risque_j2) if pd.notna(r.risque_j2) and int(r.risque_j2) > 0 else None,
            sat_1=int(r.sat_1) if pd.notna(r.sat_1) else None,
            sat_2=int(r.sat_2) if pd.notna(r.sat_2) else None,
            aspects=aspects,
            limite_neige_nord=int(r.limite_neige_nord) if pd.notna(r.limite_neige_nord) else None,
            limite_neige_sud=int(r.limite_neige_sud) if pd.notna(r.limite_neige_sud) else None,
            texte_accidentel=str(r.texte_accidentel or ""),
            texte_naturel=str(r.texte_naturel or ""),
            texte_stabilite=str(r.texte_stabilite or ""),
        )
        lookup[(str(r.massif), str(r.valid_date)[:10])] = rec

    d_site, r_max, in_crit = [], [], []
    for r in out.itertuples(index=False):
        d_iso = pd.to_datetime(r.date).strftime("%Y-%m-%d")
        rec = lookup.get((str(r.massif), d_iso))
        if rec is None:
            d_site.append(np.nan)
            r_max.append(np.nan)
            in_crit.append(False)
            continue
        z = float(r.elevation_max) if pd.notna(r.elevation_max) else float(r.dem_elevation_m or 2300.0)
        asp = str(r.aspect) if pd.notna(r.aspect) else str(r.dem_aspect_8 or "N")
        ds, ic = rec.danger_at(z, asp)
        d_site.append(float(ds) if ds is not None else np.nan)
        r_max.append(float(rec.risque_maxi) if rec.risque_maxi is not None else (float(ds) if ds is not None else np.nan))
        in_crit.append(bool(ic))

    out["bera_danger_at_site"] = d_site
    out["bera_risque_maxi"] = r_max
    out["bera_in_critical_aspect"] = in_crit
    return out


def _enrich_incidents_for_model(
    events_df: pd.DataFrame,
    bera_raw: pd.DataFrame,
    *,
    fetch_ign_8m: bool = True,
) -> pd.DataFrame:
    """Enrich localized avalanche incidents with 30 m DEM, 8-dir horizons, IGN ~8 m, and BERA."""
    df = events_df.copy().reset_index(drop=True)
    df["date_start"] = pd.to_datetime(df["date"])
    df["event_date"] = pd.to_datetime(df["date"]).dt.normalize()

    t_cache = RAW_DIR / "terrain" / "incidents_dem_cache.json"
    h_cache = RAW_DIR / "terrain" / "incidents_horizons_cache.json"
    df = enrich_dataframe_with_terrain(df, lon_col="lon", lat_col="lat", cache_path=t_cache, sleep_s=0.03)
    df = enrich_dataframe_with_horizons(df, lon_col="lon", lat_col="lat", cache_path=h_cache, sleep_s=0.03)

    if fetch_ign_8m:
        ign_mat = extract_ign_8m_for_points(
            df["lat"].tolist(),
            df["lon"].tolist(),
            tile_cache_dir=RAW_DIR / "terrain" / "ign_8m_incidents_cache",
            max_workers=4,
        )
        for j, col in enumerate(IGN_TERRAIN_8M_ALL_COLS):
            df[col] = ign_mat[:, j]

    # Match exact columns expected by _align_df_to_v5_archive & _prepare_feature_arrays
    df["elevation_max"] = pd.to_numeric(df["elevation_m"], errors="coerce").fillna(
        pd.to_numeric(df["dem_elevation_m"], errors="coerce")
    )
    dem_asp_deg = pd.to_numeric(df["dem_aspect_deg"], errors="coerce")
    rep_asp_deg = pd.to_numeric(df["aspect_deg"], errors="coerce")
    df["eff_aspect_deg"] = dem_asp_deg.fillna(rep_asp_deg).fillna(0.0).astype(np.float32)
    df["aspect"] = df["aspect"].fillna(df["dem_aspect_8"]).fillna("N")
    df["sim_aspect"] = [ASPECT_TO_4[azimuth_to_aspect_8(float(a))] for a in df["eff_aspect_deg"]]
    df["mountain"] = df["massif"].map(lambda k: ALL_FRANCE_MASSIFS[k].mountain if k in ALL_FRANCE_MASSIFS else "Autres")

    df = _attach_bera_fields(df, bera_raw)
    return df


def _extract_incident_features(
    inc_df: pd.DataFrame,
    bera_enr: pd.DataFrame,
    tfidf_scorer: BeraTfidfScorer,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact 61-feature (0% BERA) and 77-feature (+BERA) matrices for localized incidents."""
    allowed_elevs = (2100, 2500, 3000)
    meteo_v5 = pd.read_parquet(V5_4B_ARCHIVE_DIR / "era5_nivose_daily_meteo_9y.parquet")
    meteo_v5 = meteo_v5[meteo_v5["sim_elev"].isin(allowed_elevs)].copy()
    arch_v5 = SnowpackArchive(V5_4B_ARCHIVE_DIR, npz_name="profiles_2016_2025.npz")
    sp_lookup = _build_sp_lookup(V5_4B_ARCHIVE_DIR)

    df_al, profs, Xsnow, _ = _align_df_to_v5_archive(inc_df, meteo_v5, arch_v5)
    if df_al.empty:
        return df_al, np.empty((0, 61), dtype=np.float32), np.empty((0, 77), dtype=np.float32), np.empty((0, 5), dtype=np.float32)

    X51, X56, _ = _build_56_features(df_al, profs, Xsnow, sp_lookup)
    Xb5 = X56[:, 51:56].astype(np.float32)

    oi_eng = SafranLiteOI.from_historical_cache()
    Xn = oi_eng.compute_nivose_ri_for_dataframe(df_al)

    # 72h causal SNOWPACK dynamics
    idx_df = pd.read_parquet(
        V5_4B_ARCHIVE_DIR / "index.parquet",
        columns=["massif", "elevation_m", "aspect", "season", "pro_path"],
    ).drop_duplicates(["massif", "elevation_m", "aspect", "season"])
    pro_idx = {
        (str(m), int(e), str(s), str(a)): str(p)
        for m, e, s, a, p in zip(idx_df["massif"], idx_df["elevation_m"], idx_df["season"], idx_df["aspect"], idx_df["pro_path"])
    }
    dates_iso = pd.to_datetime(df_al["event_date"]).dt.strftime("%Y-%m-%d").tolist()
    paths = [
        pro_idx.get((str(m), int(e), str(s), str(a))) or pro_idx.get((str(m), int(e), str(s), "N"))
        for m, e, s, a in zip(df_al["massif"], df_al["sim_elev"], df_al["season"], df_al["sim_aspect"])
    ]
    Xd13 = extract_snowpack_dynamics_matrix(paths, dates_iso, max_workers=4)
    Xdyn = select_dynamics_cols(Xd13, SNOWPACK_DYNAMICS_PROD_COLS)

    X61 = np.hstack([X51, Xn, Xdyn]).astype(np.float32)

    # BERA text (6) + TF-IDF (1) + rolling trends (4) -> 77 features
    Xtxt, Xtrd = extract_bera_text_features_for_df(
        df_al, bera_enr, Xb5[:, 1], _aspect_deg_from_df(df_al), _elev_from_df(df_al)
    )
    t_idx = {c: i for i, c in enumerate(BERA_TEXT_SCALAR_COLS)}
    top6_idx = [t_idx[c] for c in BERA_TOP6_TEXT_COLS]
    docs = _bera_docs_for_df(df_al, bera_enr)
    tf_sc = np.array([tfidf_scorer.score_doc(str(d)) for d in docs], dtype=np.float32)
    X77 = np.column_stack([X61, Xb5, Xtxt[:, top6_idx], tf_sc, Xtrd]).astype(np.float32)
    assert X61.shape[1] == 61 and X77.shape[1] == 77
    return df_al, X61, X77, Xb5


def _score_with_deployed_ckpt(ckpt: dict, X61: np.ndarray, X77: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return calibrated (p_0pct, p_bra) from the frozen deployed 3-band two-head ensemble."""
    w_st = float(ckpt.get("b8_weight_skitour", WEIGHT_SKITOUR))
    b_c = float(ckpt["prior_logit_c2c"])
    b_s = float(ckpt["prior_logit_skitour"])
    cal0 = PlattCalibrator.from_dict(ckpt["b8_calibrator"])
    calb = PlattCalibrator.from_dict(ckpt["b9_calibrator"])

    p0_raw = _blend_centered_log_odds(
        ckpt["b8_gbdt"].predict_proba(X61)[:, 1],
        ckpt["b8_gbdt_skitour"].predict_proba(X61)[:, 1],
        w_st,
        b_c,
        b_s,
    )
    pb_raw = _blend_centered_log_odds(
        ckpt["b9_gbdt"].predict_proba(X77)[:, 1],
        ckpt["b9_gbdt_skitour"].predict_proba(X77)[:, 1],
        w_st,
        b_c,
        b_s,
    )
    return cal0.predict(p0_raw), calb.predict(pb_raw)


def _eval_zero_shot_pair(
    p_pos_0: np.ndarray,
    p_pos_b: np.ndarray,
    bera_pos: np.ndarray,
    p_neg_0: np.ndarray,
    p_neg_b: np.ndarray,
    bera_neg: np.ndarray,
) -> Dict[str, Any]:
    y = np.concatenate([np.ones(len(p_pos_b), dtype=int), np.zeros(len(p_neg_b), dtype=int)])
    s0 = np.concatenate([p_pos_0, p_neg_0])
    sb = np.concatenate([p_pos_b, p_neg_b])
    sbera = np.concatenate([bera_pos, bera_neg])

    auc_bera = float(roc_auc_score(y, sbera))
    auc_0 = float(roc_auc_score(y, s0))
    auc_b = float(roc_auc_score(y, sb))
    ci_0 = paired_bootstrap_ci(y, s0, sbera, n_boot=1000, seed=42)
    ci_b = paired_bootstrap_ci(y, sb, sbera, n_boot=1000, seed=42)
    fom_0 = float(compute_pareto_frontier(y, s0).fom_at_apr_80)
    fom_b = float(compute_pareto_frontier(y, sb).fom_at_apr_80)
    return {
        "n_pos": int(len(p_pos_b)),
        "n_neg": int(len(p_neg_b)),
        "bera_auroc": round(auc_bera, 4),
        "nivodiff_0pct_auroc": round(auc_0, 4),
        "nivodiff_0pct_delta_vs_bera": round(auc_0 - auc_bera, 4),
        "nivodiff_0pct_ci95": [ci_0["delta_ci_lo"], ci_0["delta_ci_hi"]],
        "nivodiff_0pct_p": ci_0["p_value_gt_bera"],
        "nivodiff_0pct_fom80": round(fom_0, 4),
        "nivodiff_bra_auroc": round(auc_b, 4),
        "nivodiff_bra_delta_vs_bera": round(auc_b - auc_bera, 4),
        "nivodiff_bra_ci95": [ci_b["delta_ci_lo"], ci_b["delta_ci_hi"]],
        "nivodiff_bra_p": ci_b["p_value_gt_bera"],
        "nivodiff_bra_fom80": round(fom_b, 4),
        "mean_pred_pos_bra": round(float(np.mean(p_pos_b)), 4),
        "mean_pred_neg_bra": round(float(np.mean(p_neg_b)), 4),
        "risk_ratio_pos_over_neg": round(float(np.mean(p_pos_b) / max(np.mean(p_neg_b), 1e-6)), 2),
    }


def _crown_slope_diagnostics(df: pd.DataFrame) -> Dict[str, Any]:
    rep = pd.to_numeric(df["slope_deg"], errors="coerce")
    s30 = pd.to_numeric(df["dem_slope_deg"], errors="coerce")
    s8 = pd.to_numeric(df["ign_slope_8m"], errors="coerce") if "ign_slope_8m" in df.columns else pd.Series(np.nan, index=df.index)
    s8max = pd.to_numeric(df["ign_slope_max_30m"], errors="coerce") if "ign_slope_max_30m" in df.columns else pd.Series(np.nan, index=df.index)

    m = rep.notna() & s30.notna() & s8.notna()
    if int(m.sum()) == 0:
        return {"n_with_reported_slope": 0}
    r_v, v30, v8, v8m = rep[m].to_numpy(), s30[m].to_numpy(), s8[m].to_numpy(), s8max[m].to_numpy()
    return {
        "n_with_reported_slope": int(m.sum()),
        "reported_mean_deg": round(float(np.mean(r_v)), 2),
        "dem30m_mean_deg": round(float(np.mean(v30)), 2),
        "ign8m_mean_deg": round(float(np.mean(v8)), 2),
        "ign8m_max30m_mean_deg": round(float(np.mean(v8m)), 2),
        "mae_dem30m_deg": round(float(np.mean(np.abs(v30 - r_v))), 2),
        "mae_ign8m_deg": round(float(np.mean(np.abs(v8 - r_v))), 2),
        "mae_ign8m_max30m_deg": round(float(np.mean(np.abs(v8m - r_v))), 2),
        "frac_ge30_reported": round(float(np.mean(r_v >= 30.0)), 3),
        "frac_ge30_dem30m": round(float(np.mean(v30 >= 30.0)), 3),
        "frac_ge30_ign8m": round(float(np.mean(v8 >= 30.0)), 3),
        "frac_ge30_ign8m_max30m": round(float(np.mean(v8m >= 30.0)), 3),
    }


def _run_cv_augmentation_test(
    inc_df: pd.DataFrame,
    X61_inc: np.ndarray,
    Xb5_inc: np.ndarray,
    bera_enr: pd.DataFrame,
    weights: Sequence[float] = (0.5, 1.0, 2.0),
) -> Dict[str, Any]:
    """Strictly leak-free 9y LOSO & 7-Region Spatial CV test of adding training-fold incidents."""
    if len(inc_df) < 5:
        return {"skipped": f"Too few unseen dry incidents ({len(inc_df)})"}

    npz = np.load(PROC_DIR / "_cache_v5e_3band_aligned.npz")
    X0_c = npz["X_base_c"][:, :59].astype(np.float32)
    X0_s = npz["X_base_s"][:, :59].astype(np.float32)
    Xb5_c, Xb5_s = npz["Xb5_c"].astype(np.float32), npz["Xb5_s"].astype(np.float32)
    y_c, y_s = npz["y_c2c"].astype(int), npz["y_st"].astype(int)
    sw_c, sw_s = npz["sw_c"].astype(np.float64), npz["sw_s"].astype(np.float64)
    df_c = pd.read_parquet(PROC_DIR / "_cache_v5e_3band_c2c_meta.parquet")
    df_s = pd.read_parquet(PROC_DIR / "_cache_v5e_3band_st_meta.parquet")
    for d in (df_c, df_s):
        d["mountain"] = d["massif"].map(lambda k: ALL_FRANCE_MASSIFS[k].mountain if k in ALL_FRANCE_MASSIFS else "Autres")

    Xd13_c, Xd13_s = _extract_or_load_sp_dynamics(df_c, df_s, V5_4B_ARCHIVE_DIR, (2100, 2500, 3000), True)
    X61_c = np.hstack([X0_c, select_dynamics_cols(Xd13_c, SNOWPACK_DYNAMICS_PROD_COLS)]).astype(np.float32)
    X61_s = np.hstack([X0_s, select_dynamics_cols(Xd13_s, SNOWPACK_DYNAMICS_PROD_COLS)]).astype(np.float32)

    Xtxt_c, Xtrd_c = extract_bera_text_features_for_df(df_c, bera_enr, Xb5_c[:, 1], _aspect_deg_from_df(df_c), _elev_from_df(df_c))
    Xtxt_s, Xtrd_s = extract_bera_text_features_for_df(df_s, bera_enr, Xb5_s[:, 1], _aspect_deg_from_df(df_s), _elev_from_df(df_s))
    Xtxt_i, Xtrd_i = extract_bera_text_features_for_df(inc_df, bera_enr, Xb5_inc[:, 1], _aspect_deg_from_df(inc_df), _elev_from_df(inc_df))
    t_idx = {c: i for i, c in enumerate(BERA_TEXT_SCALAR_COLS)}
    top6_idx = [t_idx[c] for c in BERA_TOP6_TEXT_COLS]
    docs_c, docs_s, docs_i = _bera_docs_for_df(df_c, bera_enr), _bera_docs_for_df(df_s, bera_enr), _bera_docs_for_df(inc_df, bera_enr)
    stop_words = list(get_bera_stop_words())

    X72_c = np.hstack([X61_c, Xb5_c, Xtxt_c[:, top6_idx]]).astype(np.float32)
    X72_s = np.hstack([X61_s, Xb5_s, Xtxt_s[:, top6_idx]]).astype(np.float32)
    X72_i = np.hstack([X61_inc, Xb5_inc, Xtxt_i[:, top6_idx]]).astype(np.float32)

    n_c = len(df_c)
    y_i = np.ones(len(inc_df), dtype=int)
    df_ci = pd.concat([df_c[["season", "massif", "mountain"]], inc_df[["season", "massif", "mountain"]]], ignore_index=True)

    def _loso(df):
        return leave_one_season_out(df["season"].astype(str).to_numpy())

    out: Dict[str, Any] = {"n_unseen_incidents_augmented": int(len(inc_df))}
    for pname, sp_fn in (("loso", _loso), ("spatial", make_geographic_cluster_splits)):
        # Baseline (no incidents)
        oc0_b, os0_b = _run_two_head_cv(df_c, X61_c, y_c, sw_c, df_s, X61_s, y_s, sw_s, sp_fn, _make_v3_gbdt_0pct)
        ocb_b, osb_b = _run_two_head_cv_with_tfidf(
            df_c, X72_c, y_c, sw_c, docs_c, df_s, X72_s, y_s, sw_s, docs_s,
            sp_fn, stop_words, X_post_c=Xtrd_c.astype(np.float32), X_post_s=Xtrd_s.astype(np.float32),
        )
        p_res: Dict[str, Any] = {
            "baseline_0pct_c2c": round(float(roc_auc_score(y_c, oc0_b)), 4),
            "baseline_0pct_st": round(float(roc_auc_score(y_s, os0_b)), 4),
            "baseline_bra_c2c": round(float(roc_auc_score(y_c, ocb_b)), 4),
            "baseline_bra_st": round(float(roc_auc_score(y_s, osb_b)), 4),
            "weights": {},
        }
        for w in weights:
            sw_ci = np.concatenate([sw_c, np.full(len(inc_df), float(w), dtype=np.float64)])
            y_ci = np.concatenate([y_c, y_i])
            oc0_w, os0_w = _run_two_head_cv(
                df_ci, np.vstack([X61_c, X61_inc]), y_ci, sw_ci, df_s, X61_s, y_s, sw_s, sp_fn, _make_v3_gbdt_0pct
            )
            ocb_w, osb_w = _run_two_head_cv_with_tfidf(
                df_ci, np.vstack([X72_c, X72_i]), y_ci, sw_ci, np.concatenate([docs_c, docs_i]),
                df_s, X72_s, y_s, sw_s, docs_s, sp_fn, stop_words,
                X_post_c=np.vstack([Xtrd_c, Xtrd_i]).astype(np.float32),
                X_post_s=Xtrd_s.astype(np.float32),
            )
            # Evaluate strictly on original C2C ([:n_c]) and Skitour test rows!
            a0c, a0s = float(roc_auc_score(y_c, oc0_w[:n_c])), float(roc_auc_score(y_s, os0_w))
            abc, abs_ = float(roc_auc_score(y_c, ocb_w[:n_c])), float(roc_auc_score(y_s, osb_w))
            ci_bc = paired_bootstrap_ci(y_c, ocb_w[:n_c], ocb_b, n_boot=1000, seed=42)
            p_res["weights"][str(w)] = {
                "0pct_c2c": round(a0c, 4),
                "0pct_c2c_delta": round(a0c - p_res["baseline_0pct_c2c"], 4),
                "0pct_st": round(a0s, 4),
                "0pct_st_delta": round(a0s - p_res["baseline_0pct_st"], 4),
                "bra_c2c": round(abc, 4),
                "bra_c2c_delta": round(abc - p_res["baseline_bra_c2c"], 4),
                "bra_c2c_ci95": [ci_bc["delta_ci_lo"], ci_bc["delta_ci_hi"]],
                "bra_st": round(abs_, 4),
                "bra_st_delta": round(abs_ - p_res["baseline_bra_st"], 4),
            }
        out[pname] = p_res
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark & evaluate localized avalanche incidents (Sérac / Data-Avalanche)")
    ap.add_argument("--source", choices=("serac", "data_avalanche"), required=True)
    ap.add_argument("--input", type=Path, default=None, help="Path to authorized Data-Avalanche export (CSV/JSON/GeoJSON/Parquet)")
    ap.add_argument("--skip-ign-8m", action="store_true", help="Skip IGN 8 m WMS fetch for crown slope diagnostics")
    ap.add_argument("--skip-cv-aug", action="store_true", help="Skip LOSO/Spatial CV augmentation test")
    ap.add_argument(
        "--aug-weights",
        type=str,
        default="1.0",
        help="Comma-separated sample weights for training-fold incident augmentation (default: '1.0')",
    )
    args = ap.parse_args()

    t0 = time.perf_counter()
    if args.source == "serac":
        print("=== [1/4] Loading/harvesting Camptocamp Sérac avalanche incidents (36 massifs) ===", flush=True)
        events_all = harvest_serac_avalanche_events(RAW_DIR / "camptocamp" / "xreports_all", sleep_s=0.15, max_workers=4)
        out_pq = PROC_DIR / "serac_france_2016_2025.parquet"
        out_json = PROC_DIR / "serac_benchmark_report.json"
    else:
        if args.input is None or not args.input.exists():
            raise FileNotFoundError("Provide an existing authorized Data-Avalanche export via --input <path>")
        print(f"=== [1/4] Loading authorized Data-Avalanche export: {args.input} ===", flush=True)
        events_all = load_data_avalanche_export(args.input)
        out_pq = PROC_DIR / "data_avalanche_france_2016_2025.parquet"
        out_json = PROC_DIR / "data_avalanche_benchmark_report.json"

    events_9y = events_all[(events_all["date"] >= "2016-11-01") & (events_all["date"] <= "2025-05-31")].reset_index(drop=True)
    c2c_raw = pd.read_parquet(PROC_DIR / "c2c_outings_france_2016_2025.parquet")
    c2c_pos = c2c_raw["has_accidental_avalanche"].fillna(False) | c2c_raw["avalanche_signs"].fillna("").str.contains(
        "danger_sign|whumpf|cracking|remote_trigger"
    )
    st_path = PROC_DIR / "skitour_outings_france_2016_2025.parquet"
    st_raw = pd.read_parquet(st_path) if st_path.exists() else None
    st_pos = (st_raw["has_accidental_avalanche"].fillna(False) | st_raw["has_danger_sign"].fillna(False)) if st_raw is not None else None

    events_9y = deduplicate_events_against_outings(
        events_9y, c2c_df=c2c_raw, c2c_pos_mask=c2c_pos, skitour_df=st_raw, skitour_pos_mask=st_pos
    )
    print(f"  All years in 36 massifs: {len(events_all)} | 9 study winters (2016-2025): {len(events_9y)}", flush=True)

    print("=== [2/4] Enriching crown terrain (30 m DEM + horizons + IGN ~8 m) & BERA ===", flush=True)
    bera_raw = pd.read_parquet(PROC_DIR / "bera_france_2016_2025_full.parquet")
    bera_enr = build_bera_enriched_table(bera_raw)
    enriched = _enrich_incidents_for_model(events_9y, bera_raw, fetch_ign_8m=not args.skip_ign_8m)
    enriched.to_parquet(out_pq, index=False)

    slope_diag = _crown_slope_diagnostics(enriched)
    print(f"  Crown slope fidelity: {json.dumps(slope_diag)}", flush=True)

    print("=== [3/4] Running strictly leak-free 9-winter LOSO localized-incident benchmark ===", flush=True)
    # Filter to non-wet, non-artificial incidents for dry-slab benchmark
    dry_mask = (enriched["regime"] != "wet") & (enriched["trigger"] != "artificial") & (~enriched["is_internal_dup"])
    dry_all = enriched.loc[dry_mask].reset_index(drop=True)
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    tfidf_scorer = BeraTfidfScorer.from_dict(ckpt["bera_tfidf_scorer"])
    df_al, X61_inc, X77_inc_full, Xb5_inc = _extract_incident_features(dry_all, bera_enr, tfidf_scorer)
    bera_inc = Xb5_inc[:, 0] + 0.35 * Xb5_inc[:, 1]

    # Strictly out-of-sample 9-winter LOSO scoring for BOTH incidents (y=1) AND RAS negatives (y=0)
    npz = np.load(PROC_DIR / "_cache_v5e_3band_aligned.npz")
    df_c = pd.read_parquet(PROC_DIR / "_cache_v5e_3band_c2c_meta.parquet")
    df_s = pd.read_parquet(PROC_DIR / "_cache_v5e_3band_st_meta.parquet")
    for d in (df_c, df_s):
        d["mountain"] = d["massif"].map(lambda k: ALL_FRANCE_MASSIFS[k].mountain if k in ALL_FRANCE_MASSIFS else "Autres")
    y_c, y_s = npz["y_c2c"].astype(int), npz["y_st"].astype(int)
    sw_c, sw_s = npz["sw_c"].astype(np.float64), npz["sw_s"].astype(np.float64)
    Xd13_c, Xd13_s = _extract_or_load_sp_dynamics(df_c, df_s, V5_4B_ARCHIVE_DIR, (2100, 2500, 3000), True)
    X61_c = np.hstack([npz["X_base_c"][:, :59], select_dynamics_cols(Xd13_c, SNOWPACK_DYNAMICS_PROD_COLS)]).astype(np.float32)
    X61_s = np.hstack([npz["X_base_s"][:, :59], select_dynamics_cols(Xd13_s, SNOWPACK_DYNAMICS_PROD_COLS)]).astype(np.float32)
    Xb5_c, Xb5_s = npz["Xb5_c"].astype(np.float32), npz["Xb5_s"].astype(np.float32)

    t_idx = {c: i for i, c in enumerate(BERA_TEXT_SCALAR_COLS)}
    top6_idx = [t_idx[c] for c in BERA_TOP6_TEXT_COLS]
    Xtxt_c, Xtrd_c = extract_bera_text_features_for_df(df_c, bera_enr, Xb5_c[:, 1], _aspect_deg_from_df(df_c), _elev_from_df(df_c))
    Xtxt_s, Xtrd_s = extract_bera_text_features_for_df(df_s, bera_enr, Xb5_s[:, 1], _aspect_deg_from_df(df_s), _elev_from_df(df_s))
    Xtxt_i, Xtrd_i = extract_bera_text_features_for_df(df_al, bera_enr, Xb5_inc[:, 1], _aspect_deg_from_df(df_al), _elev_from_df(df_al))
    docs_c, docs_s, docs_i = _bera_docs_for_df(df_c, bera_enr), _bera_docs_for_df(df_s, bera_enr), _bera_docs_for_df(df_al, bera_enr)
    stop_words = list(get_bera_stop_words())

    X72_c = np.hstack([X61_c, Xb5_c, Xtxt_c[:, top6_idx]]).astype(np.float32)
    X72_s = np.hstack([X61_s, Xb5_s, Xtxt_s[:, top6_idx]]).astype(np.float32)
    X72_i = np.hstack([X61_inc, Xb5_inc, Xtxt_i[:, top6_idx]]).astype(np.float32)

    # Fit per-winter LOSO models on C2C+Skitour (w != t), predict held-out winter t on C2C, Skitour, AND incidents
    from scipy.sparse import vstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from scripts.eval_c2c_skitour_v4 import _make_st_gbdt
    from scripts.train_v3_france import _make_v3_gbdt_bra

    p0_c_oof = np.full(len(df_c), np.nan, dtype=np.float64)
    pb_c_oof = np.full(len(df_c), np.nan, dtype=np.float64)
    p0_s_oof = np.full(len(df_s), np.nan, dtype=np.float64)
    pb_s_oof = np.full(len(df_s), np.nan, dtype=np.float64)
    p0_i_oof = np.full(len(df_al), np.nan, dtype=np.float64)
    pb_i_oof = np.full(len(df_al), np.nan, dtype=np.float64)

    seasons_all = sorted(set(df_c["season"].astype(str)) | set(df_al["season"].astype(str)))
    sc_c = df_c["season"].astype(str).to_numpy()
    sc_s = df_s["season"].astype(str).to_numpy()
    sc_i = df_al["season"].astype(str).to_numpy()
    pr_c = _logit_scalar(float(y_c.mean()))
    pr_s = _logit_scalar(float(y_s.mean()))

    for seas in seasons_all:
        tr_c = np.flatnonzero(sc_c != seas)
        te_c = np.flatnonzero(sc_c == seas)
        tr_s = np.flatnonzero(sc_s != seas)
        te_s = np.flatnonzero(sc_s == seas)
        te_i = np.flatnonzero(sc_i == seas)

        # 0% BERA heads
        m0_c = _make_v3_gbdt_0pct().fit(X61_c[tr_c], y_c[tr_c], sample_weight=sw_c[tr_c])
        m0_s = _make_st_gbdt().fit(X61_s[tr_s], y_s[tr_s], sample_weight=sw_s[tr_s])
        for arr_x, idx_te, dst in ((X61_c, te_c, p0_c_oof), (X61_s, te_s, p0_s_oof), (X61_inc, te_i, p0_i_oof)):
            if len(idx_te):
                dst[idx_te] = _blend_centered_log_odds(
                    m0_c.predict_proba(arr_x[idx_te])[:, 1],
                    m0_s.predict_proba(arr_x[idx_te])[:, 1],
                    WEIGHT_SKITOUR,
                    pr_c,
                    pr_s,
                )

        # +BERA heads with nested fold TF-IDF
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=30, max_features=800, sublinear_tf=True, stop_words=stop_words, token_pattern=r"(?u)\b[a-z]{3,}\b")
        M_tr = vec.fit_transform(np.concatenate([docs_c[tr_c], docs_s[tr_s]]))
        nc_tr = len(tr_c)
        M_c, M_s = M_tr[:nc_tr], M_tr[nc_tr:]
        lr_full = LogisticRegression(C=0.10, max_iter=200).fit(M_tr, np.concatenate([y_c[tr_c], y_s[tr_s]]))
        sub_c = np.zeros(nc_tr, dtype=np.float32)
        sub_s = np.zeros(len(tr_s), dtype=np.float32)
        for b in range(3):
            mc_va = (np.arange(nc_tr) % 3) == b
            ms_va = (np.arange(len(tr_s)) % 3) == b
            lr_sub = LogisticRegression(C=0.10, max_iter=200).fit(
                vstack([M_c[~mc_va], M_s[~ms_va]]), np.concatenate([y_c[tr_c[~mc_va]], y_s[tr_s[~ms_va]]])
            )
            sub_c[mc_va] = lr_sub.decision_function(M_c[mc_va]).astype(np.float32)
            if np.any(ms_va):
                sub_s[ms_va] = lr_sub.decision_function(M_s[ms_va]).astype(np.float32)

        mb_c = _make_v3_gbdt_bra().fit(np.column_stack([X72_c[tr_c], sub_c, Xtrd_c[tr_c]]), y_c[tr_c], sample_weight=sw_c[tr_c])
        mb_s = _make_st_gbdt().fit(np.column_stack([X72_s[tr_s], sub_s, Xtrd_s[tr_s]]), y_s[tr_s], sample_weight=sw_s[tr_s])
        for arr_x, arr_d, arr_trd, idx_te, dst in (
            (X72_c, docs_c, Xtrd_c, te_c, pb_c_oof),
            (X72_s, docs_s, Xtrd_s, te_s, pb_s_oof),
            (X72_i, docs_i, Xtrd_i, te_i, pb_i_oof),
        ):
            if len(idx_te):
                tf_te = lr_full.decision_function(vec.transform(arr_d[idx_te])).astype(np.float32)
                X_te = np.column_stack([arr_x[idx_te], tf_te, arr_trd[idx_te]]).astype(np.float32)
                dst[idx_te] = _blend_centered_log_odds(
                    mb_c.predict_proba(X_te)[:, 1],
                    mb_s.predict_proba(X_te)[:, 1],
                    WEIGHT_SKITOUR,
                    pr_c,
                    pr_s,
                )

    neg_c = y_c == 0
    neg_s = y_s == 0
    p0_nc, pb_nc = p0_c_oof[neg_c], pb_c_oof[neg_c]
    p0_ns, pb_ns = p0_s_oof[neg_s], pb_s_oof[neg_s]
    p0_inc, pb_inc = p0_i_oof, pb_i_oof
    bera_nc = Xb5_c[neg_c, 0] + 0.35 * Xb5_c[neg_c, 1]
    bera_ns = Xb5_s[neg_s, 0] + 0.35 * Xb5_s[neg_s, 1]

    unseen_mask = (~df_al["is_c2c_linked_outing"]) & (~df_al["is_c2c_pos_dup"]) & (~df_al["is_skitour_pos_dup"])
    zs_report = {
        "all_dry_vs_c2c_ras_loso_oof": _eval_zero_shot_pair(p0_inc, pb_inc, bera_inc, p0_nc, pb_nc, bera_nc),
        "all_dry_vs_skitour_ras_loso_oof": _eval_zero_shot_pair(p0_inc, pb_inc, bera_inc, p0_ns, pb_ns, bera_ns),
        "strictly_unseen_dry_vs_c2c_ras_loso_oof": _eval_zero_shot_pair(
            p0_inc[unseen_mask], pb_inc[unseen_mask], bera_inc[unseen_mask], p0_nc, pb_nc, bera_nc
        ),
        "strictly_unseen_dry_vs_skitour_ras_loso_oof": _eval_zero_shot_pair(
            p0_inc[unseen_mask], pb_inc[unseen_mask], bera_inc[unseen_mask], p0_ns, pb_ns, bera_ns
        ),
    }
    for k, v in zs_report.items():
        print(
            f"  {k:36s}: n_pos={v['n_pos']:4d} | BERA={v['bera_auroc']:.4f} | "
            f"NivoDiff 0%={v['nivodiff_0pct_auroc']:.4f} ({v['nivodiff_0pct_delta_vs_bera']:+.4f}, p={v['nivodiff_0pct_p']:.3f}) | "
            f"+BERA={v['nivodiff_bra_auroc']:.4f} ({v['nivodiff_bra_delta_vs_bera']:+.4f}, p={v['nivodiff_bra_p']:.3f}) | "
            f"risk_ratio={v['risk_ratio_pos_over_neg']:.2f}x",
            flush=True,
        )

    cv_aug = {}
    if not args.skip_cv_aug:
        print("=== [4/4] Running leak-free LOSO & Spatial CV positive-augmentation test ===", flush=True)
        aug_w = [float(x) for x in args.aug_weights.split(",") if x.strip()]
        cv_aug = _run_cv_augmentation_test(
            df_al.loc[unseen_mask].reset_index(drop=True),
            X61_inc[unseen_mask],
            Xb5_inc[unseen_mask],
            bera_enr,
            weights=aug_w,
        )
        print(json.dumps(cv_aug, indent=2), flush=True)

    report = {
        "source": args.source,
        "counts": {
            "total_all_years_36_massifs": int(len(events_all)),
            "in_study_9y": int(len(events_9y)),
            "dry_non_artificial_aligned": int(len(df_al)),
            "strictly_unseen_dry_aligned": int(unseen_mask.sum()),
            "by_regime_9y": events_9y["regime"].value_counts().to_dict(),
            "by_trigger_9y": events_9y["trigger"].value_counts().to_dict(),
        },
        "crown_slope_diagnostics": slope_diag,
        "zero_shot_benchmark": zs_report,
        "cv_augmentation": cv_aug,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved enriched parquet -> {out_pq}\nSaved benchmark report -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
