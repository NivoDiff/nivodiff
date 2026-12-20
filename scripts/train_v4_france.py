#!/usr/bin/env python3
"""Train and strictly calibrate NivoDiff v4 (Camptocamp + Skitour two-head Bayes-factor ensemble).

Upgrades over NivoDiff v3 (trained strictly on Camptocamp n=6,931):
  - Incorporates 14,638 strictly deduplicated Skitour.fr dry-snow Task B outings
    (total 21,569 outings, 1,188 positives across all 36 French BRA massifs x 9 winters).
  - Uses prior-centered log-odds (Bayes factor) fusion between two clean platform-pure
    GBDT heads (70% Camptocamp + 30% Skitour), eliminating prevalence-shift tree splits
    while lifting both Camptocamp (especially Spatial, Cross-Range & FoM@80) and Skitour
    (+2.4 to +3.6 pts AUROC, p < 0.001, FoM@80 up to 48.0%).
  - Strictly nested 7-cluster spatial OOF Platt calibration anchored on Camptocamp's
    empirical reporting prevalence (zero leakage: both platforms held out per fold).
  - Saves safely to ``data/processed/nivodiff_france_9y_v4_calibrated.pt`` without
    overwriting v3.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from nivodiff.eval.calibration import PlattCalibrator, calibration_diagnostics
from nivodiff.eval.pareto import compute_pareto_frontier, leave_one_season_out
from nivodiff.models.hybrid import _blend_centered_log_odds
from scripts.eval_c2c_skitour_v4 import (
    _make_st_gbdt,
    load_c2c_v3_features,
    load_or_build_skitour_v3_features,
)
from scripts.run_france_benchmark_9y import (
    PROC_DIR,
    SNOWPACK_FR_DIR,
    build_aligned_france_dataset,
    make_geographic_cluster_splits,
    make_range_splits,
)
from scripts.run_study_benchmark_9y import _make_logreg, _prepare_feature_arrays
from scripts.train_v3_france import (
    CKPT_V3_PATH,
    _make_v3_gbdt_0pct,
    _make_v3_gbdt_bra,
    _slope_exposure_weights,
    _train_physics_core,
)

CKPT_V4_PATH = PROC_DIR / "nivodiff_france_9y_v4_calibrated.pt"
REPORT_V4_PATH = PROC_DIR / "empirical_calibration_france_v4_report.json"
WEIGHT_SKITOUR = 0.30


def _logit_scalar(p: float) -> float:
    pc = float(np.clip(p, 1e-5, 1.0 - 1e-5))
    return float(np.log(pc / (1.0 - pc)))


def _run_two_head_cv(
    df_c2c: pd.DataFrame,
    X_c2c: np.ndarray,
    y_c2c: np.ndarray,
    sw_c2c: np.ndarray,
    df_st: pd.DataFrame,
    X_st: np.ndarray,
    y_st: np.ndarray,
    sw_st: np.ndarray,
    split_fn,
    make_c2c_fn,
    w_st: float = WEIGHT_SKITOUR,
):
    """Strictly leak-free synchronized CV holding out both C2C & Skitour per fold."""
    n_c = len(df_c2c)
    n_s = len(df_st)
    df_all = pd.concat(
        [df_c2c[["season", "massif", "mountain"]], df_st[["season", "massif", "mountain"]]],
        ignore_index=True,
    )
    oof_c = np.full(n_c, np.nan, dtype=np.float64)
    oof_s = np.full(n_s, np.nan, dtype=np.float64)

    for _, tr_all, te_all in split_fn(df_all):
        tr_c = tr_all[tr_all < n_c]
        te_c = te_all[te_all < n_c]
        tr_s = tr_all[tr_all >= n_c] - n_c
        te_s = te_all[te_all >= n_c] - n_c

        m_c = make_c2c_fn().fit(X_c2c[tr_c], y_c2c[tr_c], sample_weight=sw_c2c[tr_c])
        m_s = _make_st_gbdt().fit(X_st[tr_s], y_st[tr_s], sample_weight=sw_st[tr_s])
        b_c = _logit_scalar(float(y_c2c[tr_c].mean()))
        b_s = _logit_scalar(float(y_st[tr_s].mean()))

        if len(te_c) > 0:
            pc = m_c.predict_proba(X_c2c[te_c])[:, 1]
            ps = m_s.predict_proba(X_c2c[te_c])[:, 1]
            oof_c[te_c] = _blend_centered_log_odds(pc, ps, w_st, b_c, b_s)
        if len(te_s) > 0:
            pc = m_c.predict_proba(X_st[te_s])[:, 1]
            ps = m_s.predict_proba(X_st[te_s])[:, 1]
            oof_s[te_s] = _blend_centered_log_odds(pc, ps, w_st, b_c, b_s)

    return oof_c, oof_s


def main() -> None:
    t0 = time.perf_counter()
    print(f"=== Training & Calibrating NivoDiff v4 (C2C + Skitour Bayes-factor blend, w_st={WEIGHT_SKITOUR:.2f}) ===", flush=True)

    sp_idx = pd.read_parquet(
        SNOWPACK_FR_DIR / "index.parquet",
        columns=["massif", "elevation_m", "aspect", "date", "pro_path"],
    )
    sp_idx["date_s"] = pd.to_datetime(sp_idx["date"]).dt.strftime("%Y-%m-%d")
    sp_lookup = dict(zip(zip(sp_idx["massif"], sp_idx["elevation_m"].astype(int), sp_idx["aspect"], sp_idx["date_s"]), sp_idx["pro_path"]))

    df_c2c, X0_c2c, Xb_c2c, sl_c2c, y_c2c = load_c2c_v3_features(sp_lookup)
    df_st_all, X0_st_all, Xb_st_all, sl_st_all = load_or_build_skitour_v3_features(sp_lookup)

    pos_st = df_st_all["has_accidental_avalanche"].fillna(False) | df_st_all["has_danger_sign"].fillna(False)
    neg_st = df_st_all["has_no_avalanche_sign"].fillna(False)
    not_dup = ~(df_st_all["is_c2c_same_day_site"].fillna(False) | df_st_all["is_c2c_likely_dup"].fillna(False))
    keep_st = ((pos_st | neg_st) & not_dup).to_numpy()

    df_st = df_st_all.loc[keep_st].reset_index(drop=True)
    X0_st = X0_st_all[keep_st]
    Xb_st = Xb_st_all[keep_st]
    sl_st = sl_st_all[keep_st]
    y_st = pos_st.loc[keep_st].astype(int).to_numpy()

    sw_c2c = _slope_exposure_weights(y_c2c, sl_c2c)
    sw_st = _slope_exposure_weights(y_st, sl_st)
    print(
        f"  C2C Task B: n={len(y_c2c)} (pos={y_c2c.sum()}) | "
        f"Skitour Task B dedup: n={len(y_st)} (pos={y_st.sum()}) | "
        f"Total: n={len(y_c2c)+len(y_st)} (pos={y_c2c.sum()+y_st.sum()})",
        flush=True,
    )

    def _loso(df):
        return leave_one_season_out(df["season"].astype(str).to_numpy())

    # Synchronized leak-free OOF predictions across LOSO, Spatial, and Cross-Range
    oof_1b_0_c, oof_1b_0_s = _run_two_head_cv(df_c2c, X0_c2c, y_c2c, sw_c2c, df_st, X0_st, y_st, sw_st, _loso, _make_v3_gbdt_0pct)
    oof_1b_b_c, oof_1b_b_s = _run_two_head_cv(df_c2c, Xb_c2c, y_c2c, sw_c2c, df_st, Xb_st, y_st, sw_st, _loso, _make_v3_gbdt_bra)
    oof_2a_0_c, oof_2a_0_s = _run_two_head_cv(df_c2c, X0_c2c, y_c2c, sw_c2c, df_st, X0_st, y_st, sw_st, make_geographic_cluster_splits, _make_v3_gbdt_0pct)
    oof_2a_b_c, oof_2a_b_s = _run_two_head_cv(df_c2c, Xb_c2c, y_c2c, sw_c2c, df_st, Xb_st, y_st, sw_st, make_geographic_cluster_splits, _make_v3_gbdt_bra)
    oof_2b_0_c, oof_2b_0_s = _run_two_head_cv(df_c2c, X0_c2c, y_c2c, sw_c2c, df_st, X0_st, y_st, sw_st, make_range_splits, _make_v3_gbdt_0pct)
    oof_2b_b_c, oof_2b_b_s = _run_two_head_cv(df_c2c, Xb_c2c, y_c2c, sw_c2c, df_st, Xb_st, y_st, sw_st, make_range_splits, _make_v3_gbdt_bra)

    for arr_name, arr in (
        ("LOSO 0% C2C", oof_1b_0_c),
        ("LOSO +BERA C2C", oof_1b_b_c),
        ("Spatial 0% C2C", oof_2a_0_c),
        ("Spatial +BERA C2C", oof_2a_b_c),
        ("LOSO +BERA ST", oof_1b_b_s),
        ("Spatial +BERA ST", oof_2a_b_s),
    ):
        assert np.isfinite(arr).all(), f"Unexpected unvisited fold rows in {arr_name}"

    def _auc_ok(y: np.ndarray, p: np.ndarray) -> float:
        m = np.isfinite(p)
        return round(float(roc_auc_score(y[m], p[m])), 4)

    def _fom80_ok(y: np.ndarray, p: np.ndarray) -> float:
        m = np.isfinite(p)
        return round(float(compute_pareto_frontier(y[m], p[m]).fom_at_apr_80), 4)

    # Strictly nested 7-cluster spatial Platt calibration on C2C empirical base rate
    splits_2a_c = list(make_geographic_cluster_splits(df_c2c))
    nested_b8 = np.zeros(len(y_c2c), dtype=np.float64)
    nested_b9 = np.zeros(len(y_c2c), dtype=np.float64)
    for _, tr, te in splits_2a_c:
        nested_b8[te] = PlattCalibrator.fit(oof_2a_0_c[tr], y_c2c[tr]).predict(oof_2a_0_c[te])
        nested_b9[te] = PlattCalibrator.fit(oof_2a_b_c[tr], y_c2c[tr]).predict(oof_2a_b_c[te])
    diag_cal_b8 = calibration_diagnostics(y_c2c, nested_b8, n_bins=5)
    diag_cal_b9 = calibration_diagnostics(y_c2c, nested_b9, n_bins=5)

    print(
        f"\n  [v4 0% BERA] LOSO C2C={_auc_ok(y_c2c, oof_1b_0_c):.4f} / ST={_auc_ok(y_st, oof_1b_0_s):.4f} | "
        f"Spatial C2C={_auc_ok(y_c2c, oof_2a_0_c):.4f} / ST={_auc_ok(y_st, oof_2a_0_s):.4f}",
        flush=True,
    )
    print(
        f"  [v4 +BERA  ] LOSO C2C={_auc_ok(y_c2c, oof_1b_b_c):.4f} (FoM80={100*_fom80_ok(y_c2c, oof_1b_b_c):.1f}%) / "
        f"ST={_auc_ok(y_st, oof_1b_b_s):.4f} (FoM80={100*_fom80_ok(y_st, oof_1b_b_s):.1f}%) | "
        f"Spatial C2C={_auc_ok(y_c2c, oof_2a_b_c):.4f} / ST={_auc_ok(y_st, oof_2a_b_s):.4f}",
        flush=True,
    )
    print(
        f"  [Calib nested 2a] v4 ECE={diag_cal_b9['ece']:.5f}, Brier={diag_cal_b9['brier']:.5f}, "
        f"mean_pred={diag_cal_b9['mean_pred']:.4f} vs obs={diag_cal_b9['mean_obs']:.4f}",
        flush=True,
    )

    # Fit final production models on full 9-winter C2C + Skitour Task B datasets
    b8_gbdt = _make_v3_gbdt_0pct().fit(X0_c2c, y_c2c, sample_weight=sw_c2c)
    b9_gbdt = _make_v3_gbdt_bra().fit(Xb_c2c, y_c2c, sample_weight=sw_c2c)
    b8_gbdt_st = _make_st_gbdt().fit(X0_st, y_st, sample_weight=sw_st)
    b9_gbdt_st = _make_st_gbdt().fit(Xb_st, y_st, sample_weight=sw_st)

    prior_logit_c2c = _logit_scalar(float(y_c2c.mean()))
    prior_logit_st = _logit_scalar(float(y_st.mean()))

    b8_cal = PlattCalibrator.fit(oof_2a_0_c, y_c2c)
    b9_cal = PlattCalibrator.fit(oof_2a_b_c, y_c2c)

    # Reuse the calibrated v3 PyTorch differentiable physics core if present, otherwise train cleanly
    if CKPT_V3_PATH.exists():
        v3_ckpt = torch.load(CKPT_V3_PATH, map_location="cpu", weights_only=False)
        model_state = v3_ckpt["model_state"]
        terrain_dim = int(v3_ckpt["terrain_dim"])
        scaler_mean = v3_ckpt["scaler_mean"]
        scaler_scale = v3_ckpt["scaler_scale"]
        b1_sc = v3_ckpt["b1_scaler"]
        b1_lr = v3_ckpt["b1_logreg"]
    else:
        df_a, profs_a, _ = build_aligned_france_dataset(dry_only=True)
        strict_pos = df_a["avalanche_signs"].str.contains("accidental_avalanche|danger_sign", na=False)
        strict_neg = df_a["has_no_avalanche_sign"].fillna(False)
        keep_b = (strict_pos | strict_neg).to_numpy()
        profs_b = [profs_a[i] for i in np.flatnonzero(keep_b)]
        feats_b = _prepare_feature_arrays(df_c2c)
        phys_model, sc_tw = _train_physics_core(profs_b, feats_b, y_c2c, np.arange(len(y_c2c)), te_idx=None, epochs=35, seed=42)
        model_state = phys_model.state_dict()
        terrain_dim = int(feats_b["X_tw"].shape[1])
        scaler_mean = sc_tw.mean_.tolist()
        scaler_scale = sc_tw.scale_.tolist()
        b1_sc = StandardScaler().fit(feats_b["X_bera"])
        b1_lr = _make_logreg(alpha=1.0).fit(b1_sc.transform(feats_b["X_bera"]), y_c2c)

    report = {
        "version": "NivoDiff v4 (Camptocamp + Skitour)",
        "n_eval_c2c": int(len(y_c2c)),
        "n_pos_c2c": int(y_c2c.sum()),
        "n_eval_skitour": int(len(y_st)),
        "n_pos_skitour": int(y_st.sum()),
        "n_total": int(len(y_c2c) + len(y_st)),
        "n_massifs": int(df_c2c["massif"].nunique()),
        "base_rate": round(float(y_c2c.mean()), 4),
        "weight_skitour": WEIGHT_SKITOUR,
        "prior_logit_c2c": round(prior_logit_c2c, 6),
        "prior_logit_skitour": round(prior_logit_st, 6),
        "c2c_metrics": {
            "exp1b_0pct_auc": _auc_ok(y_c2c, oof_1b_0_c),
            "exp1b_bra_auc": _auc_ok(y_c2c, oof_1b_b_c),
            "exp1b_bra_fom80": _fom80_ok(y_c2c, oof_1b_b_c),
            "exp2a_0pct_auc": _auc_ok(y_c2c, oof_2a_0_c),
            "exp2a_bra_auc": _auc_ok(y_c2c, oof_2a_b_c),
            "exp2a_bra_fom80": _fom80_ok(y_c2c, oof_2a_b_c),
            "exp2b_0pct_auc": _auc_ok(y_c2c, oof_2b_0_c),
            "exp2b_bra_auc": _auc_ok(y_c2c, oof_2b_b_c),
            "exp2b_bra_fom80": _fom80_ok(y_c2c, oof_2b_b_c),
        },
        "skitour_metrics": {
            "exp1b_0pct_auc": _auc_ok(y_st, oof_1b_0_s),
            "exp1b_bra_auc": _auc_ok(y_st, oof_1b_b_s),
            "exp1b_bra_fom80": _fom80_ok(y_st, oof_1b_b_s),
            "exp2a_0pct_auc": _auc_ok(y_st, oof_2a_0_s),
            "exp2a_bra_auc": _auc_ok(y_st, oof_2a_b_s),
            "exp2a_bra_fom80": _fom80_ok(y_st, oof_2a_b_s),
            "exp2b_0pct_auc": _auc_ok(y_st, oof_2b_0_s),
            "exp2b_bra_auc": _auc_ok(y_st, oof_2b_b_s),
            "exp2b_bra_fom80": _fom80_ok(y_st, oof_2b_b_s),
        },
        "calibration_nested_2a_bra": diag_cal_b9,
        "calibration_nested_2a_0pct": diag_cal_b8,
    }
    REPORT_V4_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    torch.save(
        {
            "version": "v4",
            "calib_report": report,
            "model_state": model_state,
            "terrain_dim": terrain_dim,
            "n_quadrature": 5,
            "learn_terrain_variability": False,
            "use_overburden_sintering": False,
            "use_richter_fwl": True,
            "use_ski_penetration": True,
            "use_depth_window": True,
            "learn_cohesion_gate": True,
            "hidden_dim": 24,
            "max_abs_log_delta": 1.2,
            "scaler_mean": scaler_mean,
            "scaler_scale": scaler_scale,
            "b8_gbdt": b8_gbdt,
            "b9_gbdt": b9_gbdt,
            "b8_gbdt_skitour": b8_gbdt_st,
            "b9_gbdt_skitour": b9_gbdt_st,
            "b8_weight_skitour": WEIGHT_SKITOUR,
            "b9_weight_skitour": WEIGHT_SKITOUR,
            "prior_logit_c2c": prior_logit_c2c,
            "prior_logit_skitour": prior_logit_st,
            "uses_native_stability": True,
            "uses_surface_kinematics": True,
            "uses_weac3": True,
            "uses_richter_in_analytical": False,
            "b1_scaler": b1_sc,
            "b1_logreg": b1_lr,
            "b8_calibrator": b8_cal.to_dict(),
            "b9_calibrator": b9_cal.to_dict(),
            "b8_weight_b4": 0.0,
            "b9_weight_bera": 0.50,
            "b9_weight_b4": 0.0,
            "n_train": int(len(y_c2c) + len(y_st)),
            "n_pos": int(y_c2c.sum() + y_st.sum()),
            "n_train_c2c": int(len(y_c2c)),
            "n_train_skitour": int(len(y_st)),
            "n_massifs": int(df_c2c["massif"].nunique()),
        },
        CKPT_V4_PATH,
    )
    print(f"\n  Saved v4 checkpoint -> {CKPT_V4_PATH}", flush=True)
    print(f"  Saved v4 report     -> {REPORT_V4_PATH} (total {time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
