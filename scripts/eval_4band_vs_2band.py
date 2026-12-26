#!/usr/bin/env python3
"""Apples-to-apples 9-winter A/B benchmark: 4-band SNOWPACK (1700/2100/2500/3000 m) vs 2-band (2100/2500 m).

Evaluates BOTH archives on the exact same 21,569 outings (Camptocamp Task B + Skitour Task B)
across:
  - 9-winter LOSO (Exp 1b)
  - 7-region Spatial CV (Exp 2a)
  - Cross-Range LORO (Exp 2b)
  - Nested 7-region spatial Platt calibration (ECE, Brier, BSS)
  - Altitude-stratified AUROC (< 2000 m, 2000-2750 m, >= 2750 m) to isolate low & high-band gains!

Optionally saves a calibrated 4-band checkpoint (`nivodiff_france_9y_v5e_4band_calibrated.pt`)
without overwriting the production 2-band checkpoint.
"""

from __future__ import annotations

import argparse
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

from nivodiff.data.safran_lite import NIVOSE_RI_COLS, SafranLiteOI
from nivodiff.data.snowpack_runner import SnowpackArchive
from nivodiff.eval.calibration import PlattCalibrator, calibration_diagnostics
from nivodiff.eval.pareto import compute_pareto_frontier, leave_one_season_out
from scripts.eval_c2c_skitour_v4 import (
    _make_st_gbdt,
    load_c2c_v3_features,
    load_or_build_skitour_v3_features,
)
from scripts.eval_v5_era5_nivose import (
    _align_df_to_v5_archive,
    _build_56_features,
    _build_sp_lookup,
)
from scripts.run_france_benchmark_9y import (
    PROC_DIR,
    SNOWPACK_FR_DIR,
    make_geographic_cluster_splits,
    make_range_splits,
)
from scripts.run_study_benchmark_9y import _make_logreg, _prepare_feature_arrays
from scripts.train_v3_france import (
    _make_v3_gbdt_0pct,
    _make_v3_gbdt_bra,
    _slope_exposure_weights,
    _train_physics_core,
)
from scripts.train_v4_france import WEIGHT_SKITOUR, _logit_scalar, _run_two_head_cv

ARCHIVE_4B = PROC_DIR / "snowpack_safran_lite_4bands_9y"
REPORT_2B = PROC_DIR / "empirical_calibration_france_v5e_report.json"
REPORT_4B = PROC_DIR / "eval_4band_vs_2band_report.json"
CKPT_4B = PROC_DIR / "nivodiff_france_9y_v5e_4band_calibrated.pt"


def _auc_ok(y: np.ndarray, p: np.ndarray) -> float:
    m = np.isfinite(p)
    return round(float(roc_auc_score(y[m], p[m])), 4)


def _fom80_ok(y: np.ndarray, p: np.ndarray) -> float:
    m = np.isfinite(p)
    return round(float(compute_pareto_frontier(y[m], p[m]).fom_at_apr_80), 4)


def _strat_aucs(y: np.ndarray, p: np.ndarray, z: np.ndarray) -> dict:
    out = {}
    for lbl, mask in [
        ("low_<2000m", z < 2000.0),
        ("mid_2000_2750m", (z >= 2000.0) & (z < 2750.0)),
        ("high_>=2750m", z >= 2750.0),
    ]:
        m = mask & np.isfinite(p)
        if m.sum() >= 30 and len(np.unique(y[m])) == 2:
            out[lbl] = {"n": int(m.sum()), "pos": int(y[m].sum()), "auroc": round(float(roc_auc_score(y[m], p[m])), 4)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--save-ckpt", action="store_true", help="Also fit & save 4-band checkpoint")
    args = ap.parse_args()

    t0 = time.perf_counter()
    print("=== Evaluating 4-Band SAFRAN-lite (1700/2100/2500/3000 m) vs 2-Band (2100/2500 m) ===", flush=True)

    sp_v4_lookup = _build_sp_lookup(SNOWPACK_FR_DIR)
    df_c2c_base, _, _, _, y_c2c_all = load_c2c_v3_features(sp_v4_lookup)
    df_st_base, _, _, _ = load_or_build_skitour_v3_features(sp_v4_lookup)
    pos_st = df_st_base["has_accidental_avalanche"].fillna(False) | df_st_base["has_danger_sign"].fillna(False)
    neg_st = df_st_base["has_no_avalanche_sign"].fillna(False)
    not_dup = ~(df_st_base["is_c2c_same_day_site"].fillna(False) | df_st_base["is_c2c_likely_dup"].fillna(False))
    keep_st = ((pos_st | neg_st) & not_dup).to_numpy()
    df_st_base = df_st_base.loc[keep_st].reset_index(drop=True)
    y_st_all = pos_st.loc[keep_st].astype(int).to_numpy()

    meteo_4b = pd.read_parquet(ARCHIVE_4B / "era5_nivose_daily_meteo_9y.parquet")
    arch_4b = SnowpackArchive(ARCHIVE_4B, npz_name="profiles_2016_2025.npz")
    sp_4b_lookup = _build_sp_lookup(ARCHIVE_4B)

    df_c2c, profs_c2c, Xsnow_c2c, mask_c = _align_df_to_v5_archive(df_c2c_base, meteo_4b, arch_4b)
    df_st, profs_st, Xsnow_st, mask_s = _align_df_to_v5_archive(df_st_base, meteo_4b, arch_4b)
    y_c2c = y_c2c_all[mask_c]
    y_st = y_st_all[mask_s]

    print(
        f"  Aligned 4-band C2C: n={len(y_c2c)} (pos={y_c2c.sum()}) bands={df_c2c['sim_elev'].value_counts().sort_index().to_dict()}",
        flush=True,
    )
    print(
        f"  Aligned 4-band ST:  n={len(y_st)} (pos={y_st.sum()}) bands={df_st['sim_elev'].value_counts().sort_index().to_dict()}",
        flush=True,
    )

    X51_c2c, X56_c2c, sl_c2c = _build_56_features(df_c2c, profs_c2c, Xsnow_c2c, sp_4b_lookup)
    X51_st, X56_st, sl_st = _build_56_features(df_st, profs_st, Xsnow_st, sp_4b_lookup)
    Xb5_c2c = X56_c2c[:, 51:56].astype(np.float32)
    Xb5_st = X56_st[:, 51:56].astype(np.float32)

    oi_eng = SafranLiteOI.from_historical_cache()
    Xn_c2c = oi_eng.compute_nivose_ri_for_dataframe(df_c2c)
    Xn_st = oi_eng.compute_nivose_ri_for_dataframe(df_st)

    X0_c2c = np.hstack([X51_c2c, Xn_c2c]).astype(np.float32)
    Xb_c2c = np.hstack([X0_c2c, Xb5_c2c]).astype(np.float32)
    X0_st = np.hstack([X51_st, Xn_st]).astype(np.float32)
    Xb_st = np.hstack([X0_st, Xb5_st]).astype(np.float32)

    sw_c2c = _slope_exposure_weights(y_c2c, sl_c2c)
    sw_st = _slope_exposure_weights(y_st, sl_st)

    def _loso(df: pd.DataFrame):
        return leave_one_season_out(df["season"].astype(str).to_numpy())

    oof_1b_0_c, oof_1b_0_s = _run_two_head_cv(df_c2c, X0_c2c, y_c2c, sw_c2c, df_st, X0_st, y_st, sw_st, _loso, _make_v3_gbdt_0pct)
    oof_1b_b_c, oof_1b_b_s = _run_two_head_cv(df_c2c, Xb_c2c, y_c2c, sw_c2c, df_st, Xb_st, y_st, sw_st, _loso, _make_v3_gbdt_bra)
    oof_2a_0_c, oof_2a_0_s = _run_two_head_cv(df_c2c, X0_c2c, y_c2c, sw_c2c, df_st, X0_st, y_st, sw_st, make_geographic_cluster_splits, _make_v3_gbdt_0pct)
    oof_2a_b_c, oof_2a_b_s = _run_two_head_cv(df_c2c, Xb_c2c, y_c2c, sw_c2c, df_st, Xb_st, y_st, sw_st, make_geographic_cluster_splits, _make_v3_gbdt_bra)
    oof_2b_0_c, oof_2b_0_s = _run_two_head_cv(df_c2c, X0_c2c, y_c2c, sw_c2c, df_st, X0_st, y_st, sw_st, make_range_splits, _make_v3_gbdt_0pct)
    oof_2b_b_c, oof_2b_b_s = _run_two_head_cv(df_c2c, Xb_c2c, y_c2c, sw_c2c, df_st, Xb_st, y_st, sw_st, make_range_splits, _make_v3_gbdt_bra)

    splits_2a_c = list(make_geographic_cluster_splits(df_c2c))
    nested_b8 = np.zeros(len(y_c2c), dtype=np.float64)
    nested_b9 = np.zeros(len(y_c2c), dtype=np.float64)
    for _, tr, te in splits_2a_c:
        nested_b8[te] = PlattCalibrator.fit(oof_2a_0_c[tr], y_c2c[tr]).predict(oof_2a_0_c[te])
        nested_b9[te] = PlattCalibrator.fit(oof_2a_b_c[tr], y_c2c[tr]).predict(oof_2a_b_c[te])
    diag_cal_b8 = calibration_diagnostics(y_c2c, nested_b8, n_bins=5)
    diag_cal_b9 = calibration_diagnostics(y_c2c, nested_b9, n_bins=5)

    z_c2c = df_c2c["elevation_max"].fillna(df_c2c["dem_elevation_m"]).to_numpy(dtype=np.float64)
    z_st = df_st["elevation_max"].fillna(df_st["dem_elevation_m"]).to_numpy(dtype=np.float64)

    r2b = json.loads(REPORT_2B.read_text(encoding="utf-8")) if REPORT_2B.exists() else {}
    c4 = {
        "exp1b_0pct_auc": _auc_ok(y_c2c, oof_1b_0_c),
        "exp1b_0pct_fom80": _fom80_ok(y_c2c, oof_1b_0_c),
        "exp1b_bra_auc": _auc_ok(y_c2c, oof_1b_b_c),
        "exp1b_bra_fom80": _fom80_ok(y_c2c, oof_1b_b_c),
        "exp2a_0pct_auc": _auc_ok(y_c2c, oof_2a_0_c),
        "exp2a_0pct_fom80": _fom80_ok(y_c2c, oof_2a_0_c),
        "exp2a_bra_auc": _auc_ok(y_c2c, oof_2a_b_c),
        "exp2a_bra_fom80": _fom80_ok(y_c2c, oof_2a_b_c),
        "exp2b_0pct_auc": _auc_ok(y_c2c, oof_2b_0_c),
        "exp2b_0pct_fom80": _fom80_ok(y_c2c, oof_2b_0_c),
        "exp2b_bra_auc": _auc_ok(y_c2c, oof_2b_b_c),
        "exp2b_bra_fom80": _fom80_ok(y_c2c, oof_2b_b_c),
    }
    s4 = {
        "exp1b_0pct_auc": _auc_ok(y_st, oof_1b_0_s),
        "exp1b_bra_auc": _auc_ok(y_st, oof_1b_b_s),
        "exp1b_bra_fom80": _fom80_ok(y_st, oof_1b_b_s),
        "exp2a_0pct_auc": _auc_ok(y_st, oof_2a_0_s),
        "exp2a_bra_auc": _auc_ok(y_st, oof_2a_b_s),
        "exp2a_bra_fom80": _fom80_ok(y_st, oof_2a_b_s),
        "exp2b_0pct_auc": _auc_ok(y_st, oof_2b_0_s),
        "exp2b_bra_auc": _auc_ok(y_st, oof_2b_b_s),
        "exp2b_bra_fom80": _fom80_ok(y_st, oof_2b_b_s),
    }

    report = {
        "version": "NivoDiff 4-band (SAFRAN-lite ERA5/AROME + 27 Nivôses, 1700/2100/2500/3000 m)",
        "elevations_m": [1700, 2100, 2500, 3000],
        "n_eval_c2c": int(len(y_c2c)),
        "n_pos_c2c": int(y_c2c.sum()),
        "n_eval_skitour": int(len(y_st)),
        "n_pos_skitour": int(y_st.sum()),
        "band_counts_c2c": {str(k): int(v) for k, v in df_c2c["sim_elev"].value_counts().sort_index().items()},
        "band_counts_skitour": {str(k): int(v) for k, v in df_st["sim_elev"].value_counts().sort_index().items()},
        "c2c_metrics": c4,
        "skitour_metrics": s4,
        "delta_vs_2band_c2c": {k: round(c4[k] - r2b.get("c2c_metrics", {}).get(k, 0.0), 4) for k in c4},
        "delta_vs_2band_skitour": {k: round(s4[k] - r2b.get("skitour_metrics", {}).get(k, 0.0), 4) for k in s4},
        "altitude_stratified_2a_c2c_bra": _strat_aucs(y_c2c, oof_2a_b_c, z_c2c),
        "altitude_stratified_2a_st_bra": _strat_aucs(y_st, oof_2a_b_s, z_st),
        "altitude_stratified_1b_c2c_bra": _strat_aucs(y_c2c, oof_1b_b_c, z_c2c),
        "calibration_nested_2a_bra": diag_cal_b9,
        "calibration_nested_2a_0pct": diag_cal_b8,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    REPORT_4B.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== SUMMARY 4-BAND vs 2-BAND ===")
    for k in ("exp1b_0pct_auc", "exp1b_bra_auc", "exp2a_0pct_auc", "exp2a_bra_auc", "exp2b_0pct_auc", "exp2b_bra_auc"):
        old = r2b.get("c2c_metrics", {}).get(k, float("nan"))
        print(f"  C2C {k:<16s}: 2-band={old:.4f} -> 4-band={c4[k]:.4f} ({c4[k]-old:+.4f})")
    for k in ("exp1b_0pct_auc", "exp1b_bra_auc", "exp2a_0pct_auc", "exp2a_bra_auc", "exp2b_0pct_auc", "exp2b_bra_auc"):
        old = r2b.get("skitour_metrics", {}).get(k, float("nan"))
        print(f"  ST  {k:<16s}: 2-band={old:.4f} -> 4-band={s4[k]:.4f} ({s4[k]-old:+.4f})")
    print(f"  Calib nested 2a +BERA: ECE={100*diag_cal_b9['ece']:.2f}% Brier={diag_cal_b9['brier']:.5f} BSS={100*diag_cal_b9['brier_skill_score']:+.2f}%")
    print(f"  Stratified 2a C2C: {report['altitude_stratified_2a_c2c_bra']}")
    print(f"  Stratified 2a ST:  {report['altitude_stratified_2a_st_bra']}")

    if args.save_ckpt:
        print("\nFitting & saving 4-band calibrated checkpoint...", flush=True)
        b8_gbdt = _make_v3_gbdt_0pct().fit(X0_c2c, y_c2c, sample_weight=sw_c2c)
        b9_gbdt = _make_v3_gbdt_bra().fit(Xb_c2c, y_c2c, sample_weight=sw_c2c)
        b8_gbdt_st = _make_st_gbdt().fit(X0_st, y_st, sample_weight=sw_st)
        b9_gbdt_st = _make_st_gbdt().fit(Xb_st, y_st, sample_weight=sw_st)
        prior_logit_c2c = _logit_scalar(float(y_c2c.mean()))
        prior_logit_st = _logit_scalar(float(y_st.mean()))
        b8_cal = PlattCalibrator.fit(oof_2a_0_c, y_c2c)
        b9_cal = PlattCalibrator.fit(oof_2a_b_c, y_c2c)
        feats_c2c = _prepare_feature_arrays(df_c2c)
        phys_model, sc_tw = _train_physics_core(
            profs_c2c, feats_c2c, y_c2c, np.arange(len(y_c2c)), te_idx=None, epochs=35, seed=42
        )
        b1_sc = StandardScaler().fit(Xb5_c2c)
        b1_lr = _make_logreg(alpha=1.0).fit(b1_sc.transform(Xb5_c2c), y_c2c)
        torch.save(
            {
                "version": "v5e_4band",
                "calib_report": report,
                "model_state": phys_model.state_dict(),
                "terrain_dim": int(feats_c2c["X_tw"].shape[1]),
                "n_quadrature": 5,
                "learn_terrain_variability": False,
                "use_overburden_sintering": False,
                "use_richter_fwl": True,
                "use_ski_penetration": True,
                "use_depth_window": True,
                "learn_cohesion_gate": True,
                "hidden_dim": 24,
                "max_abs_log_delta": 1.2,
                "scaler_mean": sc_tw.mean_.tolist(),
                "scaler_scale": sc_tw.scale_.tolist(),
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
                "uses_nivose_ri": True,
                "uses_richter_in_analytical": False,
                "nivose_ri_cols": list(NIVOSE_RI_COLS),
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
            CKPT_4B,
        )
        print(f"  Saved 4-band checkpoint -> {CKPT_4B}", flush=True)


if __name__ == "__main__":
    main()
