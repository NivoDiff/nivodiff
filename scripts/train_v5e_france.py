#!/usr/bin/env python3
"""Train and strictly calibrate NivoDiff v5e (SAFRAN-lite ERA5/AROME + 27 Météo-France Nivôses).

Upgrades over NivoDiff v4 (NASA POWER):
  - Zero NASA POWER dependency: driven by 648 distinct 36-massif x 2-elevation x 9-winter
    SNOWPACK 3.7.0 simulations forced by coupled (T, RH, wind) 27-station Nivôse Optimal
    Interpolation (`SafranLiteOI`, Huwald et al. 2009 radiative shield correction, regional
    vertical lapse rate, coherent Konzelmann ILWR, orographic precipitation uplift).
  - Appends 8 strictly-causal (<= 06:00 UTC) range-invariant Nivôse + slope-projected wind-slab
    features (`NIVOSE_RI_COLS`) -> 59 features for 0% BERA (B8) and 64 features for +BERA (B9),
    trained with the identical two-head prior-centered log-odds ensemble (70% C2C + 30% Skitour)
    and strictly nested 7-cluster spatial OOF Platt calibration.
  - Trains a fresh PyTorch DiffFractureSlabModel core on SAFRAN-lite stratigraphy so live
    S_sk and a_c diagnostics match SAFRAN-lite profiles cleanly.
  - Saves safely to ``data/processed/nivodiff_france_9y_v5e_calibrated.pt`` without modifying v3/v4.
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

import argparse

V5C_ARCHIVE_DIR = PROC_DIR / "snowpack_safran_lite_v5c_era5_oi_v2_9y"
V5_4B_ARCHIVE_DIR = PROC_DIR / "snowpack_safran_lite_4bands_9y"
CKPT_V5E_PATH = PROC_DIR / "nivodiff_france_9y_v5e_calibrated.pt"
REPORT_V5E_PATH = PROC_DIR / "empirical_calibration_france_v5e_report.json"
CKPT_V5E_3B_PATH = PROC_DIR / "nivodiff_france_9y_v5e_3band_calibrated.pt"
REPORT_V5E_3B_PATH = PROC_DIR / "empirical_calibration_france_v5e_3band_report.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--bands",
        choices=("3band", "2band"),
        default="3band" if (V5_4B_ARCHIVE_DIR / "index.parquet").exists() else "2band",
        help="3band = (2100, 2500, 3000 m adaptive) | 2band = legacy (2100, 2500 m)",
    )
    args = ap.parse_args()
    use_3band = args.bands == "3band"
    arch_dir = V5_4B_ARCHIVE_DIR if use_3band else V5C_ARCHIVE_DIR
    ckpt_out = CKPT_V5E_3B_PATH if use_3band else CKPT_V5E_PATH
    report_out = REPORT_V5E_3B_PATH if use_3band else REPORT_V5E_PATH
    allowed_elevs = (2100, 2500, 3000) if use_3band else (2100, 2500)

    t0 = time.perf_counter()
    print(
        f"=== Training & Calibrating NivoDiff v5e ({args.bands} {allowed_elevs}, SAFRAN-lite + 27 Nivôses, w_st={WEIGHT_SKITOUR:.2f}) ===",
        flush=True,
    )
    if not (arch_dir / "index.parquet").exists():
        raise FileNotFoundError(
            f"Missing 36-massif SAFRAN-lite archive at {arch_dir}. "
            "Run `scripts/build_4band_archive_9y.py` or `scripts/run_v5c_safran_lite.py` first."
        )

    print("[1/5] Loading C2C & Skitour Task B outing tables...", flush=True)
    sp_v4_lookup = _build_sp_lookup(SNOWPACK_FR_DIR)
    df_c2c_base, _, _, _, y_c2c_all = load_c2c_v3_features(sp_v4_lookup)
    df_st_base, _, _, _ = load_or_build_skitour_v3_features(sp_v4_lookup)
    pos_st = df_st_base["has_accidental_avalanche"].fillna(False) | df_st_base["has_danger_sign"].fillna(False)
    neg_st = df_st_base["has_no_avalanche_sign"].fillna(False)
    not_dup = ~(df_st_base["is_c2c_same_day_site"].fillna(False) | df_st_base["is_c2c_likely_dup"].fillna(False))
    keep_st = ((pos_st | neg_st) & not_dup).to_numpy()
    df_st_base = df_st_base.loc[keep_st].reset_index(drop=True)
    y_st_all = pos_st.loc[keep_st].astype(int).to_numpy()

    print(f"[2/5] Aligning outings to SAFRAN-lite SNOWPACK archive ({allowed_elevs}) & extracting 59/64 features...", flush=True)
    meteo_v5 = pd.read_parquet(arch_dir / "era5_nivose_daily_meteo_9y.parquet")
    meteo_v5 = meteo_v5[meteo_v5["sim_elev"].isin(allowed_elevs)].copy()
    arch_v5 = SnowpackArchive(arch_dir, npz_name="profiles_2016_2025.npz")
    sp_v5_lookup = _build_sp_lookup(arch_dir)

    df_c2c, profs_c2c, Xsnow_c2c, mask_c = _align_df_to_v5_archive(df_c2c_base, meteo_v5, arch_v5)
    df_st, profs_st, Xsnow_st, mask_s = _align_df_to_v5_archive(df_st_base, meteo_v5, arch_v5)
    y_c2c = y_c2c_all[mask_c]
    y_st = y_st_all[mask_s]

    X51_c2c, X56_c2c, sl_c2c = _build_56_features(df_c2c, profs_c2c, Xsnow_c2c, sp_v5_lookup)
    X51_st, X56_st, sl_st = _build_56_features(df_st, profs_st, Xsnow_st, sp_v5_lookup)
    Xb5_c2c = X56_c2c[:, 51:56].astype(np.float32)
    Xb5_st = X56_st[:, 51:56].astype(np.float32)

    oi_eng = SafranLiteOI.from_historical_cache()
    Xn_c2c = oi_eng.compute_nivose_ri_for_dataframe(df_c2c)
    Xn_st = oi_eng.compute_nivose_ri_for_dataframe(df_st)

    # Exact HybridLiveBundle feature layout:
    #   B8 (0% BERA, 59 cols) = [X_51, X_niv_ri(8)]
    #   B9 (+BERA,   64 cols) = [X_51, X_niv_ri(8), X_bera(5)]
    X0_c2c = np.hstack([X51_c2c, Xn_c2c]).astype(np.float32)
    Xb_c2c = np.hstack([X0_c2c, Xb5_c2c]).astype(np.float32)
    X0_st = np.hstack([X51_st, Xn_st]).astype(np.float32)
    Xb_st = np.hstack([X0_st, Xb5_st]).astype(np.float32)
    assert X0_c2c.shape[1] == 59 and Xb_c2c.shape[1] == 64
    assert X0_st.shape[1] == 59 and Xb_st.shape[1] == 64

    sw_c2c = _slope_exposure_weights(y_c2c, sl_c2c)
    sw_st = _slope_exposure_weights(y_st, sl_st)
    print(
        f"  C2C Task B: n={len(y_c2c)} (pos={y_c2c.sum()}) | "
        f"Skitour Task B dedup: n={len(y_st)} (pos={y_st.sum()}) | "
        f"Total: n={len(y_c2c)+len(y_st)} (pos={y_c2c.sum()+y_st.sum()}) | "
        f"features=59/64",
        flush=True,
    )

    print("[3/5] Running synchronized zero-leakage 9y LOSO, 7-Region Spatial & Cross-Range CV...", flush=True)
    def _loso(df: pd.DataFrame):
        return leave_one_season_out(df["season"].astype(str).to_numpy())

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

    # Strictly nested 7-cluster spatial Platt calibration anchored on C2C empirical reporting prevalence
    splits_2a_c = list(make_geographic_cluster_splits(df_c2c))
    nested_b8 = np.zeros(len(y_c2c), dtype=np.float64)
    nested_b9 = np.zeros(len(y_c2c), dtype=np.float64)
    for _, tr, te in splits_2a_c:
        nested_b8[te] = PlattCalibrator.fit(oof_2a_0_c[tr], y_c2c[tr]).predict(oof_2a_0_c[te])
        nested_b9[te] = PlattCalibrator.fit(oof_2a_b_c[tr], y_c2c[tr]).predict(oof_2a_b_c[te])
    diag_cal_b8 = calibration_diagnostics(y_c2c, nested_b8, n_bins=5)
    diag_cal_b9 = calibration_diagnostics(y_c2c, nested_b9, n_bins=5)

    print(
        f"\n  [v5e 0% BERA] LOSO C2C={_auc_ok(y_c2c, oof_1b_0_c):.4f} / ST={_auc_ok(y_st, oof_1b_0_s):.4f} | "
        f"Spatial C2C={_auc_ok(y_c2c, oof_2a_0_c):.4f} / ST={_auc_ok(y_st, oof_2a_0_s):.4f} | "
        f"CrossRange C2C={_auc_ok(y_c2c, oof_2b_0_c):.4f}",
        flush=True,
    )
    print(
        f"  [v5e +BERA  ] LOSO C2C={_auc_ok(y_c2c, oof_1b_b_c):.4f} (FoM80={100*_fom80_ok(y_c2c, oof_1b_b_c):.1f}%) / "
        f"ST={_auc_ok(y_st, oof_1b_b_s):.4f} | "
        f"Spatial C2C={_auc_ok(y_c2c, oof_2a_b_c):.4f} (FoM80={100*_fom80_ok(y_c2c, oof_2a_b_c):.1f}%) / "
        f"ST={_auc_ok(y_st, oof_2a_b_s):.4f} | CrossRange C2C={_auc_ok(y_c2c, oof_2b_b_c):.4f}",
        flush=True,
    )
    print(
        f"  [Calib nested 2a] v5e +BERA ECE={diag_cal_b9['ece']*100:.2f}%, Brier={diag_cal_b9['brier']:.5f}, "
        f"BSS={diag_cal_b9['brier_skill_score']*100:+.2f}%",
        flush=True,
    )

    print("[4/5] Fitting final full-France GBDT heads + Platt calibrators + SAFRAN-lite DiffFractureSlabModel...", flush=True)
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

    print("[5/5] Saving calibrated checkpoint & empirical report...", flush=True)
    report = {
        "version": (
            "NivoDiff v5e (SAFRAN-lite ERA5/AROME + 27 Nivôses, 2100/2500/3000 m)"
            if use_3band
            else "NivoDiff v5e (SAFRAN-lite ERA5/AROME + 27 Nivôses)"
        ),
        "forcing": "Open-Meteo ERA5-Seamless / AROME + 27 Météo-France Nivôses (0% NASA POWER)",
        "elevations_m": list(allowed_elevs),
        "nivose_ri_features": list(NIVOSE_RI_COLS),
        "n_features_0pct": int(X0_c2c.shape[1]),
        "n_features_bra": int(Xb_c2c.shape[1]),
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
    report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    torch.save(
        {
            "version": "v5e_3band" if use_3band else "v5e",
            "elevations_m": list(allowed_elevs),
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
        ckpt_out,
    )
    print(f"\n  Saved checkpoint -> {ckpt_out} ({ckpt_out.stat().st_size/1e3:.1f} KB)", flush=True)
    print(f"  Saved report     -> {report_out} (total {time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
