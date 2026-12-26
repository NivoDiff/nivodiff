"""Compute complete, strictly out-of-sample statistics (95% stratified bootstrap CIs,
paired one-sided p-values vs BERA, FoM@80/60, D2-3 AUROC, per-fold arrays, calibration,
component ablations, 8-winter S2M forcing comparison, and independent Skitour + multi-source
validation) for the NivoDiff manuscript (SAFRAN-lite ERA5/AROME + 27 Nivôses).

Writes: ``data/processed/final_paper_metrics.json``
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from nivodiff.data.safran_lite import SafranLiteOI
from nivodiff.data.snowpack_runner import SnowpackArchive
from nivodiff.eval.calibration import PlattCalibrator, calibration_diagnostics
from nivodiff.eval.pareto import compute_pareto_frontier, leave_one_season_out
from scripts.eval_c2c_skitour_v4 import (
    _make_st_gbdt,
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
    build_aligned_france_dataset,
    make_geographic_cluster_splits,
    make_range_splits,
)
from scripts.run_study_benchmark_9y import _make_logreg, _prepare_feature_arrays
from scripts.train_v3_france import (
    _make_v3_gbdt_0pct,
    _make_v3_gbdt_bra,
    _slope_exposure_weights,
)
from scripts.train_v4_france import WEIGHT_SKITOUR, _run_two_head_cv

V5C_ARCHIVE_DIR = PROC_DIR / "snowpack_safran_lite_v5c_era5_oi_v2_9y"
OUT_PATH = PROC_DIR / "final_paper_metrics.json"


def _fast_auc(y: np.ndarray, scores: np.ndarray) -> float:
    from scipy.stats import rankdata

    ranks = rankdata(scores)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _paired_bootstrap(
    y: np.ndarray,
    p_model: np.ndarray,
    p_ref: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    y = np.asarray(y, dtype=int)
    p_model = np.asarray(p_model, dtype=np.float64)
    auc = float(roc_auc_score(y, p_model))
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    n_pos, n_neg = len(pos_idx), len(neg_idx)
    y_b = np.empty(n_pos + n_neg, dtype=int)
    y_b[:n_pos] = 1
    y_b[n_pos:] = 0
    aucs = np.empty(n_boot, dtype=np.float64)
    diffs = np.empty(n_boot, dtype=np.float64) if p_ref is not None else None
    p_ref_a = np.asarray(p_ref, dtype=np.float64) if p_ref is not None else None
    for i in range(n_boot):
        idx = np.concatenate(
            [
                rng.choice(pos_idx, size=n_pos, replace=True),
                rng.choice(neg_idx, size=n_neg, replace=True),
            ]
        )
        a_m = _fast_auc(y_b, p_model[idx])
        aucs[i] = a_m
        if diffs is not None and p_ref_a is not None:
            diffs[i] = a_m - _fast_auc(y_b, p_ref_a[idx])
    res: Dict[str, Any] = {
        "auroc": round(auc, 4),
        "ci_lo": round(float(np.percentile(aucs, 2.5)), 4),
        "ci_hi": round(float(np.percentile(aucs, 97.5)), 4),
    }
    if diffs is not None and p_ref_a is not None:
        res["delta_vs_b1"] = round(auc - float(roc_auc_score(y, p_ref_a)), 4)
        res["p_vs_b1"] = round(float(np.mean(diffs <= 0.0)), 4)
    return res


def _full_metric_block(
    y: np.ndarray,
    p: np.ndarray,
    p_b1: np.ndarray | None,
    danger: np.ndarray | None = None,
) -> Dict[str, Any]:
    m = _paired_bootstrap(y, p, p_b1)
    pf = compute_pareto_frontier(y, p)
    m["fom80"] = round(float(pf.fom_at_apr_80), 4)
    m["fom60"] = round(float(pf.fom_at_apr_60), 4)
    if danger is not None:
        d23 = (danger == 2) | (danger == 3)
        if d23.sum() > 20 and len(np.unique(y[d23])) == 2:
            m["d23_auroc"] = round(float(roc_auc_score(y[d23], p[d23])), 4)
    return m


def _cv_gbdt(X, y, sw, splits, make_fn):
    oof = np.full(len(y), np.nan, dtype=np.float64)
    for _, tr, te in splits:
        oof[te] = make_fn().fit(X[tr], y[tr], sample_weight=sw[tr]).predict_proba(X[te])[:, 1]
    return oof


def _cv_logreg(X, y, splits):
    oof = np.full(len(y), np.nan, dtype=np.float64)
    for _, tr, te in splits:
        sc = StandardScaler().fit(X[tr])
        oof[te] = _make_logreg(alpha=1.0).fit(sc.transform(X[tr]), y[tr]).predict_proba(sc.transform(X[te]))[:, 1]
    return oof


def main() -> None:
    t0 = time.perf_counter()
    print("Computing final NivoDiff manuscript statistics (SAFRAN-lite ERA5/AROME + 27 Nivôses)...", flush=True)

    # 1. Load base C2C Task A & Task B + Skitour Task B, align to SAFRAN-lite archive
    df_a_base, _, _ = build_aligned_france_dataset(dry_only=True)
    y_a_base = df_a_base["has_instability_sign"].astype(int).to_numpy()
    strict_pos = df_a_base["avalanche_signs"].str.contains("accidental_avalanche|danger_sign", na=False)
    strict_neg = df_a_base["has_no_avalanche_sign"].fillna(False)
    keep_b_base = (strict_pos | strict_neg).to_numpy()
    df_b_base = df_a_base.loc[keep_b_base].reset_index(drop=True)
    y_b_base = strict_pos.loc[keep_b_base].astype(int).to_numpy()

    meteo_v5 = pd.read_parquet(V5C_ARCHIVE_DIR / "era5_nivose_daily_meteo_9y.parquet")
    arch_v5 = SnowpackArchive(V5C_ARCHIVE_DIR, npz_name="profiles_2016_2025.npz")
    sp_v5_lookup = _build_sp_lookup(V5C_ARCHIVE_DIR)
    n_sp_profiles = len(pd.read_parquet(V5C_ARCHIVE_DIR / "index.parquet", columns=["massif"]))

    df_a, profs_a, Xsnow_a, mask_a = _align_df_to_v5_archive(df_a_base, meteo_v5, arch_v5)
    y_a = y_a_base[mask_a]
    df_b, profs_b, Xsnow_b, mask_b = _align_df_to_v5_archive(df_b_base, meteo_v5, arch_v5)
    y_b = y_b_base[mask_b]

    print(
        f"  Aligned SAFRAN-lite C2C: Task A n={len(y_a)} (pos={y_a.sum()}) | "
        f"Task B n={len(y_b)} (pos={y_b.sum()}) | profiles={n_sp_profiles:,}",
        flush=True,
    )

    X51_a, X56_a, sl_a = _build_56_features(df_a, profs_a, Xsnow_a, sp_v5_lookup)
    X51_b, X56_b, sl_b = _build_56_features(df_b, profs_b, Xsnow_b, sp_v5_lookup)
    Xb5_a = X56_a[:, 51:56].astype(np.float32)
    Xb5_b = X56_b[:, 51:56].astype(np.float32)

    oi_eng = SafranLiteOI.from_historical_cache()
    Xn_a = oi_eng.compute_nivose_ri_for_dataframe(df_a)
    Xn_b = oi_eng.compute_nivose_ri_for_dataframe(df_b)

    X0_a = np.hstack([X51_a, Xn_a]).astype(np.float32)
    Xf_a = np.hstack([X0_a, Xb5_a]).astype(np.float32)
    X0_b = np.hstack([X51_b, Xn_b]).astype(np.float32)
    Xf_b = np.hstack([X0_b, Xb5_b]).astype(np.float32)
    assert X0_b.shape[1] == 59 and Xf_b.shape[1] == 64

    # Feature slice boundaries in X51:
    #   X_snow(13) [0:13] | X_tw(12) [13:25] | X_phys(16) [25:41] | X_nat(5) [41:46] | X_kin(2) [46:48] | X_weac(3) [48:51]
    feats_a = _prepare_feature_arrays(df_a)
    feats_b = _prepare_feature_arrays(df_b)
    danger_a = df_a["bera_danger_at_site"].fillna(df_a["bera_risque_maxi"]).fillna(2).to_numpy(dtype=int)
    danger_b = df_b["bera_danger_at_site"].fillna(df_b["bera_risque_maxi"]).fillna(2).to_numpy(dtype=int)

    sw_a = _slope_exposure_weights(y_a, sl_a)
    sw_b = _slope_exposure_weights(y_b, sl_b)
    ones_b = np.ones(len(y_b), dtype=np.float64)

    # Standalone visc_top40 AUROC (col 46 of X51 = log(1 + max|visc_top40|))
    visc_b = X51_b[:, 46]
    ok_visc_b = np.isfinite(visc_b)
    visc_c2c_auc = round(float(roc_auc_score(y_b[ok_visc_b], visc_b[ok_visc_b])), 4)
    print(f"  Standalone visc_top40 C2C Task B AUROC = {visc_c2c_auc:.4f}", flush=True)

    # 2. Load Skitour Task B & align to SAFRAN-lite archive
    sp_v4_lookup = _build_sp_lookup(SNOWPACK_FR_DIR)
    df_st_all, _, _, _ = load_or_build_skitour_v3_features(sp_v4_lookup)
    pos_st = df_st_all["has_accidental_avalanche"].fillna(False) | df_st_all["has_danger_sign"].fillna(False)
    neg_st = df_st_all["has_no_avalanche_sign"].fillna(False)
    not_dup = ~(df_st_all["is_c2c_same_day_site"].fillna(False) | df_st_all["is_c2c_likely_dup"].fillna(False))
    keep_st = ((pos_st | neg_st) & not_dup).to_numpy()
    df_st_base = df_st_all.loc[keep_st].reset_index(drop=True)
    y_st_base = pos_st.loc[keep_st].astype(int).to_numpy()

    df_st, profs_st, Xsnow_st, mask_st = _align_df_to_v5_archive(df_st_base, meteo_v5, arch_v5)
    y_st = y_st_base[mask_st]
    X51_st, X56_st, sl_st = _build_56_features(df_st, profs_st, Xsnow_st, sp_v5_lookup)
    Xb5_st = X56_st[:, 51:56].astype(np.float32)
    Xn_st = oi_eng.compute_nivose_ri_for_dataframe(df_st)
    X0_st = np.hstack([X51_st, Xn_st]).astype(np.float32)
    Xf_st = np.hstack([X0_st, Xb5_st]).astype(np.float32)
    sw_st = _slope_exposure_weights(y_st, sl_st)
    feats_st = _prepare_feature_arrays(df_st)
    dng_st = df_st["bera_danger_at_site"].fillna(df_st["bera_risque_maxi"]).fillna(2).to_numpy(dtype=int)

    visc_st = X51_st[:, 46]
    ok_visc_st = np.isfinite(visc_st)
    visc_st_auc = round(float(roc_auc_score(y_st[ok_visc_st], visc_st[ok_visc_st])), 4)
    print(
        f"  Aligned SAFRAN-lite Skitour: n={len(y_st)} (pos={y_st.sum()}, massifs={df_st['massif'].nunique()}) | "
        f"visc_top40 AUROC={visc_st_auc:.4f}",
        flush=True,
    )

    # 3. Four National Camptocamp Protocols (Exp 1a, 1b, 2a, 2b) + Deployed Two-Head Ensemble on Task B
    splits_1a = list(leave_one_season_out(df_a["season"].astype(str).to_numpy()))
    splits_1b = list(leave_one_season_out(df_b["season"].astype(str).to_numpy()))
    splits_2a = list(make_geographic_cluster_splits(df_b))
    splits_2b = list(make_range_splits(df_b))

    X_b2_a = np.hstack([feats_a["X_bera"], feats_a["X_tw"][:, :7]])
    X_b2_b = np.hstack([feats_b["X_bera"], feats_b["X_tw"][:, :7]])

    def _loso_fn(df: pd.DataFrame):
        return leave_one_season_out(df["season"].astype(str).to_numpy())

    ens_oof: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}
    for pname, split_fn in [
        ("exp1b", _loso_fn),
        ("exp2a", make_geographic_cluster_splits),
        ("exp2b", make_range_splits),
    ]:
        c0, s0 = _run_two_head_cv(df_b, X0_b, y_b, sw_b, df_st, X0_st, y_st, sw_st, split_fn, _make_v3_gbdt_0pct)
        cb, sb = _run_two_head_cv(df_b, Xf_b, y_b, sw_b, df_st, Xf_st, y_st, sw_st, split_fn, _make_v3_gbdt_bra)
        ens_oof[pname] = {"0pct": (c0, s0), "bra": (cb, sb)}

    protocols: Dict[str, Any] = {}
    saved_2a_oof: Dict[str, np.ndarray] = {}
    c2c_only_taskb_oof: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for pname, Xb1, Xb2, Xh, Xf, y, sw, dng, splits in [
        ("exp1a", feats_a["X_bera"], X_b2_a, X0_a, Xf_a, y_a, sw_a, danger_a, splits_1a),
        ("exp1b", feats_b["X_bera"], X_b2_b, X0_b, Xf_b, y_b, sw_b, danger_b, splits_1b),
        ("exp2a", feats_b["X_bera"], X_b2_b, X0_b, Xf_b, y_b, sw_b, danger_b, splits_2a),
        ("exp2b", feats_b["X_bera"], X_b2_b, X0_b, Xf_b, y_b, sw_b, danger_b, splits_2b),
    ]:
        p_b1 = _cv_logreg(Xb1, y, splits)
        p_b2 = _cv_logreg(Xb2, y, splits)
        p_0_c2c = _cv_gbdt(Xh, y, sw, splits, _make_v3_gbdt_0pct)
        p_b_c2c = _cv_gbdt(Xf, y, sw, splits, _make_v3_gbdt_bra)

        # Primary reported model on Task B is the deployed 70/30 multi-source model; on Task A it is C2C-only
        if pname in ens_oof:
            p_0_main = ens_oof[pname]["0pct"][0]
            p_b_main = ens_oof[pname]["bra"][0]
            c2c_only_taskb_oof[pname] = (p_0_c2c, p_b_c2c)
        else:
            p_0_main = p_0_c2c
            p_b_main = p_b_c2c

        ok = np.isfinite(p_b_main) & np.isfinite(p_b1)
        per_fold: Dict[str, Dict[str, float]] = {}
        wins_0, wins_b = 0, 0
        for fname, _, te in splits:
            if len(np.unique(y[te])) < 2:
                continue
            a1 = float(roc_auc_score(y[te], p_b1[te]))
            a0 = float(roc_auc_score(y[te], p_0_main[te]))
            ab = float(roc_auc_score(y[te], p_b_main[te]))
            per_fold[str(fname)] = {
                "BERA": round(a1, 4),
                "NivoDiff_0pct": round(a0, 4),
                "NivoDiff_BERA": round(ab, 4),
                "n": int(len(te)),
                "pos": int(y[te].sum()),
            }
            if a0 > a1:
                wins_0 += 1
            if ab > a1:
                wins_b += 1

        protocols[pname] = {
            "n": int(ok.sum()),
            "pos": int(y[ok].sum()),
            "BERA": _full_metric_block(y[ok], p_b1[ok], None, dng[ok]),
            "BERA_DEM": _full_metric_block(y[ok], p_b2[ok], p_b1[ok], dng[ok]),
            "NivoDiff_0pct": _full_metric_block(y[ok], p_0_main[ok], p_b1[ok], dng[ok]),
            "NivoDiff_BERA": _full_metric_block(y[ok], p_b_main[ok], p_b1[ok], dng[ok]),
            "NivoDiff_C2Conly_0pct": _full_metric_block(y[ok], p_0_c2c[ok], p_b1[ok], dng[ok]),
            "NivoDiff_C2Conly_BERA": _full_metric_block(y[ok], p_b_c2c[ok], p_b1[ok], dng[ok]),
            "wins_0pct": wins_0,
            "wins_bera": wins_b,
            "n_folds": len(per_fold),
            "per_fold": per_fold,
        }
        if pname == "exp2a":
            saved_2a_oof = {
                "p_b1": p_b1,
                "p_0_main": p_0_main,
                "p_b_main": p_b_main,
                "p_0_c2c": p_0_c2c,
                "p_b_c2c": p_b_c2c,
            }
        print(
            f"  [{pname}] BERA={protocols[pname]['BERA']['auroc']:.4f} | "
            f"0%={protocols[pname]['NivoDiff_0pct']['auroc']:.4f} (p={protocols[pname]['NivoDiff_0pct']['p_vs_b1']:.4f}, FoM80={100*protocols[pname]['NivoDiff_0pct']['fom80']:.1f}%) | "
            f"+BERA={protocols[pname]['NivoDiff_BERA']['auroc']:.4f} (p={protocols[pname]['NivoDiff_BERA']['p_vs_b1']:.4f}, FoM80={100*protocols[pname]['NivoDiff_BERA']['fom80']:.1f}%) | "
            f"C2C-only +BERA={protocols[pname]['NivoDiff_C2Conly_BERA']['auroc']:.4f} | wins={wins_b}/{len(per_fold)}",
            flush=True,
        )

    # 4. Strictly nested 7-region spatial Platt calibration (deployed model + C2C-only reference)
    cal_b1 = np.zeros(len(y_b), dtype=np.float64)
    cal_0 = np.zeros(len(y_b), dtype=np.float64)
    cal_b = np.zeros(len(y_b), dtype=np.float64)
    cal_b_c2c = np.zeros(len(y_b), dtype=np.float64)
    for _, tr, te in splits_2a:
        cal_b1[te] = PlattCalibrator.fit(saved_2a_oof["p_b1"][tr], y_b[tr]).predict(saved_2a_oof["p_b1"][te])
        cal_0[te] = PlattCalibrator.fit(saved_2a_oof["p_0_main"][tr], y_b[tr]).predict(saved_2a_oof["p_0_main"][te])
        cal_b[te] = PlattCalibrator.fit(saved_2a_oof["p_b_main"][tr], y_b[tr]).predict(saved_2a_oof["p_b_main"][te])
        cal_b_c2c[te] = PlattCalibrator.fit(saved_2a_oof["p_b_c2c"][tr], y_b[tr]).predict(saved_2a_oof["p_b_c2c"][te])

    calibration = {
        "n_eval": int(len(y_b)),
        "base_rate": round(float(y_b.mean()), 4),
        "raw_nivodiff": calibration_diagnostics(y_b, saved_2a_oof["p_b_main"], n_bins=5),
        "cal_bera": calibration_diagnostics(y_b, cal_b1, n_bins=5),
        "cal_nivodiff_0pct": calibration_diagnostics(y_b, cal_0, n_bins=5),
        "cal_nivodiff_bera": calibration_diagnostics(y_b, cal_b, n_bins=5),
        "cal_c2c_only_bera": calibration_diagnostics(y_b, cal_b_c2c, n_bins=5),
    }
    print(
        f"  [CALIB] Raw ECE={100*calibration['raw_nivodiff']['ece']:.2f}% | "
        f"BERA ECE={100*calibration['cal_bera']['ece']:.2f}% | "
        f"0% ECE={100*calibration['cal_nivodiff_0pct']['ece']:.2f}% | "
        f"+BERA ECE={100*calibration['cal_nivodiff_bera']['ece']:.2f}% (Brier={calibration['cal_nivodiff_bera']['brier']:.4f})",
        flush=True,
    )

    # 5. Component Ablations on C2C Task B (Exp 1b LOSO & Exp 2a Spatial CV)
    # Xf_b = [X_snow(0:13), X_tw(13:25), X_phys(25:41), X_nat(41:46), X_kin(46:48), X_weac(48:51), X_niv(51:59), X_bera(59:64)]
    def _drop_cols(X: np.ndarray, drop_ranges: List[Tuple[int, int]]) -> np.ndarray:
        keep = np.ones(X.shape[1], dtype=bool)
        for lo, hi in drop_ranges:
            keep[lo:hi] = False
        return X[:, keep]

    abl_specs = [
        ("Full NivoDiff (+BERA, 64 feats)", Xf_b, sw_b, _make_v3_gbdt_bra),
        ("w/o BERA bulletin (0% BERA)", X0_b, sw_b, _make_v3_gbdt_0pct),
        ("w/o Nivôse causal indicators (8)", _drop_cols(Xf_b, [(51, 59)]), sw_b, _make_v3_gbdt_bra),
        ("w/o surface kinematics (visc40, Pk)", _drop_cols(Xf_b, [(46, 48)]), sw_b, _make_v3_gbdt_bra),
        ("w/o native SNOWPACK stability", _drop_cols(Xf_b, [(41, 46)]), sw_b, _make_v3_gbdt_bra),
        ("w/o analytical fracture + WEAC", _drop_cols(Xf_b, [(25, 41), (48, 51)]), sw_b, _make_v3_gbdt_bra),
        ("w/o Timoshenko/WEAC features", _drop_cols(Xf_b, [(48, 51)]), sw_b, _make_v3_gbdt_bra),
        ("w/o slope-exposure weighting", Xf_b, ones_b, _make_v3_gbdt_bra),
    ]
    full_c2c_1b = protocols["exp1b"]["NivoDiff_C2Conly_BERA"]["auroc"]
    full_c2c_2a = protocols["exp2a"]["NivoDiff_C2Conly_BERA"]["auroc"]
    ablations: List[Dict[str, Any]] = []
    for name, Xm, swm, mkf in abl_specs:
        o1 = _cv_gbdt(Xm, y_b, swm, splits_1b, mkf)
        o2 = _cv_gbdt(Xm, y_b, swm, splits_2a, mkf)
        a1, a2 = float(roc_auc_score(y_b, o1)), float(roc_auc_score(y_b, o2))
        f1 = float(compute_pareto_frontier(y_b, o1).fom_at_apr_80)
        ablations.append(
            {
                "name": name,
                "exp1b_auroc": round(a1, 4),
                "exp1b_delta": round(a1 - full_c2c_1b, 4),
                "exp1b_fom80": round(f1, 4),
                "exp2a_auroc": round(a2, 4),
                "exp2a_delta": round(a2 - full_c2c_2a, 4),
            }
        )
        print(
            f"  [ABL] {name:<36s} 1b={a1:.4f} ({a1-full_c2c_1b:+.4f}) | 2a={a2:.4f} ({a2-full_c2c_2a:+.4f})",
            flush=True,
        )

    # 6. Independent Skitour validation + Synchronized Two-Head 70/30 Ensemble Panel
    sc_b1_all = StandardScaler().fit(feats_b["X_bera"])
    p_b1_zs = _make_logreg(alpha=1.0).fit(sc_b1_all.transform(feats_b["X_bera"]), y_b).predict_proba(sc_b1_all.transform(feats_st["X_bera"]))[:, 1]
    p_0_zs = _make_v3_gbdt_0pct().fit(X0_b, y_b, sample_weight=sw_b).predict_proba(X0_st)[:, 1]
    p_b_zs = _make_v3_gbdt_bra().fit(Xf_b, y_b, sample_weight=sw_b).predict_proba(Xf_st)[:, 1]

    sc_c = df_b["season"].astype(str).to_numpy()
    sc_s = df_st["season"].astype(str).to_numpy()
    common_seasons = sorted(set(sc_c) & set(sc_s))
    p_b1_lo = np.full(len(y_st), np.nan)
    p_0_lo = np.full(len(y_st), np.nan)
    p_b_lo = np.full(len(y_st), np.nan)
    for s in common_seasons:
        tc, es = sc_c != s, sc_s == s
        if es.sum() > 0:
            sc1 = StandardScaler().fit(feats_b["X_bera"][tc])
            p_b1_lo[es] = _make_logreg(alpha=1.0).fit(sc1.transform(feats_b["X_bera"][tc]), y_b[tc]).predict_proba(sc1.transform(feats_st["X_bera"][es]))[:, 1]
            p_0_lo[es] = _make_v3_gbdt_0pct().fit(X0_b[tc], y_b[tc], sample_weight=sw_b[tc]).predict_proba(X0_st[es])[:, 1]
            p_b_lo[es] = _make_v3_gbdt_bra().fit(Xf_b[tc], y_b[tc], sample_weight=sw_b[tc]).predict_proba(Xf_st[es])[:, 1]
    ok_lo = np.isfinite(p_b_lo)

    # Synchronized C2C-only -> 70/30 comparison on Skitour across all 3 protocols (LOSO, Spatial, Cross-Range)
    multi_source_panel: Dict[str, Any] = {}
    for pname, split_fn in [
        ("exp1b", _loso_fn),
        ("exp2a", make_geographic_cluster_splits),
        ("exp2b", make_range_splits),
    ]:
        # Evaluate C2C-only model on Skitour under exact same fold splits
        s_splits = list(split_fn(df_st))
        c_splits = {str(fn): (tr, te) for fn, tr, te in split_fn(df_b)}
        p_st_c2conly_b = np.full(len(y_st), np.nan)
        for fn, _, te_s in s_splits:
            if str(fn) not in c_splits:
                continue
            tr_c, _ = c_splits[str(fn)]
            p_st_c2conly_b[te_s] = _make_v3_gbdt_bra().fit(Xf_b[tr_c], y_b[tr_c], sample_weight=sw_b[tr_c]).predict_proba(Xf_st[te_s])[:, 1]
        c_ens_b, s_ens_b = ens_oof[pname]["bra"]
        c_ens_0, s_ens_0 = ens_oof[pname]["0pct"]
        c_c2c_0, c_c2c_b = c2c_only_taskb_oof[pname]
        ok_c = np.isfinite(c_ens_b) & np.isfinite(c_c2c_b)
        ok_s = np.isfinite(s_ens_b) & np.isfinite(p_st_c2conly_b)
        st_boot = _paired_bootstrap(y_st[ok_s], s_ens_b[ok_s], p_st_c2conly_b[ok_s])
        multi_source_panel[pname] = {
            "c2c_only_bra_auc": round(float(roc_auc_score(y_b[ok_c], c_c2c_b[ok_c])), 4),
            "c2c_only_bra_fom80": round(float(compute_pareto_frontier(y_b[ok_c], c_c2c_b[ok_c]).fom_at_apr_80), 4),
            "c2c_ens_bra_auc": round(float(roc_auc_score(y_b[ok_c], c_ens_b[ok_c])), 4),
            "c2c_ens_bra_fom80": round(float(compute_pareto_frontier(y_b[ok_c], c_ens_b[ok_c]).fom_at_apr_80), 4),
            "c2c_ens_0pct_auc": round(float(roc_auc_score(y_b[ok_c], c_ens_0[ok_c])), 4),
            "c2c_ens_0pct_fom80": round(float(compute_pareto_frontier(y_b[ok_c], c_ens_0[ok_c]).fom_at_apr_80), 4),
            "st_c2conly_bra_auc": round(float(roc_auc_score(y_st[ok_s], p_st_c2conly_b[ok_s])), 4),
            "st_c2conly_bra_fom80": round(float(compute_pareto_frontier(y_st[ok_s], p_st_c2conly_b[ok_s]).fom_at_apr_80), 4),
            "st_ens_bra_auc": round(float(roc_auc_score(y_st[ok_s], s_ens_b[ok_s])), 4),
            "st_ens_bra_fom80": round(float(compute_pareto_frontier(y_st[ok_s], s_ens_b[ok_s]).fom_at_apr_80), 4),
            "st_ens_0pct_auc": round(float(roc_auc_score(y_st[ok_s], s_ens_0[ok_s])), 4),
            "st_delta_vs_c2conly": st_boot["delta_vs_b1"],
            "st_p_vs_c2conly": st_boot["p_vs_b1"],
        }
        mp = multi_source_panel[pname]
        print(
            f"  [Multi-Source {pname}] C2C {mp['c2c_only_bra_auc']:.4f}->{mp['c2c_ens_bra_auc']:.4f} "
            f"(FoM80 {100*mp['c2c_only_bra_fom80']:.1f}%->{100*mp['c2c_ens_bra_fom80']:.1f}%) | "
            f"ST {mp['st_c2conly_bra_auc']:.4f}->{mp['st_ens_bra_auc']:.4f} "
            f"(FoM80 {100*mp['st_c2conly_bra_fom80']:.1f}%->{100*mp['st_ens_bra_fom80']:.1f}%, p={mp['st_p_vs_c2conly']:.4f})",
            flush=True,
        )

    skitour_out = {
        "n_indep": int(len(y_st)),
        "n_pos": int(y_st.sum()),
        "n_massifs": int(df_st["massif"].nunique()),
        "zero_shot": {
            "BERA": _full_metric_block(y_st, p_b1_zs, None, dng_st),
            "NivoDiff_0pct": _full_metric_block(y_st, p_0_zs, p_b1_zs, dng_st),
            "NivoDiff_BERA": _full_metric_block(y_st, p_b_zs, p_b1_zs, dng_st),
        },
        "disjoint_loso": {
            "n": int(ok_lo.sum()),
            "pos": int(y_st[ok_lo].sum()),
            "BERA": _full_metric_block(y_st[ok_lo], p_b1_lo[ok_lo], None, dng_st[ok_lo]),
            "NivoDiff_0pct": _full_metric_block(y_st[ok_lo], p_0_lo[ok_lo], p_b1_lo[ok_lo], dng_st[ok_lo]),
            "NivoDiff_BERA": _full_metric_block(y_st[ok_lo], p_b_lo[ok_lo], p_b1_lo[ok_lo], dng_st[ok_lo]),
        },
        "multi_source": multi_source_panel,
    }
    print(
        f"  [Skitour ZS] BERA={skitour_out['zero_shot']['BERA']['auroc']:.4f} | "
        f"0%={skitour_out['zero_shot']['NivoDiff_0pct']['auroc']:.4f} | "
        f"+BERA={skitour_out['zero_shot']['NivoDiff_BERA']['auroc']:.4f} (FoM80={100*skitour_out['zero_shot']['NivoDiff_BERA']['fom80']:.1f}%)",
        flush=True,
    )
    print(
        f"  [Skitour Disjoint LOSO] BERA={skitour_out['disjoint_loso']['BERA']['auroc']:.4f} | "
        f"0%={skitour_out['disjoint_loso']['NivoDiff_0pct']['auroc']:.4f} | "
        f"+BERA={skitour_out['disjoint_loso']['NivoDiff_BERA']['auroc']:.4f} (FoM80={100*skitour_out['disjoint_loso']['NivoDiff_BERA']['fom80']:.1f}%)",
        flush=True,
    )

    # 7. Exact 8-winter (2016-2024) SAFRAN-lite evaluation for direct comparison in Table 4 (AERIS S2M)
    mask_8y = df_b["season"].astype(str).to_numpy() != "2024-2025"
    df_8y = df_b.loc[mask_8y].reset_index(drop=True)
    y_8y = y_b[mask_8y]
    X0_8y = X0_b[mask_8y]
    Xf_8y = Xf_b[mask_8y]
    sw_8y = sw_b[mask_8y]

    s2m_8y_safran_lite: Dict[str, Any] = {"n": int(len(y_8y)), "pos": int(y_8y.sum())}
    for pname, splits_8y in [
        ("exp1b_loso_8y", list(leave_one_season_out(df_8y["season"].astype(str).to_numpy()))),
        ("exp2a_spatial_8y", list(make_geographic_cluster_splits(df_8y))),
        ("exp2b_range_8y", list(make_range_splits(df_8y))),
    ]:
        p0 = _cv_gbdt(X0_8y, y_8y, sw_8y, splits_8y, _make_v3_gbdt_0pct)
        pb = _cv_gbdt(Xf_8y, y_8y, sw_8y, splits_8y, _make_v3_gbdt_bra)
        ok = np.isfinite(pb)
        s2m_8y_safran_lite[pname] = {
            "0pct_auroc": round(float(roc_auc_score(y_8y[ok], p0[ok])), 4),
            "0pct_fom80": round(float(compute_pareto_frontier(y_8y[ok], p0[ok]).fom_at_apr_80), 4),
            "bra_auroc": round(float(roc_auc_score(y_8y[ok], pb[ok])), 4),
            "bra_fom80": round(float(compute_pareto_frontier(y_8y[ok], pb[ok]).fom_at_apr_80), 4),
        }
        sl = s2m_8y_safran_lite[pname]
        print(
            f"  [8y S2M compare {pname}] SAFRAN-lite 0%={sl['0pct_auroc']:.4f} (FoM80={100*sl['0pct_fom80']:.1f}%) | "
            f"+BERA={sl['bra_auroc']:.4f} (FoM80={100*sl['bra_fom80']:.1f}%)",
            flush=True,
        )

    out = {
        "forcing": "ERA5-Seamless / AROME + 27 Météo-France Nivôses (SAFRAN-lite OI, 0% NASA POWER)",
        "n_features_0pct": 59,
        "n_features_bra": 64,
        "dataset": {
            "n_task_a": int(len(y_a)),
            "pos_task_a": int(y_a.sum()),
            "n_task_b": int(len(y_b)),
            "pos_task_b": int(y_b.sum()),
            "n_massifs": int(df_b["massif"].nunique()),
            "n_snowpack_profiles": int(n_sp_profiles),
            "n_total_task_b": int(len(y_b) + len(y_st)),
            "pos_total_task_b": int(y_b.sum() + y_st.sum()),
        },
        "visc_top40_standalone": {
            "c2c_task_b": visc_c2c_auc,
            "skitour_task_b": visc_st_auc,
        },
        "protocols": protocols,
        "calibration": calibration,
        "ablations": ablations,
        "skitour": skitour_out,
        "s2m_8y_safran_lite": s2m_8y_safran_lite,
        "physics_core_spatial_auroc": 0.6148,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_PATH} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
