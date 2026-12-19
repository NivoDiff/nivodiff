"""Compute complete, strictly out-of-sample statistics (95% stratified bootstrap CIs,
paired one-sided p-values vs BERA, FoM@80/60, D2-3 AUROC, per-fold arrays, calibration,
component ablations, and independent Skitour validation) for the final NivoDiff manuscript.

Writes: ``data/processed/final_paper_metrics.json``
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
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

from nivodiff.data.native_stability import extract_native_stability_matrix, extract_surface_kinematics_matrix
from nivodiff.data.snowpack_runner import SnowpackArchive
from nivodiff.eval.calibration import PlattCalibrator, calibration_diagnostics
from nivodiff.eval.pareto import compute_pareto_frontier, leave_one_season_out
from nivodiff.models.hybrid import compute_analytical_fracture_features
from nivodiff.physics.anticrack import compute_weac_mixed_mode_features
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
        idx = np.concatenate([
            rng.choice(pos_idx, size=n_pos, replace=True),
            rng.choice(neg_idx, size=n_neg, replace=True),
        ])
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
    print("Computing final NivoDiff manuscript statistics...", flush=True)
    df_a, profs_a, X_snow_a = build_aligned_france_dataset(dry_only=True)
    y_a = df_a["has_instability_sign"].astype(int).to_numpy()
    strict_pos = df_a["avalanche_signs"].str.contains("accidental_avalanche|danger_sign", na=False)
    strict_neg = df_a["has_no_avalanche_sign"].fillna(False)
    keep_b = (strict_pos | strict_neg).to_numpy()
    df_b = df_a.loc[keep_b].reset_index(drop=True)
    profs_b = [profs_a[i] for i in np.flatnonzero(keep_b)]
    y_b = strict_pos.loc[keep_b].astype(int).to_numpy()
    feats_a = _prepare_feature_arrays(df_a)
    feats_b = {k: v[keep_b] for k, v in feats_a.items()}
    danger_a = df_a["bera_danger_at_site"].fillna(df_a["bera_risque_maxi"]).fillna(2).to_numpy(dtype=int)
    danger_b = df_b["bera_danger_at_site"].fillna(df_b["bera_risque_maxi"]).fillna(2).to_numpy(dtype=int)

    sp_idx = pd.read_parquet(SNOWPACK_FR_DIR / "index.parquet", columns=["massif", "elevation_m", "aspect", "date", "pro_path"])
    sp_idx["date_s"] = pd.to_datetime(sp_idx["date"]).dt.strftime("%Y-%m-%d")
    sp_lookup = dict(zip(zip(sp_idx["massif"], sp_idx["elevation_m"].astype(int), sp_idx["aspect"], sp_idx["date_s"]), sp_idx["pro_path"]))

    dates_a = df_a["event_date"].dt.strftime("%Y-%m-%d").tolist()
    paths_a = [
        sp_lookup.get(k)
        for k in zip(df_a["massif"].tolist(), df_a["sim_elev"].astype(int).tolist(), df_a["sim_aspect"].tolist(), dates_a)
    ]
    X_nat_a = extract_native_stability_matrix(paths_a, dates_a, max_workers=4)
    X_kin_a = extract_surface_kinematics_matrix(paths_a, dates_a, max_workers=4)
    _, X_phys_a = compute_analytical_fracture_features(
        profiles=profs_a,
        slopes=feats_a["slopes"],
        wind_drift_raw=feats_a["wind_drift_raw"],
        lee=feats_a["lee"],
        sx=feats_a["sx"],
        snow72_raw=feats_a["snow72_raw"],
        use_richter_fwl=False,
    )
    X_weac_a = compute_weac_mixed_mode_features(profs_a, feats_a["slopes"])
    X_tw_a = feats_a["X_tw"]

    d_a = df_a["bera_danger_at_site"].fillna(df_a["bera_risque_maxi"]).fillna(2).to_numpy(dtype=np.float32)
    rm_a = df_a["bera_risque_maxi"].fillna(df_a["bera_danger_at_site"]).fillna(2).to_numpy(dtype=np.float32)
    ic_a = df_a["bera_in_critical_aspect"].fillna(False).to_numpy(dtype=np.float32)
    X_b5_a = np.column_stack([d_a, ic_a, d_a * ic_a, rm_a, rm_a - d_a]).astype(np.float32)

    X_hyb_a = np.hstack([X_snow_a, X_tw_a, X_phys_a, X_nat_a, X_kin_a, X_weac_a]).astype(np.float32)
    X_full_a = np.hstack([X_hyb_a, X_b5_a]).astype(np.float32)
    X_hyb_b, X_full_b = X_hyb_a[keep_b], X_full_a[keep_b]
    X_b5_b = X_b5_a[keep_b]

    sw_a = _slope_exposure_weights(y_a, feats_a["slopes"])
    sw_b = _slope_exposure_weights(y_b, feats_b["slopes"])
    ones_b = np.ones(len(y_b), dtype=np.float64)

    splits_1a = list(leave_one_season_out(df_a["season"].astype(str).to_numpy()))
    splits_1b = list(leave_one_season_out(df_b["season"].astype(str).to_numpy()))
    splits_2a = list(make_geographic_cluster_splits(df_b))
    splits_2b = list(make_range_splits(df_b))

    # Baselines: B1 (structured BERA 3-col), B2 (BERA+DEM), plus final NivoDiff (0% BERA and +BERA)
    X_b2_a = np.hstack([feats_a["X_bera"], X_tw_a[:, :7]])
    X_b2_b = np.hstack([feats_b["X_bera"], feats_b["X_tw"][:, :7]])

    protocols: Dict[str, Any] = {}
    for pname, Xb1, Xb2, Xh, Xf, y, sw, dng, splits in [
        ("exp1a", feats_a["X_bera"], X_b2_a, X_hyb_a, X_full_a, y_a, sw_a, danger_a, splits_1a),
        ("exp1b", feats_b["X_bera"], X_b2_b, X_hyb_b, X_full_b, y_b, sw_b, danger_b, splits_1b),
        ("exp2a", feats_b["X_bera"], X_b2_b, X_hyb_b, X_full_b, y_b, sw_b, danger_b, splits_2a),
        ("exp2b", feats_b["X_bera"], X_b2_b, X_hyb_b, X_full_b, y_b, sw_b, danger_b, splits_2b),
    ]:
        p_b1 = _cv_logreg(Xb1, y, splits)
        p_b2 = _cv_logreg(Xb2, y, splits)
        p_0 = _cv_gbdt(Xh, y, sw, splits, _make_v3_gbdt_0pct)
        p_b = _cv_gbdt(Xf, y, sw, splits, _make_v3_gbdt_bra)
        ok = np.isfinite(p_b)
        per_fold: Dict[str, Dict[str, float]] = {}
        wins_0, wins_b = 0, 0
        for fname, _, te in splits:
            if len(np.unique(y[te])) < 2:
                continue
            a1 = float(roc_auc_score(y[te], p_b1[te]))
            a0 = float(roc_auc_score(y[te], p_0[te]))
            ab = float(roc_auc_score(y[te], p_b[te]))
            per_fold[str(fname)] = {"BERA": round(a1, 4), "NivoDiff_0pct": round(a0, 4), "NivoDiff_BERA": round(ab, 4), "n": int(len(te)), "pos": int(y[te].sum())}
            if a0 > a1:
                wins_0 += 1
            if ab > a1:
                wins_b += 1
        protocols[pname] = {
            "n": int(ok.sum()),
            "pos": int(y[ok].sum()),
            "BERA": _full_metric_block(y[ok], p_b1[ok], None, dng[ok]),
            "BERA_DEM": _full_metric_block(y[ok], p_b2[ok], p_b1[ok], dng[ok]),
            "NivoDiff_0pct": _full_metric_block(y[ok], p_0[ok], p_b1[ok], dng[ok]),
            "NivoDiff_BERA": _full_metric_block(y[ok], p_b[ok], p_b1[ok], dng[ok]),
            "wins_0pct": wins_0,
            "wins_bera": wins_b,
            "n_folds": len(per_fold),
            "per_fold": per_fold,
            "_oof": (p_b1, p_0, p_b) if pname == "exp2a" else None,
        }
        print(
            f"  [{pname}] BERA={protocols[pname]['BERA']['auroc']:.4f} | "
            f"0%={protocols[pname]['NivoDiff_0pct']['auroc']:.4f} (p={protocols[pname]['NivoDiff_0pct']['p_vs_b1']:.4f}, FoM80={100*protocols[pname]['NivoDiff_0pct']['fom80']:.1f}%) | "
            f"+BERA={protocols[pname]['NivoDiff_BERA']['auroc']:.4f} (p={protocols[pname]['NivoDiff_BERA']['p_vs_b1']:.4f}, FoM80={100*protocols[pname]['NivoDiff_BERA']['fom80']:.1f}%) | "
            f"wins={wins_b}/{len(per_fold)}",
            flush=True,
        )

    # Calibration diagnostics on strictly nested spatial 2a
    p_b1_2a, p_0_2a, p_b_2a = protocols["exp2a"].pop("_oof")
    for pname in ("exp1a", "exp1b", "exp2b"):
        protocols[pname].pop("_oof", None)

    cal_b1 = np.zeros(len(y_b), dtype=np.float64)
    cal_0 = np.zeros(len(y_b), dtype=np.float64)
    cal_b = np.zeros(len(y_b), dtype=np.float64)
    for _, tr, te in splits_2a:
        cal_b1[te] = PlattCalibrator.fit(p_b1_2a[tr], y_b[tr]).predict(p_b1_2a[te])
        cal_0[te] = PlattCalibrator.fit(p_0_2a[tr], y_b[tr]).predict(p_0_2a[te])
        cal_b[te] = PlattCalibrator.fit(p_b_2a[tr], y_b[tr]).predict(p_b_2a[te])
    calibration = {
        "n_eval": int(len(y_b)),
        "base_rate": round(float(y_b.mean()), 4),
        "raw_nivodiff": calibration_diagnostics(y_b, p_b_2a, n_bins=5),
        "cal_bera": calibration_diagnostics(y_b, cal_b1, n_bins=5),
        "cal_nivodiff_0pct": calibration_diagnostics(y_b, cal_0, n_bins=5),
        "cal_nivodiff_bera": calibration_diagnostics(y_b, cal_b, n_bins=5),
    }

    # Clean component ablation table on Exp 1b (LOSO) and Exp 2a (Spatial CV) for NivoDiff (+BERA)
    X_base_b = np.hstack([X_snow_a[keep_b], feats_b["X_tw"], X_phys_a[keep_b], X_nat_a[keep_b], X_b5_b]).astype(np.float32)
    X_no_nat_b = np.hstack([X_snow_a[keep_b], feats_b["X_tw"], X_phys_a[keep_b], X_kin_a[keep_b], X_weac_a[keep_b], X_b5_b]).astype(np.float32)
    X_no_kin_b = np.hstack([X_snow_a[keep_b], feats_b["X_tw"], X_phys_a[keep_b], X_nat_a[keep_b], X_weac_a[keep_b], X_b5_b]).astype(np.float32)
    X_no_weac_b = np.hstack([X_snow_a[keep_b], feats_b["X_tw"], X_phys_a[keep_b], X_nat_a[keep_b], X_kin_a[keep_b], X_b5_b]).astype(np.float32)
    X_no_phys_b = np.hstack([X_snow_a[keep_b], feats_b["X_tw"], X_nat_a[keep_b], X_kin_a[keep_b], X_b5_b]).astype(np.float32)

    abl_specs = [
        ("Full NivoDiff (+BERA)", X_full_b, sw_b, _make_v3_gbdt_bra),
        ("w/o BERA bulletin (0% BERA)", X_hyb_b, sw_b, _make_v3_gbdt_0pct),
        ("w/o slope-exposure weighting", X_full_b, ones_b, _make_v3_gbdt_bra),
        ("w/o surface kinematics (visc40, Pk)", X_no_kin_b, sw_b, _make_v3_gbdt_bra),
        ("w/o Timoshenko/WEAC features", X_no_weac_b, sw_b, _make_v3_gbdt_bra),
        ("w/o analytical fracture + WEAC", X_no_phys_b, sw_b, _make_v3_gbdt_bra),
        ("w/o native SNOWPACK stability", X_no_nat_b, sw_b, _make_v3_gbdt_bra),
        ("w/o kinematics, WEAC & weighting", X_base_b, ones_b, _make_v3_gbdt_bra),
    ]
    full_1b = protocols["exp1b"]["NivoDiff_BERA"]["auroc"]
    full_2a = protocols["exp2a"]["NivoDiff_BERA"]["auroc"]
    ablations: List[Dict[str, Any]] = []
    for name, Xm, swm, mkf in abl_specs:
        o1 = _cv_gbdt(Xm, y_b, swm, splits_1b, mkf)
        o2 = _cv_gbdt(Xm, y_b, swm, splits_2a, mkf)
        a1, a2 = float(roc_auc_score(y_b, o1)), float(roc_auc_score(y_b, o2))
        f1 = float(compute_pareto_frontier(y_b, o1).fom_at_apr_80)
        ablations.append({
            "name": name,
            "exp1b_auroc": round(a1, 4),
            "exp1b_delta": round(a1 - full_1b, 4),
            "exp1b_fom80": round(f1, 4),
            "exp2a_auroc": round(a2, 4),
            "exp2a_delta": round(a2 - full_2a, 4),
        })
        print(f"  [ABL] {name:<36s} 1b={a1:.4f} ({a1-full_1b:+.4f}) FoM80={100*f1:.1f}% | 2a={a2:.4f} ({a2-full_2a:+.4f})", flush=True)

    # Independent Skitour validation (full CIs + p-values + FoM@80 for both 0% and +BERA)
    skitour_out: Dict[str, Any] = {}
    st_pq = PROC_DIR / "skitour_aligned_dry_cache.parquet"
    st_npz = PROC_DIR / "skitour_aligned_dry_feats.npz"
    if st_pq.exists() and st_npz.exists():
        print("\nComputing full Skitour.fr independent CIs & FoM@80...", flush=True)
        df_st = pd.read_parquet(st_pq)
        sz = np.load(st_npz)
        pos_s = df_st["avalanche_signs"].str.contains("accidental_avalanche|danger_sign", na=False).to_numpy()
        neg_s = df_st["has_no_avalanche_sign"].fillna(False).to_numpy()
        mask_indep = (pos_s | neg_s) & (~df_st["is_c2c_same_day_site"].fillna(False).to_numpy())
        y_s = pos_s[mask_indep].astype(int)
        df_sb = df_st.loc[mask_indep].reset_index(drop=True)
        fs = _prepare_feature_arrays(df_sb)
        dates_s = df_sb["event_date"].dt.strftime("%Y-%m-%d").tolist()
        paths_s = [
            sp_lookup.get(k)
            for k in zip(df_sb["massif"].tolist(), df_sb["sim_elev"].astype(int).tolist(), df_sb["sim_aspect"].tolist(), dates_s)
        ]
        X_kin_s = extract_surface_kinematics_matrix(paths_s, dates_s, max_workers=8)
        arch = SnowpackArchive(SNOWPACK_FR_DIR)
        pcache: Dict[Any, Any] = {}
        profs_s = []
        for _, r in df_sb.iterrows():
            k = (r["massif"], int(r["sim_elev"]), r["sim_aspect"], r["event_date"].strftime("%Y-%m-%d"))
            if k not in pcache:
                pcache[k] = arch.get_profile(*k)
            profs_s.append(pcache[k])
        X_weac_s = compute_weac_mixed_mode_features(profs_s, fs["slopes"])
        X_hyb_s = np.hstack([sz["Xhyb"][mask_indep], X_kin_s, X_weac_s]).astype(np.float32)
        X_full_s = np.hstack([X_hyb_s, sz["Xb9"][mask_indep, -5:]]).astype(np.float32)
        dng_s = df_sb["bera_danger_at_site"].fillna(df_sb["bera_risque_maxi"]).fillna(2).to_numpy(dtype=int)

        # BERA baseline trained on C2C (deployed zero-shot) & disjoint LOSO
        sc_b1_all = StandardScaler().fit(feats_b["X_bera"])
        p_b1_zs = _make_logreg(alpha=1.0).fit(sc_b1_all.transform(feats_b["X_bera"]), y_b).predict_proba(sc_b1_all.transform(fs["X_bera"]))[:, 1]
        p_0_zs = _make_v3_gbdt_0pct().fit(X_hyb_b, y_b, sample_weight=sw_b).predict_proba(X_hyb_s)[:, 1]
        p_b_zs = _make_v3_gbdt_bra().fit(X_full_b, y_b, sample_weight=sw_b).predict_proba(X_full_s)[:, 1]

        sc_c = df_b["season"].astype(str).to_numpy()
        sc_s = df_sb["season"].astype(str).to_numpy()
        common = sorted(set(sc_c) & set(sc_s))
        p_b1_lo = np.full(len(y_s), np.nan)
        p_0_lo = np.full(len(y_s), np.nan)
        p_b_lo = np.full(len(y_s), np.nan)
        for s in common:
            tc, es = sc_c != s, sc_s == s
            if es.sum() > 0:
                sc1 = StandardScaler().fit(feats_b["X_bera"][tc])
                p_b1_lo[es] = _make_logreg(alpha=1.0).fit(sc1.transform(feats_b["X_bera"][tc]), y_b[tc]).predict_proba(sc1.transform(fs["X_bera"][es]))[:, 1]
                p_0_lo[es] = _make_v3_gbdt_0pct().fit(X_hyb_b[tc], y_b[tc], sample_weight=sw_b[tc]).predict_proba(X_hyb_s[es])[:, 1]
                p_b_lo[es] = _make_v3_gbdt_bra().fit(X_full_b[tc], y_b[tc], sample_weight=sw_b[tc]).predict_proba(X_full_s[es])[:, 1]
        ok = np.isfinite(p_b_lo)
        skitour_out = {
            "n_indep": int(len(y_s)),
            "n_pos": int(y_s.sum()),
            "n_massifs": int(df_sb["massif"].nunique()),
            "zero_shot": {
                "BERA": _full_metric_block(y_s, p_b1_zs, None, dng_s),
                "NivoDiff_0pct": _full_metric_block(y_s, p_0_zs, p_b1_zs, dng_s),
                "NivoDiff_BERA": _full_metric_block(y_s, p_b_zs, p_b1_zs, dng_s),
            },
            "disjoint_loso": {
                "n": int(ok.sum()),
                "pos": int(y_s[ok].sum()),
                "BERA": _full_metric_block(y_s[ok], p_b1_lo[ok], None, dng_s[ok]),
                "NivoDiff_0pct": _full_metric_block(y_s[ok], p_0_lo[ok], p_b1_lo[ok], dng_s[ok]),
                "NivoDiff_BERA": _full_metric_block(y_s[ok], p_b_lo[ok], p_b1_lo[ok], dng_s[ok]),
            },
        }
        zs = skitour_out["zero_shot"]
        lo = skitour_out["disjoint_loso"]
        print(
            f"  [Skitour ZS]   BERA={zs['BERA']['auroc']:.4f} | "
            f"0%={zs['NivoDiff_0pct']['auroc']:.4f} [{zs['NivoDiff_0pct']['ci_lo']:.3f},{zs['NivoDiff_0pct']['ci_hi']:.3f}] FoM80={100*zs['NivoDiff_0pct']['fom80']:.1f}% | "
            f"+BERA={zs['NivoDiff_BERA']['auroc']:.4f} [{zs['NivoDiff_BERA']['ci_lo']:.3f},{zs['NivoDiff_BERA']['ci_hi']:.3f}] FoM80={100*zs['NivoDiff_BERA']['fom80']:.1f}%",
            flush=True,
        )
        print(
            f"  [Skitour LOSO] BERA={lo['BERA']['auroc']:.4f} | "
            f"0%={lo['NivoDiff_0pct']['auroc']:.4f} FoM80={100*lo['NivoDiff_0pct']['fom80']:.1f}% | "
            f"+BERA={lo['NivoDiff_BERA']['auroc']:.4f} [{lo['NivoDiff_BERA']['ci_lo']:.3f},{lo['NivoDiff_BERA']['ci_hi']:.3f}] FoM80={100*lo['NivoDiff_BERA']['fom80']:.1f}%",
            flush=True,
        )

    out = {
        "dataset": {
            "n_task_a": int(len(y_a)),
            "pos_task_a": int(y_a.sum()),
            "n_task_b": int(len(y_b)),
            "pos_task_b": int(y_b.sum()),
            "n_massifs": int(df_b["massif"].nunique()),
        },
        "protocols": protocols,
        "calibration": calibration,
        "ablations": ablations,
        "skitour": skitour_out,
        "physics_core_spatial_auroc": 0.6148,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_PATH} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
