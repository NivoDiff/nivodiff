"""Evaluate the leak-free v5 upgrade (5 native SLF SNOWPACK stability indices with NaN
kept + BERA5 including bera_risque_maxi + regularized shallow HGBDT d=2) on the exact
4 All-France splits (Exp 1a LOSO, Exp 1b LOSO, Exp 2a 7-cluster spatial, Exp 2b LORO)
with stratified bootstrap 95% CIs and paired p-values against exact B1 (BERA only).
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

from nivodiff.data.native_stability import extract_native_stability_matrix
from nivodiff.eval.pareto import compute_pareto_frontier, leave_one_season_out
from nivodiff.models.hybrid import compute_analytical_fracture_features
from scripts.run_france_benchmark_9y import (
    PROC_DIR,
    SNOWPACK_FR_DIR,
    build_aligned_france_dataset,
    make_geographic_cluster_splits,
    make_range_splits,
)
from scripts.run_study_benchmark_9y import _make_logreg, _prepare_feature_arrays, paired_bootstrap_ci

OUT_PATH = PROC_DIR / "france_9y_v5_eval.json"


def _make_b8_gbdt() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=110, min_samples_leaf=25, l2_regularization=3.0, random_state=42
    )


def _make_b9_gbdt() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_depth=2, learning_rate=0.05, max_iter=160, min_samples_leaf=40, l2_regularization=5.0, random_state=42
    )


def _summarize(y: np.ndarray, s: np.ndarray, s_b1: np.ndarray, danger: np.ndarray, n_boot: int = 1000) -> dict:
    auc = float(roc_auc_score(y, s))
    ci = paired_bootstrap_ci(y, s, s_b1, n_boot=n_boot, seed=42)
    pf = compute_pareto_frontier(y, s)
    d23 = (danger == 2) | (danger == 3)
    d23_auc = float(roc_auc_score(y[d23], s[d23])) if d23.sum() > 20 and len(np.unique(y[d23])) > 1 else float("nan")
    d23_fom80 = float(compute_pareto_frontier(y[d23], s[d23]).fom_at_apr_80) if np.isfinite(d23_auc) else float("nan")
    return {
        "auroc": round(auc, 4),
        "auroc_ci_lo": ci["auroc_ci_lo"],
        "auroc_ci_hi": ci["auroc_ci_hi"],
        "delta_vs_bera": ci["delta_vs_bera"],
        "delta_ci_lo": ci["delta_ci_lo"],
        "delta_ci_hi": ci["delta_ci_hi"],
        "p_value_gt_bera": ci["p_value_gt_bera"],
        "brier": round(float(brier_score_loss(y, s)), 4),
        "fom_at_apr_80": round(float(pf.fom_at_apr_80), 4),
        "fom_at_apr_60": round(float(pf.fom_at_apr_60), 4),
        "d23_auroc": round(d23_auc, 4) if np.isfinite(d23_auc) else None,
        "d23_fom_at_apr_80": round(d23_fom80, 4) if np.isfinite(d23_fom80) else None,
    }


def _eval_split(name: str, y: np.ndarray, danger: np.ndarray, X_b1: np.ndarray, X_b5: np.ndarray, X_hyb: np.ndarray, X_b9: np.ndarray, splits) -> dict:
    n = len(y)
    oof_b1 = np.zeros(n)
    oof_b1_5 = np.zeros(n)
    oof_b8g = np.zeros(n)
    oof_b9 = np.zeros(n)
    per_fold = {}
    for fname, tr, te in splits:
        sc1 = StandardScaler().fit(X_b1[tr])
        oof_b1[te] = _make_logreg(1.0).fit(sc1.transform(X_b1[tr]), y[tr]).predict_proba(sc1.transform(X_b1[te]))[:, 1]

        sc5 = StandardScaler().fit(X_b5[tr])
        oof_b1_5[te] = _make_logreg(1.0).fit(sc5.transform(X_b5[tr]), y[tr]).predict_proba(sc5.transform(X_b5[te]))[:, 1]

        oof_b8g[te] = _make_b8_gbdt().fit(X_hyb[tr], y[tr]).predict_proba(X_hyb[te])[:, 1]
        oof_b9[te] = _make_b9_gbdt().fit(X_b9[tr], y[tr]).predict_proba(X_b9[te])[:, 1]

        if len(np.unique(y[te])) > 1 and y[te].sum() >= 5:
            per_fold[fname] = {
                "n": int(len(te)),
                "pos": int(y[te].sum()),
                "B1": round(float(roc_auc_score(y[te], oof_b1[te])), 4),
                "B1_rmax": round(float(roc_auc_score(y[te], oof_b1_5[te])), 4),
                "B8g_v5": round(float(roc_auc_score(y[te], oof_b8g[te])), 4),
                "B9_v5": round(float(roc_auc_score(y[te], oof_b9[te])), 4),
            }

    res = {
        "n": int(n),
        "n_pos": int(y.sum()),
        "metrics": {
            "B1_exact": _summarize(y, oof_b1, oof_b1, danger),
            "B1_rmax": _summarize(y, oof_b1_5, oof_b1, danger),
            "B8g_v5_native_0pctBERA": _summarize(y, oof_b8g, oof_b1, danger),
            "B9_v5_native_BERA5": _summarize(y, oof_b9, oof_b1, danger),
        },
        "per_fold": per_fold,
    }
    wins_b9 = sum(1 for v in per_fold.values() if v["B9_v5"] > v["B1"])
    wins_b8 = sum(1 for v in per_fold.values() if v["B8g_v5"] > v["B1"])
    m = res["metrics"]
    print(
        f"[{name}] B1={m['B1_exact']['auroc']:.4f} | B1+rmax={m['B1_rmax']['auroc']:.4f} | "
        f"B8g_v5={m['B8g_v5_native_0pctBERA']['auroc']:.4f} (p={m['B8g_v5_native_0pctBERA']['p_value_gt_bera']:.3f}, wins {wins_b8}/{len(per_fold)}) | "
        f"B9_v5={m['B9_v5_native_BERA5']['auroc']:.4f} [{m['B9_v5_native_BERA5']['auroc_ci_lo']:.4f},{m['B9_v5_native_BERA5']['auroc_ci_hi']:.4f}] "
        f"(d={m['B9_v5_native_BERA5']['delta_vs_bera']:+.4f}, p={m['B9_v5_native_BERA5']['p_value_gt_bera']:.3f}, "
        f"FoM80={100*m['B9_v5_native_BERA5']['fom_at_apr_80']:.1f}%, wins {wins_b9}/{len(per_fold)})",
        flush=True,
    )
    return res


def main() -> None:
    t0 = time.perf_counter()
    df_a, profs_a, X_snow_a = build_aligned_france_dataset(dry_only=True)
    y_a = df_a["has_instability_sign"].astype(int).to_numpy()
    strict_pos = df_a["avalanche_signs"].str.contains("accidental_avalanche|danger_sign", na=False)
    strict_neg = df_a["has_no_avalanche_sign"].fillna(False)
    keep_b = (strict_pos | strict_neg).to_numpy()
    df_b = df_a.loc[keep_b].reset_index(drop=True)
    y_b = strict_pos.loc[keep_b].astype(int).to_numpy()

    feats_a = _prepare_feature_arrays(df_a)
    _, X_phys_a = compute_analytical_fracture_features(
        profiles=profs_a,
        slopes=feats_a["slopes"],
        wind_drift_raw=feats_a["wind_drift_raw"],
        lee=feats_a["lee"],
        sx=feats_a["sx"],
        snow72_raw=feats_a["snow72_raw"],
    )

    sp_idx = pd.read_parquet(
        SNOWPACK_FR_DIR / "index.parquet",
        columns=["massif", "elevation_m", "aspect", "date", "pro_path"],
    )
    sp_idx["date_s"] = pd.to_datetime(sp_idx["date"]).dt.strftime("%Y-%m-%d")
    lookup = dict(zip(zip(sp_idx["massif"], sp_idx["elevation_m"].astype(int), sp_idx["aspect"], sp_idx["date_s"]), sp_idx["pro_path"]))
    dates_a = df_a["event_date"].dt.strftime("%Y-%m-%d").tolist()
    paths_a = [lookup.get(k) for k in zip(df_a["massif"].tolist(), df_a["sim_elev"].astype(int).tolist(), df_a["sim_aspect"].tolist(), dates_a)]
    X_nat_a = extract_native_stability_matrix(paths_a, dates_a, max_workers=8)
    print(f"Native finite frac Task A: {100*np.isfinite(X_nat_a).mean():.1f}%", flush=True)

    d_a = df_a["bera_danger_at_site"].fillna(df_a["bera_risque_maxi"]).fillna(2).to_numpy(dtype=np.float32)
    rm_a = df_a["bera_risque_maxi"].fillna(df_a["bera_danger_at_site"]).fillna(2).to_numpy(dtype=np.float32)
    ic_a = df_a["bera_in_critical_aspect"].fillna(False).to_numpy(dtype=np.float32)
    X_b5_a = np.column_stack([d_a, ic_a, d_a * ic_a, rm_a, rm_a - d_a]).astype(np.float32)
    X_b1_a = feats_a["X_bera"].astype(np.float32)
    X_hyb_a = np.hstack([X_snow_a, feats_a["X_tw"], X_phys_a, X_nat_a]).astype(np.float32)
    X_b9_a = np.hstack([X_hyb_a, X_b5_a]).astype(np.float32)

    X_b1_b, X_b5_b, X_hyb_b, X_b9_b = X_b1_a[keep_b], X_b5_a[keep_b], X_hyb_a[keep_b], X_b9_a[keep_b]
    danger_a = feats_a["danger"]
    danger_b = danger_a[keep_b]

    out = {
        "exp1a": _eval_split("Exp1a LOSO Task A", y_a, danger_a, X_b1_a, X_b5_a, X_hyb_a, X_b9_a, list(leave_one_season_out(df_a["season"].astype(str).to_numpy()))),
        "exp1b": _eval_split("Exp1b LOSO Task B", y_b, danger_b, X_b1_b, X_b5_b, X_hyb_b, X_b9_b, list(leave_one_season_out(df_b["season"].astype(str).to_numpy()))),
        "exp2a": _eval_split("Exp2a Spatial 7-cl", y_b, danger_b, X_b1_b, X_b5_b, X_hyb_b, X_b9_b, make_geographic_cluster_splits(df_b)),
        "exp2b": _eval_split("Exp2b LORO Range", y_b, danger_b, X_b1_b, X_b5_b, X_hyb_b, X_b9_b, make_range_splits(df_b)),
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_PATH} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
