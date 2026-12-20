#!/usr/bin/env python3
"""Strict 9-winter LOSO + 7-cluster Spatial + Cross-Range benchmark for NivoDiff v4
combining Camptocamp (n=6,931 Task B) + Skitour (n=14,638 strictly deduplicated Task B)
on identical 56 v3 physical/SNOWPACK/WEAC/BERA features (zero forcing domain shift).

Zero-leakage protocol:
  - In every LOSO winter fold, BOTH Camptocamp and Skitour outings from that winter are held out.
  - In every Spatial / Range fold, BOTH Camptocamp and Skitour outings from those massifs are held out.
  - All same-day/same-site C2C-Skitour duplicates (is_c2c_same_day_site / is_c2c_likely_dup) are excluded.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import warnings
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from nivodiff.data.native_stability import (
    extract_native_stability_matrix,
    extract_surface_kinematics_matrix,
)
from nivodiff.data.snowpack_runner import SnowpackArchive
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
from scripts.run_study_benchmark_9y import _prepare_feature_arrays, paired_bootstrap_ci
from scripts.train_v3_france import (
    _make_v3_gbdt_0pct,
    _make_v3_gbdt_bra,
    _slope_exposure_weights,
)

ST_RAW_PQ = PROC_DIR / "skitour_outings_france_2016_2025.parquet"
ST_CACHE_PQ = PROC_DIR / "skitour_aligned_dry_cache.parquet"
ST_V2_NPZ = PROC_DIR / "skitour_aligned_dry_feats.npz"
ST_V3_NPZ = PROC_DIR / "skitour_aligned_dry_v3_feats.npz"
OUT_JSON = PROC_DIR / "c2c_skitour_v4_benchmark.json"


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))


def _score(y: np.ndarray, p: np.ndarray, ref: np.ndarray | None = None, n_boot: int = 250) -> Dict[str, Any]:
    ok = np.isfinite(p) & (np.isfinite(ref) if ref is not None else True)
    y_ok = y[ok]
    p_ok = p[ok]
    auroc = float(roc_auc_score(y_ok, p_ok))
    pf = compute_pareto_frontier(y_ok, p_ok)
    out: Dict[str, Any] = {
        "auroc": round(auroc, 4),
        "fom80": round(float(pf.fom_at_apr_80), 4),
        "fom60": round(float(pf.fom_at_apr_60), 4),
    }
    if ref is not None:
        b = paired_bootstrap_ci(y_ok, p_ok, ref[ok], n_boot=n_boot, seed=42)
        out["delta_vs_v3"] = b["delta_vs_bera"]
        out["ci95_delta"] = [b["delta_ci_lo"], b["delta_ci_hi"]]
        out["p_vs_v3"] = b["p_value_gt_bera"]
    return out


def load_or_build_skitour_v3_features(sp_lookup: dict) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Load cached Skitour dry outings and build exact 56-column v3 feature matrices."""
    if not (ST_CACHE_PQ.exists() and ST_V2_NPZ.exists()):
        from scripts.eval_skitour_experiment import align_outings_to_snowpack, build_v2_feature_matrices

        df_st_raw = pd.read_parquet(ST_RAW_PQ)
        df_st_new, profs_st, X_snow_st = align_outings_to_snowpack(df_st_raw, dry_only=True)
        Xb1_st, Xhyb_st, Xb9_st, d_st = build_v2_feature_matrices(df_st_new, profs_st, X_snow_st, sp_lookup)
        df_st_new.to_parquet(ST_CACHE_PQ, index=False)
        np.savez(ST_V2_NPZ, Xb1=Xb1_st, Xhyb=Xhyb_st, Xb9=Xb9_st, d=d_st)

    df_st = pd.read_parquet(ST_CACHE_PQ)
    z2 = np.load(ST_V2_NPZ)
    Xhyb_v2 = z2["Xhyb"].astype(np.float32)  # 46 cols: snow(16)+tw(15)+phys(10)+nat(5)
    Xb9_v2 = z2["Xb9"].astype(np.float32)    # 51 cols: hyb(46)+b5(5)
    Xb5 = Xb9_v2[:, 46:51].astype(np.float32)

    if ST_V3_NPZ.exists():
        z3 = np.load(ST_V3_NPZ)
        return df_st, z3["X_0pct"], z3["X_bera"], z3["slopes"]

    print(f"Building missing v3 features (kinematics + WEAC3) for {len(df_st)} Skitour outings...", flush=True)
    t0 = time.perf_counter()
    dates_s = pd.to_datetime(df_st["event_date"]).dt.strftime("%Y-%m-%d").tolist()
    keys = list(zip(df_st["massif"].tolist(), df_st["sim_elev"].astype(int).tolist(), df_st["sim_aspect"].tolist(), dates_s))
    paths = [sp_lookup.get(k) for k in keys]

    # Deduplicate (path, date) for fast surface kinematics extraction
    uniq_pd: Dict[Tuple[str, str], int] = {}
    for p, d in zip(paths, dates_s):
        if p is not None and (p, d) not in uniq_pd:
            uniq_pd[(p, d)] = len(uniq_pd)
    u_paths = [k[0] for k in uniq_pd]
    u_dates = [k[1] for k in uniq_pd]
    X_kin_u = extract_surface_kinematics_matrix(u_paths, u_dates, max_workers=8)
    X_kin = np.full((len(df_st), 2), np.nan, dtype=np.float32)
    for i, (p, d) in enumerate(zip(paths, dates_s)):
        if p is not None:
            X_kin[i] = X_kin_u[uniq_pd[(p, d)]]

    # Deduplicate (massif, elev, aspect, date, rounded_slope) for WEAC3
    slopes = np.clip(0.5 * 38.0 + 0.5 * df_st["dem_slope_deg"].fillna(35.0).to_numpy(dtype=np.float32), 32.0, 42.0)
    archive = SnowpackArchive(SNOWPACK_FR_DIR)
    prof_cache: Dict[Tuple[str, int, str, str], Any] = {}
    profs = []
    for k in keys:
        if k not in prof_cache:
            prof_cache[k] = archive.get_profile(*k)
        profs.append(prof_cache[k])
    X_weac = compute_weac_mixed_mode_features(profs, slopes)

    X_0pct = np.hstack([Xhyb_v2, X_kin, X_weac]).astype(np.float32)   # 51 cols
    X_bera = np.hstack([X_0pct, Xb5]).astype(np.float32)              # 56 cols
    np.savez(ST_V3_NPZ, X_0pct=X_0pct, X_bera=X_bera, slopes=slopes)
    print(f"Cached Skitour v3 features {X_bera.shape} in {time.perf_counter()-t0:.1f}s.", flush=True)
    return df_st, X_0pct, X_bera, slopes


def load_c2c_v3_features(sp_lookup: dict) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load Camptocamp dry Task B outings with exact 56-column v3 features."""
    df_a, profs_a, X_snow_a = build_aligned_france_dataset(dry_only=True)
    strict_pos = df_a["avalanche_signs"].str.contains("accidental_avalanche|danger_sign", na=False)
    strict_neg = df_a["has_no_avalanche_sign"].fillna(False)
    keep_b = (strict_pos | strict_neg).to_numpy()

    df_b = df_a.loc[keep_b].reset_index(drop=True)
    profs_b = [profs_a[i] for i in np.flatnonzero(keep_b)]
    X_snow_b = X_snow_a[keep_b]
    y_b = strict_pos.loc[keep_b].astype(int).to_numpy()

    feats_b = _prepare_feature_arrays(df_b)
    _, X_phys_b = compute_analytical_fracture_features(
        profiles=profs_b,
        slopes=feats_b["slopes"],
        wind_drift_raw=feats_b["wind_drift_raw"],
        lee=feats_b["lee"],
        sx=feats_b["sx"],
        snow72_raw=feats_b["snow72_raw"],
        use_richter_fwl=False,
    )
    X_weac_b = compute_weac_mixed_mode_features(profs_b, feats_b["slopes"])
    dates_b = df_b["event_date"].dt.strftime("%Y-%m-%d").tolist()
    paths_b = [
        sp_lookup.get(k)
        for k in zip(df_b["massif"].tolist(), df_b["sim_elev"].astype(int).tolist(), df_b["sim_aspect"].tolist(), dates_b)
    ]
    X_nat_b = extract_native_stability_matrix(paths_b, dates_b, max_workers=8)
    X_kin_b = extract_surface_kinematics_matrix(paths_b, dates_b, max_workers=8)

    d = df_b["bera_danger_at_site"].fillna(df_b["bera_risque_maxi"]).fillna(2).to_numpy(dtype=np.float32)
    rm = df_b["bera_risque_maxi"].fillna(df_b["bera_danger_at_site"]).fillna(2).to_numpy(dtype=np.float32)
    ic = df_b["bera_in_critical_aspect"].fillna(False).to_numpy(dtype=np.float32)
    X_b5 = np.column_stack([d, ic, d * ic, rm, rm - d]).astype(np.float32)

    X_0pct = np.hstack([X_snow_b, feats_b["X_tw"], X_phys_b, X_nat_b, X_kin_b, X_weac_b]).astype(np.float32)
    X_bera = np.hstack([X_0pct, X_b5]).astype(np.float32)
    return df_b, X_0pct, X_bera, feats_b["slopes"], y_b


def _make_pooled_d3() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_depth=3,
        learning_rate=0.04,
        max_iter=200,
        min_samples_leaf=80,
        l2_regularization=20.0,
        random_state=42,
    )


def _make_st_gbdt() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_depth=2,
        learning_rate=0.05,
        max_iter=160,
        min_samples_leaf=100,
        l2_regularization=20.0,
        random_state=42,
    )


def _run_protocol(
    proto_name: str,
    df_c2c: pd.DataFrame,
    X_c2c: np.ndarray,
    y_c2c: np.ndarray,
    sw_c2c: np.ndarray,
    df_st: pd.DataFrame,
    X_st: np.ndarray,
    y_st: np.ndarray,
    sw_st: np.ndarray,
    split_fn,
    make_base_fn,
) -> Dict[str, Any]:
    """Run all candidate architectures on one leak-free CV protocol."""
    # Combine frames to build perfectly synchronized leak-free splits
    n_c2c = len(df_c2c)
    n_st = len(df_st)
    df_all = pd.concat(
        [df_c2c[["season", "massif", "mountain"]], df_st[["season", "massif", "mountain"]]],
        ignore_index=True,
    )
    splits_all = list(split_fn(df_all))

    cands = [
        "M0_C2C_only_v3",
        "M1_Skitour_only",
        "M2a_LogitBlend_w30",
        "M2b_LogitBlend_w40",
        "M2c_LogitBlend_w50",
        "M3a_Pooled_isST_d2_raw",
        "M3b_Pooled_isST_d2_bal",
        "M4_Pooled_isST_d3_bal",
        "M5_SuperBlend_HeadsPlusPooled",
    ]
    oof_c2c = {k: np.full(n_c2c, np.nan, dtype=np.float64) for k in cands}
    oof_st = {k: np.full(n_st, np.nan, dtype=np.float64) for k in cands}

    is_st_c2c = np.zeros((n_c2c, 1), dtype=np.float32)
    is_st_st = np.ones((n_st, 1), dtype=np.float32)

    for _, tr_all, te_all in splits_all:
        tr_c = tr_all[tr_all < n_c2c]
        te_c = te_all[te_all < n_c2c]
        tr_s = tr_all[tr_all >= n_c2c] - n_c2c
        te_s = te_all[te_all >= n_c2c] - n_c2c

        if len(tr_c) < 50 or len(tr_s) < 50:
            continue

        # 1) Platform-specific heads
        m_c2c = make_base_fn().fit(X_c2c[tr_c], y_c2c[tr_c], sample_weight=sw_c2c[tr_c])
        m_st = _make_st_gbdt().fit(X_st[tr_s], y_st[tr_s], sample_weight=sw_st[tr_s])

        # Center log-odds by training fold base-rate prior so heads combine on identical Bayes-factor scale
        b_c2c = float(_logit(np.array([y_c2c[tr_c].mean()]))[0])
        b_st = float(_logit(np.array([y_st[tr_s].mean()]))[0])

        # 2) Pooled + is_skitour models (raw weight vs source-balanced positive weight)
        X_tr_pool = np.vstack([np.hstack([X_c2c[tr_c], is_st_c2c[tr_c]]), np.hstack([X_st[tr_s], is_st_st[tr_s]])])
        y_tr_pool = np.concatenate([y_c2c[tr_c], y_st[tr_s]])
        w_tr_raw = np.concatenate([sw_c2c[tr_c], sw_st[tr_s]])

        # Balanced: equalize total weight per platform so Skitour doesn't overwhelm C2C 2.2:1
        scale_st = float(sw_c2c[tr_c].sum() / max(sw_st[tr_s].sum(), 1.0))
        w_tr_bal = np.concatenate([sw_c2c[tr_c], sw_st[tr_s] * scale_st])

        m_p_d2_raw = make_base_fn().fit(X_tr_pool, y_tr_pool, sample_weight=w_tr_raw)
        m_p_d2_bal = make_base_fn().fit(X_tr_pool, y_tr_pool, sample_weight=w_tr_bal)
        m_p_d3_bal = _make_pooled_d3().fit(X_tr_pool, y_tr_pool, sample_weight=w_tr_bal)

        def _predict_into(X_ev: np.ndarray, te_idx: np.ndarray, store: Dict[str, np.ndarray]) -> None:
            if len(te_idx) == 0:
                return
            p_c = m_c2c.predict_proba(X_ev)[:, 1]
            p_s = m_st.predict_proba(X_ev)[:, 1]
            lc = _logit(p_c) - b_c2c
            ls = _logit(p_s) - b_st

            store["M0_C2C_only_v3"][te_idx] = p_c
            store["M1_Skitour_only"][te_idx] = p_s
            store["M2a_LogitBlend_w30"][te_idx] = _sigmoid(0.70 * lc + 0.30 * ls + b_c2c)
            store["M2b_LogitBlend_w40"][te_idx] = _sigmoid(0.60 * lc + 0.40 * ls + b_c2c)
            store["M2c_LogitBlend_w50"][te_idx] = _sigmoid(0.50 * lc + 0.50 * ls + b_c2c)

            # Evaluate pooled models at neutral/average source indicator (0.5*(logit@0 + logit@1))
            X0 = np.hstack([X_ev, np.zeros((len(X_ev), 1), dtype=np.float32)])
            X1 = np.hstack([X_ev, np.ones((len(X_ev), 1), dtype=np.float32)])
            lp_raw = 0.5 * (_logit(m_p_d2_raw.predict_proba(X0)[:, 1]) + _logit(m_p_d2_raw.predict_proba(X1)[:, 1]))
            lp_bal = 0.5 * (_logit(m_p_d2_bal.predict_proba(X0)[:, 1]) + _logit(m_p_d2_bal.predict_proba(X1)[:, 1]))
            lp_d3 = 0.5 * (_logit(m_p_d3_bal.predict_proba(X0)[:, 1]) + _logit(m_p_d3_bal.predict_proba(X1)[:, 1]))

            store["M3a_Pooled_isST_d2_raw"][te_idx] = _sigmoid(lp_raw)
            store["M3b_Pooled_isST_d2_bal"][te_idx] = _sigmoid(lp_bal)
            store["M4_Pooled_isST_d3_bal"][te_idx] = _sigmoid(lp_d3)

            # SuperBlend: 40% C2C head + 30% Skitour head + 30% Pooled d2 balanced (all centered log-odds)
            lp_bal_c = lp_bal - float(np.mean(lp_bal))
            store["M5_SuperBlend_HeadsPlusPooled"][te_idx] = _sigmoid(0.40 * lc + 0.30 * ls + 0.30 * lp_bal_c + b_c2c)

        _predict_into(X_c2c[te_c], te_c, oof_c2c)
        _predict_into(X_st[te_s], te_s, oof_st)

    ref_c = oof_c2c["M0_C2C_only_v3"]
    ref_s = oof_st["M0_C2C_only_v3"]
    out: Dict[str, Any] = {"c2c": {}, "skitour": {}, "macro_auroc": {}}
    print(f"\n=== {proto_name} ===", flush=True)
    for k in cands:
        sc_c = _score(y_c2c, oof_c2c[k], ref=None if k == "M0_C2C_only_v3" else ref_c)
        sc_s = _score(y_st, oof_st[k], ref=None if k == "M0_C2C_only_v3" else ref_s)
        macro = round(0.5 * (sc_c["auroc"] + sc_s["auroc"]), 4)
        out["c2c"][k] = sc_c
        out["skitour"][k] = sc_s
        out["macro_auroc"][k] = macro
        dc = f" ({sc_c['delta_vs_v3']:+.4f} p={sc_c['p_vs_v3']})" if "delta_vs_v3" in sc_c else ""
        ds = f" ({sc_s['delta_vs_v3']:+.4f} p={sc_s['p_vs_v3']})" if "delta_vs_v3" in sc_s else ""
        print(
            f"  {k:30s} | C2C={sc_c['auroc']:.4f} FoM80={100*sc_c['fom80']:4.1f}%{dc:20s} | "
            f"ST={sc_s['auroc']:.4f} FoM80={100*sc_s['fom80']:4.1f}%{ds:20s} | Macro={macro:.4f}",
            flush=True,
        )
    return out


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("0pct_BERA", "plus_BERA", "both"), default="both")
    args = ap.parse_args()

    t0 = time.perf_counter()
    sp_idx = pd.read_parquet(
        SNOWPACK_FR_DIR / "index.parquet",
        columns=["massif", "elevation_m", "aspect", "date", "pro_path"],
    )
    sp_idx["date_s"] = pd.to_datetime(sp_idx["date"]).dt.strftime("%Y-%m-%d")
    sp_lookup = dict(zip(zip(sp_idx["massif"], sp_idx["elevation_m"].astype(int), sp_idx["aspect"], sp_idx["date_s"]), sp_idx["pro_path"]))

    print("=== Loading C2C Task B (v3, 56 cols) & Skitour Task B dedup (v3, 56 cols) ===", flush=True)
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

    print(
        f"  C2C Task B: n={len(y_c2c)} (pos={y_c2c.sum()}, {100*y_c2c.mean():.2f}%) | "
        f"Skitour Task B dedup: n={len(y_st)} (pos={y_st.sum()}, {100*y_st.mean():.2f}%) | "
        f"Total: n={len(y_c2c)+len(y_st)} (pos={y_c2c.sum()+y_st.sum()})",
        flush=True,
    )

    sw_c2c = _slope_exposure_weights(y_c2c, sl_c2c)
    sw_st = _slope_exposure_weights(y_st, sl_st)

    def _loso(df):
        return leave_one_season_out(df["season"].astype(str).to_numpy())

    report: Dict[str, Any] = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    report.update(
        {
            "n_c2c": int(len(y_c2c)),
            "pos_c2c": int(y_c2c.sum()),
            "n_skitour_dedup": int(len(y_st)),
            "pos_skitour_dedup": int(y_st.sum()),
        }
    )

    modes = [
        ("0pct_BERA", X0_c2c, X0_st, _make_v3_gbdt_0pct),
        ("plus_BERA", Xb_c2c, Xb_st, _make_v3_gbdt_bra),
    ]
    for mode, Xc, Xs, mk_fn in modes:
        if args.mode != "both" and args.mode != mode:
            continue
        report[f"loso_9y_{mode}"] = _run_protocol(f"LOSO 9y ({mode})", df_c2c, Xc, y_c2c, sw_c2c, df_st, Xs, y_st, sw_st, _loso, mk_fn)
        report[f"spatial_7c_{mode}"] = _run_protocol(f"Spatial 7-cluster ({mode})", df_c2c, Xc, y_c2c, sw_c2c, df_st, Xs, y_st, sw_st, make_geographic_cluster_splits, mk_fn)
        report[f"range_3r_{mode}"] = _run_protocol(f"Cross-Range ({mode})", df_c2c, Xc, y_c2c, sw_c2c, df_st, Xs, y_st, sw_st, make_range_splits, mk_fn)

    report["elapsed_s"] = round(time.perf_counter() - t0, 1)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full v4 C2C+Skitour benchmark -> {OUT_JSON} ({report['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
