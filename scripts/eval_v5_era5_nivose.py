#!/usr/bin/env python3
"""Apples-to-apples 9-winter (2016-2025) benchmark: NivoDiff v5 (ERA5-Seamless + Causal Nivôse) vs v4 (NASA POWER).

Evaluates BOTH models on the EXACT same 21,569 outings (Camptocamp n~6,931 + Skitour n~14,638)
using identical 56 physical/SNOWPACK/WEAC/BERA features, identical two-head Bayes-factor ensemble
(70% C2C + 30% Skitour), identical strictly nested 7-cluster spatial Platt calibration, and identical splits:
  - Exp 1b: 9-winter Leave-One-Season-Out (LOSO)
  - Exp 2a: 7-region Spatial CV
  - Exp 2b: Cross-Range CV (Alps <-> Pyrenees <-> Corsica)
  - Calibration: Nested OOF ECE, Brier, quintile monotonicity
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from nivodiff.data.massifs import ASPECTS_8
from nivodiff.data.native_stability import extract_native_stability_matrix, extract_surface_kinematics_matrix
from nivodiff.data.snowpack_io import SnowProfile
from nivodiff.data.snowpack_runner import DEFAULT_ELEVATIONS_M, SnowpackArchive
from nivodiff.data.terrain import compute_lee_alignment, compute_winstral_sx
from nivodiff.eval.calibration import PlattCalibrator, calibration_diagnostics
from nivodiff.eval.pareto import compute_pareto_frontier, leave_one_season_out
from nivodiff.models.hybrid import _blend_centered_log_odds, compute_analytical_fracture_features
from nivodiff.physics.anticrack import compute_weac_mixed_mode_features
from scripts.eval_c2c_skitour_v4 import ST_CACHE_PQ, _make_st_gbdt, load_c2c_v3_features, load_or_build_skitour_v3_features
from scripts.run_france_benchmark_9y import (
    PROC_DIR,
    SNOWPACK_FR_DIR,
    build_aligned_france_dataset,
    make_geographic_cluster_splits,
    make_range_splits,
)
from scripts.run_study_benchmark_9y import (
    _prepare_feature_arrays,
    extract_snowpack_summary_features,
    paired_bootstrap_ci,
)
from scripts.train_v3_france import _make_v3_gbdt_0pct, _make_v3_gbdt_bra, _slope_exposure_weights

V5_SP_DIR = PROC_DIR / "snowpack_era5_nivose_9y"
V5_METEO_PQ = V5_SP_DIR / "era5_nivose_daily_meteo_9y.parquet"
REPORT_PATH = PROC_DIR / "v5_era5_nivose_vs_v4_benchmark.json"
WEIGHT_SKITOUR = 0.30


def _build_sp_lookup(sp_dir: Path) -> Dict[Tuple[str, int, str, str], str]:
    idx = pd.read_parquet(sp_dir / "index.parquet")
    col = "pro_path" if "pro_path" in idx.columns else "pro_file"
    return {
        (str(m), int(e), str(a), str(d)[:10]): str(p)
        for m, e, a, d, p in zip(idx["massif"], idx["elevation_m"], idx["aspect"], idx["date"], idx[col])
    }


def _align_df_to_v5_archive(
    df_base: pd.DataFrame, meteo_v5: pd.DataFrame, archive_v5: SnowpackArchive
) -> Tuple[pd.DataFrame, List[SnowProfile], np.ndarray, np.ndarray]:
    meteo_cols = [c for c in meteo_v5.columns if c not in ("massif", "sim_elev", "date")]
    df = df_base.drop(columns=[c for c in meteo_cols if c in df_base.columns], errors="ignore").copy()
    if "date" in df.columns:
        df = df.drop(columns=["date"])
    if "event_date" not in df.columns and "date_start" in df.columns:
        df["event_date"] = pd.to_datetime(df["date_start"]).dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
    else:
        df["event_date"] = pd.to_datetime(df["event_date"]).dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")

    m5 = meteo_v5.copy()
    m5["date"] = pd.to_datetime(m5["date"]).dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
    m5["sim_elev"] = m5["sim_elev"].astype(int)

    # Discover available elevation bands per massif directly from the archive's meteo table
    bands_by_massif: Dict[str, Tuple[int, ...]] = {
        str(mk): tuple(sorted(int(e) for e in grp["sim_elev"].unique()))
        for mk, grp in m5.groupby("massif", sort=False)
    }

    site_elev = df["elevation_max"].fillna(df["dem_elevation_m"]).fillna(2300.0).to_numpy(dtype=np.float64)
    massif_arr = df["massif"].astype(str).to_numpy()
    aspect_arr = df["sim_aspect"].astype(str).to_numpy()
    date_arr = df["event_date"].dt.strftime("%Y-%m-%d").to_numpy()

    profs: List[SnowProfile] = []
    summaries: List[np.ndarray] = []
    valid_mask = np.zeros(len(df), dtype=bool)
    chosen_elev = np.full(len(df), 2500, dtype=np.int32)
    prof_cache: Dict[Tuple[str, int, str, str], Any] = {}

    for i in range(len(df)):
        mk = massif_arr[i]
        bands = bands_by_massif.get(mk, tuple(DEFAULT_ELEVATIONS_M))
        zi = float(site_elev[i])
        # Primary snap: nearest band; fallback prefers higher bands if a low band (e.g. 1700m) is snow-free
        primary = min(bands, key=lambda e: (abs(zi - float(e)), -e))
        cand_order = [primary] + sorted(
            [e for e in bands if e != primary],
            key=lambda e: (0 if e > primary else 1, abs(e - primary)),
        )
        found_prof = None
        found_el = primary
        for el in cand_order:
            key = (mk, int(el), aspect_arr[i], date_arr[i])
            if key not in prof_cache:
                prof_cache[key] = archive_v5.get_profile(*key)
            prof = prof_cache[key]
            if prof is not None and prof.num_layers >= 2 and prof.total_depth >= 0.10:
                found_prof = prof
                found_el = int(el)
                break
        if found_prof is None:
            continue
        chosen_elev[i] = found_el
        profs.append(found_prof)
        summaries.append(extract_snowpack_summary_features(found_prof))
        valid_mask[i] = True

    df["sim_elev"] = chosen_elev
    df = df.loc[valid_mask].reset_index(drop=True)
    df = df.merge(
        m5,
        left_on=["massif", "sim_elev", "event_date"],
        right_on=["massif", "sim_elev", "date"],
        how="left",
        suffixes=("", "_m"),
    )

    h_cols = [f"horizon_{a}" for a in ASPECTS_8]
    if all(c in df.columns for c in h_cols) and "eff_aspect_deg" in df.columns:
        h_mat = df[h_cols].to_numpy(dtype=np.float64)
        w_dir = df["wind72_dir_from_deg"].fillna(270.0).to_numpy(dtype=np.float64)
        asp_deg = df["eff_aspect_deg"].to_numpy(dtype=np.float64)
        df["winstral_sx_deg"] = np.array([compute_winstral_sx(h_mat[i], w_dir[i]) for i in range(len(df))], dtype=np.float32)
        df["lee_alignment"] = np.array([compute_lee_alignment(asp_deg[i], w_dir[i]) for i in range(len(df))], dtype=np.float32)

    return df, profs, np.vstack(summaries), valid_mask


def _build_56_features(df: pd.DataFrame, profs: List[SnowProfile], X_snow: np.ndarray, sp_lookup: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    feats = _prepare_feature_arrays(df)
    _, X_phys = compute_analytical_fracture_features(
        profiles=profs,
        slopes=feats["slopes"],
        wind_drift_raw=feats["wind_drift_raw"],
        lee=feats["lee"],
        sx=feats["sx"],
        snow72_raw=feats["snow72_raw"],
        use_richter_fwl=False,
    )
    dates_s = pd.to_datetime(df["event_date"]).dt.strftime("%Y-%m-%d").tolist()
    keys = list(zip(df["massif"].tolist(), df["sim_elev"].astype(int).tolist(), df["sim_aspect"].tolist(), dates_s))
    paths = [sp_lookup.get(k) for k in keys]

    uniq_pd: Dict[Tuple[str, str], int] = {}
    for p, d in zip(paths, dates_s):
        if p is not None and (str(p), d) not in uniq_pd:
            uniq_pd[(str(p), d)] = len(uniq_pd)
    u_paths = [k[0] for k in uniq_pd]
    u_dates = [k[1] for k in uniq_pd]

    X_nat_u = extract_native_stability_matrix(u_paths, u_dates, max_workers=8)
    X_kin_u = extract_surface_kinematics_matrix(u_paths, u_dates, max_workers=8)
    X_nat = np.full((len(df), X_nat_u.shape[1]), np.nan, dtype=np.float32)
    X_kin = np.full((len(df), X_kin_u.shape[1]), np.nan, dtype=np.float32)
    for i, (p, d) in enumerate(zip(paths, dates_s)):
        if p is not None:
            u_idx = uniq_pd[(str(p), d)]
            X_nat[i] = X_nat_u[u_idx]
            X_kin[i] = X_kin_u[u_idx]

    X_weac = compute_weac_mixed_mode_features(profs, feats["slopes"])
    d = df["bera_danger_at_site"].fillna(df["bera_risque_maxi"]).fillna(2).to_numpy(dtype=np.float32)
    rm = df["bera_risque_maxi"].fillna(df["bera_danger_at_site"]).fillna(2).to_numpy(dtype=np.float32)
    ic = df["bera_in_critical_aspect"].fillna(False).to_numpy(dtype=np.float32)
    X_b5 = np.column_stack([d, ic, d * ic, rm, rm - d]).astype(np.float32)

    X_0pct = np.hstack([X_snow, feats["X_tw"], X_phys, X_nat, X_kin, X_weac]).astype(np.float32)
    X_bera = np.hstack([X_0pct, X_b5]).astype(np.float32)
    return X_0pct, X_bera, feats["slopes"]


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
) -> Tuple[np.ndarray, np.ndarray]:
    n_c, n_s = len(df_c2c), len(df_st)
    df_all = pd.concat([df_c2c[["season", "massif", "mountain"]], df_st[["season", "massif", "mountain"]]], ignore_index=True)
    oof_c = np.full(n_c, np.nan, dtype=np.float64)
    oof_s = np.full(n_s, np.nan, dtype=np.float64)

    for _, tr_all, te_all in split_fn(df_all):
        tr_c = tr_all[tr_all < n_c]
        te_c = te_all[te_all < n_c]
        tr_s = tr_all[tr_all >= n_c] - n_c
        te_s = te_all[te_all >= n_c] - n_c
        if len(tr_c) < 50 or len(tr_s) < 50:
            continue
        m_c = make_c2c_fn()
        m_c.fit(X_c2c[tr_c], y_c2c[tr_c], sample_weight=sw_c2c[tr_c])
        m_s = _make_st_gbdt()
        m_s.fit(X_st[tr_s], y_st[tr_s], sample_weight=sw_st[tr_s])
        p_c_bar = float(np.clip(y_c2c[tr_c].mean(), 1e-5, 1.0 - 1e-5))
        p_s_bar = float(np.clip(y_st[tr_s].mean(), 1e-5, 1.0 - 1e-5))
        b_c = float(np.log(p_c_bar / (1.0 - p_c_bar)))
        b_s = float(np.log(p_s_bar / (1.0 - p_s_bar)))
        if len(te_c) > 0:
            pc = m_c.predict_proba(X_c2c[te_c])[:, 1]
            ps = m_s.predict_proba(X_c2c[te_c])[:, 1]
            oof_c[te_c] = _blend_centered_log_odds(pc, ps, w_st, b_c, b_s)
        if len(te_s) > 0:
            pc = m_c.predict_proba(X_st[te_s])[:, 1]
            ps = m_s.predict_proba(X_st[te_s])[:, 1]
            oof_s[te_s] = _blend_centered_log_odds(pc, ps, w_st, b_c, b_s)
    return oof_c, oof_s


def _nested_spatial_calibration(df_c2c: pd.DataFrame, y_c2c: np.ndarray, oof_raw: np.ndarray) -> dict:
    cal_oof = np.full(len(y_c2c), np.nan, dtype=np.float64)
    for _, tr_idx, te_idx in make_geographic_cluster_splits(df_c2c):
        ok_tr = np.isfinite(oof_raw[tr_idx])
        platt = PlattCalibrator.fit(oof_raw[tr_idx][ok_tr], y_c2c[tr_idx][ok_tr])
        cal_oof[te_idx] = platt.predict(oof_raw[te_idx])
    ok = np.isfinite(cal_oof)
    diag = calibration_diagnostics(y_c2c[ok], cal_oof[ok], n_bins=5)
    return {
        "ece": diag["ece"],
        "brier": diag["brier"],
        "brier_skill_score": diag["brier_skill_score"],
        "mean_pred": diag["mean_pred"],
        "mean_obs": diag["mean_obs"],
        "bins": diag["bins"],
    }


def _score(y: np.ndarray, p_v5: np.ndarray, p_v4: np.ndarray) -> dict:
    ok = np.isfinite(p_v5) & np.isfinite(p_v4)
    y_ok, pv5, pv4 = y[ok], p_v5[ok], p_v4[ok]
    pf5 = compute_pareto_frontier(y_ok, pv5)
    pf4 = compute_pareto_frontier(y_ok, pv4)
    b = paired_bootstrap_ci(y_ok, pv5, pv4, n_boot=300, seed=42)
    return {
        "n": int(len(y_ok)),
        "v4_auroc": round(float(roc_auc_score(y_ok, pv4)), 4),
        "v5_auroc": round(float(roc_auc_score(y_ok, pv5)), 4),
        "delta_auroc": round(float(b["delta_vs_bera"]), 4),
        "p_v5_gt_v4": round(float(b["p_value_gt_bera"]), 4),
        "v4_fom80": round(float(pf4.fom_at_apr_80), 4),
        "v5_fom80": round(float(pf5.fom_at_apr_80), 4),
        "delta_fom80": round(float(pf5.fom_at_apr_80 - pf4.fom_at_apr_80), 4),
    }


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--sp-dir", type=Path, default=V5_SP_DIR)
    ap.add_argument("--report", type=Path, default=REPORT_PATH)
    args = ap.parse_args()
    sp_dir = Path(args.sp_dir)
    meteo_pq = sp_dir / "era5_nivose_daily_meteo_9y.parquet"
    report_path = Path(args.report)

    t0 = time.perf_counter()
    print(f"[1/4] Loading v4 (NASA POWER) C2C + Skitour feature tables (comparing vs {sp_dir.name})...", flush=True)
    sp_v4_lookup = _build_sp_lookup(SNOWPACK_FR_DIR)
    df_c2c_v4, Xc_0_v4, Xc_b_v4, slc_v4, yc_v4 = load_c2c_v3_features(sp_v4_lookup)
    df_st_v4, Xs_0_v4, Xs_b_v4, sls_v4 = load_or_build_skitour_v3_features(sp_v4_lookup)
    # Apply strict Skitour Task B filter (matching eval_c2c_skitour_v4.py & train_v4_france.py)
    sk_pos = df_st_v4["has_accidental_avalanche"].fillna(False) | df_st_v4["has_danger_sign"].fillna(False)
    sk_neg = df_st_v4["has_no_avalanche_sign"].fillna(False)
    sk_not_dup = ~(df_st_v4["is_c2c_same_day_site"].fillna(False) | df_st_v4["is_c2c_likely_dup"].fillna(False))
    keep_st = ((sk_pos | sk_neg) & sk_not_dup).to_numpy()
    df_st_v4 = df_st_v4.loc[keep_st].reset_index(drop=True)
    Xs_0_v4, Xs_b_v4, sls_v4 = Xs_0_v4[keep_st], Xs_b_v4[keep_st], sls_v4[keep_st]
    ys_v4 = sk_pos.loc[keep_st].astype(int).to_numpy()

    print(f"[2/4] Aligning C2C (n={len(df_c2c_v4)}) & Skitour (n={len(df_st_v4)}) to {sp_dir.name}...", flush=True)
    meteo_v5 = pd.read_parquet(meteo_pq)
    arch_v5 = SnowpackArchive(sp_dir, npz_name="profiles_2016_2025.npz")
    sp_v5_lookup = _build_sp_lookup(sp_dir)

    df_c2c_v5, profs_c_v5, Xsnow_c_v5, mask_c = _align_df_to_v5_archive(df_c2c_v4, meteo_v5, arch_v5)
    df_st_v5, profs_s_v5, Xsnow_s_v5, mask_s = _align_df_to_v5_archive(df_st_v4, meteo_v5, arch_v5)
    print(f"  Matched C2C: {mask_c.sum()}/{len(mask_c)} | Matched Skitour: {mask_s.sum()}/{len(mask_s)}", flush=True)

    # Restrict both v4 and v5 to exact intersection for 100% fair apples-to-apples paired bootstrap
    df_c2c = df_c2c_v4.loc[mask_c].reset_index(drop=True)
    yc = yc_v4[mask_c]
    Xc_0_v4, Xc_b_v4, slc = Xc_0_v4[mask_c], Xc_b_v4[mask_c], slc_v4[mask_c]
    df_st = df_st_v4.loc[mask_s].reset_index(drop=True)
    ys = ys_v4[mask_s]
    Xs_0_v4, Xs_b_v4, sls = Xs_0_v4[mask_s], Xs_b_v4[mask_s], sls_v4[mask_s]

    print("[3/4] Extracting exact 56 v5 SNOWPACK/WEAC/kinematics/BERA features...", flush=True)
    Xc_0_v5, Xc_b_v5, _ = _build_56_features(df_c2c_v5, profs_c_v5, Xsnow_c_v5, sp_v5_lookup)
    Xs_0_v5, Xs_b_v5, _ = _build_56_features(df_st_v5, profs_s_v5, Xsnow_s_v5, sp_v5_lookup)
    assert Xc_0_v5.shape == Xc_0_v4.shape, f"Shape mismatch 0pct C2C: v5={Xc_0_v5.shape} vs v4={Xc_0_v4.shape}"
    assert Xc_b_v5.shape == Xc_b_v4.shape, f"Shape mismatch BRA C2C: v5={Xc_b_v5.shape} vs v4={Xc_b_v4.shape}"
    assert Xs_0_v5.shape == Xs_0_v4.shape, f"Shape mismatch 0pct ST: v5={Xs_0_v5.shape} vs v4={Xs_0_v4.shape}"
    assert Xs_b_v5.shape == Xs_b_v4.shape, f"Shape mismatch BRA ST: v5={Xs_b_v5.shape} vs v4={Xs_b_v4.shape}"

    swc = _slope_exposure_weights(yc, slc)
    sws = _slope_exposure_weights(ys, sls)

    print("[4/4] Running synchronized 9y LOSO, 7-Region Spatial & Cross-Range CV (v5 vs v4)...", flush=True)
    splits_map = {
        "exp1b_loso_9y": lambda d: list(leave_one_season_out(d["season"].astype(str).to_numpy())),
        "exp2a_spatial_7reg": lambda d: list(make_geographic_cluster_splits(d)),
        "exp2b_cross_range": lambda d: list(make_range_splits(d)),
    }

    results: Dict[str, Any] = {
        "n_c2c": int(len(yc)),
        "pos_c2c": int(yc.sum()),
        "n_skitour": int(len(ys)),
        "pos_skitour": int(ys.sum()),
        "c2c_0pct": {},
        "c2c_bra": {},
        "skitour_0pct": {},
        "skitour_bra": {},
    }

    oof_c_spatial = {}
    for sp_name, sp_fn in splits_map.items():
        c4_0, s4_0 = _run_two_head_cv(df_c2c, Xc_0_v4, yc, swc, df_st, Xs_0_v4, ys, sws, sp_fn, _make_v3_gbdt_0pct)
        c5_0, s5_0 = _run_two_head_cv(df_c2c, Xc_0_v5, yc, swc, df_st, Xs_0_v5, ys, sws, sp_fn, _make_v3_gbdt_0pct)
        c4_b, s4_b = _run_two_head_cv(df_c2c, Xc_b_v4, yc, swc, df_st, Xs_b_v4, ys, sws, sp_fn, _make_v3_gbdt_bra)
        c5_b, s5_b = _run_two_head_cv(df_c2c, Xc_b_v5, yc, swc, df_st, Xs_b_v5, ys, sws, sp_fn, _make_v3_gbdt_bra)

        results["c2c_0pct"][sp_name] = _score(yc, c5_0, c4_0)
        results["c2c_bra"][sp_name] = _score(yc, c5_b, c4_b)
        results["skitour_0pct"][sp_name] = _score(ys, s5_0, s4_0)
        results["skitour_bra"][sp_name] = _score(ys, s5_b, s4_b)
        if sp_name == "exp2a_spatial_7reg":
            oof_c_spatial = {"v4_0": c4_0, "v5_0": c5_0, "v4_b": c4_b, "v5_b": c5_b}

    results["calibration_spatial_c2c"] = {
        "v4_bra": _nested_spatial_calibration(df_c2c, yc, oof_c_spatial["v4_b"]),
        "v5_bra": _nested_spatial_calibration(df_c2c, yc, oof_c_spatial["v5_b"]),
        "v4_0pct": _nested_spatial_calibration(df_c2c, yc, oof_c_spatial["v4_0"]),
        "v5_0pct": _nested_spatial_calibration(df_c2c, yc, oof_c_spatial["v5_0"]),
    }
    results["elapsed_s"] = round(time.perf_counter() - t0, 1)
    report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\n================ NIVODIFF {sp_dir.name} vs v4 (NASA POWER) ================")
    for grp in ("c2c_bra", "c2c_0pct", "skitour_bra", "skitour_0pct"):
        print(f"\n[{grp}]")
        for sp_name, m in results[grp].items():
            print(
                f"  {sp_name:20s} | AUROC v4={m['v4_auroc']:.4f} -> v5={m['v5_auroc']:.4f} ({m['delta_auroc']:+.4f}, p={m['p_v5_gt_v4']:.3f}) | "
                f"FoM@80 v4={m['v4_fom80']*100:4.1f}% -> v5={m['v5_fom80']*100:4.1f}% ({m['delta_fom80']*100:+.1f}pts)"
            )
    print("\n[Calibration Spatial C2C]", json.dumps(results["calibration_spatial_c2c"], indent=2))
    print(f"\nSaved full v5 vs v4 report to {report_path} in {results['elapsed_s']:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
