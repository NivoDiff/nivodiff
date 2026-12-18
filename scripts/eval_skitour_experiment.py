"""Local Skitour.fr validation & experimental training benchmark (never modifies prod checkpoint).

Runs:
  1. Qualitative spot-check of parsed Skitour avalanche labels (10 random per class).
  2. Zero-shot independent evaluation of the deployed NivoDiff v2 checkpoint (trained ONLY on
     Camptocamp) against Skitour outings (strictly excluding same-day <=1.5 km C2C overlaps).
  3. 9-winter LOSO CV comparing:
       - C2C-only training -> evaluated on C2C & on Skitour
       - Skitour-only training -> evaluated on C2C & on Skitour
       - C2C + Skitour (deduplicated) training -> evaluated on C2C & on Skitour
  4. Saves full JSON report to ``data/processed/skitour_experiment_results.json``.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

from nivodiff.data.massifs import ALL_FRANCE_MASSIFS, ASPECT_TO_DEG, ASPECTS_8
from nivodiff.data.native_stability import extract_native_stability_matrix
from nivodiff.data.snowpack_runner import SnowpackArchive
from nivodiff.data.terrain import compute_lee_alignment, compute_winstral_sx
from nivodiff.eval.pareto import compute_pareto_frontier, leave_one_season_out
from nivodiff.models.hybrid import compute_analytical_fracture_features
from scripts.eval_v5_upgrade_france import _make_b8_gbdt, _make_b9_gbdt, _summarize
from scripts.run_france_benchmark_9y import (
    CKPT_FR_PATH,
    METEO_FR_DIR,
    PROC_DIR,
    SNOWPACK_FR_DIR,
    build_aligned_france_dataset,
)
from scripts.run_study_benchmark_9y import (
    ASPECT_TO_4,
    _make_logreg,
    _prepare_feature_arrays,
    extract_snowpack_summary_features,
    load_meteo_daily_features,
)

SKITOUR_PATH = PROC_DIR / "skitour_outings_france_2016_2025.parquet"
OUT_JSON = PROC_DIR / "skitour_experiment_results.json"


def align_outings_to_snowpack(df_raw: pd.DataFrame, dry_only: bool = True):
    """Align any NivoDiff-schema outings DataFrame with SNOWPACK_FR_DIR & METEO_FR_DIR."""
    df = df_raw[df_raw["avalanche_signs"].notna() & df_raw["bera_matched"]].copy()
    df["event_date"] = pd.to_datetime(df["date_start"]).dt.normalize()
    if "mountain" not in df.columns:
        df["mountain"] = df["massif"].map(lambda k: ALL_FRANCE_MASSIFS[k].mountain if k in ALL_FRANCE_MASSIFS else "Autre")

    site_elev = df["elevation_max"].fillna(df["dem_elevation_m"]).fillna(2300.0)
    df["sim_elev"] = np.where(site_elev < 2300.0, 2100, 2500)

    asp_raw = df["primary_orientation"].fillna(df["dem_aspect_8"]).fillna("N").str.upper()
    df["sim_aspect"] = asp_raw.map(lambda a: ASPECT_TO_4.get(a, "N"))
    route_az = df["primary_orientation"].str.upper().map(ASPECT_TO_DEG)
    df["eff_aspect_deg"] = route_az.fillna(df["dem_aspect_deg"]).fillna(0.0)

    meteo_df = load_meteo_daily_features(METEO_FR_DIR)
    df = df.merge(meteo_df, left_on=["massif", "sim_elev", "event_date"], right_on=["massif", "sim_elev", "date"], how="left")

    h_cols = [f"horizon_{a}" for a in ASPECTS_8]
    h_mat = df[h_cols].to_numpy(dtype=np.float64)
    w_dir = df["wind72_dir_from_deg"].fillna(270.0).to_numpy(dtype=np.float64)
    asp_deg = df["eff_aspect_deg"].to_numpy(dtype=np.float64)

    df["winstral_sx_deg"] = np.array([compute_winstral_sx(h_mat[i], w_dir[i]) for i in range(len(df))], dtype=np.float32)
    df["lee_alignment"] = np.array([compute_lee_alignment(asp_deg[i], w_dir[i]) for i in range(len(df))], dtype=np.float32)

    archive = SnowpackArchive(SNOWPACK_FR_DIR)
    profiles = []
    snow_summaries = []
    keep_rows = []
    # Cache (massif, elev, aspect, date) -> (prof, summary, mean_lwc) to avoid redundant lookups on 50k rows
    prof_cache = {}
    for idx, row in df.iterrows():
        key = (row["massif"], int(row["sim_elev"]), row["sim_aspect"], row["event_date"].strftime("%Y-%m-%d"))
        if key not in prof_cache:
            prof = archive.get_profile(*key)
            if prof is None or prof.num_layers < 2 or prof.total_depth < 0.15:
                prof_cache[key] = None
            else:
                mlwc = float(np.sum(prof.thickness * prof.lwc) / max(prof.total_depth, 1e-3))
                prof_cache[key] = (prof, extract_snowpack_summary_features(prof), mlwc)
        entry = prof_cache[key]
        if entry is None:
            continue
        prof, summ, mlwc = entry
        if dry_only:
            sat1 = row.get("bera_sat_1")
            if pd.notna(sat1) and int(sat1) == 4:
                continue
            if mlwc > 0.015:
                continue
        profiles.append(prof)
        snow_summaries.append(summ)
        keep_rows.append(idx)

    df_aligned = df.loc[keep_rows].reset_index(drop=True)
    return df_aligned, profiles, np.vstack(snow_summaries)


def build_v2_feature_matrices(df: pd.DataFrame, profiles, X_snow: np.ndarray, sp_lookup: dict):
    feats = _prepare_feature_arrays(df)
    _, X_phys = compute_analytical_fracture_features(
        profiles=profiles,
        slopes=feats["slopes"],
        wind_drift_raw=feats["wind_drift_raw"],
        lee=feats["lee"],
        sx=feats["sx"],
        snow72_raw=feats["snow72_raw"],
    )
    dates = df["event_date"].dt.strftime("%Y-%m-%d").tolist()
    keys = list(zip(df["massif"].tolist(), df["sim_elev"].astype(int).tolist(), df["sim_aspect"].tolist(), dates))
    paths = [sp_lookup.get(k) for k in keys]
    # Deduplicate (path, date) lookups for speed on large Skitour tables
    uniq_pd = {}
    for p, d in zip(paths, dates):
        if p is not None and (p, d) not in uniq_pd:
            uniq_pd[(p, d)] = len(uniq_pd)
    u_paths = [k[0] for k in uniq_pd.keys()]
    u_dates = [k[1] for k in uniq_pd.keys()]
    X_nat_u = extract_native_stability_matrix(u_paths, u_dates, max_workers=8) if u_paths else np.empty((0, 5), dtype=np.float32)
    X_nat = np.full((len(df), 5), np.nan, dtype=np.float32)
    for i, (p, d) in enumerate(zip(paths, dates)):
        if p is not None:
            X_nat[i] = X_nat_u[uniq_pd[(p, d)]]

    d_site = df["bera_danger_at_site"].fillna(df["bera_risque_maxi"]).fillna(2).to_numpy(dtype=np.float32)
    rmax = df["bera_risque_maxi"].fillna(df["bera_danger_at_site"]).fillna(2).to_numpy(dtype=np.float32)
    ic = df["bera_in_critical_aspect"].fillna(False).to_numpy(dtype=np.float32)
    X_b5 = np.column_stack([d_site, ic, d_site * ic, rmax, rmax - d_site]).astype(np.float32)
    X_b1 = feats["X_bera"].astype(np.float32)
    X_hyb = np.hstack([X_snow, feats["X_tw"], X_phys, X_nat]).astype(np.float32)
    X_b9 = np.hstack([X_hyb, X_b5]).astype(np.float32)
    return X_b1, X_hyb, X_b9, feats["danger"]


def spot_check_labels(df_st: pd.DataFrame) -> None:
    print("\n=== [0] Qualitative spot-check of Skitour parser labels (seed=42) ===", flush=True)
    rng = np.random.default_rng(42)
    for label_name, mask in [
        ("accidental_avalanche", df_st["has_accidental_avalanche"].fillna(False)),
        ("danger_sign (whumpf/crack)", df_st["has_danger_sign"].fillna(False)),
        ("explicit no (RAS)", df_st["has_no_avalanche_sign"].fillna(False)),
    ]:
        sub = df_st[mask]
        print(f"\n--- {label_name} (n={len(sub)}) ---", flush=True)
        if len(sub) == 0:
            continue
        take = rng.choice(len(sub), size=min(8, len(sub)), replace=False)
        for i in take:
            r = sub.iloc[i]
            txt = str(r.get("nivo_text") or "").replace("\n", " ")[:180]
            print(f"  [{r['skitour_id']}] ({str(r['date_start'])[:10]}, {r['massif']}, wet={bool(r.get('is_wet_mention'))}) {txt}", flush=True)


def main() -> None:
    t0 = time.perf_counter()
    print("=== Loading Camptocamp & Skitour datasets ===", flush=True)
    df_st_raw = pd.read_parquet(SKITOUR_PATH)
    spot_check_labels(df_st_raw)

    sp_idx = pd.read_parquet(
        SNOWPACK_FR_DIR / "index.parquet",
        columns=["massif", "elevation_m", "aspect", "date", "pro_path"],
    )
    sp_idx["date_s"] = pd.to_datetime(sp_idx["date"]).dt.strftime("%Y-%m-%d")
    sp_lookup = dict(zip(zip(sp_idx["massif"], sp_idx["elevation_m"].astype(int), sp_idx["aspect"], sp_idx["date_s"]), sp_idx["pro_path"]))

    print("\n=== Aligning Camptocamp (dry_only=True) ===", flush=True)
    df_c2c, profs_c2c, X_snow_c2c = build_aligned_france_dataset(dry_only=True)
    Xb1_c2c, Xhyb_c2c, Xb9_c2c, d_c2c = build_v2_feature_matrices(df_c2c, profs_c2c, X_snow_c2c, sp_lookup)
    print(f"  C2C aligned (Task A dry): n={len(df_c2c)}, X_b9={Xb9_c2c.shape}", flush=True)

    print("\n=== Aligning Skitour (dry_only=True) ===", flush=True)
    st_cache_pq = PROC_DIR / "skitour_aligned_dry_cache.parquet"
    st_cache_npz = PROC_DIR / "skitour_aligned_dry_feats.npz"
    if st_cache_pq.exists() and st_cache_npz.exists() and st_cache_npz.stat().st_mtime >= SKITOUR_PATH.stat().st_mtime:
        df_st = pd.read_parquet(st_cache_pq)
        z = np.load(st_cache_npz)
        Xb1_st, Xhyb_st, Xb9_st, d_st = z["Xb1"], z["Xhyb"], z["Xb9"], z["d"]
        print(f"  Loaded cached Skitour aligned (Task A dry): n={len(df_st)}, X_b9={Xb9_st.shape}", flush=True)
    else:
        df_st, profs_st, X_snow_st = align_outings_to_snowpack(df_st_raw, dry_only=True)
        Xb1_st, Xhyb_st, Xb9_st, d_st = build_v2_feature_matrices(df_st, profs_st, X_snow_st, sp_lookup)
        df_st.to_parquet(st_cache_pq, index=False)
        np.savez(st_cache_npz, Xb1=Xb1_st, Xhyb=Xhyb_st, Xb9=Xb9_st, d=d_st)
        print(f"  Skitour aligned & cached (Task A dry): n={len(df_st)}, X_b9={Xb9_st.shape} in {time.perf_counter()-t0:.1f}s", flush=True)

    # Task B masks (strict dry-slab triggers/whumpfs vs explicit no)
    pos_c2c_b = df_c2c["avalanche_signs"].str.contains("accidental_avalanche|danger_sign", na=False).to_numpy()
    neg_c2c_b = df_c2c["has_no_avalanche_sign"].fillna(False).to_numpy()
    keep_c2c_b = pos_c2c_b | neg_c2c_b

    pos_st_b = df_st["avalanche_signs"].str.contains("accidental_avalanche|danger_sign", na=False).to_numpy()
    neg_st_b = df_st["has_no_avalanche_sign"].fillna(False).to_numpy()
    not_wet_st = ~df_st["is_wet_mention"].fillna(False).to_numpy()
    keep_st_b_all = pos_st_b | neg_st_b
    keep_st_b_drytxt = keep_st_b_all & not_wet_st
    not_dup_strict = ~df_st["is_c2c_same_day_site"].fillna(False).to_numpy()
    not_dup_likely = ~df_st["is_c2c_likely_dup"].fillna(False).to_numpy()
    keep_st_b_indep = keep_st_b_all & not_dup_strict
    keep_st_b_indep_drytxt = keep_st_b_drytxt & not_dup_strict

    y_st_a = df_st["has_instability_sign"].astype(int).to_numpy()
    keep_st_a_indep = not_dup_strict

    print(
        f"\n  Task B counts | C2C: {keep_c2c_b.sum()} (pos={pos_c2c_b.sum()}, {100*pos_c2c_b.sum()/keep_c2c_b.sum():.1f}%) | "
        f"Skitour all: {keep_st_b_all.sum()} (pos={pos_st_b.sum()}, {100*pos_st_b.sum()/keep_st_b_all.sum():.1f}%) | "
        f"Skitour indep: {keep_st_b_indep.sum()} (pos={(pos_st_b & keep_st_b_indep).sum()}) | "
        f"Skitour indep+drytxt: {keep_st_b_indep_drytxt.sum()} (pos={(pos_st_b & keep_st_b_indep_drytxt).sum()})",
        flush=True,
    )

    # === Experiment S1: Zero-shot independent validation of deployed NivoDiff v2 ===
    print("\n=== [S1] Zero-shot evaluation of deployed NivoDiff v2 (trained ONLY on C2C) ===", flush=True)
    ckpt = torch.load(CKPT_FR_PATH, map_location="cpu", weights_only=False)
    b1_lr, b1_sc = ckpt["b1_logreg"], ckpt["b1_scaler"]
    b9_gbdt = ckpt["b9_gbdt"]
    b8_gbdt = ckpt["b8_gbdt"]

    s_b1_st = b1_lr.predict_proba(b1_sc.transform(Xb1_st))[:, 1]
    s_b8_st = b8_gbdt.predict_proba(Xhyb_st)[:, 1]
    s_b9_st = b9_gbdt.predict_proba(Xb9_st)[:, 1]

    zero_shot = {}
    for label, mask, y_vec in [
        ("skitour_taskA_indep", keep_st_a_indep, y_st_a),
        ("skitour_taskB_all", keep_st_b_all, pos_st_b.astype(int)),
        ("skitour_taskB_indep", keep_st_b_indep, pos_st_b.astype(int)),
        ("skitour_taskB_indep_drytxt", keep_st_b_indep_drytxt, pos_st_b.astype(int)),
    ]:
        ym = y_vec[mask]
        m_b1 = _summarize(ym, s_b1_st[mask], s_b1_st[mask], d_st[mask], n_boot=1000)
        m_b8 = _summarize(ym, s_b8_st[mask], s_b1_st[mask], d_st[mask], n_boot=1000)
        m_b9 = _summarize(ym, s_b9_st[mask], s_b1_st[mask], d_st[mask], n_boot=1000)
        zero_shot[label] = {"n": int(mask.sum()), "n_pos": int(ym.sum()), "B1": m_b1, "v2_0pctBERA": m_b8, "v2": m_b9}
        print(
            f"  [{label:<26}] n={mask.sum():5d} (pos={ym.sum():4d}) | "
            f"B1={m_b1['auroc']:.4f} (FoM80={100*m_b1['fom_at_apr_80']:.1f}%) | "
            f"v2_0%={m_b8['auroc']:.4f} (p={m_b8['p_value_gt_bera']:.3f}) | "
            f"v2={m_b9['auroc']:.4f} [{m_b9['auroc_ci_lo']:.4f},{m_b9['auroc_ci_hi']:.4f}] "
            f"(d={m_b9['delta_vs_bera']:+.4f}, p={m_b9['p_value_gt_bera']:.3f}, FoM80={100*m_b9['fom_at_apr_80']:.1f}%, d23={m_b9['d23_auroc']})",
            flush=True,
        )

    # === Experiment S2: 9-winter LOSO CV comparing training sets ===
    print("\n=== [S2] 9-winter LOSO CV: C2C-only vs Skitour-only vs C2C+Skitour (Task B) ===", flush=True)
    seasons = sorted(set(df_c2c["season"].astype(str)).union(set(df_st["season"].astype(str))))

    # Prepare Task B arrays
    X_c = Xb9_c2c[keep_c2c_b]
    Xb1_c = Xb1_c2c[keep_c2c_b]
    y_c = pos_c2c_b[keep_c2c_b].astype(int)
    s_c = df_c2c.loc[keep_c2c_b, "season"].astype(str).to_numpy()
    dc = d_c2c[keep_c2c_b]

    keep_st_tr = keep_st_b_all & not_dup_likely  # drop likely cross-posts when combining
    X_s = Xb9_st[keep_st_tr]
    Xb1_s = Xb1_st[keep_st_tr]
    y_s = pos_st_b[keep_st_tr].astype(int)
    s_s = df_st.loc[keep_st_tr, "season"].astype(str).to_numpy()
    ds = d_st[keep_st_tr]

    oof_c_from = {k: np.zeros(len(y_c)) for k in ("B1", "c2c_only", "st_only", "combined")}
    oof_s_from = {k: np.zeros(len(y_s)) for k in ("B1", "c2c_only", "st_only", "combined")}

    for seas in seasons:
        tr_c, te_c = (s_c != seas), (s_c == seas)
        tr_s, te_s = (s_s != seas), (s_s == seas)

        # B1 baseline fit on C2C (same as published benchmark)
        sc = StandardScaler().fit(Xb1_c[tr_c])
        lr = _make_logreg(1.0).fit(sc.transform(Xb1_c[tr_c]), y_c[tr_c])
        if te_c.any():
            oof_c_from["B1"][te_c] = lr.predict_proba(sc.transform(Xb1_c[te_c]))[:, 1]
        if te_s.any():
            oof_s_from["B1"][te_s] = lr.predict_proba(sc.transform(Xb1_s[te_s]))[:, 1]

        m_c2c = _make_b9_gbdt().fit(X_c[tr_c], y_c[tr_c])
        m_st = _make_b9_gbdt().fit(X_s[tr_s], y_s[tr_s])
        m_comb = _make_b9_gbdt().fit(np.vstack([X_c[tr_c], X_s[tr_s]]), np.concatenate([y_c[tr_c], y_s[tr_s]]))

        if te_c.any():
            oof_c_from["c2c_only"][te_c] = m_c2c.predict_proba(X_c[te_c])[:, 1]
            oof_c_from["st_only"][te_c] = m_st.predict_proba(X_c[te_c])[:, 1]
            oof_c_from["combined"][te_c] = m_comb.predict_proba(X_c[te_c])[:, 1]
        if te_s.any():
            oof_s_from["c2c_only"][te_s] = m_c2c.predict_proba(X_s[te_s])[:, 1]
            oof_s_from["st_only"][te_s] = m_st.predict_proba(X_s[te_s])[:, 1]
            oof_s_from["combined"][te_s] = m_comb.predict_proba(X_s[te_s])[:, 1]

    loso = {"eval_on_c2c": {}, "eval_on_skitour": {}}
    print("\n  -- Evaluated on Camptocamp Task B (9-winter LOSO, n=%d, pos=%d) --" % (len(y_c), y_c.sum()), flush=True)
    for k in ("B1", "c2c_only", "st_only", "combined"):
        res = _summarize(y_c, oof_c_from[k], oof_c_from["B1"], dc, n_boot=1000)
        loso["eval_on_c2c"][k] = res
        print(
            f"    train={k:<10} | AUROC={res['auroc']:.4f} (d_vs_B1={res['delta_vs_bera']:+.4f}, p={res['p_value_gt_bera']:.3f}) | "
            f"FoM80={100*res['fom_at_apr_80']:.1f}% | Brier={res['brier']:.4f} | d23={res['d23_auroc']}",
            flush=True,
        )

    print("\n  -- Evaluated on Skitour Task B (9-winter LOSO, n=%d, pos=%d) --" % (len(y_s), y_s.sum()), flush=True)
    for k in ("B1", "c2c_only", "st_only", "combined"):
        res = _summarize(y_s, oof_s_from[k], oof_s_from["B1"], ds, n_boot=1000)
        loso["eval_on_skitour"][k] = res
        print(
            f"    train={k:<10} | AUROC={res['auroc']:.4f} (d_vs_B1={res['delta_vs_bera']:+.4f}, p={res['p_value_gt_bera']:.3f}) | "
            f"FoM80={100*res['fom_at_apr_80']:.1f}% | Brier={res['brier']:.4f} | d23={res['d23_auroc']}",
            flush=True,
        )

    # Paired bootstrap: combined vs c2c_only on C2C and on Skitour
    from scripts.run_study_benchmark_9y import paired_bootstrap_ci
    delta_comb_c2c = paired_bootstrap_ci(y_c, oof_c_from["combined"], oof_c_from["c2c_only"], n_boot=1000, seed=42)
    delta_comb_st = paired_bootstrap_ci(y_s, oof_s_from["combined"], oof_s_from["c2c_only"], n_boot=1000, seed=42)
    print(f"\n  Paired combined vs c2c_only on C2C    : delta={delta_comb_c2c['delta_vs_bera']:+.4f} [{delta_comb_c2c['delta_ci_lo']:+.4f}, {delta_comb_c2c['delta_ci_hi']:+.4f}], p={delta_comb_c2c['p_value_gt_bera']:.3f}", flush=True)
    print(f"  Paired combined vs c2c_only on Skitour: delta={delta_comb_st['delta_vs_bera']:+.4f} [{delta_comb_st['delta_ci_lo']:+.4f}, {delta_comb_st['delta_ci_hi']:+.4f}], p={delta_comb_st['p_value_gt_bera']:.3f}", flush=True)

    payload = {
        "counts": {
            "skitour_raw_total": int(len(df_st_raw)),
            "skitour_aligned_dry": int(len(df_st)),
            "c2c_aligned_dry": int(len(df_c2c)),
            "c2c_taskB": int(len(y_c)),
            "skitour_taskB_dedup": int(len(y_s)),
        },
        "zero_shot_v2": zero_shot,
        "loso_9y": loso,
        "paired_combined_vs_c2c_only": {
            "on_c2c": delta_comb_c2c,
            "on_skitour": delta_comb_st,
        },
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
