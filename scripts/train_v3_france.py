"""Train and strictly validate NivoDiff v3 (trained strictly on Camptocamp; Skitour held out for blind validation).

Upgrades over NivoDiff v2:
  1. Differentiable physics core:
       - Exact Richter et al. (2019) weak-layer factor F_wl (fixes inverted grain-size sign)
       - Eliminates double-counted overburden sintering & overfitting terrain_net on sigma
       - Schweizer et al. (2006) ski penetration P_k = 34.6 / rho_30 + depth window [P_k, P_k + 1.05 m]
       - Learnable slab-cohesion gate threshold & sharpness
       - Retains 5-node Gauss-Hermite thin-spot quadrature
  2. Hybrid GBDT (v3):
       - Adds Mayer et al. (2022) surface kinematics: visc_top40 (0523) + P_k (2 cols)
       - Adds Rosendahl & Weißgraeber (2020) / Sigrist (2006) Timoshenko-WEAC mixed-mode
         & tensile-arrest features: log1p(G_tot), log1p(eta_tim), log(tens_margin) (3 cols)
       - Slope-exposure negative weighting: w_neg = 0.25 + 0.75 * sigmoid((slope - 28) / 5)
       - Stronger regularization: HGBDT(max_depth=2, max_iter=160, min_samples_leaf=80, l2=15.0)
  3. Safety: saves to ``data/processed/nivodiff_france_9y_v3_calibrated.pt`` without overwriting v2.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from nivodiff.data.native_stability import extract_native_stability_matrix, extract_surface_kinematics_matrix
from nivodiff.data.snowpack_io import SnowProfileBatch, collate_profiles
from nivodiff.data.snowpack_runner import SnowpackArchive
from nivodiff.eval.calibration import PlattCalibrator, calibration_diagnostics
from nivodiff.eval.pareto import compute_pareto_frontier, leave_one_season_out
from nivodiff.models.fracture_net import DiffFractureSlabModel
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

CKPT_V3_PATH = PROC_DIR / "nivodiff_france_9y_v3_calibrated.pt"
REPORT_V3_PATH = PROC_DIR / "empirical_calibration_france_v3_report.json"


def _slope_exposure_weights(y: np.ndarray, slopes_deg: np.ndarray) -> np.ndarray:
    """Downweight negative (RAS) outings on mellow slopes relative to steep-slope tests."""
    return np.where(
        y == 1,
        1.0,
        0.25 + 0.75 / (1.0 + np.exp(-np.clip((slopes_deg - 28.0) / 5.0, -20.0, 20.0))),
    ).astype(np.float64)


def _make_v3_gbdt_0pct() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=120, min_samples_leaf=60, l2_regularization=12.0, random_state=42
    )


def _make_v3_gbdt_bra() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_depth=2, learning_rate=0.05, max_iter=160, min_samples_leaf=80, l2_regularization=15.0, random_state=42
    )


def _make_v3_physics_model(terrain_dim: int) -> DiffFractureSlabModel:
    return DiffFractureSlabModel(
        terrain_dim=terrain_dim,
        n_quadrature=5,
        base_sigma=0.25,
        learnable_constitutive=True,
        learn_terrain_variability=False,
        use_wind_slab=True,
        use_overburden_sintering=False,
        use_richter_fwl=True,
        use_ski_penetration=True,
        use_depth_window=True,
        learn_cohesion_gate=True,
        hidden_dim=24,
        max_abs_log_delta=1.2,
    )


def _train_physics_core(
    profs, feats, y, tr_idx, te_idx=None, *, epochs: int = 35, seed: int = 42,
):
    torch.manual_seed(seed)
    sc = StandardScaler()
    tw_tr = sc.fit_transform(feats["X_tw"][tr_idx]).astype(np.float32)
    tr_b = collate_profiles([profs[i] for i in tr_idx])
    tr_s = torch.tensor(feats["slopes"][tr_idx], dtype=torch.float32)
    tr_t = torch.tensor(tw_tr, dtype=torch.float32)
    tr_w = torch.tensor(feats["wind_drift_raw"][tr_idx], dtype=torch.float32)
    tr_sn = torch.tensor(feats["snow72_raw"][tr_idx], dtype=torch.float32)
    tr_lee = torch.tensor(feats["lee"][tr_idx], dtype=torch.float32)
    tr_sx = torch.tensor(feats["sx"][tr_idx], dtype=torch.float32)
    y_tr = torch.tensor(y[tr_idx], dtype=torch.float32)

    model = _make_v3_physics_model(tw_tr.shape[1])
    pr = float(np.clip(y[tr_idx].mean(), 0.02, 0.98))
    sw = torch.where(y_tr > 0.5, torch.tensor(0.5 / pr), torch.tensor(0.5 / (1.0 - pr)))
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-2, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(tr_idx))
        for s0 in range(0, len(tr_idx), 512):
            im = perm[s0 : s0 + 512]
            sm = tr_b.mask[im]
            nm = int(sm.sum(dim=-1).max().item())
            sb = SnowProfileBatch(
                tr_b.thickness[im, :nm], tr_b.density[im, :nm], tr_b.temperature[im, :nm],
                tr_b.grain_size[im, :nm], tr_b.grain_type[im, :nm], tr_b.lwc[im, :nm], sm[:, :nm],
            )
            opt.zero_grad()
            pred = model(sb, tr_s[im], terrain_features=tr_t[im], wind_drift_raw=tr_w[im], lee_alignment=tr_lee[im], winstral_sx_deg=tr_sx[im], snow72_raw=tr_sn[im])
            loss = model.compute_loss(pred, y_tr[im], sb.mask, sample_weights=sw[im], lambda_physics=0.08)["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()
        sched.step()

    model.eval()
    if te_idx is None:
        return model, sc
    tw_te = sc.transform(feats["X_tw"][te_idx]).astype(np.float32)
    te_b = collate_profiles([profs[i] for i in te_idx])
    with torch.no_grad():
        p_te = model(
            te_b,
            torch.tensor(feats["slopes"][te_idx], dtype=torch.float32),
            terrain_features=torch.tensor(tw_te, dtype=torch.float32),
            wind_drift_raw=torch.tensor(feats["wind_drift_raw"][te_idx], dtype=torch.float32),
            lee_alignment=torch.tensor(feats["lee"][te_idx], dtype=torch.float32),
            winstral_sx_deg=torch.tensor(feats["sx"][te_idx], dtype=torch.float32),
            snow72_raw=torch.tensor(feats["snow72_raw"][te_idx], dtype=torch.float32),
        ).prob.numpy()
    return p_te, model


def main() -> None:
    t0 = time.perf_counter()
    print("=== Training & Validating NivoDiff v3 (All-France 9y, C2C-only) ===", flush=True)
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
    print(f"  Task A: n={len(y_a)} (pos={y_a.sum()}) | Task B: n={len(y_b)} (pos={y_b.sum()})", flush=True)

    _, X_phys_a = compute_analytical_fracture_features(
        profiles=profs_a, slopes=feats_a["slopes"], wind_drift_raw=feats_a["wind_drift_raw"],
        lee=feats_a["lee"], sx=feats_a["sx"], snow72_raw=feats_a["snow72_raw"], use_richter_fwl=False,
    )
    X_weac_a = compute_weac_mixed_mode_features(profs_a, feats_a["slopes"])

    sp_idx = pd.read_parquet(SNOWPACK_FR_DIR / "index.parquet", columns=["massif", "elevation_m", "aspect", "date", "pro_path"])
    sp_idx["date_s"] = pd.to_datetime(sp_idx["date"]).dt.strftime("%Y-%m-%d")
    sp_lookup = dict(zip(zip(sp_idx["massif"], sp_idx["elevation_m"].astype(int), sp_idx["aspect"], sp_idx["date_s"]), sp_idx["pro_path"]))
    dates_a = df_a["event_date"].dt.strftime("%Y-%m-%d").tolist()
    paths_a = [sp_lookup.get(k) for k in zip(df_a["massif"].tolist(), df_a["sim_elev"].astype(int).tolist(), df_a["sim_aspect"].tolist(), dates_a)]
    X_nat_a = extract_native_stability_matrix(paths_a, dates_a, max_workers=8)
    X_kin_a = extract_surface_kinematics_matrix(paths_a, dates_a, max_workers=8)
    print(f"  Features ready: nat finite={100*np.isfinite(X_nat_a).mean():.1f}%, kin finite={100*np.isfinite(X_kin_a).mean():.1f}%, weac finite={100*np.isfinite(X_weac_a).mean():.1f}%", flush=True)

    d_a = df_a["bera_danger_at_site"].fillna(df_a["bera_risque_maxi"]).fillna(2).to_numpy(dtype=np.float32)
    rm_a = df_a["bera_risque_maxi"].fillna(df_a["bera_danger_at_site"]).fillna(2).to_numpy(dtype=np.float32)
    ic_a = df_a["bera_in_critical_aspect"].fillna(False).to_numpy(dtype=np.float32)
    X_b5_a = np.column_stack([d_a, ic_a, d_a * ic_a, rm_a, rm_a - d_a]).astype(np.float32)

    X_hyb_a = np.hstack([X_snow_a, feats_a["X_tw"], X_phys_a, X_nat_a, X_kin_a, X_weac_a]).astype(np.float32)
    X_full_a = np.hstack([X_hyb_a, X_b5_a]).astype(np.float32)
    X_hyb_b, X_full_b = X_hyb_a[keep_b], X_full_a[keep_b]

    sw_a = _slope_exposure_weights(y_a, feats_a["slopes"])
    sw_b = _slope_exposure_weights(y_b, feats_b["slopes"])

    splits_1a = list(leave_one_season_out(df_a["season"].astype(str).to_numpy()))
    splits_1b = list(leave_one_season_out(df_b["season"].astype(str).to_numpy()))
    splits_2a = list(make_geographic_cluster_splits(df_b))
    splits_2b = list(make_range_splits(df_b))

    def _cv(X, y, sw, splits, make_fn):
        oof = np.zeros(len(y), dtype=np.float64)
        for _, tr, te in splits:
            oof[te] = make_fn().fit(X[tr], y[tr], sample_weight=sw[tr]).predict_proba(X[te])[:, 1]
        return oof

    oof_1a_0 = _cv(X_hyb_a, y_a, sw_a, splits_1a, _make_v3_gbdt_0pct)
    oof_1a_b = _cv(X_full_a, y_a, sw_a, splits_1a, _make_v3_gbdt_bra)
    oof_1b_0 = _cv(X_hyb_b, y_b, sw_b, splits_1b, _make_v3_gbdt_0pct)
    oof_1b_b = _cv(X_full_b, y_b, sw_b, splits_1b, _make_v3_gbdt_bra)
    oof_2a_0 = _cv(X_hyb_b, y_b, sw_b, splits_2a, _make_v3_gbdt_0pct)
    oof_2a_b = _cv(X_full_b, y_b, sw_b, splits_2a, _make_v3_gbdt_bra)
    oof_2b_0 = _cv(X_hyb_b, y_b, sw_b, splits_2b, _make_v3_gbdt_0pct)
    oof_2b_b = _cv(X_full_b, y_b, sw_b, splits_2b, _make_v3_gbdt_bra)

    # BERA baseline on Task B 2a spatial
    oof_b1_2a = np.zeros(len(y_b), dtype=np.float64)
    for _, tr, te in splits_2a:
        sc1 = StandardScaler().fit(feats_b["X_bera"][tr])
        oof_b1_2a[te] = _make_logreg(alpha=1.0).fit(sc1.transform(feats_b["X_bera"][tr]), y_b[tr]).predict_proba(sc1.transform(feats_b["X_bera"][te]))[:, 1]

    print(
        f"\n  [C2C GBDT 0% BRA] 1a={roc_auc_score(y_a, oof_1a_0):.4f} | 1b={roc_auc_score(y_b, oof_1b_0):.4f} | "
        f"2a={roc_auc_score(y_b, oof_2a_0):.4f} | 2b={roc_auc_score(y_b, oof_2b_0):.4f} | "
        f"1b FoM80={100*compute_pareto_frontier(y_b, oof_1b_0).fom_at_apr_80:.1f}%",
        flush=True,
    )
    print(
        f"  [C2C GBDT +BRA  ] 1a={roc_auc_score(y_a, oof_1a_b):.4f} | 1b={roc_auc_score(y_b, oof_1b_b):.4f} | "
        f"2a={roc_auc_score(y_b, oof_2a_b):.4f} | 2b={roc_auc_score(y_b, oof_2b_b):.4f} | "
        f"1b FoM80={100*compute_pareto_frontier(y_b, oof_1b_b).fom_at_apr_80:.1f}%",
        flush=True,
    )

    # Strictly nested spatial Platt calibration (maps weighted GBDT output cleanly back to true C2C base rate!)
    nested_b9 = np.zeros(len(y_b), dtype=np.float64)
    nested_b8 = np.zeros(len(y_b), dtype=np.float64)
    for _, tr, te in splits_2a:
        nested_b8[te] = PlattCalibrator.fit(oof_2a_0[tr], y_b[tr]).predict(oof_2a_0[te])
        nested_b9[te] = PlattCalibrator.fit(oof_2a_b[tr], y_b[tr]).predict(oof_2a_b[te])
    diag_cal_b9 = calibration_diagnostics(y_b, nested_b9, n_bins=5)
    diag_cal_b8 = calibration_diagnostics(y_b, nested_b8, n_bins=5)
    print(f"  [Calib nested 2a] v3 ECE={diag_cal_b9['ece']:.5f}, Brier={diag_cal_b9['brier']:.5f}, mean_pred={diag_cal_b9['mean_pred']:.4f} vs obs={diag_cal_b9['mean_obs']:.4f}", flush=True)

    # Optional independent Skitour validation (if cached)
    st_report = None
    st_pq = PROC_DIR / "skitour_aligned_dry_cache.parquet"
    st_npz = PROC_DIR / "skitour_aligned_dry_feats.npz"
    if st_pq.exists() and st_npz.exists():
        print("\n  Running independent Skitour.fr validation...", flush=True)
        df_st = pd.read_parquet(st_pq)
        sz = np.load(st_npz)
        pos_s = df_st["avalanche_signs"].str.contains("accidental_avalanche|danger_sign", na=False).to_numpy()
        neg_s = df_st["has_no_avalanche_sign"].fillna(False).to_numpy()
        mask_s = (pos_s | neg_s) & (~df_st["is_c2c_same_day_site"].fillna(False).to_numpy())
        y_s = pos_s[mask_s].astype(int)
        df_sb = df_st.loc[mask_s].reset_index(drop=True)
        fs = _prepare_feature_arrays(df_sb)
        dates_s = df_sb["event_date"].dt.strftime("%Y-%m-%d").tolist()
        paths_s = [sp_lookup.get(k) for k in zip(df_sb["massif"].tolist(), df_sb["sim_elev"].astype(int).tolist(), df_sb["sim_aspect"].tolist(), dates_s)]
        X_kin_s = extract_surface_kinematics_matrix(paths_s, dates_s, max_workers=8)
        arch = SnowpackArchive(SNOWPACK_FR_DIR)
        pcache = {}
        profs_s = []
        for _, r in df_sb.iterrows():
            k = (r["massif"], int(r["sim_elev"]), r["sim_aspect"], r["event_date"].strftime("%Y-%m-%d"))
            if k not in pcache:
                pcache[k] = arch.get_profile(*k)
            profs_s.append(pcache[k])
        X_weac_s = compute_weac_mixed_mode_features(profs_s, fs["slopes"])
        X_hyb_s = np.hstack([sz["Xhyb"][mask_s], X_kin_s, X_weac_s]).astype(np.float32)
        X_full_s = np.hstack([X_hyb_s, sz["Xb9"][mask_s, -5:]]).astype(np.float32)

        sc_c = df_b["season"].astype(str).to_numpy()
        sc_s = df_sb["season"].astype(str).to_numpy()
        common = sorted(set(sc_c) & set(sc_s))
        oof_s_0, oof_s_b = np.full(len(y_s), np.nan), np.full(len(y_s), np.nan)
        for s in common:
            tc, es = sc_c != s, sc_s == s
            if es.sum() > 0:
                oof_s_0[es] = _make_v3_gbdt_0pct().fit(X_hyb_b[tc], y_b[tc], sample_weight=sw_b[tc]).predict_proba(X_hyb_s[es])[:, 1]
                oof_s_b[es] = _make_v3_gbdt_bra().fit(X_full_b[tc], y_b[tc], sample_weight=sw_b[tc]).predict_proba(X_full_s[es])[:, 1]
        ok = np.isfinite(oof_s_b)
        m_full_0 = _make_v3_gbdt_0pct().fit(X_hyb_b, y_b, sample_weight=sw_b)
        m_full_b = _make_v3_gbdt_bra().fit(X_full_b, y_b, sample_weight=sw_b)
        zs_0 = m_full_0.predict_proba(X_hyb_s)[:, 1]
        zs_b = m_full_b.predict_proba(X_full_s)[:, 1]
        st_report = {
            "n_indep": int(len(y_s)),
            "n_pos": int(y_s.sum()),
            "zs_0pct_auc": round(float(roc_auc_score(y_s, zs_0)), 4),
            "zs_bra_auc": round(float(roc_auc_score(y_s, zs_b)), 4),
            "loso_0pct_auc": round(float(roc_auc_score(y_s[ok], oof_s_0[ok])), 4),
            "loso_bra_auc": round(float(roc_auc_score(y_s[ok], oof_s_b[ok])), 4),
            "loso_bra_fom80": round(float(compute_pareto_frontier(y_s[ok], oof_s_b[ok]).fom_at_apr_80), 4),
            "zs_bra_fom80": round(float(compute_pareto_frontier(y_s, zs_b).fom_at_apr_80), 4),
        }
        print(
            f"  [Skitour indep] n={len(y_s)} | ZS 0%={st_report['zs_0pct_auc']:.4f}, +BRA={st_report['zs_bra_auc']:.4f} "
            f"(FoM80={100*st_report['zs_bra_fom80']:.1f}%) | LOSO 0%={st_report['loso_0pct_auc']:.4f}, +BRA={st_report['loso_bra_auc']:.4f} "
            f"(FoM80={100*st_report['loso_bra_fom80']:.1f}%)",
            flush=True,
        )

    # Train final differentiable PyTorch core (all C2C Task B, 35 epochs, n_quadrature=5) + final GBDTs
    print("\n  Training final PyTorch v3 physics core + GBDT bundle on all C2C Task B...", flush=True)
    torch.set_num_threads(4)
    all_idx = np.arange(len(y_b))
    phys_model, sc_tw = _train_physics_core(profs_b, feats_b, y_b, all_idx, te_idx=None, epochs=35, seed=42)
    b8_gbdt = _make_v3_gbdt_0pct().fit(X_hyb_b, y_b, sample_weight=sw_b)
    b9_gbdt = _make_v3_gbdt_bra().fit(X_full_b, y_b, sample_weight=sw_b)
    b1_sc = StandardScaler().fit(feats_b["X_bera"])
    b1_lr = _make_logreg(alpha=1.0).fit(b1_sc.transform(feats_b["X_bera"]), y_b)
    b8_cal = PlattCalibrator.fit(oof_2a_0, y_b)
    b9_cal = PlattCalibrator.fit(oof_2a_b, y_b)

    report = {
        "version": "NivoDiff v3",
        "n_eval": int(len(y_b)),
        "n_massifs": int(df_b["massif"].nunique()),
        "base_rate": round(float(y_b.mean()), 4),
        "c2c_metrics": {
            "exp1a_0pct_auc": round(float(roc_auc_score(y_a, oof_1a_0)), 4),
            "exp1a_bra_auc": round(float(roc_auc_score(y_a, oof_1a_b)), 4),
            "exp1b_0pct_auc": round(float(roc_auc_score(y_b, oof_1b_0)), 4),
            "exp1b_bra_auc": round(float(roc_auc_score(y_b, oof_1b_b)), 4),
            "exp1b_bra_fom80": round(float(compute_pareto_frontier(y_b, oof_1b_b).fom_at_apr_80), 4),
            "exp2a_0pct_auc": round(float(roc_auc_score(y_b, oof_2a_0)), 4),
            "exp2a_bra_auc": round(float(roc_auc_score(y_b, oof_2a_b)), 4),
            "exp2b_0pct_auc": round(float(roc_auc_score(y_b, oof_2b_0)), 4),
            "exp2b_bra_auc": round(float(roc_auc_score(y_b, oof_2b_b)), 4),
        },
        "calibration_nested_2a_bra": diag_cal_b9,
        "calibration_nested_2a_0pct": diag_cal_b8,
        "skitour_independent": st_report,
    }
    REPORT_V3_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    torch.save(
        {
            "version": "v3",
            "model_state": phys_model.state_dict(),
            "terrain_dim": int(feats_b["X_tw"].shape[1]),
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
            "n_train": int(len(y_b)),
            "n_pos": int(y_b.sum()),
            "n_massifs": int(df_b["massif"].nunique()),
        },
        CKPT_V3_PATH,
    )
    print(f"\n  Saved v3 checkpoint -> {CKPT_V3_PATH}", flush=True)
    print(f"  Saved v3 report     -> {REPORT_V3_PATH} (total {time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
