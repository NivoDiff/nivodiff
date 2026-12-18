"""Train and save the 9-winter x 6-massif calibrated NivoDiff v4 + Hybrid (B4, B8, B9) live bundle."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from nivodiff.data.snowpack_io import collate_profiles
from nivodiff.eval.calibration import PlattCalibrator, calibration_diagnostics
from nivodiff.models.fracture_net import DiffFractureSlabModel
from nivodiff.models.hybrid import compute_analytical_fracture_features
from scripts.run_study_benchmark_9y import _prepare_feature_arrays, build_aligned_9y_dataset, train_nivodiff_split

ROOT = Path(__file__).resolve().parents[1]
CKPT_PATH = ROOT / "data" / "processed" / "nivodiff_9y_calibrated.pt"
CALIB_REPORT_PATH = ROOT / "data" / "processed" / "empirical_calibration_report.json"


def _make_b1_logreg() -> LogisticRegression:
    try:
        return LogisticRegression(class_weight="balanced", alpha=1.0, max_iter=500)
    except TypeError:
        return LogisticRegression(class_weight="balanced", C=1.0, max_iter=500)


def main() -> None:
    torch.manual_seed(42)
    print("Loading 9-winter x 6-massif dry-snow dataset...", flush=True)
    df_dry, profs_dry, X_snow_dry = build_aligned_9y_dataset(dry_only=True)

    # Train on Task B (direct skier triggers & whumpfs vs explicit 'no') for crisp human-trigger calibration
    strict_pos = df_dry["avalanche_signs"].str.contains("accidental_avalanche|danger_sign", na=False)
    strict_neg = df_dry["has_no_avalanche_sign"].fillna(False)
    keep = (strict_pos | strict_neg).to_numpy()
    df_b = df_dry.loc[keep].reset_index(drop=True)
    profs_b = [profs_dry[i] for i in np.flatnonzero(keep)]
    X_snow_b = X_snow_dry[keep]
    y = strict_pos.loc[keep].astype(int).to_numpy()
    massifs = df_b["massif"].to_numpy()

    feats = _prepare_feature_arrays(df_b)

    # 1. Leak-free analytical B3 fracture features (0 learned parameters)
    print("Computing zero-parameter B3 fracture diagnostics...", flush=True)
    _, X_phys_b3 = compute_analytical_fracture_features(
        profiles=profs_b,
        slopes=feats["slopes"],
        wind_drift_raw=feats["wind_drift_raw"],
        lee=feats["lee"],
        sx=feats["sx"],
        snow72_raw=feats["snow72_raw"],
    )
    X_hybrid = np.hstack([X_snow_b, feats["X_tw"], X_phys_b3]).astype(np.float32)

    # 2. 6-Massif Leave-One-Massif-Out OOF predictions to calibrate B8 & B9 without overfitting
    print("Computing 6-massif LOMO out-of-fold scores for strict empirical probability calibration...", flush=True)
    unique_massifs = sorted(np.unique(massifs))

    def _oof_fold(m_name: str):
        torch.set_num_threads(1)
        tr = np.flatnonzero(massifs != m_name)
        te = np.flatnonzero(massifs == m_name)
        p_b4_te, _ = train_nivodiff_split(profs_b, feats, y, tr, te, epochs=45)
        sc1 = StandardScaler()
        clf1 = _make_b1_logreg().fit(sc1.fit_transform(feats["X_bera"][tr]), y[tr])
        p_b1_te = clf1.predict_proba(sc1.transform(feats["X_bera"][te]))[:, 1]
        clf8 = HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=110, min_samples_leaf=25, l2_regularization=3.0, random_state=42
        ).fit(X_hybrid[tr], y[tr])
        p_gbdt_te = clf8.predict_proba(X_hybrid[te])[:, 1]
        return m_name, te, p_b1_te, p_b4_te, p_gbdt_te

    oof_b1 = np.zeros(len(y), dtype=np.float64)
    oof_b4 = np.zeros(len(y), dtype=np.float64)
    oof_b8 = np.zeros(len(y), dtype=np.float64)
    oof_b9 = np.zeros(len(y), dtype=np.float64)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for _, te, p1, p4, pg in pool.map(_oof_fold, unique_massifs):
            oof_b1[te] = p1
            oof_b4[te] = p4
            oof_b8[te] = 0.30 * p4 + 0.70 * pg
            oof_b9[te] = 0.50 * p1 + 0.50 * oof_b8[te]

    # Strictly nested LOMO evaluation of empirical calibration (fit Platt on 5 massifs -> evaluate on 6th)
    nested_b8_emp = np.zeros(len(y), dtype=np.float64)
    nested_b9_emp = np.zeros(len(y), dtype=np.float64)
    nested_b1_emp = np.zeros(len(y), dtype=np.float64)
    for m_name in unique_massifs:
        tr = np.flatnonzero(massifs != m_name)
        te = np.flatnonzero(massifs == m_name)
        nested_b1_emp[te] = PlattCalibrator.fit(oof_b1[tr], y[tr]).predict(oof_b1[te])
        nested_b8_emp[te] = PlattCalibrator.fit(oof_b8[tr], y[tr]).predict(oof_b8[te])
        nested_b9_emp[te] = PlattCalibrator.fit(oof_b9[tr], y[tr]).predict(oof_b9[te])

    diag_raw_b9 = calibration_diagnostics(y, oof_b9, n_bins=5)
    diag_cal_b9 = calibration_diagnostics(y, nested_b9_emp, n_bins=5)
    diag_cal_b8 = calibration_diagnostics(y, nested_b8_emp, n_bins=5)
    diag_cal_b1 = calibration_diagnostics(y, nested_b1_emp, n_bins=5)

    print(
        f"  B9 raw -> calibrated (nested LOMO): Brier {diag_raw_b9['brier']:.4f} -> {diag_cal_b9['brier']:.4f} | "
        f"ECE {diag_raw_b9['ece']:.4f} -> {diag_cal_b9['ece']:.4f} | mean pred {100*diag_cal_b9['mean_pred']:.1f}% vs obs {100*diag_cal_b9['mean_obs']:.1f}%",
        flush=True,
    )
    print("  B9 Nested-OOF 5-bin Reliability (Predicted % vs Observed %):", flush=True)
    for b_row in diag_cal_b9["bins"]:
        print(
            f"    Bin {b_row['bin']} (n={b_row['n']:3d}): Pred={100*b_row['pred_mean']:5.1f}% | Obs={100*b_row['obs_rate']:5.1f}% "
            f"[{100*b_row['pred_min']:4.1f}%..{100*b_row['pred_max']:4.1f}%]",
            flush=True,
        )

    # Fit final Platt calibrators on all 6-massif OOF scores (zero in-sample overfitting!)
    b8_calibrator = PlattCalibrator.fit(oof_b8, y)
    b9_calibrator = PlattCalibrator.fit(oof_b9, y)

    # 3. Train final production B4, B8_gbdt, and B1_logreg on all 9 winters x 6 massifs
    print("Training final production B4 + B8 + B9 models on all 9 winters x 6 massifs...", flush=True)
    sc_tw = StandardScaler()
    tw_scaled = sc_tw.fit_transform(feats["X_tw"]).astype(np.float32)

    batch = collate_profiles(profs_b)
    slopes = torch.tensor(feats["slopes"], dtype=torch.float32)
    terrain_t = torch.tensor(tw_scaled, dtype=torch.float32)
    wind_w = torch.tensor(feats["wind_drift_raw"], dtype=torch.float32)
    snow72_t = torch.tensor(feats["snow72_raw"], dtype=torch.float32)
    lee_t = torch.tensor(feats["lee"], dtype=torch.float32)
    sx_t = torch.tensor(feats["sx"], dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.float32)

    pos_rate = float(np.clip(y.mean(), 0.02, 0.98))
    weights = torch.where(y_t > 0.5, torch.tensor(0.5 / pos_rate), torch.tensor(0.5 / (1.0 - pos_rate)))

    model = DiffFractureSlabModel(
        terrain_dim=tw_scaled.shape[1],
        n_quadrature=5,
        base_sigma=0.25,
        learnable_constitutive=True,
        learn_terrain_variability=True,
        use_wind_slab=True,
        use_overburden_sintering=True,
        hidden_dim=24,
        max_abs_log_delta=1.2,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-2, weight_decay=1e-3)
    epochs = 60
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n = len(y)
    bsz = 512
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n)
        ep_loss = 0.0
        for s0 in range(0, n, bsz):
            idx_m = perm[s0 : s0 + bsz]
            sub_mask = batch.mask[idx_m]
            n_max_sub = int(sub_mask.sum(dim=-1).max().item())
            sub_b = type(batch)(
                thickness=batch.thickness[idx_m, :n_max_sub],
                density=batch.density[idx_m, :n_max_sub],
                temperature=batch.temperature[idx_m, :n_max_sub],
                grain_size=batch.grain_size[idx_m, :n_max_sub],
                grain_type=batch.grain_type[idx_m, :n_max_sub],
                lwc=batch.lwc[idx_m, :n_max_sub],
                mask=sub_mask[:, :n_max_sub],
            )
            opt.zero_grad()
            pred = model(
                sub_b,
                slopes[idx_m],
                terrain_features=terrain_t[idx_m],
                wind_drift_raw=wind_w[idx_m],
                lee_alignment=lee_t[idx_m],
                winstral_sx_deg=sx_t[idx_m],
                snow72_raw=snow72_t[idx_m],
            )
            losses = model.compute_loss(pred, y_t[idx_m], sub_b.mask, sample_weights=weights[idx_m], lambda_physics=0.08)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()
            ep_loss += float(losses["loss"].item()) * len(idx_m)
        scheduler.step()
        if (ep + 1) % 20 == 0:
            print(f"  Epoch {ep+1:2d}/{epochs} | loss={ep_loss/n:.4f}", flush=True)

    b8_gbdt = HistGradientBoostingClassifier(
        max_depth=3,
        learning_rate=0.05,
        max_iter=110,
        min_samples_leaf=25,
        l2_regularization=3.0,
        random_state=42,
    ).fit(X_hybrid, y)

    b1_scaler = StandardScaler()
    b1_logreg = _make_b1_logreg().fit(b1_scaler.fit_transform(feats["X_bera"]), y)

    calib_report = {
        "n_eval": int(len(y)),
        "base_rate": round(float(y.mean()), 4),
        "b9_raw_oof": diag_raw_b9,
        "b9_calibrated_nested_oof": diag_cal_b9,
        "b8_calibrated_nested_oof": diag_cal_b8,
        "b1_calibrated_nested_oof": diag_cal_b1,
        "b8_platt": b8_calibrator.to_dict(),
        "b9_platt": b9_calibrator.to_dict(),
    }
    CALIB_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    CALIB_REPORT_PATH.write_text(json.dumps(calib_report, indent=2), encoding="utf-8")

    CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "terrain_dim": int(tw_scaled.shape[1]),
            "scaler_mean": sc_tw.mean_.tolist(),
            "scaler_scale": sc_tw.scale_.tolist(),
            "b8_gbdt": b8_gbdt,
            "b1_scaler": b1_scaler,
            "b1_logreg": b1_logreg,
            "b8_calibrator": b8_calibrator.to_dict(),
            "b9_calibrator": b9_calibrator.to_dict(),
            "b8_weight_b4": 0.30,
            "b9_weight_bera": 0.50,
            "n_train": int(n),
            "n_pos": int(y.sum()),
        },
        CKPT_PATH,
    )
    print(f"Saved calibrated NivoDiff v4 + B8/B9 empirical bundle to {CKPT_PATH}")


if __name__ == "__main__":
    main()
