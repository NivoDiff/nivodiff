"""Publication-grade 9-winter (2016-2025) x 6-massif French Alps & Pyrenees benchmark.

Evaluates NivoDiff v3 (differentiable fracture mechanics + overburden sintering +
directional wind-slab + IGN RGE ALTI Winstral Sx + Gauss-Hermite thin spots) across:
  1. 9-fold Leave-One-Season-Out CV (2016-2017 .. 2024-2025) on:
     - Task A: Field instability signs (dry snow)
     - Task B: Direct skier triggers & whumpfs/cracking (dry snow)
  2. Stratified 1,000-sample bootstrap 95% confidence intervals & paired delta-AUROC p-values
     comparing NivoDiff & BERA+NivoDiff against official Météo-France BERA.
  3. Strict spatial generalization:
     - Zero-shot Alps -> Pyrenees transfer (train on 5 Alpine massifs, test on Haute-Bigorre)
     - 6-fold Leave-One-Massif-Out CV across all 6 massifs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from nivodiff.data.massifs import ASPECT_TO_DEG, ASPECTS_8
from nivodiff.data.snowpack_io import GRAIN_TYPES, SnowProfile, collate_profiles
from nivodiff.data.snowpack_runner import SnowpackArchive
from nivodiff.data.terrain import compute_lee_alignment, compute_winstral_sx
from nivodiff.eval.pareto import compute_pareto_frontier, leave_one_season_out
from nivodiff.models.fracture_net import DiffFractureSlabModel

ROOT = Path(__file__).resolve().parents[1]
OUTINGS_9Y_PATH = ROOT / "data" / "processed" / "c2c_outings_study_2016_2025.parquet"
SNOWPACK_9Y_DIR = ROOT / "data" / "processed" / "snowpack_9y"
METEO_9Y_DIR = ROOT / "data" / "raw" / "meteo_9y"
RESULTS_PATH = ROOT / "data" / "processed" / "study_benchmark_9y_results.json"

ASPECT_TO_4: Dict[str, str] = {
    "N": "N",
    "NE": "N",
    "NW": "N",
    "E": "E",
    "SE": "S",
    "S": "S",
    "SW": "S",
    "W": "W",
}


def _make_logreg(alpha: float = 1.0) -> LogisticRegression:
    try:
        return LogisticRegression(class_weight="balanced", alpha=alpha, max_iter=500)
    except TypeError:
        return LogisticRegression(class_weight="balanced", C=1.0 / alpha, max_iter=500)


def load_meteo_daily_features(meteo_dir: Path = METEO_9Y_DIR) -> pd.DataFrame:
    """Aggregate hourly ERA5-Land JSON files into daily 72h snow, wind speed, and U^3 wind direction."""
    rows: List[pd.DataFrame] = []
    for p in sorted(meteo_dir.glob("*.json")):
        tokens = p.stem.split("_")
        elev_idx = next(i for i, tok in enumerate(tokens) if tok.endswith("m") and tok[:-1].isdigit())
        massif = "_".join(tokens[:elev_idx])
        elev = int(tokens[elev_idx][:-1])

        raw = json.loads(p.read_text(encoding="utf-8"))
        h = raw["hourly"]
        ta = np.asarray(h["temperature_2m"], dtype=np.float32)
        precip = np.asarray(h["precipitation"], dtype=np.float32)
        vw = np.asarray(h["wind_speed_10m"], dtype=np.float32)
        dw = np.asarray(h["wind_direction_10m"], dtype=np.float32)

        w_flux = np.power(np.clip(vw, 0.0, None), 3.0)
        dw_rad = np.deg2rad(dw)
        df_h = pd.DataFrame(
            {
                "time": pd.to_datetime(h["time"]),
                "ta": ta,
                "precip": precip,
                "snow_mm": np.where(ta <= 1.0, precip, 0.0),
                "vw": vw,
                "ux_flux": w_flux * np.sin(dw_rad),
                "uy_flux": w_flux * np.cos(dw_rad),
            }
        )
        df_h["date"] = df_h["time"].dt.normalize()
        daily = (
            df_h.groupby("date", as_index=False)
            .agg(
                ta24_mean=("ta", "mean"),
                ta24_max=("ta", "max"),
                snow24_mm=("snow_mm", "sum"),
                precip24_mm=("precip", "sum"),
                vw24_mean=("vw", "mean"),
                vw24_max=("vw", "max"),
                ux_day=("ux_flux", "sum"),
                uy_day=("uy_flux", "sum"),
            )
            .sort_values("date")
        )
        daily["snow72_mm"] = daily["snow24_mm"].rolling(3, min_periods=1).sum()
        daily["snow7d_mm"] = daily["snow24_mm"].rolling(7, min_periods=1).sum()
        daily["vw72_max"] = daily["vw24_max"].rolling(3, min_periods=1).max()
        daily["vw72_mean"] = daily["vw24_mean"].rolling(3, min_periods=1).mean()
        daily["wind_drift_idx"] = daily["snow72_mm"] * daily["vw72_mean"] / 10.0

        ux72 = daily["ux_day"].rolling(3, min_periods=1).sum()
        uy72 = daily["uy_day"].rolling(3, min_periods=1).sum()
        daily["wind72_dir_from_deg"] = (np.degrees(np.arctan2(ux72, uy72)) + 360.0) % 360.0
        daily["massif"] = massif
        daily["sim_elev"] = elev
        rows.append(daily)

    return pd.concat(rows, ignore_index=True)


def extract_snowpack_summary_features(prof: SnowProfile) -> np.ndarray:
    h = prof.thickness
    rho = prof.density
    gt = prof.grain_type
    lwc = prof.lwc
    total_h = float(h.sum())
    mean_rho = float(np.sum(h * rho) / max(total_h, 1e-3))
    max_rho = float(np.max(rho))
    mean_lwc = float(np.sum(h * lwc) / max(total_h, 1e-3))
    max_lwc = float(np.max(lwc))

    cum_top = np.cumsum(h) - h
    pwl_mask = np.isin(gt, [3, 4, 5]) & (cum_top >= 0.10)
    has_buried_pwl = float(np.any(pwl_mask))
    pwl_depth = float(cum_top[pwl_mask][0]) if np.any(pwl_mask) else 2.5
    pwl_frac = float(h[np.isin(gt, [3, 4, 5])].sum() / max(total_h, 1e-3))
    new_snow_h = float(h[np.isin(gt, [0, 1])].sum())
    top_mask = cum_top < 0.50
    top50_rho = float(np.sum(h[top_mask] * rho[top_mask]) / max(h[top_mask].sum(), 1e-3)) if np.any(top_mask) else mean_rho

    return np.array(
        [total_h, mean_rho, max_rho, top50_rho, mean_lwc, max_lwc, has_buried_pwl, pwl_depth, pwl_frac, new_snow_h],
        dtype=np.float32,
    )


def build_aligned_9y_dataset(dry_only: bool = True) -> Tuple[pd.DataFrame, List[SnowProfile], np.ndarray]:
    df = pd.read_parquet(OUTINGS_9Y_PATH)
    df = df[df["avalanche_signs"].notna() & df["bera_matched"]].copy()
    df["event_date"] = pd.to_datetime(df["date_start"]).dt.normalize()

    site_elev = df["elevation_max"].fillna(df["dem_elevation_m"]).fillna(2300.0)
    df["sim_elev"] = np.where(site_elev < 2300.0, 2100, 2500)

    asp_raw = df["primary_orientation"].fillna(df["dem_aspect_8"]).fillna("N").str.upper()
    df["sim_aspect"] = asp_raw.map(lambda a: ASPECT_TO_4.get(a, "N"))
    route_az = df["primary_orientation"].str.upper().map(ASPECT_TO_DEG)
    df["eff_aspect_deg"] = route_az.fillna(df["dem_aspect_deg"]).fillna(0.0)

    meteo_df = load_meteo_daily_features(METEO_9Y_DIR)
    df = df.merge(meteo_df, left_on=["massif", "sim_elev", "event_date"], right_on=["massif", "sim_elev", "date"], how="left")

    h_cols = [f"horizon_{a}" for a in ASPECTS_8]
    h_mat = df[h_cols].to_numpy(dtype=np.float64)
    w_dir = df["wind72_dir_from_deg"].fillna(270.0).to_numpy(dtype=np.float64)
    asp_deg = df["eff_aspect_deg"].to_numpy(dtype=np.float64)

    sx_vals = np.array([compute_winstral_sx(h_mat[i], w_dir[i]) for i in range(len(df))], dtype=np.float32)
    lee_vals = np.array([compute_lee_alignment(asp_deg[i], w_dir[i]) for i in range(len(df))], dtype=np.float32)
    df["winstral_sx_deg"] = sx_vals
    df["lee_alignment"] = lee_vals

    archive = SnowpackArchive(SNOWPACK_9Y_DIR)
    profiles: List[SnowProfile] = []
    snow_summaries: List[np.ndarray] = []
    keep_rows: List[int] = []

    for idx, row in df.iterrows():
        d_str = row["event_date"].strftime("%Y-%m-%d")
        prof = archive.get_profile(row["massif"], int(row["sim_elev"]), row["sim_aspect"], d_str)
        if prof is None or prof.num_layers < 2 or prof.total_depth < 0.15:
            continue
        mean_lwc = float(np.sum(prof.thickness * prof.lwc) / max(prof.total_depth, 1e-3))
        if dry_only:
            sat1 = row.get("bera_sat_1")
            if pd.notna(sat1) and int(sat1) == 4:
                continue
            if mean_lwc > 0.015:
                continue
        profiles.append(prof)
        snow_summaries.append(extract_snowpack_summary_features(prof))
        keep_rows.append(idx)

    df_aligned = df.loc[keep_rows].reset_index(drop=True)
    return df_aligned, profiles, np.vstack(snow_summaries)


def _prepare_feature_arrays(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    danger = df["bera_danger_at_site"].fillna(df["bera_risque_maxi"]).fillna(2).to_numpy(dtype=np.int64)
    in_crit = df["bera_in_critical_aspect"].fillna(False).to_numpy(dtype=np.float32)
    X_bera = np.column_stack([danger.astype(np.float32), in_crit, danger.astype(np.float32) * in_crit])

    X_dem = np.column_stack(
        [
            df["dem_slope_deg"].fillna(28.0).to_numpy(dtype=np.float32),
            df["dem_curvature"].fillna(0.0).to_numpy(dtype=np.float32),
            df["dem_tpi_m"].fillna(0.0).to_numpy(dtype=np.float32),
            df["dem_tri_m"].fillna(25.0).to_numpy(dtype=np.float32),
            df["elevation_max"].fillna(2300.0).to_numpy(dtype=np.float32),
            np.cos(np.deg2rad(df["eff_aspect_deg"].to_numpy(dtype=np.float32))),
            np.sin(np.deg2rad(df["eff_aspect_deg"].to_numpy(dtype=np.float32))),
        ]
    )
    lee_arr = df["lee_alignment"].fillna(0.0).to_numpy(dtype=np.float32)
    sx_arr = df["winstral_sx_deg"].fillna(0.0).to_numpy(dtype=np.float32)
    wind_drift_raw = np.clip(df["wind_drift_idx"].fillna(0.0).to_numpy(dtype=np.float32), 0.0, None)
    snow72_raw = np.clip(df["snow72_mm"].fillna(0.0).to_numpy(dtype=np.float32), 0.0, None)

    X_wind = np.column_stack(
        [
            df["snow24_mm"].fillna(0.0).to_numpy(dtype=np.float32),
            snow72_raw,
            df["vw72_max"].fillna(5.0).to_numpy(dtype=np.float32),
            wind_drift_raw,
            df["ta24_mean"].fillna(-5.0).to_numpy(dtype=np.float32),
            lee_arr,
            sx_arr,
            wind_drift_raw * np.maximum(lee_arr, 0.0),
        ]
    )
    X_tw = np.hstack([X_dem, X_wind])
    eff_slopes = np.clip(0.5 * 38.0 + 0.5 * df["dem_slope_deg"].fillna(35.0).to_numpy(dtype=np.float32), 32.0, 42.0)

    return {
        "danger": danger,
        "X_bera": X_bera,
        "X_dem": X_dem,
        "X_tw": X_tw,
        "wind_drift_raw": wind_drift_raw,
        "snow72_raw": snow72_raw,
        "lee": lee_arr,
        "sx": sx_arr,
        "slopes": eff_slopes,
    }


def extract_fracture_diagnostics(pred, batch) -> np.ndarray:
    """Extract interpretable slope-scale fracture-mechanics features from a NivoDiff forward pass."""
    trig = pred.trigger
    wind = pred.wind_slab
    bsz = trig.p_slab.shape[0]
    row_idx = torch.arange(bsz, device=trig.p_slab.device)
    dom = trig.dominant_layer_idx

    # Depth of dominant weak layer
    h_masked = batch.thickness * batch.mask.to(batch.thickness.dtype)
    z_top = torch.cumsum(h_masked, dim=-1) - h_masked
    wl_depth = z_top[row_idx, dom]

    p_init_thin_dom = trig.p_init_layer[row_idx, dom]
    p_init_amb_dom = trig.p_init_mean_depth[row_idx, dom]
    thin_spot_gap = p_init_thin_dom - p_init_amb_dom
    p_prop_dom = trig.p_prop_layer[row_idx, dom]
    log_ssk_dom = torch.log(torch.clamp(trig.skier_stability_mean[row_idx, dom], min=1.0e-3))
    log_ac_dom = torch.log(torch.clamp(trig.critical_crack_length[row_idx, dom], min=1.0e-3))

    # Minimum S_sk and minimum a_c across all valid weak layers
    valid = batch.mask.clone()
    valid[:, 0] = False
    ssk_inf = trig.skier_stability_mean.masked_fill(~valid, 1.0e3)
    ac_inf = trig.critical_crack_length.masked_fill(~valid, 1.0e2)
    log_ssk_min = torch.log(torch.clamp(ssk_inf.min(dim=-1).values, min=1.0e-3))
    log_ac_min = torch.log(torch.clamp(ac_inf.min(dim=-1).values, min=1.0e-3))
    max_p_prop = trig.p_prop_layer.max(dim=-1).values

    feats = torch.stack(
        [
            trig.p_slab,
            trig.p_skier_slab,
            trig.p_natural_slab,
            p_init_thin_dom,
            p_init_amb_dom,
            thin_spot_gap,
            p_prop_dom,
            max_p_prop,
            log_ssk_dom,
            log_ssk_min,
            log_ac_dom,
            log_ac_min,
            wl_depth,
            wind.lee_factor,
            wind.mean_surface_delta_rho,
            wind.surface_load_multiplier,
        ],
        dim=-1,
    )
    return feats.detach().cpu().numpy().astype(np.float32)


def train_nivodiff_split(
    profiles: List[SnowProfile],
    feats: Dict[str, np.ndarray],
    y: np.ndarray,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    epochs: int = 55,
    lr: float = 1.5e-2,
    lambda_physics: float = 0.08,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Train NivoDiff v4 on tr_idx with dynamic-trimmed mini-batches and evaluate on te_idx."""
    torch.manual_seed(seed)
    sc_tw = StandardScaler()
    tw_tr = sc_tw.fit_transform(feats["X_tw"][tr_idx]).astype(np.float32)
    tw_te = sc_tw.transform(feats["X_tw"][te_idx]).astype(np.float32)

    tr_profs = [profiles[i] for i in tr_idx]
    te_profs = [profiles[i] for i in te_idx]

    tr_batch = collate_profiles(tr_profs)
    te_batch = collate_profiles(te_profs)

    tr_s = torch.tensor(feats["slopes"][tr_idx], dtype=torch.float32)
    te_s = torch.tensor(feats["slopes"][te_idx], dtype=torch.float32)
    tr_t = torch.tensor(tw_tr, dtype=torch.float32)
    te_t = torch.tensor(tw_te, dtype=torch.float32)
    tr_w = torch.tensor(feats["wind_drift_raw"][tr_idx], dtype=torch.float32)
    te_w = torch.tensor(feats["wind_drift_raw"][te_idx], dtype=torch.float32)
    tr_sn = torch.tensor(feats["snow72_raw"][tr_idx], dtype=torch.float32)
    te_sn = torch.tensor(feats["snow72_raw"][te_idx], dtype=torch.float32)
    tr_lee = torch.tensor(feats["lee"][tr_idx], dtype=torch.float32)
    te_lee = torch.tensor(feats["lee"][te_idx], dtype=torch.float32)
    tr_sx = torch.tensor(feats["sx"][tr_idx], dtype=torch.float32)
    te_sx = torch.tensor(feats["sx"][te_idx], dtype=torch.float32)
    y_tr = torch.tensor(y[tr_idx], dtype=torch.float32)

    pos_rate = float(np.clip(y[tr_idx].mean(), 0.02, 0.98))
    w_pos = 0.5 / pos_rate
    w_neg = 0.5 / (1.0 - pos_rate)
    weights = torch.where(y_tr > 0.5, torch.tensor(w_pos), torch.tensor(w_neg))

    model = DiffFractureSlabModel(
        terrain_dim=tw_tr.shape[1],
        n_quadrature=5,
        base_sigma=0.25,
        learnable_constitutive=True,
        learn_terrain_variability=True,
        use_wind_slab=True,
        use_overburden_sintering=True,
        hidden_dim=24,
        max_abs_log_delta=1.2,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n_tr = len(tr_idx)
    bsz = 512
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_tr)
        for s0 in range(0, n_tr, bsz):
            idx_m = perm[s0 : s0 + bsz]
            sub_mask = tr_batch.mask[idx_m]
            n_max_sub = int(sub_mask.sum(dim=-1).max().item())
            sub_b = type(tr_batch)(
                thickness=tr_batch.thickness[idx_m, :n_max_sub],
                density=tr_batch.density[idx_m, :n_max_sub],
                temperature=tr_batch.temperature[idx_m, :n_max_sub],
                grain_size=tr_batch.grain_size[idx_m, :n_max_sub],
                grain_type=tr_batch.grain_type[idx_m, :n_max_sub],
                lwc=tr_batch.lwc[idx_m, :n_max_sub],
                mask=sub_mask[:, :n_max_sub],
            )
            opt.zero_grad()
            pred = model(
                sub_b,
                tr_s[idx_m],
                terrain_features=tr_t[idx_m],
                wind_drift_raw=tr_w[idx_m],
                lee_alignment=tr_lee[idx_m],
                winstral_sx_deg=tr_sx[idx_m],
                snow72_raw=tr_sn[idx_m],
            )
            losses = model.compute_loss(
                pred, y_tr[idx_m], sub_b.mask, sample_weights=weights[idx_m], lambda_physics=lambda_physics
            )
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        te_pred = model(
            te_batch,
            te_s,
            terrain_features=te_t,
            wind_drift_raw=te_w,
            lee_alignment=te_lee,
            winstral_sx_deg=te_sx,
            snow72_raw=te_sn,
        )
        mask_np = te_batch.mask.numpy()
        gt_np = te_batch.grain_type.numpy()
        dtau = te_pred.constitutive.delta_log_tau.numpy()

        phys_diag: Dict[str, float] = {
            "sinter_beta": float(torch.clamp(model.constitutive.sinter_beta, 0.0, 1.5).item()),
            "gamma_thin": float(torch.clamp(model.integrator.gamma_thin, 0.0, 1.5).item()),
            "beta_pool": float(torch.clamp(model.integrator.beta_pool, 1.5, 12.0).item()),
            "ac_crit_m": float(np.exp(model.integrator.log_ac_crit.item())),
            "mean_sigma": float(te_pred.trigger.thin_spot_sigma.mean().item()),
            "wind_align_weight": float(torch.nn.functional.softplus(model.wind_slab.raw_align_weight).item()),
            "wind_sx_weight": float(torch.nn.functional.softplus(model.wind_slab.raw_sx_weight).item()),
            "wind_pack_kg_m3": float(
                model.wind_slab.max_delta_rho * torch.sigmoid(model.wind_slab.logit_pack_strength).item()
            ),
            "storm_pack_kg_m3": float(
                model.wind_slab.max_storm_delta_rho * torch.sigmoid(model.wind_slab.logit_storm_pack).item()
            ),
        }
        for g_idx, g_name in GRAIN_TYPES.items():
            gm = mask_np & (gt_np == g_idx)
            if gm.sum() > 20:
                phys_diag[f"delta_log_tau_{g_name}"] = float(dtau[gm].mean())

    return te_pred.prob.numpy(), phys_diag


def paired_bootstrap_ci(
    y: np.ndarray,
    score_model: np.ndarray,
    score_ref: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Stratified paired bootstrap 95% CI for AUROC and paired delta-AUROC vs. reference."""
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    aucs = np.empty(n_boot, dtype=np.float64)
    deltas = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        bp = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        bn = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([bp, bn])
        yb = y[idx]
        am = float(roc_auc_score(yb, score_model[idx]))
        ar = float(roc_auc_score(yb, score_ref[idx]))
        aucs[b] = am
        deltas[b] = am - ar

    lo, hi = np.percentile(aucs, [2.5, 97.5])
    d_lo, d_hi = np.percentile(deltas, [2.5, 97.5])
    p_val = float(np.mean(deltas <= 0.0))
    return {
        "auroc_ci_lo": round(float(lo), 4),
        "auroc_ci_hi": round(float(hi), 4),
        "delta_vs_bera": round(float(deltas.mean()), 4),
        "delta_ci_lo": round(float(d_lo), 4),
        "delta_ci_hi": round(float(d_hi), 4),
        "p_value_gt_bera": round(p_val, 4),
    }


def _run_one_fold(args):
    fold_name, tr_idx, te_idx, profiles, feats, X_gbdt_all, X_hybrid_all, y = args
    torch.set_num_threads(1)

    sc1 = StandardScaler()
    clf1 = _make_logreg(alpha=1.0)
    clf1.fit(sc1.fit_transform(feats["X_bera"][tr_idx]), y[tr_idx])
    p_b1 = clf1.predict_proba(sc1.transform(feats["X_bera"][te_idx]))[:, 1]

    sc2 = StandardScaler()
    clf2 = _make_logreg(alpha=2.0)
    X_b2_tr = np.hstack([feats["X_bera"][tr_idx], feats["X_dem"][tr_idx]])
    X_b2_te = np.hstack([feats["X_bera"][te_idx], feats["X_dem"][te_idx]])
    clf2.fit(sc2.fit_transform(X_b2_tr), y[tr_idx])
    p_b2 = clf2.predict_proba(sc2.transform(X_b2_te))[:, 1]

    p_b4, p_diag = train_nivodiff_split(profiles, feats, y, tr_idx, te_idx)

    clf5 = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=100, min_samples_leaf=25, l2_regularization=2.0, random_state=42
    )
    clf5.fit(X_gbdt_all[tr_idx], y[tr_idx])
    p_b5 = clf5.predict_proba(X_gbdt_all[te_idx])[:, 1]

    clf8 = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=110, min_samples_leaf=25, l2_regularization=3.0, random_state=42
    )
    clf8.fit(X_hybrid_all[tr_idx], y[tr_idx])
    p_phys_gbdt = clf8.predict_proba(X_hybrid_all[te_idx])[:, 1]
    p_b8 = 0.30 * p_b4 + 0.70 * p_phys_gbdt

    return fold_name, te_idx, p_b1, p_b2, p_b4, p_b5, p_b8, p_diag


def evaluate_cv(
    title: str,
    df: pd.DataFrame,
    profiles: List[SnowProfile],
    X_snow_summary: np.ndarray,
    y: np.ndarray,
    splits: List[Tuple[str, np.ndarray, np.ndarray]],
) -> Dict[str, object]:
    import time
    from concurrent.futures import ThreadPoolExecutor

    t0 = time.perf_counter()
    feats = _prepare_feature_arrays(df)
    X_gbdt_all = np.hstack([X_snow_summary, feats["X_tw"]])

    # Pure analytical physics (B3 v4, theta=0 — strictly zero learned parameters -> zero leakage)
    m_b3 = DiffFractureSlabModel(
        terrain_dim=0,
        n_quadrature=5,
        base_sigma=0.25,
        learnable_constitutive=False,
        use_wind_slab=True,
        use_overburden_sintering=True,
    )
    m_b3.eval()
    all_batch = collate_profiles(profiles)
    with torch.no_grad():
        pred_b3 = m_b3(
            all_batch,
            torch.tensor(feats["slopes"], dtype=torch.float32),
            wind_drift_raw=torch.tensor(feats["wind_drift_raw"], dtype=torch.float32),
            lee_alignment=torch.tensor(feats["lee"], dtype=torch.float32),
            winstral_sx_deg=torch.tensor(feats["sx"], dtype=torch.float32),
            snow72_raw=torch.tensor(feats["snow72_raw"], dtype=torch.float32),
        )
        oof_b3 = pred_b3.prob.numpy()
        X_phys_b3 = extract_fracture_diagnostics(pred_b3, all_batch)

    X_hybrid_all = np.hstack([X_gbdt_all, X_phys_b3])

    oof: Dict[str, np.ndarray] = {
        "B1_BERA_only": np.zeros(len(y), dtype=np.float64),
        "B2_SLABS_BERA_DEM": np.zeros(len(y), dtype=np.float64),
        "B3_Analytical_v4": oof_b3.astype(np.float64),
        "B4_NivoDiff_v4": np.zeros(len(y), dtype=np.float64),
        "B5_GBDT_Snowpack_Sx": np.zeros(len(y), dtype=np.float64),
        "B6_BERA_plus_NivoDiff": np.zeros(len(y), dtype=np.float64),
        "B7_BERA_plus_GBDT": np.zeros(len(y), dtype=np.float64),
        "B8_NivoDiff_Hybrid": np.zeros(len(y), dtype=np.float64),
        "B9_BERA_plus_Hybrid": np.zeros(len(y), dtype=np.float64),
    }
    covered = np.zeros(len(y), dtype=bool)
    fold_phys_diags: List[Dict[str, float]] = []
    per_fold_rows: Dict[str, Dict[str, float]] = {}

    valid_tasks = [
        (fold_name, tr_idx, te_idx, profiles, feats, X_gbdt_all, X_hybrid_all, y)
        for fold_name, tr_idx, te_idx in splits
        if len(np.unique(y[tr_idx])) == 2 and len(np.unique(y[te_idx])) == 2
    ]

    # PyTorch releases the GIL for C++ tensor ops, so ThreadPoolExecutor avoids pickling profiles
    with ThreadPoolExecutor(max_workers=4) as pool:
        for fold_name, te_idx, p_b1, p_b2, p_b4, p_b5, p_b8, p_diag in pool.map(_run_one_fold, valid_tasks):
            covered[te_idx] = True
            oof["B1_BERA_only"][te_idx] = p_b1
            oof["B2_SLABS_BERA_DEM"][te_idx] = p_b2
            oof["B4_NivoDiff_v4"][te_idx] = p_b4
            oof["B5_GBDT_Snowpack_Sx"][te_idx] = p_b5
            oof["B6_BERA_plus_NivoDiff"][te_idx] = 0.5 * p_b1 + 0.5 * p_b4
            oof["B7_BERA_plus_GBDT"][te_idx] = 0.5 * p_b1 + 0.5 * p_b5
            oof["B8_NivoDiff_Hybrid"][te_idx] = p_b8
            oof["B9_BERA_plus_Hybrid"][te_idx] = 0.5 * p_b1 + 0.5 * p_b8
            fold_phys_diags.append(p_diag)

            per_fold_rows[fold_name] = {
                "n": int(len(te_idx)),
                "pos": int(y[te_idx].sum()),
                "B1": round(float(roc_auc_score(y[te_idx], p_b1)), 4),
                "B4": round(float(roc_auc_score(y[te_idx], p_b4)), 4),
                "B5": round(float(roc_auc_score(y[te_idx], p_b5)), 4),
                "B6": round(float(roc_auc_score(y[te_idx], oof["B6_BERA_plus_NivoDiff"][te_idx])), 4),
                "B8": round(float(roc_auc_score(y[te_idx], p_b8)), 4),
                "B9": round(float(roc_auc_score(y[te_idx], oof["B9_BERA_plus_Hybrid"][te_idx])), 4),
            }
            print(
                f"  [fold {fold_name}] B1={per_fold_rows[fold_name]['B1']:.3f} | "
                f"B4={per_fold_rows[fold_name]['B4']:.3f} | B6={per_fold_rows[fold_name]['B6']:.3f} | "
                f"B8={per_fold_rows[fold_name]['B8']:.3f} | B9={per_fold_rows[fold_name]['B9']:.3f} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    idx_eval = np.flatnonzero(covered)
    y_ev = y[idx_eval]
    d23_ev = np.isin(feats["danger"][idx_eval], [2, 3])
    ref_b1 = oof["B1_BERA_only"][idx_eval]

    print(f"\n================ {title} (N={len(y_ev)}, pos={int(y_ev.sum())} [{100*y_ev.mean():.1f}%]) ================")
    header = (
        f"{'Model':<24} | {'AUROC (95% CI)':<21} | {'p(>BERA)':>8} | {'FoM@80':>6} | "
        f"{'D2-3 AUROC':>10} | {'D2-3 FoM@80':>11}"
    )
    print(header)
    print("-" * len(header))

    summary_out: Dict[str, Dict[str, float]] = {}
    for name, raw_scores in oof.items():
        scores = raw_scores[idx_eval]
        ov = compute_pareto_frontier(y_ev, scores)
        d23 = compute_pareto_frontier(y_ev[d23_ev], scores[d23_ev])
        boot = paired_bootstrap_ci(y_ev, scores, ref_b1, n_boot=1000, seed=42)
        summary_out[name] = {
            "auroc": round(ov.auroc, 4),
            **boot,
            "brier": round(ov.brier, 4),
            "fom_at_apr_80": round(ov.fom_at_apr_80, 4),
            "fom_at_apr_60": round(ov.fom_at_apr_60, 4),
            "d23_auroc": round(d23.auroc, 4),
            "d23_fom_at_apr_80": round(d23.fom_at_apr_80, 4),
        }
        ci_str = f"{ov.auroc:.3f} [{boot['auroc_ci_lo']:.3f},{boot['auroc_ci_hi']:.3f}]"
        p_str = "   —    " if name == "B1_BERA_only" else f"{boot['p_value_gt_bera']:8.4f}"
        print(
            f"{name:<24} | {ci_str:<21} | {p_str} | {ov.fom_at_apr_80:6.3f} | "
            f"{d23.auroc:10.3f} | {d23.fom_at_apr_80:11.3f}"
        )

    all_keys = sorted({k for d in fold_phys_diags for k in d})
    mean_phys = {k: round(float(np.mean([d[k] for d in fold_phys_diags if k in d])), 4) for k in all_keys}
    print("Learned physical parameters (fold mean):")
    for k, v in mean_phys.items():
        print(f"  {k:<24}: {v:+.4f}")

    return {
        "n": int(len(y_ev)),
        "n_pos": int(y_ev.sum()),
        "metrics": summary_out,
        "per_fold": per_fold_rows,
        "learned_physics": mean_phys,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", choices=["all", "exp1a", "exp1b", "exp2"], default="all")
    args = parser.parse_args()

    print("Loading & aligning 9-winter (2016-2025) x 6-massif dry-snow study dataset...", flush=True)
    df_dry, profs_dry, X_snow_dry = build_aligned_9y_dataset(dry_only=True)
    print(f"Aligned dry-snow outings: {len(df_dry)}", flush=True)

    out_dir = RESULTS_PATH.parent
    results_bundle: Dict[str, object] = {}

    if args.exp in ("all", "exp1a"):
        seasons_a = df_dry["season"].to_numpy()
        loso_splits_a = list(leave_one_season_out(seasons_a))
        y_instab = df_dry["has_instability_sign"].astype(int).to_numpy()
        res_a = evaluate_cv("EXP 1A: 9-Winter LOSO — Field Instability Signs (Dry-Snow, v4)", df_dry, profs_dry, X_snow_dry, y_instab, loso_splits_a)
        (out_dir / "study_9y_exp1a_v4.json").write_text(json.dumps(res_a, indent=2), encoding="utf-8")
        results_bundle["exp1a_9y_loso_instability"] = res_a

    if args.exp in ("all", "exp1b", "exp2"):
        strict_pos = df_dry["avalanche_signs"].str.contains("accidental_avalanche|danger_sign", na=False)
        strict_neg = df_dry["has_no_avalanche_sign"].fillna(False)
        keep_b = (strict_pos | strict_neg).to_numpy()
        df_b = df_dry.loc[keep_b].reset_index(drop=True)
        profs_b = [profs_dry[i] for i in np.flatnonzero(keep_b)]
        X_snow_b = X_snow_dry[keep_b]
        y_strict = strict_pos.loc[keep_b].astype(int).to_numpy()

        if args.exp in ("all", "exp1b"):
            loso_splits_b = list(leave_one_season_out(df_b["season"].to_numpy()))
            res_b = evaluate_cv("EXP 1B: 9-Winter LOSO — Direct Skier Triggers & Whumpfs (Dry-Snow, v4)", df_b, profs_b, X_snow_b, y_strict, loso_splits_b)
            (out_dir / "study_9y_exp1b_v4.json").write_text(json.dumps(res_b, indent=2), encoding="utf-8")
            results_bundle["exp1b_9y_loso_skier_triggers"] = res_b

        if args.exp in ("all", "exp2"):
            massifs_b = df_b["massif"].to_numpy()
            lomo_splits_b = [
                (m, np.flatnonzero(massifs_b != m), np.flatnonzero(massifs_b == m))
                for m in sorted(np.unique(massifs_b))
            ]
            res_lomo = evaluate_cv("EXP 2: 6-Massif Leave-One-Massif-Out Spatial Transfer (Task B, v4)", df_b, profs_b, X_snow_b, y_strict, lomo_splits_b)

            print("\n=== Spatial Transfer Per-Massif Breakdown (Task B, v4: Train on 5 other massifs -> Test zero-shot) ===", flush=True)
            for m, row in res_lomo["per_fold"].items():
                tag = " [PYRENEES ZERO-SHOT]" if m == "haute_bigorre" else ""
                print(
                    f"  {m:<14} (n={row['n']:4d}, pos={row['pos']:3d}): B1={row['B1']:.3f} | "
                    f"B4_v4={row['B4']:.3f} | B6={row['B6']:.3f} | B8_Hybrid={row['B8']:.3f} | B9_BERA+Hyb={row['B9']:.3f}{tag}",
                    flush=True,
                )
            (out_dir / "study_9y_exp2_v4.json").write_text(json.dumps(res_lomo, indent=2), encoding="utf-8")
            results_bundle["exp2_6m_lomo_skier_triggers"] = res_lomo

    if args.exp == "all":
        RESULTS_PATH.write_text(json.dumps(results_bundle, indent=2), encoding="utf-8")
        print(f"\nSaved full 9-winter x 6-massif study results to {RESULTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
