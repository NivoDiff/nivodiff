"""4-winter Leave-One-Season-Out benchmark on Belledonne, Aravis, and Mont-Blanc (v3).

Upgrades vs. v2:
  - Real 8-direction IGN RGE ALTI topographic horizon ring -> Winstral Sx wind-shelter index,
    Topographic Position Index (TPI), and Terrain Roughness (TRI)
  - 72h snow-transport-weighted (U^3) dominant wind direction -> exact directional leeward
    alignment (-cos(aspect - wind_from)) fed into DifferentiableWindSlab (leeward deposition
    vs. windward scouring)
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
from sklearn.preprocessing import StandardScaler

from nivodiff.data.massifs import ASPECT_TO_DEG, ASPECTS_8
from nivodiff.data.snowpack_io import GRAIN_TYPES, SnowProfile, collate_profiles
from nivodiff.data.snowpack_runner import SnowpackArchive
from nivodiff.data.terrain import (
    compute_lee_alignment,
    compute_winstral_sx,
    enrich_dataframe_with_horizons,
)
from nivodiff.eval.pareto import (
    ParetoSummary,
    compute_pareto_frontier,
    leave_one_season_out,
)
from nivodiff.models.fracture_net import DiffFractureSlabModel

ROOT = Path(__file__).resolve().parents[1]
OUTINGS_PATH = ROOT / "data" / "processed" / "c2c_outings_detailed_2021_2025.parquet"
SNOWPACK_DIR = ROOT / "data" / "processed" / "snowpack"
METEO_DIR = ROOT / "data" / "raw" / "meteo"
HORIZON_CACHE = ROOT / "data" / "raw" / "terrain" / "ign_horizon_cache.json"
RESULTS_PATH = ROOT / "data" / "processed" / "pilot_benchmark_2021_2025_v3.json"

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


def load_meteo_daily_features(meteo_dir: Path = METEO_DIR) -> pd.DataFrame:
    """Aggregate cached hourly Open-Meteo ERA5-Land data into daily 72h snow, wind speed,
    and U^3 transport-weighted dominant wind-from direction."""
    rows: List[pd.DataFrame] = []
    for p in sorted(meteo_dir.glob("*.json")):
        stem = p.stem
        # Match <massif>_<elev>m_<start>_<end>
        tokens = stem.split("_")
        elev_idx = next(i for i, tok in enumerate(tokens) if tok.endswith("m") and tok[:-1].isdigit())
        massif = "_".join(tokens[:elev_idx])
        elev = int(tokens[elev_idx][:-1])

        raw = json.loads(p.read_text(encoding="utf-8"))
        h = raw["hourly"]
        ta = np.asarray(h["temperature_2m"], dtype=np.float32)
        precip = np.asarray(h["precipitation"], dtype=np.float32)
        vw = np.asarray(h["wind_speed_10m"], dtype=np.float32)
        dw = np.asarray(h["wind_direction_10m"], dtype=np.float32)

        # Snow-transport flux scales as U^3 (Pomeroy / Liston)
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

        # 72h transport-weighted dominant wind-from azimuth in [0, 360)
        ux72 = daily["ux_day"].rolling(3, min_periods=1).sum()
        uy72 = daily["uy_day"].rolling(3, min_periods=1).sum()
        daily["wind72_dir_from_deg"] = (np.degrees(np.arctan2(ux72, uy72)) + 360.0) % 360.0
        daily["massif"] = massif
        daily["sim_elev"] = elev
        rows.append(daily)

    return pd.concat(rows, ignore_index=True)


def extract_snowpack_summary_features(prof: SnowProfile) -> np.ndarray:
    """Compact summary vector from a real SNOWPACK profile for the black-box GBDT baseline (B5)."""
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


def build_aligned_dataset(
    outings_path: Path = OUTINGS_PATH,
    snowpack_dir: Path = SNOWPACK_DIR,
    meteo_dir: Path = METEO_DIR,
    dry_only: bool = True,
) -> Tuple[pd.DataFrame, List[SnowProfile], np.ndarray]:
    """Align Camptocamp outings with SNOWPACK 3.7.0 profiles, BERA, IGN DEM+Horizons, and directional wind."""
    df = pd.read_parquet(outings_path)
    df = df[df["avalanche_signs"].notna() & df["bera_matched"]].copy()
    df["event_date"] = pd.to_datetime(df["date_start"]).dt.normalize()

    # Ensure 8-direction IGN RGE ALTI horizon angles exist (cached on disk)
    if "horizon_N" not in df.columns or df["horizon_N"].isna().mean() > 0.1:
        print("Enriching outings with 8-direction IGN RGE ALTI horizon rings (Winstral Sx)...")
        df = enrich_dataframe_with_horizons(df, cache_path=HORIZON_CACHE, ign_batch_points=10, sleep_s=0.03)

    site_elev = df["elevation_max"].fillna(df["dem_elevation_m"]).fillna(2300.0)
    df["sim_elev"] = np.where(site_elev < 2300.0, 2100, 2500)

    asp_raw = df["primary_orientation"].fillna(df["dem_aspect_8"]).fillna("N").str.upper()
    df["sim_aspect"] = asp_raw.map(lambda a: ASPECT_TO_4.get(a, "N"))
    # Prefer route primary orientation azimuth if present, else DEM aspect
    route_az = df["primary_orientation"].str.upper().map(ASPECT_TO_DEG)
    df["eff_aspect_deg"] = route_az.fillna(df["dem_aspect_deg"]).fillna(0.0)

    meteo_df = load_meteo_daily_features(meteo_dir)
    df = df.merge(meteo_df, left_on=["massif", "sim_elev", "event_date"], right_on=["massif", "sim_elev", "date"], how="left")

    # Compute exact directional leeward alignment and Winstral Sx wind-shelter index per outing
    h_cols = [f"horizon_{a}" for a in ASPECTS_8]
    sx_vals = np.zeros(len(df), dtype=np.float32)
    lee_vals = np.zeros(len(df), dtype=np.float32)
    h_mat = df[h_cols].to_numpy(dtype=np.float64)
    w_dir = df["wind72_dir_from_deg"].fillna(270.0).to_numpy(dtype=np.float64)
    asp_deg = df["eff_aspect_deg"].to_numpy(dtype=np.float64)

    for i in range(len(df)):
        sx_vals[i] = compute_winstral_sx(h_mat[i], w_dir[i])
        lee_vals[i] = compute_lee_alignment(asp_deg[i], w_dir[i])

    df["winstral_sx_deg"] = sx_vals
    df["lee_alignment"] = lee_vals

    archive = SnowpackArchive(snowpack_dir)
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
    X_snow_summary = np.vstack(snow_summaries)
    return df_aligned, profiles, X_snow_summary


def train_nivodiff_fold(
    train_profiles: List[SnowProfile],
    train_slopes: np.ndarray,
    train_terrain: np.ndarray,
    train_wind_drift: np.ndarray,
    train_lee: np.ndarray,
    train_sx: np.ndarray,
    y_train: np.ndarray,
    test_profiles: List[SnowProfile],
    test_slopes: np.ndarray,
    test_terrain: np.ndarray,
    test_wind_drift: np.ndarray,
    test_lee: np.ndarray,
    test_sx: np.ndarray,
    epochs: int = 80,
    lr: float = 1.2e-2,
    lambda_physics: float = 0.08,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Train DiffFractureSlabModel with directional lee-loading & Winstral Sx physics."""
    torch.manual_seed(seed)
    tr_batch = collate_profiles(train_profiles)
    te_batch = collate_profiles(test_profiles)

    tr_s = torch.tensor(train_slopes, dtype=torch.float32)
    te_s = torch.tensor(test_slopes, dtype=torch.float32)
    tr_t = torch.tensor(train_terrain, dtype=torch.float32)
    te_t = torch.tensor(test_terrain, dtype=torch.float32)
    tr_w = torch.tensor(train_wind_drift, dtype=torch.float32)
    te_w = torch.tensor(test_wind_drift, dtype=torch.float32)
    tr_lee = torch.tensor(train_lee, dtype=torch.float32)
    te_lee = torch.tensor(test_lee, dtype=torch.float32)
    tr_sx = torch.tensor(train_sx, dtype=torch.float32)
    te_sx = torch.tensor(test_sx, dtype=torch.float32)
    y_tr = torch.tensor(y_train, dtype=torch.float32)

    pos_rate = float(np.clip(y_train.mean(), 0.02, 0.98))
    w_pos = 0.5 / pos_rate
    w_neg = 0.5 / (1.0 - pos_rate)
    weights = torch.where(y_tr > 0.5, torch.tensor(w_pos), torch.tensor(w_neg))

    model = DiffFractureSlabModel(
        terrain_dim=train_terrain.shape[1],
        n_quadrature=7,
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

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        pred = model(
            tr_batch, tr_s, terrain_features=tr_t, wind_drift_raw=tr_w, lee_alignment=tr_lee, winstral_sx_deg=tr_sx
        )
        losses = model.compute_loss(pred, y_tr, tr_batch.mask, sample_weights=weights, lambda_physics=lambda_physics)
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        opt.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        te_pred = model(
            te_batch, te_s, terrain_features=te_t, wind_drift_raw=te_w, lee_alignment=te_lee, winstral_sx_deg=te_sx
        )
        mask_np = te_batch.mask.numpy()
        gt_np = te_batch.grain_type.numpy()
        dtau = te_pred.constitutive.delta_log_tau.numpy()

        phys_diag: Dict[str, float] = {
            "sinter_beta": float(torch.clamp(model.constitutive.sinter_beta, 0.0, 1.5).item()),
            "gamma_thin": float(torch.clamp(model.integrator.gamma_thin, 0.0, 1.5).item()),
            "ac_crit_m": float(np.exp(model.integrator.log_ac_crit.item())),
            "mean_sigma": float(te_pred.trigger.thin_spot_sigma.mean().item()),
            "wind_align_weight": float(torch.nn.functional.softplus(model.wind_slab.raw_align_weight).item()),
            "wind_sx_weight": float(torch.nn.functional.softplus(model.wind_slab.raw_sx_weight).item()),
            "wind_pack_kg_m3": float(
                model.wind_slab.max_delta_rho * torch.sigmoid(model.wind_slab.logit_pack_strength).item()
            ),
            "mean_lee_factor": float(te_pred.wind_slab.lee_factor.mean().item()),
        }
        for g_idx, g_name in GRAIN_TYPES.items():
            gm = mask_np & (gt_np == g_idx)
            if gm.sum() > 20:
                phys_diag[f"delta_log_tau_{g_name}"] = float(dtau[gm].mean())

    return te_pred.prob.numpy(), phys_diag


def run_task_benchmark(
    task_name: str,
    df: pd.DataFrame,
    profiles: List[SnowProfile],
    X_snow_summary: np.ndarray,
    y: np.ndarray,
) -> Dict[str, object]:
    seasons = df["season"].to_numpy()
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

    X_wind = np.column_stack(
        [
            df["snow24_mm"].fillna(0.0).to_numpy(dtype=np.float32),
            df["snow72_mm"].fillna(0.0).to_numpy(dtype=np.float32),
            df["vw72_max"].fillna(5.0).to_numpy(dtype=np.float32),
            wind_drift_raw,
            df["ta24_mean"].fillna(-5.0).to_numpy(dtype=np.float32),
            lee_arr,
            sx_arr,
            wind_drift_raw * np.maximum(lee_arr, 0.0),
        ]
    )
    X_terrain_wind = np.hstack([X_dem, X_wind])
    eff_slopes = np.clip(0.5 * 38.0 + 0.5 * df["dem_slope_deg"].fillna(35.0).to_numpy(dtype=np.float32), 32.0, 42.0)

    # B3: Pure analytical physics with directional lee + Winstral Sx (theta=0)
    model_b3 = DiffFractureSlabModel(
        terrain_dim=0, n_quadrature=7, base_sigma=0.25, learnable_constitutive=False,
        use_wind_slab=True, use_overburden_sintering=True,
    )
    model_b3.eval()
    with torch.no_grad():
        oof_b3 = model_b3(
            collate_profiles(profiles),
            torch.tensor(eff_slopes, dtype=torch.float32),
            wind_drift_raw=torch.tensor(wind_drift_raw, dtype=torch.float32),
            lee_alignment=torch.tensor(lee_arr, dtype=torch.float32),
            winstral_sx_deg=torch.tensor(sx_arr, dtype=torch.float32),
        ).prob.numpy()

    X_gbdt_all = np.hstack([X_snow_summary, X_terrain_wind])
    oof: Dict[str, np.ndarray] = {
        "B1_BERA_only": np.zeros(len(y), dtype=np.float64),
        "B2_SLABS_BERA_DEM": np.zeros(len(y), dtype=np.float64),
        "B3_Analytical_v3": oof_b3.astype(np.float64),
        "B4_NivoDiff_v3": np.zeros(len(y), dtype=np.float64),
        "B5_GBDT_Snowpack_Sx": np.zeros(len(y), dtype=np.float64),
        "B6_BERA_plus_NivoDiff": np.zeros(len(y), dtype=np.float64),
        "B7_BERA_plus_GBDT": np.zeros(len(y), dtype=np.float64),
    }
    fold_phys_diags: List[Dict[str, float]] = []

    for _, tr_idx, te_idx in leave_one_season_out(seasons):
        sc1 = StandardScaler()
        clf1 = _make_logreg(alpha=1.0)
        clf1.fit(sc1.fit_transform(X_bera[tr_idx]), y[tr_idx])
        p_b1 = clf1.predict_proba(sc1.transform(X_bera[te_idx]))[:, 1]
        oof["B1_BERA_only"][te_idx] = p_b1

        sc2 = StandardScaler()
        clf2 = _make_logreg(alpha=2.0)
        clf2.fit(sc2.fit_transform(np.hstack([X_bera[tr_idx], X_dem[tr_idx]])), y[tr_idx])
        oof["B2_SLABS_BERA_DEM"][te_idx] = clf2.predict_proba(
            sc2.transform(np.hstack([X_bera[te_idx], X_dem[te_idx]]))
        )[:, 1]

        sc_tw = StandardScaler()
        tw_tr = sc_tw.fit_transform(X_terrain_wind[tr_idx]).astype(np.float32)
        tw_te = sc_tw.transform(X_terrain_wind[te_idx]).astype(np.float32)
        p_b4, p_diag = train_nivodiff_fold(
            [profiles[i] for i in tr_idx], eff_slopes[tr_idx], tw_tr, wind_drift_raw[tr_idx],
            lee_arr[tr_idx], sx_arr[tr_idx], y[tr_idx],
            [profiles[i] for i in te_idx], eff_slopes[te_idx], tw_te, wind_drift_raw[te_idx],
            lee_arr[te_idx], sx_arr[te_idx],
        )
        oof["B4_NivoDiff_v3"][te_idx] = p_b4
        fold_phys_diags.append(p_diag)

        clf5 = HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=80, min_samples_leaf=20, l2_regularization=2.0, random_state=42
        )
        clf5.fit(X_gbdt_all[tr_idx], y[tr_idx])
        p_b5 = clf5.predict_proba(X_gbdt_all[te_idx])[:, 1]
        oof["B5_GBDT_Snowpack_Sx"][te_idx] = p_b5

        # Zero-variance equal-weight calibrated fusion (BERA + Physics / GBDT)
        oof["B6_BERA_plus_NivoDiff"][te_idx] = 0.5 * p_b1 + 0.5 * p_b4
        oof["B7_BERA_plus_GBDT"][te_idx] = 0.5 * p_b1 + 0.5 * p_b5

    d23_mask = np.isin(danger, [2, 3])
    print(f"\n================ {task_name} (N={len(y)}, pos={int(y.sum())} [{100*y.mean():.1f}%]) ================")
    header = f"{'Model':<24} | {'AUROC':>6} | {'FoM@80':>6} | {'FoM@60':>6} | {'D2-3 AUROC':>10} | {'D2-3 FoM@80':>11}"
    print(header)
    print("-" * len(header))

    summary_out: Dict[str, Dict[str, float]] = {}
    for name, scores in oof.items():
        ov: ParetoSummary = compute_pareto_frontier(y, scores)
        d23: ParetoSummary = compute_pareto_frontier(y[d23_mask], scores[d23_mask])
        summary_out[name] = {
            "auroc": round(ov.auroc, 4),
            "brier": round(ov.brier, 4),
            "fom_at_apr_80": round(ov.fom_at_apr_80, 4),
            "fom_at_apr_60": round(ov.fom_at_apr_60, 4),
            "d23_auroc": round(d23.auroc, 4),
            "d23_fom_at_apr_80": round(d23.fom_at_apr_80, 4),
        }
        print(
            f"{name:<24} | {ov.auroc:6.3f} | {ov.fom_at_apr_80:6.3f} | {ov.fom_at_apr_60:6.3f} | "
            f"{d23.auroc:10.3f} | {d23.fom_at_apr_80:11.3f}"
        )

    all_keys = sorted({k for d in fold_phys_diags for k in d})
    mean_phys = {k: round(float(np.mean([d[k] for d in fold_phys_diags if k in d])), 4) for k in all_keys}
    print("Learned physical parameters (4-fold mean):")
    for k, v in mean_phys.items():
        print(f"  {k:<24}: {v:+.4f}")

    return {"n": int(len(y)), "n_pos": int(y.sum()), "metrics": summary_out, "learned_physics": mean_phys}


def main() -> None:
    df_dry, profs_dry, X_snow_dry = build_aligned_dataset(dry_only=True)
    print(
        f"Aligned dry-snow outings: {len(df_dry)} | Winstral Sx p10/p50/p90: "
        f"{np.percentile(df_dry['winstral_sx_deg'], [10, 50, 90]).round(1)} deg | "
        f"lee_alignment mean: {df_dry['lee_alignment'].mean():+.3f}"
    )

    y_instab = df_dry["has_instability_sign"].astype(int).to_numpy()
    res_a = run_task_benchmark("TASK A: Field Instability Signs (Dry-Snow, v3 + Winstral Sx)", df_dry, profs_dry, X_snow_dry, y_instab)

    strict_pos = df_dry["avalanche_signs"].str.contains("accidental_avalanche|danger_sign", na=False)
    strict_neg = df_dry["has_no_avalanche_sign"].fillna(False)
    keep_b = (strict_pos | strict_neg).to_numpy()
    df_b = df_dry.loc[keep_b].reset_index(drop=True)
    profs_b = [profs_dry[i] for i in np.flatnonzero(keep_b)]
    X_snow_b = X_snow_dry[keep_b]
    y_strict = strict_pos.loc[keep_b].astype(int).to_numpy()
    res_b = run_task_benchmark("TASK B: Direct Skier Triggers & Whumpfs (Dry-Snow, v3 + Winstral Sx)", df_b, profs_b, X_snow_b, y_strict)

    RESULTS_PATH.write_text(
        json.dumps({"task_a_instability": res_a, "task_b_skier_triggers": res_b}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved full v3 benchmark results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
