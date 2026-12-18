"""National 9-winter (2016-2025) x All-France (36 BRA massifs) benchmark, cross-range transfer,
component ablations, nested OOF calibration, and production checkpoint training.

Evaluates NivoDiff v4 + Hybrid (B8, B9) across the complete French mountain territory
(Northern Alps, Southern Alps, Pyrenees + Andorra, Corsica):
  - EXP 1A: 9-Winter LOSO CV — Field Instability Signs (Dry Snow, Task A)
  - EXP 1B: 9-Winter LOSO CV — Direct Skier Triggers & Whumpfs (Dry Snow, Task B)
  - EXP 2 : Geographic Spatial Transfer (5-fold spatial cluster + Leave-One-Range-Out:
            zero-shot Alps North / Alps South / Pyrenees+Andorra / Corsica + per-massif breakdown)
  - ABL   : Component ablation study (all 7 physical building blocks on Task B)
  - CALIB : Strictly nested spatial OOF Platt calibration + production checkpoint
            saved to ``data/processed/nivodiff_france_9y_calibrated.pt``.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from nivodiff.data.massifs import ALL_FRANCE_MASSIFS, ASPECT_TO_DEG, ASPECTS_8
from nivodiff.data.native_stability import extract_native_stability_matrix
from nivodiff.data.snowpack_io import SnowProfile, collate_profiles
from nivodiff.data.snowpack_runner import SnowpackArchive
from nivodiff.data.terrain import compute_lee_alignment, compute_winstral_sx
from nivodiff.eval.calibration import PlattCalibrator, calibration_diagnostics
from nivodiff.eval.pareto import compute_pareto_frontier, leave_one_season_out
from nivodiff.models.fracture_net import DiffFractureSlabModel
from nivodiff.models.hybrid import compute_analytical_fracture_features
import scripts.run_study_benchmark_9y as _sb9
from scripts.run_study_benchmark_9y import (
    ASPECT_TO_4,
    _make_logreg,
    _prepare_feature_arrays,
    evaluate_cv,
    extract_snowpack_summary_features,
    load_meteo_daily_features,
    paired_bootstrap_ci,
)

_orig_train_split = _sb9.train_nivodiff_split


def train_nivodiff_split(profiles, feats, y, tr_idx, te_idx, epochs: int = 30, **kw):
    return _orig_train_split(profiles, feats, y, tr_idx, te_idx, epochs=epochs, **kw)


_sb9.train_nivodiff_split = train_nivodiff_split

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
OUTINGS_FR_PATH = PROC_DIR / "c2c_outings_france_2016_2025.parquet"
SNOWPACK_FR_DIR = PROC_DIR / "snowpack_france_9y"
METEO_FR_DIR = ROOT / "data" / "raw" / "meteo_france_9y"

CKPT_FR_PATH = PROC_DIR / "nivodiff_france_9y_calibrated.pt"
CALIB_FR_PATH = PROC_DIR / "empirical_calibration_france_report.json"
ABL_FR_PATH = PROC_DIR / "paper_ablations_france_v4.json"
RESULTS_FR_PATH = PROC_DIR / "france_benchmark_9y_results.json"


def build_aligned_france_dataset(dry_only: bool = True) -> Tuple[pd.DataFrame, List[SnowProfile], np.ndarray]:
    df = pd.read_parquet(OUTINGS_FR_PATH)
    df = df[df["avalanche_signs"].notna() & df["bera_matched"]].copy()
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

    sx_vals = np.array([compute_winstral_sx(h_mat[i], w_dir[i]) for i in range(len(df))], dtype=np.float32)
    lee_vals = np.array([compute_lee_alignment(asp_deg[i], w_dir[i]) for i in range(len(df))], dtype=np.float32)
    df["winstral_sx_deg"] = sx_vals
    df["lee_alignment"] = lee_vals

    archive = SnowpackArchive(SNOWPACK_FR_DIR)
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


def make_geographic_cluster_splits(df: pd.DataFrame) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Create 8 contiguous geographic massif-group folds covering 100% of French massifs (zero leakage).

    Ensures every massif is tested strictly out-of-massif while keeping each validation fold
    well-powered for reliable fold-level AUROC and fast execution.
    """
    cluster_map = {
        # Cluster 1: Savoie Haute-Savoie North
        "chablais": "N-Alps: Chablais/Aravis/MB",
        "aravis": "N-Alps: Chablais/Aravis/MB",
        "mont_blanc": "N-Alps: Chablais/Aravis/MB",
        # Cluster 2: Prealps North
        "bauges": "N-Alps: Prealps & Belledonne",
        "beaufortain": "N-Alps: Prealps & Belledonne",
        "chartreuse": "N-Alps: Prealps & Belledonne",
        "belledonne": "N-Alps: Prealps & Belledonne",
        "vercors": "N-Alps: Prealps & Belledonne",
        # Cluster 3: Inner Savoie
        "haute_tarentaise": "N-Alps: Vanoise/Maurienne",
        "vanoise": "N-Alps: Vanoise/Maurienne",
        "maurienne": "N-Alps: Vanoise/Maurienne",
        "haute_maurienne": "N-Alps: Vanoise/Maurienne",
        "grandes_rousses": "N-Alps: Vanoise/Maurienne",
        # Cluster 4: Dauphine / Ecrins
        "oisans": "Dauphine: Oisans/Pelvoux",
        "pelvoux": "Dauphine: Oisans/Pelvoux",
        "champsaur": "Dauphine: Oisans/Pelvoux",
        "devoluy": "Dauphine: Oisans/Pelvoux",
        # Cluster 5: Southern Alps Continental (Brianconnais / Queyras / Ubaye / Mercantour)
        "thabor": "S-Alps: Queyras/Ubaye/Mercantour",
        "queyras": "S-Alps: Queyras/Ubaye/Mercantour",
        "embrunais_parpaillon": "S-Alps: Queyras/Ubaye/Mercantour",
        "ubaye": "S-Alps: Queyras/Ubaye/Mercantour",
        "haut_var_haut_verdon": "S-Alps: Queyras/Ubaye/Mercantour",
        "mercantour": "S-Alps: Queyras/Ubaye/Mercantour",
        # Cluster 6: Western & Central Pyrenees
        "pays_basque": "Pyrenees W/C: Ossau/Bigorre/Luchon",
        "aspe_ossau": "Pyrenees W/C: Ossau/Bigorre/Luchon",
        "haute_bigorre": "Pyrenees W/C: Ossau/Bigorre/Luchon",
        "aure_louron": "Pyrenees W/C: Ossau/Bigorre/Luchon",
        "luchonnais": "Pyrenees W/C: Ossau/Bigorre/Luchon",
        # Cluster 7: Eastern Pyrenees, Andorra & Corsica
        "couserans": "Pyrenees E, Andorra & Corsica",
        "haute_ariege": "Pyrenees E, Andorra & Corsica",
        "andorre": "Pyrenees E, Andorra & Corsica",
        "orlu_st_barthelemy": "Pyrenees E, Andorra & Corsica",
        "capcir_puymorens": "Pyrenees E, Andorra & Corsica",
        "cerdagne_canigou": "Pyrenees E, Andorra & Corsica",
        "cinto_rotondo": "Pyrenees E, Andorra & Corsica",
        "renoso_incudine": "Pyrenees E, Andorra & Corsica",
    }
    groups = df["massif"].map(lambda k: cluster_map.get(k, "Other")).to_numpy()
    splits = []
    for g in sorted(np.unique(groups)):
        te = np.flatnonzero(groups == g)
        tr = np.flatnonzero(groups != g)
        splits.append((str(g), tr, te))
    return splits


def make_range_splits(df: pd.DataFrame) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """Strict Leave-One-Mountain-Range-Out splits (Alps North, Alps South, Pyrenees+Andorra, Corsica)."""
    ranges = df["mountain"].to_numpy()
    splits = []
    for r in ("Alpes du Nord", "Alpes du Sud", "Pyrénées", "Corse"):
        te = np.flatnonzero(ranges == r)
        tr = np.flatnonzero(ranges != r)
        if len(te) >= 10:
            splits.append((r, tr, te))
    return splits


def run_ablation_suite(
    df_b: pd.DataFrame,
    profs_b: List[SnowProfile],
    y: np.ndarray,
    splits: List[Tuple[str, np.ndarray, np.ndarray]],
    subset: str = "all",
) -> Dict[str, Any]:
    """Run all 7 physical component ablations under strict spatial cluster CV."""
    feats = _prepare_feature_arrays(df_b)

    def _run_variant(
        name: str,
        *,
        use_wind_slab: bool = True,
        use_thin_spots: bool = True,
        use_overburden_sintering: bool = True,
        use_sx: bool = True,
        learnable_constitutive: bool = True,
        train_model: bool = True,
        epochs: int = 25,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        torch.set_num_threads(1)
        oof = np.zeros(len(y), dtype=np.float32)
        sx_arr = feats["sx"] if use_sx else np.zeros_like(feats["sx"])

        def _fold(item):
            f_idx, (fname, tr_idx, te_idx) = item
            torch.manual_seed(42 + f_idx)
            sc_tw = StandardScaler()
            tw_tr = sc_tw.fit_transform(feats["X_tw"][tr_idx]).astype(np.float32)
            tw_te = sc_tw.transform(feats["X_tw"][te_idx]).astype(np.float32)
            if not use_sx:
                tw_tr[:, 13] = 0.0
                tw_te[:, 13] = 0.0
            tr_batch = collate_profiles([profs_b[i] for i in tr_idx])
            te_batch = collate_profiles([profs_b[i] for i in te_idx])

            model = DiffFractureSlabModel(
                terrain_dim=tw_tr.shape[1],
                n_quadrature=5 if use_thin_spots else 1,
                base_sigma=0.25 if use_thin_spots else 0.0,
                learnable_constitutive=learnable_constitutive,
                learn_terrain_variability=use_thin_spots,
                use_wind_slab=use_wind_slab,
                use_overburden_sintering=use_overburden_sintering,
                hidden_dim=24,
                max_abs_log_delta=1.2,
            )
            ov_sigma = None if use_thin_spots else 0.0
            if train_model:
                params = [p for p in model.parameters() if p.requires_grad]
                if params:
                    y_tr = torch.tensor(y[tr_idx], dtype=torch.float32)
                    pos_rate = float(np.clip(y[tr_idx].mean(), 0.02, 0.98))
                    weights = torch.where(y_tr > 0.5, torch.tensor(0.5 / pos_rate), torch.tensor(0.5 / (1.0 - pos_rate)))
                    tr_s = torch.tensor(feats["slopes"][tr_idx], dtype=torch.float32)
                    tr_t = torch.tensor(tw_tr, dtype=torch.float32)
                    tr_w = torch.tensor(feats["wind_drift_raw"][tr_idx], dtype=torch.float32)
                    tr_sn = torch.tensor(feats["snow72_raw"][tr_idx], dtype=torch.float32)
                    tr_lee = torch.tensor(feats["lee"][tr_idx], dtype=torch.float32)
                    tr_sx = torch.tensor(sx_arr[tr_idx], dtype=torch.float32)
                    opt = torch.optim.AdamW(params, lr=1.5e-2, weight_decay=1e-3)
                    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
                    bsz = 512
                    n_tr = len(tr_idx)
                    model.train()
                    for _ in range(epochs):
                        perm = torch.randperm(n_tr)
                        for s0 in range(0, n_tr, bsz):
                            idx_m = perm[s0 : s0 + bsz]
                            sub_mask = tr_batch.mask[idx_m]
                            n_max = int(sub_mask.sum(dim=-1).max().item())
                            sub_b = type(tr_batch)(
                                thickness=tr_batch.thickness[idx_m, :n_max],
                                density=tr_batch.density[idx_m, :n_max],
                                temperature=tr_batch.temperature[idx_m, :n_max],
                                grain_size=tr_batch.grain_size[idx_m, :n_max],
                                grain_type=tr_batch.grain_type[idx_m, :n_max],
                                lwc=tr_batch.lwc[idx_m, :n_max],
                                mask=sub_mask[:, :n_max],
                            )
                            opt.zero_grad()
                            pred = model(
                                sub_b, tr_s[idx_m], terrain_features=tr_t[idx_m],
                                wind_drift_raw=tr_w[idx_m], lee_alignment=tr_lee[idx_m],
                                winstral_sx_deg=tr_sx[idx_m], snow72_raw=tr_sn[idx_m],
                                override_sigma=ov_sigma,
                            )
                            loss = model.compute_loss(pred, y_tr[idx_m], sub_b.mask, sample_weights=weights[idx_m], lambda_physics=0.08)["loss"]
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(params, max_norm=2.0)
                            opt.step()
                        sched.step()
            model.eval()
            with torch.no_grad():
                p_te = model(
                    te_batch,
                    torch.tensor(feats["slopes"][te_idx], dtype=torch.float32),
                    terrain_features=torch.tensor(tw_te, dtype=torch.float32),
                    wind_drift_raw=torch.tensor(feats["wind_drift_raw"][te_idx], dtype=torch.float32),
                    lee_alignment=torch.tensor(feats["lee"][te_idx], dtype=torch.float32),
                    winstral_sx_deg=torch.tensor(sx_arr[te_idx], dtype=torch.float32),
                    snow72_raw=torch.tensor(feats["snow72_raw"][te_idx], dtype=torch.float32),
                    override_sigma=ov_sigma,
                ).prob.numpy()
            return te_idx, p_te

        with ThreadPoolExecutor(max_workers=4) as pool:
            for te_idx, p_te in pool.map(_fold, enumerate(splits)):
                oof[te_idx] = p_te

        ov = compute_pareto_frontier(y, oof)
        res = {
            "name": name,
            "auroc": round(float(ov.auroc), 4),
            "fom_at_apr_80": round(float(ov.fom_at_apr_80), 4),
            "fom_at_apr_60": round(float(ov.fom_at_apr_60), 4),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        print(f"  [ABL] {name:<36} | AUROC={res['auroc']:.4f} | FoM@80={100*res['fom_at_apr_80']:.1f}% ({res['elapsed_s']}s)", flush=True)
        return res, oof

    variants = [
        ("Full NivoDiff v4 (B4)", dict()),
        ("w/o Thin-Spot Quadrature", dict(use_thin_spots=False)),
        ("w/o Winstral Sx Shelter", dict(use_sx=False)),
        ("w/o Overburden Sintering", dict(use_overburden_sintering=False)),
        ("w/o Wind & Storm Slab", dict(use_wind_slab=False)),
        ("w/o Learned Constitutive MLPs", dict(learnable_constitutive=False)),
        ("Untrained Analytical Prior (B3)", dict(learnable_constitutive=False, train_model=False)),
    ]
    existing_by_name: Dict[str, Dict[str, Any]] = {}
    if ABL_FR_PATH.exists():
        try:
            for row in json.loads(ABL_FR_PATH.read_text(encoding="utf-8")).get("ablations", []):
                existing_by_name[row["name"]] = row
        except Exception:
            pass

    if subset == "abl1":
        run_indices = [0, 1, 2, 3]
    elif subset == "abl2":
        run_indices = [4, 5, 6]
    else:
        run_indices = list(range(len(variants)))

    for idx in run_indices:
        vname, kw = variants[idx]
        if vname in existing_by_name:
            print(f"  [ABL] CACHED {vname:<30} | AUROC={existing_by_name[vname]['auroc']:.4f}", flush=True)
            continue
        r, _ = _run_variant(vname, **kw)
        existing_by_name[vname] = r
        rows = [existing_by_name[vn] for vn, _ in variants if vn in existing_by_name]
        if rows and rows[0]["name"] == variants[0][0]:
            full_auc = rows[0]["auroc"]
            for rr in rows:
                rr["delta_vs_full"] = round(float(rr["auroc"] - full_auc), 4)
        payload = {"n": int(len(y)), "n_pos": int(y.sum()), "task": "Task B (All-France Spatial Cluster CV)", "ablations": rows}
        ABL_FR_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    rows = [existing_by_name[vname] for vname, _ in variants if vname in existing_by_name]
    if rows and rows[0]["name"] == variants[0][0]:
        full_auc = rows[0]["auroc"]
        for r in rows:
            r["delta_vs_full"] = round(float(r["auroc"] - full_auc), 4)

    payload = {"n": int(len(y)), "n_pos": int(y.sum()), "task": "Task B (All-France Spatial Cluster CV)", "ablations": rows}
    ABL_FR_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def train_and_calibrate_national_bundle(
    df_b: pd.DataFrame,
    profs_b: List[SnowProfile],
    X_snow_b: np.ndarray,
    y: np.ndarray,
    splits: List[Tuple[str, np.ndarray, np.ndarray]],
) -> Dict[str, Any]:
    """Run strictly nested spatial OOF Platt calibration and train final All-France production checkpoint."""
    t0 = time.perf_counter()
    feats = _prepare_feature_arrays(df_b)
    _, X_phys_b3 = compute_analytical_fracture_features(
        profiles=profs_b,
        slopes=feats["slopes"],
        wind_drift_raw=feats["wind_drift_raw"],
        lee=feats["lee"],
        sx=feats["sx"],
        snow72_raw=feats["snow72_raw"],
    )

    # Leak-free native SLF SNOWPACK stability indices (Sn38, Sk38, Sdef, SSI_min, rc_min; NaN if missing)
    sp_idx = pd.read_parquet(
        SNOWPACK_FR_DIR / "index.parquet",
        columns=["massif", "elevation_m", "aspect", "date", "pro_path"],
    )
    sp_idx["date_s"] = pd.to_datetime(sp_idx["date"]).dt.strftime("%Y-%m-%d")
    sp_lookup = dict(
        zip(
            zip(sp_idx["massif"], sp_idx["elevation_m"].astype(int), sp_idx["aspect"], sp_idx["date_s"]),
            sp_idx["pro_path"],
        )
    )
    dates_s = df_b["event_date"].dt.strftime("%Y-%m-%d").tolist()
    row_paths = [
        sp_lookup.get(k)
        for k in zip(df_b["massif"].tolist(), df_b["sim_elev"].astype(int).tolist(), df_b["sim_aspect"].tolist(), dates_s)
    ]
    X_nat = extract_native_stability_matrix(row_paths, dates_s, max_workers=8)
    print(f"  [NATIVE] Parsed 5 native SNOWPACK indices (NaN kept, finite frac={100*np.isfinite(X_nat).mean():.1f}%)", flush=True)

    d_site = df_b["bera_danger_at_site"].fillna(df_b["bera_risque_maxi"]).fillna(2).to_numpy(dtype=np.float32)
    r_max = df_b["bera_risque_maxi"].fillna(df_b["bera_danger_at_site"]).fillna(2).to_numpy(dtype=np.float32)
    in_crit = df_b["bera_in_critical_aspect"].fillna(False).to_numpy(dtype=np.float32)
    X_bera5 = np.column_stack([d_site, in_crit, d_site * in_crit, r_max, r_max - d_site]).astype(np.float32)

    X_hybrid = np.hstack([X_snow_b, feats["X_tw"], X_phys_b3, X_nat]).astype(np.float32)
    X_b9 = np.hstack([X_hybrid, X_bera5]).astype(np.float32)

    def _make_b8_gbdt():
        return HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=110, min_samples_leaf=25, l2_regularization=3.0, random_state=42
        )

    def _make_b9_gbdt():
        return HistGradientBoostingClassifier(
            max_depth=2, learning_rate=0.05, max_iter=160, min_samples_leaf=40, l2_regularization=5.0, random_state=42
        )

    def _oof_fold(item):
        fname, tr, te = item
        torch.set_num_threads(1)
        p4, _ = train_nivodiff_split(profs_b, feats, y, tr, te, epochs=25)
        sc1 = StandardScaler()
        clf1 = _make_logreg(alpha=1.0).fit(sc1.fit_transform(feats["X_bera"][tr]), y[tr])
        p1 = clf1.predict_proba(sc1.transform(feats["X_bera"][te]))[:, 1]
        pg8 = _make_b8_gbdt().fit(X_hybrid[tr], y[tr]).predict_proba(X_hybrid[te])[:, 1]
        pg9 = _make_b9_gbdt().fit(X_b9[tr], y[tr]).predict_proba(X_b9[te])[:, 1]
        return te, p1, p4, pg8, pg9

    oof_b1 = np.zeros(len(y), dtype=np.float64)
    oof_b4 = np.zeros(len(y), dtype=np.float64)
    oof_b8 = np.zeros(len(y), dtype=np.float64)
    oof_b9 = np.zeros(len(y), dtype=np.float64)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for te, p1, p4, pg8, pg9 in pool.map(_oof_fold, splits):
            oof_b1[te] = p1
            oof_b4[te] = p4
            oof_b8[te] = 0.30 * p4 + 0.70 * pg8
            oof_b9[te] = pg9

    # Also compute leak-free 9-winter LOSO OOF metrics for B8-GBDT and B9-GBDT (no NaN leakage)
    loso_b8 = np.zeros(len(y), dtype=np.float64)
    loso_b9 = np.zeros(len(y), dtype=np.float64)
    for _, tr, te in leave_one_season_out(df_b["season"].astype(str).to_numpy()):
        loso_b8[te] = _make_b8_gbdt().fit(X_hybrid[tr], y[tr]).predict_proba(X_hybrid[te])[:, 1]
        loso_b9[te] = _make_b9_gbdt().fit(X_b9[tr], y[tr]).predict_proba(X_b9[te])[:, 1]

    # Strictly nested spatial calibration
    nested_b1 = np.zeros(len(y), dtype=np.float64)
    nested_b8 = np.zeros(len(y), dtype=np.float64)
    nested_b9 = np.zeros(len(y), dtype=np.float64)
    for _, tr, te in splits:
        nested_b1[te] = PlattCalibrator.fit(oof_b1[tr], y[tr]).predict(oof_b1[te])
        nested_b8[te] = PlattCalibrator.fit(oof_b8[tr], y[tr]).predict(oof_b8[te])
        nested_b9[te] = PlattCalibrator.fit(oof_b9[tr], y[tr]).predict(oof_b9[te])

    diag_raw_b9 = calibration_diagnostics(y, oof_b9, n_bins=5)
    diag_cal_b9 = calibration_diagnostics(y, nested_b9, n_bins=5)
    diag_cal_b8 = calibration_diagnostics(y, nested_b8, n_bins=5)
    diag_cal_b1 = calibration_diagnostics(y, nested_b1, n_bins=5)
    auc_b8_sp = float(roc_auc_score(y, oof_b8))
    auc_b9_sp = float(roc_auc_score(y, oof_b9))
    auc_b8_lo = float(roc_auc_score(y, loso_b8))
    auc_b9_lo = float(roc_auc_score(y, loso_b9))
    fom_b9_lo = float(compute_pareto_frontier(y, loso_b9).fom_at_apr_80)
    print(
        f"  [CALIB] Spatial OOF AUC: B8={auc_b8_sp:.4f} | B9={auc_b9_sp:.4f} | "
        f"LOSO AUC (leak-free NaN): B8g={auc_b8_lo:.4f} | B9={auc_b9_lo:.4f} (FoM@80={100*fom_b9_lo:.1f}%)",
        flush=True,
    )
    print(
        f"  [CALIB] B9 raw->cal: ECE {100*diag_raw_b9['ece']:.2f}% -> {100*diag_cal_b9['ece']:.2f}% | "
        f"Brier {diag_raw_b9['brier']:.4f} -> {diag_cal_b9['brier']:.4f} | B8 cal ECE={100*diag_cal_b8['ece']:.2f}%",
        flush=True,
    )

    b8_cal = PlattCalibrator.fit(oof_b8, y)
    b9_cal = PlattCalibrator.fit(oof_b9, y)

    # Final production models trained on 100% of national 9-winter x 36-massif Task B dataset
    torch.manual_seed(42)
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
        terrain_dim=tw_scaled.shape[1], n_quadrature=5, base_sigma=0.25,
        learnable_constitutive=True, learn_terrain_variability=True,
        use_wind_slab=True, use_overburden_sintering=True, hidden_dim=24, max_abs_log_delta=1.2,
    )
    torch.set_num_threads(4)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-2, weight_decay=1e-3)
    epochs = 40
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = len(y)
    bsz = 512
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for s0 in range(0, n, bsz):
            idx_m = perm[s0 : s0 + bsz]
            sub_mask = batch.mask[idx_m]
            n_max = int(sub_mask.sum(dim=-1).max().item())
            sub_b = type(batch)(
                thickness=batch.thickness[idx_m, :n_max],
                density=batch.density[idx_m, :n_max],
                temperature=batch.temperature[idx_m, :n_max],
                grain_size=batch.grain_size[idx_m, :n_max],
                grain_type=batch.grain_type[idx_m, :n_max],
                lwc=batch.lwc[idx_m, :n_max],
                mask=sub_mask[:, :n_max],
            )
            opt.zero_grad()
            pred = model(
                sub_b, slopes[idx_m], terrain_features=terrain_t[idx_m],
                wind_drift_raw=wind_w[idx_m], lee_alignment=lee_t[idx_m],
                winstral_sx_deg=sx_t[idx_m], snow72_raw=snow72_t[idx_m],
            )
            loss = model.compute_loss(pred, y_t[idx_m], sub_b.mask, sample_weights=weights[idx_m], lambda_physics=0.08)["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            opt.step()
        sched.step()

    b8_gbdt = _make_b8_gbdt().fit(X_hybrid, y)
    b9_gbdt = _make_b9_gbdt().fit(X_b9, y)
    b1_scaler = StandardScaler()
    b1_logreg = _make_logreg(alpha=1.0).fit(b1_scaler.fit_transform(feats["X_bera"]), y)

    calib_report = {
        "n_eval": int(len(y)),
        "n_massifs": int(df_b["massif"].nunique()),
        "base_rate": round(float(y.mean()), 4),
        "uses_native_stability": True,
        "uses_bera_risque_maxi": True,
        "b9_model": "HGBDT(d=2,it=160,leaf=40,l2=5)",
        "spatial_oof_auc_b8": round(auc_b8_sp, 4),
        "spatial_oof_auc_b9": round(auc_b9_sp, 4),
        "loso_oof_auc_b8_gbdt": round(auc_b8_lo, 4),
        "loso_oof_auc_b9": round(auc_b9_lo, 4),
        "loso_oof_fom80_b9": round(fom_b9_lo, 4),
        "b9_raw_oof": diag_raw_b9,
        "b9_calibrated_nested_oof": diag_cal_b9,
        "b8_calibrated_nested_oof": diag_cal_b8,
        "b1_calibrated_nested_oof": diag_cal_b1,
        "b8_platt": b8_cal.to_dict(),
        "b9_platt": b9_cal.to_dict(),
    }
    CALIB_FR_PATH.write_text(json.dumps(calib_report, indent=2), encoding="utf-8")
    torch.save(
        {
            "model_state": model.state_dict(),
            "terrain_dim": int(tw_scaled.shape[1]),
            "scaler_mean": sc_tw.mean_.tolist(),
            "scaler_scale": sc_tw.scale_.tolist(),
            "b8_gbdt": b8_gbdt,
            "b9_gbdt": b9_gbdt,
            "uses_native_stability": True,
            "b1_scaler": b1_scaler,
            "b1_logreg": b1_logreg,
            "b8_calibrator": b8_cal.to_dict(),
            "b9_calibrator": b9_cal.to_dict(),
            "b8_weight_b4": 0.30,
            "b9_weight_bera": 0.50,
            "b9_weight_b4": 0.0,
            "n_train": int(n),
            "n_pos": int(y.sum()),
            "n_massifs": int(df_b["massif"].nunique()),
        },
        CKPT_FR_PATH,
    )
    print(f"  Saved national calibrated checkpoint to {CKPT_FR_PATH} in {time.perf_counter()-t0:.1f}s", flush=True)
    return calib_report


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=["exp1a", "exp1b", "exp2a", "exp2b", "abl1", "abl2", "calib", "combine", "all"],
        default="all",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("=== Loading & aligning National 9-Winter x 36-Massif Dry-Snow Dataset ===", flush=True)
    df_dry, profs_dry, X_snow_dry = build_aligned_france_dataset(dry_only=True)
    print(
        f"Aligned national dry-snow outings: {len(df_dry)} across {df_dry['massif'].nunique()} massifs "
        f"({df_dry['mountain'].value_counts().to_dict()})",
        flush=True,
    )

    y_a = df_dry["has_instability_sign"].astype(int).to_numpy()
    strict_pos = df_dry["avalanche_signs"].str.contains("accidental_avalanche|danger_sign", na=False)
    strict_neg = df_dry["has_no_avalanche_sign"].fillna(False)
    keep_b = (strict_pos | strict_neg).to_numpy()
    df_b = df_dry.loc[keep_b].reset_index(drop=True)
    profs_b = [profs_dry[i] for i in np.flatnonzero(keep_b)]
    X_snow_b = X_snow_dry[keep_b]
    y_b = strict_pos.loc[keep_b].astype(int).to_numpy()
    print(
        f"Task B (skier-proximal dry-slab): N={len(df_b)}, pos={int(y_b.sum())} ({100*y_b.mean():.1f}%) "
        f"across {df_b['massif'].nunique()} massifs | ranges={df_b['mountain'].value_counts().to_dict()}",
        flush=True,
    )

    geo_splits = make_geographic_cluster_splits(df_b)

    if args.stage in ("exp1a", "all"):
        loso_a = list(leave_one_season_out(df_dry["season"].to_numpy()))
        res_1a = evaluate_cv("EXP 1A (ALL-FRANCE): 9-Winter LOSO — Field Instability Signs", df_dry, profs_dry, X_snow_dry, y_a, loso_a)
        (PROC_DIR / "france_9y_exp1a_v4.json").write_text(json.dumps(res_1a, indent=2), encoding="utf-8")

    if args.stage in ("exp1b", "all"):
        loso_b = list(leave_one_season_out(df_b["season"].to_numpy()))
        res_1b = evaluate_cv("EXP 1B (ALL-FRANCE): 9-Winter LOSO — Direct Skier Triggers & Whumpfs", df_b, profs_b, X_snow_b, y_b, loso_b)
        (PROC_DIR / "france_9y_exp1b_v4.json").write_text(json.dumps(res_1b, indent=2), encoding="utf-8")

    if args.stage in ("exp2a", "all"):
        res_2a = evaluate_cv("EXP 2A (ALL-FRANCE): 7-Cluster Spatial Transfer (All Massifs Out-of-Massif)", df_b, profs_b, X_snow_b, y_b, geo_splits)
        (PROC_DIR / "france_9y_exp2_spatial_v4.json").write_text(json.dumps(res_2a, indent=2), encoding="utf-8")

    if args.stage in ("exp2b", "all"):
        range_splits = make_range_splits(df_b)
        res_2b = evaluate_cv("EXP 2B (ALL-FRANCE): Leave-One-Mountain-Range-Out Zero-Shot Transfer", df_b, profs_b, X_snow_b, y_b, range_splits)
        (PROC_DIR / "france_9y_exp2_range_v4.json").write_text(json.dumps(res_2b, indent=2), encoding="utf-8")

    if args.stage in ("abl1", "abl2", "all"):
        print(f"\n=== Running National Component Ablation Study ({args.stage}) ===", flush=True)
        run_ablation_suite(df_b, profs_b, y_b, geo_splits, subset=args.stage)

    if args.stage in ("calib", "all"):
        print("\n=== Running Nested Spatial Calibration & Training Final All-France Bundle ===", flush=True)
        train_and_calibrate_national_bundle(df_b, profs_b, X_snow_b, y_b, geo_splits)

    if args.stage in ("combine", "calib", "all"):
        req = [
            PROC_DIR / "france_9y_exp1a_v4.json",
            PROC_DIR / "france_9y_exp1b_v4.json",
            PROC_DIR / "france_9y_exp2_spatial_v4.json",
            PROC_DIR / "france_9y_exp2_range_v4.json",
            ABL_FR_PATH,
            CALIB_FR_PATH,
        ]
        if all(p.exists() for p in req):
            massif_summary = []
            for mk, grp in df_dry.groupby("massif"):
                b_grp = df_b[df_b["massif"] == mk]
                massif_summary.append({
                    "key": mk,
                    "name": ALL_FRANCE_MASSIFS[mk].name,
                    "mountain": ALL_FRANCE_MASSIFS[mk].mountain,
                    "n_task_a": int(len(grp)),
                    "pos_task_a": int(grp["has_instability_sign"].sum()),
                    "n_task_b": int(len(b_grp)),
                    "pos_task_b": int(b_grp["avalanche_signs"].str.contains("accidental_avalanche|danger_sign", na=False).sum()),
                })
            bundle_out = {
                "dataset": {
                    "n_massifs_task_a": int(df_dry["massif"].nunique()),
                    "n_massifs_task_b": int(df_b["massif"].nunique()),
                    "n_task_a": int(len(df_dry)),
                    "pos_task_a": int(y_a.sum()),
                    "n_task_b": int(len(df_b)),
                    "pos_task_b": int(y_b.sum()),
                    "by_range_task_a": {k: int(v) for k, v in df_dry["mountain"].value_counts().items()},
                    "by_range_task_b": {k: int(v) for k, v in df_b["mountain"].value_counts().items()},
                    "by_massif": sorted(massif_summary, key=lambda x: (-x["n_task_a"], x["key"])),
                },
                "exp1a": json.loads((PROC_DIR / "france_9y_exp1a_v4.json").read_text(encoding="utf-8")),
                "exp1b": json.loads((PROC_DIR / "france_9y_exp1b_v4.json").read_text(encoding="utf-8")),
                "exp2_spatial": json.loads((PROC_DIR / "france_9y_exp2_spatial_v4.json").read_text(encoding="utf-8")),
                "exp2_range": json.loads((PROC_DIR / "france_9y_exp2_range_v4.json").read_text(encoding="utf-8")),
                "ablations": json.loads(ABL_FR_PATH.read_text(encoding="utf-8")),
                "calibration": json.loads(CALIB_FR_PATH.read_text(encoding="utf-8")),
                "wall_time_s": round(time.perf_counter() - t0, 1),
            }
            RESULTS_FR_PATH.write_text(json.dumps(bundle_out, indent=2), encoding="utf-8")
            print(f"\nCOMBINED ALL-FRANCE BENCHMARK SUMMARY SAVED -> {RESULTS_FR_PATH}", flush=True)


if __name__ == "__main__":
    main()
