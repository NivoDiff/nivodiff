#!/usr/bin/env python3
"""Apples-to-apples 8-winter (2016-2024) AERIS S2M benchmark for NivoDiff.

Compares on the exact same 36-massif French mountain dataset (2016-2017 .. 2023-2024,
matching S2M v2024.1 temporal extent):
  1. Official Météo-France Crocus-MEPRA (ACC_LEV, NAT_LEV, DEP_HIG, DEP_MOD) directly
     from S2M allslopes PRO_*.nc on Camptocamp Task A/B and Skitour Task B.
  2. Current NivoDiff v3 driven by NASA POWER (50 km) + SLF SNOWPACK 3.7.0.
  3. NivoDiff v3 driven by SAFRAN (300 m obs-assimilated) + SLF SNOWPACK 3.7.0
     (clean 2x2 forcing ablation).
  4. Combined SAFRAN + SNOWPACK + S2M Crocus/MEPRA upper bound.
  5. Cross-forcing transfer test: train on SAFRAN+SNOWPACK -> evaluate on
     NASA POWER+SNOWPACK (directly tests operational benefit for live nivodiff.cloud.run).

Stages (run individually or via --stage all):
  --stage mepra     Evaluate official Crocus-MEPRA from PRO_*.nc (no SNOWPACK run needed)
  --stage snowpack  Run SLF SNOWPACK 3.7.0 forced by SAFRAN flat FORCING_*.nc (8 winters)
  --stage full      Run complete 2x2 ablation + cross-forcing transfer & write JSON report
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from nivodiff.data.massifs import ALL_FRANCE_MASSIFS, ASPECT_TO_DEG, ASPECTS_8
from nivodiff.data.native_stability import extract_native_stability_matrix, extract_surface_kinematics_matrix
from nivodiff.data.s2m import (
    ALL_PRO_EXTRACT_VARS,
    discover_s2m_files,
    extract_s2m_pro_for_outings,
    extract_safran_hourly,
    safran_hourly_to_daily_features,
)
from nivodiff.data.snowpack_io import SnowProfile
from nivodiff.data.snowpack_runner import (
    STUDY_WINTERS_9Y,
    SimulationResult,
    SnowpackArchive,
    build_snowpack_archive,
    load_existing_snowpack_run,
    run_snowpack_season,
)
from nivodiff.data.terrain import compute_lee_alignment, compute_winstral_sx
from nivodiff.eval.pareto import compute_pareto_frontier, leave_one_season_out
from nivodiff.models.hybrid import compute_analytical_fracture_features
from nivodiff.physics.anticrack import compute_weac_mixed_mode_features
from scripts.run_france_benchmark_9y import (
    OUTINGS_FR_PATH,
    PROC_DIR,
    SNOWPACK_FR_DIR,
    build_aligned_france_dataset,
    make_geographic_cluster_splits,
    make_range_splits,
)
from scripts.run_study_benchmark_9y import (
    ASPECT_TO_4,
    _prepare_feature_arrays,
    extract_snowpack_summary_features,
    paired_bootstrap_ci,
)
from scripts.train_v3_france import (
    _make_v3_gbdt_0pct,
    _make_v3_gbdt_bra,
    _slope_exposure_weights,
)

S2M_RAW_DIR = ROOT / "data" / "raw" / "s2m" / "2024.1"
S2M_SP_DIR = PROC_DIR / "snowpack_s2m_8y"
S2M_METEO_PARQUET = S2M_SP_DIR / "safran_daily_meteo_8y.parquet"
S2M_PRO_CACHE_C2C = PROC_DIR / "s2m_pro_aligned_c2c_8y.parquet"
S2M_PRO_CACHE_SKITOUR = PROC_DIR / "s2m_pro_aligned_skitour_8y.parquet"
REPORT_PATH = PROC_DIR / "s2m_benchmark_report.json"

# 8 overlapping winters in S2M v2024.1 (2016-2017 through 2023-2024)
S2M_WINTERS_8Y: Tuple[Tuple[str, str, str], ...] = tuple(
    (lbl, s0, f"{s1[:4]}-05-15") for lbl, s0, s1 in STUDY_WINTERS_9Y if lbl != "2024-2025"
)
S2M_SEASONS_SET = {lbl for lbl, _, _ in S2M_WINTERS_8Y}
# Use 2100 m and 2400 m (exact SAFRAN 300 m bands, snapping to nearest band for lower massifs)
S2M_ELEVATIONS_M: Tuple[int, int] = (2100, 2400)


def _score_predictions(
    y: np.ndarray,
    scores: np.ndarray,
    ref_scores: np.ndarray | None = None,
    *,
    n_boot: int = 500,
) -> Dict[str, Any]:
    """Compute AUROC, FOM@80%/60%, and optional paired bootstrap delta/p-value."""
    valid = np.isfinite(scores)
    if valid.sum() < 20 or len(np.unique(y[valid])) < 2:
        return {"n_valid": int(valid.sum()), "coverage": float(valid.mean()), "auroc": None}
    yv = y[valid]
    sv = scores[valid]
    auroc = float(roc_auc_score(yv, sv))
    pf = compute_pareto_frontier(yv, sv)
    out: Dict[str, Any] = {
        "n_valid": int(valid.sum()),
        "coverage": round(float(valid.mean()), 4),
        "auroc": round(auroc, 4),
        "fom80": round(float(pf.fom_at_apr_80), 4),
        "fom60": round(float(pf.fom_at_apr_60), 4),
    }
    if ref_scores is not None:
        ref_v = ref_scores[valid]
        if np.all(np.isfinite(ref_v)):
            boot = paired_bootstrap_ci(yv, sv, ref_v, n_boot=n_boot, seed=42)
            out["auroc_ci95"] = [boot["auroc_ci_lo"], boot["auroc_ci_hi"]]
            out["delta_vs_ref"] = boot["delta_vs_bera"]
            out["ci95_delta"] = [boot["delta_ci_lo"], boot["delta_ci_hi"]]
            out["p_vs_ref"] = boot["p_value_gt_bera"]
    return out


def _cv_gbdt(
    X: np.ndarray,
    y: np.ndarray,
    sw: np.ndarray,
    splits: List[Tuple[str, np.ndarray, np.ndarray]],
    make_fn,
) -> np.ndarray:
    oof = np.zeros(len(y), dtype=np.float64)
    for _, tr, te in splits:
        oof[te] = make_fn().fit(X[tr], y[tr], sample_weight=sw[tr]).predict_proba(X[te])[:, 1]
    return oof


def _build_v3_features_for_archive(
    df: pd.DataFrame,
    profs: List[SnowProfile],
    X_snow: np.ndarray,
    sp_dir: Path,
) -> Dict[str, np.ndarray]:
    """Compute the exact NivoDiff v3 feature blocks (physics + native + kinematics + WEAC + BERA)."""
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
    X_weac = compute_weac_mixed_mode_features(profs, feats["slopes"])

    sp_idx = pd.read_parquet(
        sp_dir / "index.parquet",
        columns=["massif", "elevation_m", "aspect", "date", "pro_path"],
    )
    sp_idx["date_s"] = pd.to_datetime(sp_idx["date"]).dt.strftime("%Y-%m-%d")
    sp_lookup = dict(
        zip(
            zip(sp_idx["massif"], sp_idx["elevation_m"].astype(int), sp_idx["aspect"], sp_idx["date_s"]),
            sp_idx["pro_path"],
        )
    )
    dates_s = df["event_date"].dt.strftime("%Y-%m-%d").tolist()
    paths = [
        sp_lookup.get(k)
        for k in zip(df["massif"].tolist(), df["sim_elev"].astype(int).tolist(), df["sim_aspect"].tolist(), dates_s)
    ]
    X_nat = extract_native_stability_matrix(paths, dates_s, max_workers=8)
    X_kin = extract_surface_kinematics_matrix(paths, dates_s, max_workers=8)

    d = df["bera_danger_at_site"].fillna(df["bera_risque_maxi"]).fillna(2).to_numpy(dtype=np.float32)
    rm = df["bera_risque_maxi"].fillna(df["bera_danger_at_site"]).fillna(2).to_numpy(dtype=np.float32)
    ic = df["bera_in_critical_aspect"].fillna(False).to_numpy(dtype=np.float32)
    X_b5 = np.column_stack([d, ic, d * ic, rm, rm - d]).astype(np.float32)

    X_0pct = np.hstack([X_snow, feats["X_tw"], X_phys, X_nat, X_kin, X_weac]).astype(np.float32)
    X_bera = np.hstack([X_0pct, X_b5]).astype(np.float32)
    return {
        "X_0pct": X_0pct,
        "X_bera": X_bera,
        "X_b5": X_b5,
        "bera_site": d.astype(np.float64),
        "slopes": feats["slopes"],
    }


def _run_safran_snowpack_worker(args: Tuple[str, int, List[str], str]) -> Tuple[List[dict], pd.DataFrame]:
    """Worker running SLF SNOWPACK 3.7.0 across all 8 winters for one (massif, elev)."""
    massif_key, target_elev, forcing_strs, out_dir_str = args
    forcing_paths = [Path(p) for p in forcing_strs]
    out_dir = Path(out_dir_str)
    runs_root = out_dir / "runs"
    hourly_df, actual_zs = extract_safran_hourly(forcing_paths, massif_key, target_elev)
    daily_df = safran_hourly_to_daily_features(hourly_df, massif_key, target_elev, actual_zs)

    results_meta: List[dict] = []
    for season_lbl, s_start, s_end in S2M_WINTERS_8Y:
        existing = load_existing_snowpack_run(
            massif_key=massif_key,
            elevation_m=target_elev,
            season_label=season_lbl,
            search_roots=[runs_root],
        )
        if existing is None:
            t0 = pd.Timestamp(f"{s_start}T00:00:00Z") - pd.Timedelta(days=1)
            t1 = pd.Timestamp(f"{s_end}T23:00:00Z")
            sub = hourly_df[(hourly_df["timestamp"] >= t0) & (hourly_df["timestamp"] <= t1)]
            if len(sub) < 24 * 60:
                continue
            existing = run_snowpack_season(
                massif_key=massif_key,
                elevation_m=target_elev,
                season_label=season_lbl,
                start_date=s_start,
                end_date=s_end,
                meteo_df=hourly_df,
                work_root=runs_root,
                calculation_step_length=30.0,
                height_new_elem=0.03,
            )
        results_meta.append(
            {
                "massif": existing.massif,
                "elevation_m": existing.elevation_m,
                "season": existing.season,
                "station_id": existing.station_id,
                "pro_files": {k: str(v) for k, v in existing.pro_files.items()},
                "returncode": existing.returncode,
                "duration_s": existing.duration_s,
            }
        )
    return results_meta, daily_df


def run_stage_snowpack(s2m_dir: Path, workers: int = 4) -> Dict[str, Any]:
    """Extract SAFRAN hourly forcing and run SLF SNOWPACK 3.7.0 across all 36 massifs x 8 winters."""
    inv = discover_s2m_files(s2m_dir)
    forcing_files = inv.forcing_flat or inv.forcing_allslopes
    if not forcing_files:
        raise FileNotFoundError(
            f"No S2M FORCING_*.nc files found under {s2m_dir}. "
            "Download batch1 (alp/pyr/cor flat meteo) via scripts/s2m_aeris_client.py first."
        )
    print(f"Found {len(forcing_files)} SAFRAN FORCING NetCDF files under {s2m_dir}.", flush=True)
    S2M_SP_DIR.mkdir(parents=True, exist_ok=True)

    tasks = [
        (mkey, elev, [str(p) for p in forcing_files], str(S2M_SP_DIR))
        for mkey in sorted(ALL_FRANCE_MASSIFS.keys())
        for elev in S2M_ELEVATIONS_M
    ]
    t0 = time.perf_counter()
    sim_results: List[SimulationResult] = []
    daily_frames: List[pd.DataFrame] = []

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_run_safran_snowpack_worker, t): (t[0], t[1]) for t in tasks}
        done = 0
        for fut in as_completed(futs):
            mkey, elev = futs[fut]
            done += 1
            meta_list, daily_df = fut.result()
            daily_frames.append(daily_df)
            for m in meta_list:
                sim_results.append(
                    SimulationResult(
                        massif=m["massif"],
                        elevation_m=m["elevation_m"],
                        season=m["season"],
                        station_id=m["station_id"],
                        pro_files={k: Path(v) for k, v in m["pro_files"].items()},
                        returncode=m["returncode"],
                        duration_s=m["duration_s"],
                        stdout="",
                        stderr="",
                    )
                )
            if done % 6 == 0 or done == len(tasks):
                print(f"  [{done}/{len(tasks)}] finished {mkey} {elev}m ({time.perf_counter()-t0:.1f}s)", flush=True)

    daily_all = pd.concat(daily_frames, ignore_index=True)
    daily_all.to_parquet(S2M_METEO_PARQUET, index=False)
    print(f"Saved SAFRAN daily meteo ({len(daily_all)} rows) -> {S2M_METEO_PARQUET}", flush=True)

    _, idx_path, npz_path = build_snowpack_archive(
        sim_results,
        out_dir=S2M_SP_DIR,
        npz_name="profiles_2016_2024.npz",
    )
    elapsed = time.perf_counter() - t0
    print(f"Built S2M SNOWPACK archive ({idx_path}, {npz_path}) in {elapsed:.1f}s.", flush=True)
    return {
        "n_forcing_files": len(forcing_files),
        "n_runs": len(sim_results),
        "daily_meteo_rows": len(daily_all),
        "elapsed_s": round(elapsed, 1),
    }


def _load_c2c_8y_base() -> Tuple[pd.DataFrame, List[SnowProfile], np.ndarray, np.ndarray]:
    """Load Camptocamp dry aligned dataset restricted strictly to S2M's 8 winters (2016-2024)."""
    df_a, profs_a, X_snow_a = build_aligned_france_dataset(dry_only=True)
    mask8 = df_a["season"].astype(str).isin(S2M_SEASONS_SET).to_numpy()
    idx8 = np.flatnonzero(mask8)
    df8 = df_a.iloc[idx8].reset_index(drop=True)
    profs8 = [profs_a[i] for i in idx8]
    X_snow8 = X_snow_a[idx8]

    strict_pos = df8["avalanche_signs"].str.contains("accidental_avalanche|danger_sign", na=False)
    strict_neg = df8["has_no_avalanche_sign"].fillna(False)
    keep_b = (strict_pos | strict_neg).to_numpy()
    return df8, profs8, X_snow8, keep_b


def run_stage_mepra(s2m_dir: Path, *, force_extract: bool = False) -> Dict[str, Any]:
    """Evaluate official Météo-France Crocus-MEPRA directly on Camptocamp Task A/B & Skitour."""
    inv = discover_s2m_files(s2m_dir)
    pro_files = inv.pro_allslopes or inv.pro_flat
    if not pro_files:
        raise FileNotFoundError(
            f"No S2M PRO_*.nc files found under {s2m_dir}. "
            "Download batch2+batch3 (alp/pyr/cor allslopes pro) via scripts/s2m_aeris_client.py first."
        )
    print(f"Found {len(pro_files)} S2M PRO NetCDF files under {s2m_dir}.", flush=True)

    df8, _, _, keep_b = _load_c2c_8y_base()
    if S2M_PRO_CACHE_C2C.exists() and not force_extract:
        pro_df = pd.read_parquet(S2M_PRO_CACHE_C2C)
        if len(pro_df) != len(df8):
            pro_df = extract_s2m_pro_for_outings(pro_files, df8, target_slope=40.0)
            pro_df.to_parquet(S2M_PRO_CACHE_C2C, index=False)
    else:
        pro_df = extract_s2m_pro_for_outings(pro_files, df8, target_slope=40.0)
        pro_df.to_parquet(S2M_PRO_CACHE_C2C, index=False)

    y_a = df8["has_instability_sign"].astype(int).to_numpy()
    bera_a = df8["bera_danger_at_site"].fillna(df8["bera_risque_maxi"]).fillna(2).to_numpy(dtype=np.float64)
    y_b = df8.loc[keep_b, "avalanche_signs"].str.contains("accidental_avalanche|danger_sign", na=False).astype(int).to_numpy()
    bera_b = bera_a[keep_b]

    report: Dict[str, Any] = {
        "n_pro_files": len(pro_files),
        "c2c_task_a_n": int(len(df8)),
        "c2c_task_a_pos": int(y_a.sum()),
        "c2c_task_a_s2m_matched": int(pro_df["s2m_matched"].sum()),
        "c2c_task_b_n": int(keep_b.sum()),
        "c2c_task_b_pos": int(y_b.sum()),
        "c2c_task_a": {},
        "c2c_task_b": {},
    }

    mepra_cols = [
        ("BERA_site", bera_a),
        ("MEPRA_ACC_LEV_aspect", pro_df["s2m_ACC_LEV"].to_numpy(dtype=np.float64)),
        ("MEPRA_ACC_LEV_max_aspect", pro_df["s2m_ACC_LEV_max_aspect"].to_numpy(dtype=np.float64)),
        ("MEPRA_NAT_LEV_aspect", pro_df["s2m_NAT_LEV"].to_numpy(dtype=np.float64)),
        ("MEPRA_NAT_LEV_max_aspect", pro_df["s2m_NAT_LEV_max_aspect"].to_numpy(dtype=np.float64)),
        ("Crocus_SD_3DY", pro_df["s2m_SD_3DY_ISBA"].to_numpy(dtype=np.float64)),
        ("Crocus_SWE_3DY", pro_df["s2m_SWE_3DY_ISBA"].to_numpy(dtype=np.float64)),
        ("Crocus_RAMSOND", pro_df["s2m_RAMSOND_ISBA"].to_numpy(dtype=np.float64)),
    ]
    for name, arr in mepra_cols:
        report["c2c_task_a"][name] = _score_predictions(y_a, arr, ref_scores=bera_a)
        report["c2c_task_b"][name] = _score_predictions(y_b, arr[keep_b], ref_scores=bera_b)

    # Also evaluate learned GBDT on S2M Crocus+MEPRA tabular features alone (LOSO 8y)
    s2m_feat_cols = [f"s2m_{v}" for v in ALL_PRO_EXTRACT_VARS if f"s2m_{v}" in pro_df.columns] + [
        "s2m_ACC_LEV_max_aspect",
        "s2m_NAT_LEV_max_aspect",
    ]
    X_s2m_a = pro_df[s2m_feat_cols].to_numpy(dtype=np.float32)
    feats8 = _prepare_feature_arrays(df8)
    sw_a = _slope_exposure_weights(y_a, feats8["slopes"])
    sw_b = _slope_exposure_weights(y_b, feats8["slopes"][keep_b])
    splits_a = list(leave_one_season_out(df8["season"].astype(str).to_numpy()))
    splits_b = list(leave_one_season_out(df8.loc[keep_b, "season"].astype(str).to_numpy()))

    oof_mepra_gbdt_a = _cv_gbdt(X_s2m_a, y_a, sw_a, splits_a, _make_v3_gbdt_0pct)
    oof_mepra_gbdt_b = _cv_gbdt(X_s2m_a[keep_b], y_b, sw_b, splits_b, _make_v3_gbdt_0pct)
    report["c2c_task_a"]["S2M_Crocus_MEPRA_GBDT_0pct"] = _score_predictions(y_a, oof_mepra_gbdt_a, ref_scores=bera_a)
    report["c2c_task_b"]["S2M_Crocus_MEPRA_GBDT_0pct"] = _score_predictions(y_b, oof_mepra_gbdt_b, ref_scores=bera_b)

    # External validation on Skitour 8y if available
    sk_path = PROC_DIR / "skitour_aligned_dry_cache.parquet"
    if sk_path.exists():
        sk = pd.read_parquet(sk_path)
        sk8 = sk[sk["season"].astype(str).isin(S2M_SEASONS_SET)].reset_index(drop=True)
        if "event_date" not in sk8.columns and "date" in sk8.columns:
            sk8["event_date"] = pd.to_datetime(sk8["date"]).dt.normalize()
        if S2M_PRO_CACHE_SKITOUR.exists() and not force_extract:
            sk_pro = pd.read_parquet(S2M_PRO_CACHE_SKITOUR)
            if len(sk_pro) != len(sk8):
                sk_pro = extract_s2m_pro_for_outings(pro_files, sk8, target_slope=40.0)
                sk_pro.to_parquet(S2M_PRO_CACHE_SKITOUR, index=False)
        else:
            sk_pro = extract_s2m_pro_for_outings(pro_files, sk8, target_slope=40.0)
            sk_pro.to_parquet(S2M_PRO_CACHE_SKITOUR, index=False)

        sk_strict_pos = sk8["has_accidental_avalanche"].fillna(False) | sk8["has_danger_sign"].fillna(False)
        sk_strict_neg = sk8["has_no_avalanche_sign"].fillna(False)
        sk_not_dup = ~sk8["is_c2c_likely_dup"].fillna(False) if "is_c2c_likely_dup" in sk8.columns else True
        keep_skb = ((sk_strict_pos | sk_strict_neg) & sk_not_dup).to_numpy()
        y_skb = sk_strict_pos.loc[keep_skb].astype(int).to_numpy()
        bera_skb = (
            sk8.loc[keep_skb, "bera_danger_at_site"]
            .fillna(sk8.loc[keep_skb, "bera_risque_maxi"])
            .fillna(2)
            .to_numpy(dtype=np.float64)
        )
        report["skitour_task_b"] = {
            "n": int(len(y_skb)),
            "pos": int(y_skb.sum()),
            "s2m_matched": int(sk_pro.loc[keep_skb, "s2m_matched"].sum()),
            "BERA_site": _score_predictions(y_skb, bera_skb),
            "MEPRA_ACC_LEV_aspect": _score_predictions(
                y_skb, sk_pro.loc[keep_skb, "s2m_ACC_LEV"].to_numpy(dtype=np.float64), ref_scores=bera_skb
            ),
            "MEPRA_ACC_LEV_max_aspect": _score_predictions(
                y_skb, sk_pro.loc[keep_skb, "s2m_ACC_LEV_max_aspect"].to_numpy(dtype=np.float64), ref_scores=bera_skb
            ),
            "MEPRA_NAT_LEV_aspect": _score_predictions(
                y_skb, sk_pro.loc[keep_skb, "s2m_NAT_LEV"].to_numpy(dtype=np.float64), ref_scores=bera_skb
            ),
            "MEPRA_NAT_LEV_max_aspect": _score_predictions(
                y_skb, sk_pro.loc[keep_skb, "s2m_NAT_LEV_max_aspect"].to_numpy(dtype=np.float64), ref_scores=bera_skb
            ),
            "Crocus_SD_3DY": _score_predictions(
                y_skb, sk_pro.loc[keep_skb, "s2m_SD_3DY_ISBA"].to_numpy(dtype=np.float64), ref_scores=bera_skb
            ),
            "Crocus_SWE_3DY": _score_predictions(
                y_skb, sk_pro.loc[keep_skb, "s2m_SWE_3DY_ISBA"].to_numpy(dtype=np.float64), ref_scores=bera_skb
            ),
        }

    return report


def _build_s2m_snowpack_aligned_for_df(df_base: pd.DataFrame) -> Tuple[pd.DataFrame, List[SnowProfile], np.ndarray, np.ndarray]:
    """Align ``df_base`` outings to SAFRAN daily meteo + SAFRAN-forced SNOWPACK profiles."""
    if not S2M_METEO_PARQUET.exists() or not (S2M_SP_DIR / "index.parquet").exists():
        raise FileNotFoundError(
            f"S2M SNOWPACK archive missing under {S2M_SP_DIR}. Run --stage snowpack first."
        )
    meteo_s2m = pd.read_parquet(S2M_METEO_PARQUET)
    meteo_cols = [c for c in meteo_s2m.columns if c not in ("massif", "sim_elev", "date")]

    df = df_base.drop(columns=[c for c in meteo_cols if c in df_base.columns], errors="ignore").copy()
    site_elev = df["elevation_max"].fillna(df["dem_elevation_m"]).fillna(2250.0)
    df["sim_elev"] = np.where(site_elev < 2250.0, S2M_ELEVATIONS_M[0], S2M_ELEVATIONS_M[1])
    df = df.merge(
        meteo_s2m,
        left_on=["massif", "sim_elev", "event_date"],
        right_on=["massif", "sim_elev", "date"],
        how="left",
    )

    h_cols = [f"horizon_{a}" for a in ASPECTS_8]
    h_mat = df[h_cols].to_numpy(dtype=np.float64)
    w_dir = df["wind72_dir_from_deg"].fillna(270.0).to_numpy(dtype=np.float64)
    asp_deg = df["eff_aspect_deg"].to_numpy(dtype=np.float64)
    df["winstral_sx_deg"] = np.array([compute_winstral_sx(h_mat[i], w_dir[i]) for i in range(len(df))], dtype=np.float32)
    df["lee_alignment"] = np.array([compute_lee_alignment(asp_deg[i], w_dir[i]) for i in range(len(df))], dtype=np.float32)

    archive = SnowpackArchive(S2M_SP_DIR, npz_name="profiles_2016_2024.npz")
    profs: List[SnowProfile] = []
    summaries: List[np.ndarray] = []
    valid_mask = np.zeros(len(df), dtype=bool)
    for i, row in df.iterrows():
        d_str = row["event_date"].strftime("%Y-%m-%d")
        prof = archive.get_profile(row["massif"], int(row["sim_elev"]), row["sim_aspect"], d_str)
        if prof is None or prof.num_layers < 2 or prof.total_depth < 0.15:
            continue
        profs.append(prof)
        summaries.append(extract_snowpack_summary_features(prof))
        valid_mask[i] = True

    df_valid = df.loc[valid_mask].reset_index(drop=True)
    return df_valid, profs, np.vstack(summaries), valid_mask


def run_stage_full(s2m_dir: Path) -> Dict[str, Any]:
    """Run full 2x2 forcing x model ablation + cross-forcing operational transfer test on 2016-2024."""
    df_nasa_all, profs_nasa_all, X_snow_nasa_all, _ = _load_c2c_8y_base()
    df_s2m, profs_s2m, X_snow_s2m, valid_s2m = _build_s2m_snowpack_aligned_for_df(df_nasa_all)

    # Restrict both forcing datasets to the exact intersection of valid outings for strict apples-to-apples comparison
    idx_common = np.flatnonzero(valid_s2m)
    df_nasa = df_nasa_all.iloc[idx_common].reset_index(drop=True)
    profs_nasa = [profs_nasa_all[i] for i in idx_common]
    X_snow_nasa = X_snow_nasa_all[idx_common]

    y_a = df_nasa["has_instability_sign"].astype(int).to_numpy()
    strict_pos = df_nasa["avalanche_signs"].str.contains("accidental_avalanche|danger_sign", na=False)
    strict_neg = df_nasa["has_no_avalanche_sign"].fillna(False)
    keep_b = (strict_pos | strict_neg).to_numpy()
    y_b = strict_pos.loc[keep_b].astype(int).to_numpy()

    print(f"  Aligned common 8y outings: Task A n={len(y_a)} (pos={y_a.sum()}), Task B n={len(y_b)} (pos={y_b.sum()})", flush=True)
    f_nasa = _build_v3_features_for_archive(df_nasa, profs_nasa, X_snow_nasa, SNOWPACK_FR_DIR)
    print("  Built NASA POWER + SNOWPACK v3 features.", flush=True)
    f_s2m = _build_v3_features_for_archive(df_s2m, profs_s2m, X_snow_s2m, S2M_SP_DIR)
    print("  Built SAFRAN + SNOWPACK v3 features.", flush=True)

    # Optionally stack S2M Crocus+MEPRA features if PRO_*.nc was extracted
    X_pro_a: np.ndarray | None = None
    if S2M_PRO_CACHE_C2C.exists():
        pro_df = pd.read_parquet(S2M_PRO_CACHE_C2C).iloc[idx_common].reset_index(drop=True)
        s2m_cols = [f"s2m_{v}" for v in ALL_PRO_EXTRACT_VARS if f"s2m_{v}" in pro_df.columns] + [
            "s2m_ACC_LEV_max_aspect",
            "s2m_NAT_LEV_max_aspect",
        ]
        X_pro_a = pro_df[s2m_cols].to_numpy(dtype=np.float32)

    sw_a = _slope_exposure_weights(y_a, f_nasa["slopes"])
    sw_b = _slope_exposure_weights(y_b, f_nasa["slopes"][keep_b])
    splits_1a = list(leave_one_season_out(df_nasa["season"].astype(str).to_numpy()))
    splits_1b = list(leave_one_season_out(df_nasa.loc[keep_b, "season"].astype(str).to_numpy()))
    splits_2a = list(make_geographic_cluster_splits(df_nasa.loc[keep_b].reset_index(drop=True)))
    splits_2b = list(make_range_splits(df_nasa.loc[keep_b].reset_index(drop=True)))

    def _eval_protocol(
        name: str,
        y: np.ndarray,
        sw: np.ndarray,
        splits: List[Tuple[str, np.ndarray, np.ndarray]],
        mask: np.ndarray | None = None,
    ) -> Dict[str, Any]:
        print(f"  Evaluating protocol {name} (n={len(y)}, pos={int(y.sum())}, folds={len(splits)})...", flush=True)
        sl = slice(None) if mask is None else mask
        bera_ref = f_nasa["bera_site"][sl]
        Xn0, Xnb = f_nasa["X_0pct"][sl], f_nasa["X_bera"][sl]
        Xs0, Xsb = f_s2m["X_0pct"][sl], f_s2m["X_bera"][sl]

        oof_n0 = _cv_gbdt(Xn0, y, sw, splits, _make_v3_gbdt_0pct)
        oof_nb = _cv_gbdt(Xnb, y, sw, splits, _make_v3_gbdt_bra)
        oof_s0 = _cv_gbdt(Xs0, y, sw, splits, _make_v3_gbdt_0pct)
        oof_sb = _cv_gbdt(Xsb, y, sw, splits, _make_v3_gbdt_bra)

        # Cross-forcing operational transfer: train on SAFRAN+SNOWPACK -> evaluate on NASA POWER+SNOWPACK
        oof_xfer0 = np.zeros(len(y), dtype=np.float64)
        oof_xferb = np.zeros(len(y), dtype=np.float64)
        for _, tr, te in splits:
            oof_xfer0[te] = _make_v3_gbdt_0pct().fit(Xs0[tr], y[tr], sample_weight=sw[tr]).predict_proba(Xn0[te])[:, 1]
            oof_xferb[te] = _make_v3_gbdt_bra().fit(Xsb[tr], y[tr], sample_weight=sw[tr]).predict_proba(Xnb[te])[:, 1]

        res: Dict[str, Any] = {
            "n": int(len(y)),
            "pos": int(y.sum()),
            "BERA": _score_predictions(y, bera_ref),
            "NASA_SNOWPACK_v3_0pct": _score_predictions(y, oof_n0, ref_scores=bera_ref),
            "NASA_SNOWPACK_v3_BERA": _score_predictions(y, oof_nb, ref_scores=bera_ref),
            "SAFRAN_SNOWPACK_v3_0pct": _score_predictions(y, oof_s0, ref_scores=oof_n0),
            "SAFRAN_SNOWPACK_v3_BERA": _score_predictions(y, oof_sb, ref_scores=oof_nb),
            "Transfer_SAFRAN_to_NASA_0pct": _score_predictions(y, oof_xfer0, ref_scores=oof_n0),
            "Transfer_SAFRAN_to_NASA_BERA": _score_predictions(y, oof_xferb, ref_scores=oof_nb),
        }

        if X_pro_a is not None:
            Xp = X_pro_a[sl]
            oof_comb0 = _cv_gbdt(np.hstack([Xs0, Xp]), y, sw, splits, _make_v3_gbdt_0pct)
            oof_combb = _cv_gbdt(np.hstack([Xsb, Xp]), y, sw, splits, _make_v3_gbdt_bra)
            res["SAFRAN_SNOWPACK_plus_CrocusMEPRA_0pct"] = _score_predictions(y, oof_comb0, ref_scores=oof_n0)
            res["SAFRAN_SNOWPACK_plus_CrocusMEPRA_BERA"] = _score_predictions(y, oof_combb, ref_scores=oof_nb)
        print(
            f"    -> {name}: NASA_0={res['NASA_SNOWPACK_v3_0pct']['auroc']} | "
            f"SAFRAN_0={res['SAFRAN_SNOWPACK_v3_0pct']['auroc']} | "
            f"NASA+B={res['NASA_SNOWPACK_v3_BERA']['auroc']} | "
            f"SAFRAN+B={res['SAFRAN_SNOWPACK_v3_BERA']['auroc']}",
            flush=True,
        )
        return res

    return {
        "n_common_task_a": int(len(y_a)),
        "n_common_task_b": int(len(y_b)),
        "exp1a_loso_8y": _eval_protocol("exp1a", y_a, sw_a, splits_1a, None),
        "exp1b_loso_8y": _eval_protocol("exp1b", y_b, sw_b, splits_1b, keep_b),
        "exp2a_spatial_8y": _eval_protocol("exp2a", y_b, sw_b, splits_2a, keep_b),
        "exp2b_range_8y": _eval_protocol("exp2b", y_b, sw_b, splits_2b, keep_b),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="8-winter (2016-2024) AERIS S2M benchmark for NivoDiff")
    parser.add_argument("--s2m-dir", default=str(S2M_RAW_DIR))
    parser.add_argument("--stage", choices=("mepra", "snowpack", "full", "all"), default="all")
    parser.add_argument("--workers", type=int, default=max(1, min(4, os.cpu_count() or 4)))
    parser.add_argument("--force-extract", action="store_true")
    args = parser.parse_args(argv)

    s2m_dir = Path(args.s2m_dir)
    report: Dict[str, Any] = {}
    if REPORT_PATH.exists():
        try:
            report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        except Exception:
            report = {}

    if args.stage in ("mepra", "all"):
        print("\n=== STAGE 1: Official Météo-France Crocus-MEPRA Evaluation (8 winters, 2016-2024) ===", flush=True)
        report["mepra_official"] = run_stage_mepra(s2m_dir, force_extract=args.force_extract)

    if args.stage in ("snowpack", "all"):
        print("\n=== STAGE 2: SAFRAN-forced SLF SNOWPACK 3.7.0 Simulation (36 massifs x 8 winters) ===", flush=True)
        report["safran_snowpack_build"] = run_stage_snowpack(s2m_dir, workers=args.workers)

    if args.stage in ("full", "all"):
        print("\n=== STAGE 3: 2x2 Forcing x Model Ablation & Cross-Forcing Transfer (2016-2024) ===", flush=True)
        report["ablation_2x2"] = run_stage_full(s2m_dir)

    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved S2M benchmark report -> {REPORT_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
