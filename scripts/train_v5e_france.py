#!/usr/bin/env python3
"""Train and strictly calibrate NivoDiff v5e (SAFRAN-lite ERA5/AROME + 27 Météo-France Nivôses).

Upgrades over NivoDiff v4 (NASA POWER):
  - Zero NASA POWER dependency: driven by 648 distinct 36-massif x 2-elevation x 9-winter
    SNOWPACK 3.7.0 simulations forced by coupled (T, RH, wind) 27-station Nivôse Optimal
    Interpolation (`SafranLiteOI`, Huwald et al. 2009 radiative shield correction, regional
    vertical lapse rate, coherent Konzelmann ILWR, orographic precipitation uplift).
  - Appends 8 strictly-causal (<= 06:00 UTC) range-invariant Nivôse + slope-projected wind-slab
    features (`NIVOSE_RI_COLS`) -> 59 features for 0% BERA (B8) and 64 features for +BERA (B9),
    trained with the identical two-head prior-centered log-odds ensemble (70% C2C + 30% Skitour)
    and strictly nested 7-cluster spatial OOF Platt calibration.
  - Trains a fresh PyTorch DiffFractureSlabModel core on SAFRAN-lite stratigraphy so live
    S_sk and a_c diagnostics match SAFRAN-lite profiles cleanly.
  - Saves safely to ``data/processed/nivodiff_france_9y_v5e_calibrated.pt`` without modifying v3/v4.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from typing import Optional

from nivodiff.data.bera_text import (
    BERA_TEXT7_COLS,
    BERA_TEXT_SCALAR_COLS,
    BERA_TOP6_TEXT_COLS,
    BERA_TREND_COLS,
    build_bera_enriched_table,
    build_bera_text_doc,
    extract_bera_text_features_for_df,
    fit_bera_tfidf_scorer,
    get_bera_stop_words,
)
from nivodiff.data.massifs import ALL_FRANCE_MASSIFS, ASPECT_TO_DEG
from nivodiff.data.terrain import azimuth_to_aspect_8
from nivodiff.live.forecaster import ASPECT_TO_4
from nivodiff.data.safran_lite import NIVOSE_RI_COLS, SafranLiteOI
from nivodiff.data.snowpack_dynamics import (
    SNOWPACK_DYNAMICS_PROD_COLS,
    extract_snowpack_dynamics_matrix,
    select_dynamics_cols,
)
from nivodiff.data.snowpack_runner import SnowpackArchive, nearest_massif_elevation_m
from nivodiff.eval.calibration import PlattCalibrator, calibration_diagnostics
from nivodiff.eval.pareto import compute_pareto_frontier, leave_one_season_out
from scipy.sparse import vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from scripts.eval_c2c_skitour_v4 import (
    _make_st_gbdt,
    load_c2c_v3_features,
    load_or_build_skitour_v3_features,
)
from scripts.eval_v5_era5_nivose import (
    _align_df_to_v5_archive,
    _build_56_features,
    _build_sp_lookup,
)
from scripts.run_france_benchmark_9y import (
    PROC_DIR,
    SNOWPACK_FR_DIR,
    make_geographic_cluster_splits,
    make_range_splits,
)
from scripts.run_study_benchmark_9y import _make_logreg, _prepare_feature_arrays
from scripts.train_v3_france import (
    _make_v3_gbdt_0pct,
    _make_v3_gbdt_bra,
    _slope_exposure_weights,
    _train_physics_core,
)
from scripts.train_v4_france import WEIGHT_SKITOUR, _logit_scalar, _run_two_head_cv

import argparse

V5C_ARCHIVE_DIR = PROC_DIR / "snowpack_safran_lite_v5c_era5_oi_v2_9y"
V5_4B_ARCHIVE_DIR = PROC_DIR / "snowpack_safran_lite_4bands_9y"
CKPT_V5E_PATH = PROC_DIR / "nivodiff_france_9y_v5e_calibrated.pt"
REPORT_V5E_PATH = PROC_DIR / "empirical_calibration_france_v5e_report.json"
CKPT_V5E_3B_PATH = PROC_DIR / "nivodiff_france_9y_v5e_3band_calibrated.pt"
REPORT_V5E_3B_PATH = PROC_DIR / "empirical_calibration_france_v5e_3band_report.json"


def _prob_to_logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def _aspect_deg_from_df(df: pd.DataFrame) -> np.ndarray:
    raw = (
        pd.to_numeric(df["dem_aspect_deg"], errors="coerce").to_numpy(dtype=np.float32)
        if "dem_aspect_deg" in df.columns
        else np.full(len(df), np.nan, dtype=np.float32)
    )
    fb = (
        np.array([float(ASPECT_TO_DEG.get(str(a).upper(), 0.0)) for a in df["aspect"]], dtype=np.float32)
        if "aspect" in df.columns
        else np.zeros(len(df), dtype=np.float32)
    )
    return np.where(np.isfinite(raw), raw, fb).astype(np.float32)


def _elev_from_df(df: pd.DataFrame) -> np.ndarray:
    e1 = pd.to_numeric(df.get("elevation_max", pd.Series(np.nan, index=df.index)), errors="coerce").to_numpy(dtype=np.float32)
    e2 = pd.to_numeric(df.get("dem_elevation_m", pd.Series(np.nan, index=df.index)), errors="coerce").to_numpy(dtype=np.float32)
    out = np.where(np.isfinite(e1) & (e1 > 200), e1, e2)
    return np.where(np.isfinite(out) & (out > 200), out, 2300.0).astype(np.float32)


def _bera_docs_for_df(df: pd.DataFrame, bera_enr: pd.DataFrame) -> np.ndarray:
    dc = "date_start" if "date_start" in df.columns else "date"
    keys = pd.DataFrame(
        {
            "massif": df["massif"].astype(str).to_numpy(),
            "date_iso": pd.to_datetime(df[dc]).dt.strftime("%Y-%m-%d").to_numpy(),
        }
    )
    j = keys.merge(
        bera_enr[["massif", "date_iso", "texte_accidentel", "texte_stabilite"]],
        on=["massif", "date_iso"],
        how="left",
    )
    return np.array(
        [build_bera_text_doc(a, s) for a, s in zip(j["texte_accidentel"].fillna(""), j["texte_stabilite"].fillna(""))],
        dtype=object,
    )


def _extract_or_load_sp_dynamics(
    df_c2c: pd.DataFrame,
    df_st: pd.DataFrame,
    arch_dir: Path,
    allowed_elevs: tuple[int, ...],
    use_fast_cache: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(Xd13_c2c, Xd13_st)` strictly causal 13-feature temporal SNOWPACK dynamics."""
    dyn_cache = (
        PROC_DIR / "_cache_sp_dynamics_9y.npz"
        if arch_dir == V5_4B_ARCHIVE_DIR
        else arch_dir / "_cache_sp_dynamics_9y.npz"
    )
    if use_fast_cache and dyn_cache.exists():
        d_npz = np.load(dyn_cache)
        xc, xs = d_npz["Xd_c"].astype(np.float32), d_npz["Xd_s"].astype(np.float32)
        if len(xc) == len(df_c2c) and len(xs) == len(df_st):
            return xc, xs

    pro_index: dict[tuple[str, int, str, str], str] = {}
    idx_pq = arch_dir / "index.parquet"
    if idx_pq.exists():
        idx_df = pd.read_parquet(idx_pq, columns=["massif", "elevation_m", "aspect", "season", "pro_path"]).drop_duplicates(
            ["massif", "elevation_m", "aspect", "season"]
        )
        for mk, el, asp, seas, pp in zip(
            idx_df["massif"].astype(str),
            idx_df["elevation_m"].astype(int),
            idx_df["aspect"].astype(str),
            idx_df["season"].astype(str),
            idx_df["pro_path"].astype(str),
        ):
            pro_index[(mk, el, seas, asp)] = pp
    else:
        runs_dir = arch_dir / "runs"
        asp_idx_map = {"N": 1, "E": 2, "S": 3, "W": 4}
        for pat in ("*_*m_*/output/*.pro", "*_*m_*/*.pro"):
            for p in runs_dir.glob(pat):
                run_name = p.parent.parent.name if p.parent.name == "output" else p.parent.name
                parts = run_name.rsplit("_", 2)
                if len(parts) != 3:
                    continue
                mk, e_str, seas = parts[0], parts[1].rstrip("m"), parts[2]
                if not e_str.isdigit():
                    continue
                elev = int(e_str)
                for a4, idx_s in asp_idx_map.items():
                    if f"{elev}{idx_s}_" in p.name or p.name.endswith(f"_{idx_s}.pro"):
                        pro_index[(mk, elev, seas, a4)] = str(p)
                        break

    def _row_paths(df: pd.DataFrame) -> tuple[list[Optional[str]], list[str]]:
        dc = "date_start" if "date_start" in df.columns else "date"
        dates_iso = pd.to_datetime(df[dc]).dt.strftime("%Y-%m-%d").tolist()
        asps_deg = _aspect_deg_from_df(df)
        elevs_m = _elev_from_df(df)
        sim_elevs = df["sim_elev"].astype(int).tolist() if "sim_elev" in df.columns else None
        sim_asps = df["sim_aspect"].astype(str).tolist() if "sim_aspect" in df.columns else None
        paths: list[Optional[str]] = []
        for i, (mk, seas, z_v, a_deg) in enumerate(
            zip(df["massif"].astype(str), df["season"].astype(str), elevs_m, asps_deg)
        ):
            se = sim_elevs[i] if sim_elevs is not None else nearest_massif_elevation_m(mk, float(z_v), available=allowed_elevs)
            a4 = sim_asps[i] if sim_asps is not None else ASPECT_TO_4[azimuth_to_aspect_8(float(a_deg))]
            pp = pro_index.get((mk, se, seas, a4)) or pro_index.get((mk, se, seas, "N"))
            paths.append(pp)
        return paths, dates_iso

    pc, dc_list = _row_paths(df_c2c)
    ps, ds_list = _row_paths(df_st)
    all_mat = extract_snowpack_dynamics_matrix(pc + ps, dc_list + ds_list, max_workers=4)
    xc = all_mat[: len(df_c2c)].astype(np.float32)
    xs = all_mat[len(df_c2c) :].astype(np.float32)
    np.savez_compressed(dyn_cache, Xd_c=xc, Xd_s=xs)
    return xc, xs


def _run_two_head_cv_with_tfidf(
    df_c: pd.DataFrame,
    X_c: np.ndarray,
    y_c: np.ndarray,
    sw_c: np.ndarray,
    docs_c: np.ndarray,
    df_s: pd.DataFrame,
    X_s: np.ndarray,
    y_s: np.ndarray,
    sw_s: np.ndarray,
    docs_s: np.ndarray,
    split_fn,
    stop_words: list[str],
    w_st: float = WEIGHT_SKITOUR,
    X_post_c: Optional[np.ndarray] = None,
    X_post_s: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly zero-leakage two-head CV with nested confounder-free TF-IDF inside every fold.

    Feature order matches HybridLiveBundle.predict_grid: `[X_pre, tfidf_score, X_post]`.
    """
    df_all = pd.concat(
        [df_c[["season", "massif", "mountain"]], df_s[["season", "massif", "mountain"]]],
        ignore_index=True,
    )
    n_c = len(df_c)
    oof_c = np.full(n_c, np.nan, dtype=np.float64)
    oof_s = np.full(len(df_s), np.nan, dtype=np.float64)
    pr_c = _logit_scalar(float(y_c.mean()))
    pr_s = _logit_scalar(float(y_s.mean()))

    def _assemble(X_pre: np.ndarray, tf_sc: np.ndarray, X_post: Optional[np.ndarray], idx: np.ndarray) -> np.ndarray:
        if X_post is not None and X_post.shape[1] > 0:
            return np.column_stack([X_pre[idx], tf_sc, X_post[idx]])
        return np.column_stack([X_pre[idx], tf_sc])

    for _, tr_all, te_all in split_fn(df_all):
        tr_c = tr_all[tr_all < n_c]
        te_c = te_all[te_all < n_c]
        tr_s = tr_all[tr_all >= n_c] - n_c
        te_s = te_all[te_all >= n_c] - n_c

        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=30,
            max_features=800,
            sublinear_tf=True,
            stop_words=stop_words,
            token_pattern=r"(?u)\b[a-z]{3,}\b",
        )
        M_tr = vec.fit_transform(np.concatenate([docs_c[tr_c], docs_s[tr_s]]))
        nc = len(tr_c)
        M_c, M_s = M_tr[:nc], M_tr[nc:]
        y_all = np.concatenate([y_c[tr_c], y_s[tr_s]])
        lr = LogisticRegression(C=0.10, max_iter=200).fit(M_tr, y_all)

        te_c_sc = lr.decision_function(vec.transform(docs_c[te_c])).astype(np.float32) if len(te_c) else np.empty(0, dtype=np.float32)
        te_s_sc = lr.decision_function(vec.transform(docs_s[te_s])).astype(np.float32) if len(te_s) else np.empty(0, dtype=np.float32)

        sub_c = np.zeros(nc, dtype=np.float32)
        sub_s = np.zeros(len(tr_s), dtype=np.float32)
        for b in range(3):
            mc_va = (np.arange(nc) % 3) == b
            ms_va = (np.arange(len(tr_s)) % 3) == b
            M_sub = vstack([M_c[~mc_va], M_s[~ms_va]])
            y_sub = np.concatenate([y_c[tr_c[~mc_va]], y_s[tr_s[~ms_va]]])
            lr_sub = LogisticRegression(C=0.10, max_iter=200).fit(M_sub, y_sub)
            sub_c[mc_va] = lr_sub.decision_function(M_c[mc_va]).astype(np.float32)
            if np.any(ms_va):
                sub_s[ms_va] = lr_sub.decision_function(M_s[ms_va]).astype(np.float32)

        clf_c = _make_v3_gbdt_bra().fit(_assemble(X_c, sub_c, X_post_c, tr_c), y_c[tr_c], sample_weight=sw_c[tr_c])
        clf_s = _make_st_gbdt().fit(_assemble(X_s, sub_s, X_post_s, tr_s), y_s[tr_s], sample_weight=sw_s[tr_s])

        if len(te_c):
            Xc_te = _assemble(X_c, te_c_sc, X_post_c, te_c)
            lc = _prob_to_logit(clf_c.predict_proba(Xc_te)[:, 1]) - pr_c
            ls = _prob_to_logit(clf_s.predict_proba(Xc_te)[:, 1]) - pr_s
            oof_c[te_c] = 1.0 / (1.0 + np.exp(-((1.0 - w_st) * lc + w_st * ls + pr_c)))
        if len(te_s):
            Xs_te = _assemble(X_s, te_s_sc, X_post_s, te_s)
            lc_s = _prob_to_logit(clf_c.predict_proba(Xs_te)[:, 1]) - pr_c
            ls_s = _prob_to_logit(clf_s.predict_proba(Xs_te)[:, 1]) - pr_s
            oof_s[te_s] = 1.0 / (1.0 + np.exp(-((1.0 - w_st) * lc_s + w_st * ls_s + pr_s)))

    return oof_c, oof_s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--bands",
        choices=("3band", "2band"),
        default="3band" if (V5_4B_ARCHIVE_DIR / "index.parquet").exists() else "2band",
        help="3band = (2100, 2500, 3000 m adaptive) | 2band = legacy (2100, 2500 m)",
    )
    ap.add_argument(
        "--no-bera-text",
        action="store_true",
        help="Disable 7-feature BERA full-text + confounder-free TF-IDF block (legacy 64-feature mode)",
    )
    ap.add_argument(
        "--no-snowpack-dynamics",
        action="store_true",
        help="Disable causal 72h SNOWPACK fracture-mechanics dynamics (sp_d_sn38_3d, sp_d_rc_3d)",
    )
    ap.add_argument(
        "--no-bera-trends",
        action="store_true",
        help="Disable 4-feature causal rolling BERA danger trends (trend_1d, trend_3d, max_3d, days_ge3_7d)",
    )
    ap.add_argument(
        "--reuse-aligned-cache",
        action="store_true",
        help="Reuse pre-aligned 3-band feature cache & 0%-BERA physics core if present (identical inputs)",
    )
    ap.add_argument(
        "--archive-dir",
        type=Path,
        default=None,
        help="Optional override path for the SNOWPACK archive directory",
    )
    ap.add_argument(
        "--out-ckpt",
        type=Path,
        default=None,
        help="Optional override path for the saved calibrated PyTorch checkpoint",
    )
    ap.add_argument(
        "--out-report",
        type=Path,
        default=None,
        help="Optional override path for the saved empirical calibration JSON report",
    )
    args = ap.parse_args()
    use_3band = args.bands == "3band"
    use_bera_text = not bool(args.no_bera_text)
    use_snowpack_dynamics = not bool(args.no_snowpack_dynamics)
    use_bera_trends = not bool(args.no_bera_trends)
    dyn_cols = SNOWPACK_DYNAMICS_PROD_COLS if use_snowpack_dynamics else ()
    arch_dir = args.archive_dir.resolve() if args.archive_dir is not None else (V5_4B_ARCHIVE_DIR if use_3band else V5C_ARCHIVE_DIR)
    ckpt_out = args.out_ckpt.resolve() if args.out_ckpt is not None else (CKPT_V5E_3B_PATH if use_3band else CKPT_V5E_PATH)
    report_out = args.out_report.resolve() if args.out_report is not None else (REPORT_V5E_3B_PATH if use_3band else REPORT_V5E_PATH)
    allowed_elevs = (2100, 2500, 3000) if use_3band else (2100, 2500)

    t0 = time.perf_counter()
    print(
        f"=== Training & Calibrating NivoDiff v5e ({args.bands} {allowed_elevs}, "
        f"archive={arch_dir.name}, SAFRAN-lite + 27 Nivôses, sp_dyn={list(dyn_cols)}, "
        f"bera_text={use_bera_text}, bera_trends={use_bera_trends}, w_st={WEIGHT_SKITOUR:.2f}) ===",
        flush=True,
    )

    cache_npz = PROC_DIR / "_cache_v5e_3band_aligned.npz"
    cache_c_meta = PROC_DIR / "_cache_v5e_3band_c2c_meta.parquet"
    cache_s_meta = PROC_DIR / "_cache_v5e_3band_st_meta.parquet"
    prev_ckpt_path = ROOT / "models" / "nivodiff_france_9y_v5e_3band_calibrated.pt"
    use_fast_cache = (
        bool(args.reuse_aligned_cache)
        and use_3band
        and arch_dir == V5_4B_ARCHIVE_DIR
        and cache_npz.exists()
        and cache_c_meta.exists()
        and cache_s_meta.exists()
        and prev_ckpt_path.exists()
    )

    profs_c2c = None
    if use_fast_cache:
        print("[1-2/5] Loading cached aligned 3-band SAFRAN-lite matrices (identical inputs)...", flush=True)
        npz = np.load(cache_npz)
        Xb_c2c = npz["X_base_c"].astype(np.float32)
        Xb_st = npz["X_base_s"].astype(np.float32)
        Xb5_c2c = npz["Xb5_c"].astype(np.float32)
        Xb5_st = npz["Xb5_s"].astype(np.float32)
        X0_c2c = Xb_c2c[:, :59].copy()
        X0_st = Xb_st[:, :59].copy()
        y_c2c = npz["y_c2c"].astype(int)
        y_st = npz["y_st"].astype(int)
        sw_c2c = npz["sw_c"].astype(np.float64)
        sw_st = npz["sw_s"].astype(np.float64)
        df_c2c = pd.read_parquet(cache_c_meta)
        df_st = pd.read_parquet(cache_s_meta)
        for d in (df_c2c, df_st):
            d["mountain"] = d["massif"].map(lambda k: ALL_FRANCE_MASSIFS[k].mountain if k in ALL_FRANCE_MASSIFS else "Autres")
        assert X0_c2c.shape[1] == 59 and Xb_c2c.shape[1] == 64
        assert X0_st.shape[1] == 59 and Xb_st.shape[1] == 64
    else:
        if not (arch_dir / "index.parquet").exists():
            raise FileNotFoundError(
                f"Missing 36-massif SAFRAN-lite archive at {arch_dir}. "
                "Run `scripts/build_4band_archive_9y.py` or `scripts/run_v5c_safran_lite.py` first."
            )

        print("[1/5] Loading C2C & Skitour Task B outing tables...", flush=True)
        sp_v4_lookup = _build_sp_lookup(SNOWPACK_FR_DIR)
        df_c2c_base, _, _, _, y_c2c_all = load_c2c_v3_features(sp_v4_lookup)
        df_st_base, _, _, _ = load_or_build_skitour_v3_features(sp_v4_lookup)
        pos_st = df_st_base["has_accidental_avalanche"].fillna(False) | df_st_base["has_danger_sign"].fillna(False)
        neg_st = df_st_base["has_no_avalanche_sign"].fillna(False)
        not_dup = ~(df_st_base["is_c2c_same_day_site"].fillna(False) | df_st_base["is_c2c_likely_dup"].fillna(False))
        keep_st = ((pos_st | neg_st) & not_dup).to_numpy()
        df_st_base = df_st_base.loc[keep_st].reset_index(drop=True)
        y_st_all = pos_st.loc[keep_st].astype(int).to_numpy()

        print(f"[2/5] Aligning outings to SAFRAN-lite SNOWPACK archive ({allowed_elevs}) & extracting features...", flush=True)
        meteo_v5 = pd.read_parquet(arch_dir / "era5_nivose_daily_meteo_9y.parquet")
        meteo_v5 = meteo_v5[meteo_v5["sim_elev"].isin(allowed_elevs)].copy()
        arch_v5 = SnowpackArchive(arch_dir, npz_name="profiles_2016_2025.npz")
        sp_v5_lookup = _build_sp_lookup(arch_dir)

        df_c2c, profs_c2c, Xsnow_c2c, mask_c = _align_df_to_v5_archive(df_c2c_base, meteo_v5, arch_v5)
        df_st, profs_st, Xsnow_st, mask_s = _align_df_to_v5_archive(df_st_base, meteo_v5, arch_v5)
        for d in (df_c2c, df_st):
            d["mountain"] = d["massif"].map(lambda k: ALL_FRANCE_MASSIFS[k].mountain if k in ALL_FRANCE_MASSIFS else "Autres")
        y_c2c = y_c2c_all[mask_c]
        y_st = y_st_all[mask_s]

        X51_c2c, X56_c2c, sl_c2c = _build_56_features(df_c2c, profs_c2c, Xsnow_c2c, sp_v5_lookup)
        X51_st, X56_st, sl_st = _build_56_features(df_st, profs_st, Xsnow_st, sp_v5_lookup)
        Xb5_c2c = X56_c2c[:, 51:56].astype(np.float32)
        Xb5_st = X56_st[:, 51:56].astype(np.float32)

        oi_eng = SafranLiteOI.from_historical_cache()
        Xn_c2c = oi_eng.compute_nivose_ri_for_dataframe(df_c2c)
        Xn_st = oi_eng.compute_nivose_ri_for_dataframe(df_st)

        # Exact HybridLiveBundle feature layout:
        #   B8 (0% BERA, 59+k cols) = [X_51, X_niv_ri(8), X_sp_dyn(k)]
        #   B9 (+BERA,   77 cols)   = [X_51, X_niv_ri(8), X_sp_dyn(k), X_bera(5), X_top6(6), bera_tfidf(1), X_bera_trends(4)]
        X0_c2c = np.hstack([X51_c2c, Xn_c2c]).astype(np.float32)
        X0_st = np.hstack([X51_st, Xn_st]).astype(np.float32)
        assert X0_c2c.shape[1] == 59 and X0_st.shape[1] == 59
        sw_c2c = _slope_exposure_weights(y_c2c, sl_c2c)
        sw_st = _slope_exposure_weights(y_st, sl_st)

    if use_snowpack_dynamics and dyn_cols:
        Xd13_c, Xd13_s = _extract_or_load_sp_dynamics(df_c2c, df_st, arch_dir, allowed_elevs, use_fast_cache)
        Xdyn_c = select_dynamics_cols(Xd13_c, dyn_cols)
        Xdyn_s = select_dynamics_cols(Xd13_s, dyn_cols)
        X0_c2c = np.hstack([X0_c2c, Xdyn_c]).astype(np.float32)
        X0_st = np.hstack([X0_st, Xdyn_s]).astype(np.float32)

    Xb_c2c = np.hstack([X0_c2c, Xb5_c2c]).astype(np.float32)
    Xb_st = np.hstack([X0_st, Xb5_st]).astype(np.float32)

    docs_c2c: Optional[np.ndarray] = None
    docs_st: Optional[np.ndarray] = None
    Xtrd_c: Optional[np.ndarray] = None
    Xtrd_s: Optional[np.ndarray] = None
    stop_words = list(get_bera_stop_words())
    if use_bera_text or use_bera_trends:
        bera_raw = pd.read_parquet(PROC_DIR / "bera_france_2016_2025_full.parquet")
        bera_enr = build_bera_enriched_table(bera_raw)
        Xtxt_c, Xtrd_c_all = extract_bera_text_features_for_df(
            df_c2c, bera_enr, Xb5_c2c[:, 1], _aspect_deg_from_df(df_c2c), _elev_from_df(df_c2c)
        )
        Xtxt_s, Xtrd_s_all = extract_bera_text_features_for_df(
            df_st, bera_enr, Xb5_st[:, 1], _aspect_deg_from_df(df_st), _elev_from_df(df_st)
        )
        if use_bera_trends:
            Xtrd_c = Xtrd_c_all.astype(np.float32)
            Xtrd_s = Xtrd_s_all.astype(np.float32)
        if use_bera_text:
            t_idx = {c: i for i, c in enumerate(BERA_TEXT_SCALAR_COLS)}
            top6_idx = [t_idx[c] for c in BERA_TOP6_TEXT_COLS]
            Xb_c2c_pre = np.hstack([Xb_c2c, Xtxt_c[:, top6_idx]]).astype(np.float32)
            Xb_st_pre = np.hstack([Xb_st, Xtxt_s[:, top6_idx]]).astype(np.float32)
            docs_c2c = _bera_docs_for_df(df_c2c, bera_enr)
            docs_st = _bera_docs_for_df(df_st, bera_enr)
            n_feat_bra = Xb_c2c_pre.shape[1] + 1 + (Xtrd_c.shape[1] if Xtrd_c is not None else 0)
        else:
            Xb_c2c_pre = np.hstack([Xb_c2c, Xtrd_c]).astype(np.float32) if Xtrd_c is not None else Xb_c2c
            Xb_st_pre = np.hstack([Xb_st, Xtrd_s]).astype(np.float32) if Xtrd_s is not None else Xb_st
            n_feat_bra = Xb_c2c_pre.shape[1]
    else:
        Xb_c2c_pre = Xb_c2c
        Xb_st_pre = Xb_st
        n_feat_bra = Xb_c2c.shape[1]

    print(
        f"  C2C Task B: n={len(y_c2c)} (pos={y_c2c.sum()}) | "
        f"Skitour Task B dedup: n={len(y_st)} (pos={y_st.sum()}) | "
        f"Total: n={len(y_c2c)+len(y_st)} (pos={y_c2c.sum()+y_st.sum()}) | "
        f"features={X0_c2c.shape[1]}/{n_feat_bra}",
        flush=True,
    )

    print("[3/5] Running synchronized zero-leakage 9y LOSO, 7-Region Spatial & Cross-Range CV...", flush=True)
    def _loso(df: pd.DataFrame):
        return leave_one_season_out(df["season"].astype(str).to_numpy())

    oof_1b_0_c, oof_1b_0_s = _run_two_head_cv(df_c2c, X0_c2c, y_c2c, sw_c2c, df_st, X0_st, y_st, sw_st, _loso, _make_v3_gbdt_0pct)
    oof_2a_0_c, oof_2a_0_s = _run_two_head_cv(df_c2c, X0_c2c, y_c2c, sw_c2c, df_st, X0_st, y_st, sw_st, make_geographic_cluster_splits, _make_v3_gbdt_0pct)
    oof_2b_0_c, oof_2b_0_s = _run_two_head_cv(df_c2c, X0_c2c, y_c2c, sw_c2c, df_st, X0_st, y_st, sw_st, make_range_splits, _make_v3_gbdt_0pct)

    if use_bera_text and docs_c2c is not None and docs_st is not None:
        oof_1b_b_c, oof_1b_b_s = _run_two_head_cv_with_tfidf(
            df_c2c, Xb_c2c_pre, y_c2c, sw_c2c, docs_c2c, df_st, Xb_st_pre, y_st, sw_st, docs_st,
            _loso, stop_words, X_post_c=Xtrd_c, X_post_s=Xtrd_s,
        )
        oof_2a_b_c, oof_2a_b_s = _run_two_head_cv_with_tfidf(
            df_c2c, Xb_c2c_pre, y_c2c, sw_c2c, docs_c2c, df_st, Xb_st_pre, y_st, sw_st, docs_st,
            make_geographic_cluster_splits, stop_words, X_post_c=Xtrd_c, X_post_s=Xtrd_s,
        )
        oof_2b_b_c, oof_2b_b_s = _run_two_head_cv_with_tfidf(
            df_c2c, Xb_c2c_pre, y_c2c, sw_c2c, docs_c2c, df_st, Xb_st_pre, y_st, sw_st, docs_st,
            make_range_splits, stop_words, X_post_c=Xtrd_c, X_post_s=Xtrd_s,
        )
    else:
        oof_1b_b_c, oof_1b_b_s = _run_two_head_cv(df_c2c, Xb_c2c_pre, y_c2c, sw_c2c, df_st, Xb_st_pre, y_st, sw_st, _loso, _make_v3_gbdt_bra)
        oof_2a_b_c, oof_2a_b_s = _run_two_head_cv(df_c2c, Xb_c2c_pre, y_c2c, sw_c2c, df_st, Xb_st_pre, y_st, sw_st, make_geographic_cluster_splits, _make_v3_gbdt_bra)
        oof_2b_b_c, oof_2b_b_s = _run_two_head_cv(df_c2c, Xb_c2c_pre, y_c2c, sw_c2c, df_st, Xb_st_pre, y_st, sw_st, make_range_splits, _make_v3_gbdt_bra)

    for arr_name, arr in (
        ("LOSO 0% C2C", oof_1b_0_c),
        ("LOSO +BERA C2C", oof_1b_b_c),
        ("Spatial 0% C2C", oof_2a_0_c),
        ("Spatial +BERA C2C", oof_2a_b_c),
        ("LOSO +BERA ST", oof_1b_b_s),
        ("Spatial +BERA ST", oof_2a_b_s),
    ):
        assert np.isfinite(arr).all(), f"Unexpected unvisited fold rows in {arr_name}"

    def _auc_ok(y: np.ndarray, p: np.ndarray) -> float:
        m = np.isfinite(p)
        return round(float(roc_auc_score(y[m], p[m])), 4)

    def _fom80_ok(y: np.ndarray, p: np.ndarray) -> float:
        m = np.isfinite(p)
        return round(float(compute_pareto_frontier(y[m], p[m]).fom_at_apr_80), 4)

    # Strictly nested 7-cluster spatial Platt calibration anchored on C2C empirical reporting prevalence
    splits_2a_c = list(make_geographic_cluster_splits(df_c2c))
    nested_b8 = np.zeros(len(y_c2c), dtype=np.float64)
    nested_b9 = np.zeros(len(y_c2c), dtype=np.float64)
    for _, tr, te in splits_2a_c:
        nested_b8[te] = PlattCalibrator.fit(oof_2a_0_c[tr], y_c2c[tr]).predict(oof_2a_0_c[te])
        nested_b9[te] = PlattCalibrator.fit(oof_2a_b_c[tr], y_c2c[tr]).predict(oof_2a_b_c[te])
    diag_cal_b8 = calibration_diagnostics(y_c2c, nested_b8, n_bins=5)
    diag_cal_b9 = calibration_diagnostics(y_c2c, nested_b9, n_bins=5)

    print(
        f"\n  [v5e 0% BERA] LOSO C2C={_auc_ok(y_c2c, oof_1b_0_c):.4f} / ST={_auc_ok(y_st, oof_1b_0_s):.4f} | "
        f"Spatial C2C={_auc_ok(y_c2c, oof_2a_0_c):.4f} / ST={_auc_ok(y_st, oof_2a_0_s):.4f} | "
        f"CrossRange C2C={_auc_ok(y_c2c, oof_2b_0_c):.4f}",
        flush=True,
    )
    print(
        f"  [v5e +BERA  ] LOSO C2C={_auc_ok(y_c2c, oof_1b_b_c):.4f} (FoM80={100*_fom80_ok(y_c2c, oof_1b_b_c):.1f}%) / "
        f"ST={_auc_ok(y_st, oof_1b_b_s):.4f} | "
        f"Spatial C2C={_auc_ok(y_c2c, oof_2a_b_c):.4f} (FoM80={100*_fom80_ok(y_c2c, oof_2a_b_c):.1f}%) / "
        f"ST={_auc_ok(y_st, oof_2a_b_s):.4f} | CrossRange C2C={_auc_ok(y_c2c, oof_2b_b_c):.4f} / "
        f"ST={_auc_ok(y_st, oof_2b_b_s):.4f}",
        flush=True,
    )
    print(
        f"  [Calib nested 2a] v5e +BERA ECE={diag_cal_b9['ece']*100:.2f}%, Brier={diag_cal_b9['brier']:.5f}, "
        f"BSS={diag_cal_b9['brier_skill_score']*100:+.2f}%",
        flush=True,
    )

    print("[4/5] Fitting final full-France GBDT heads + Platt calibrators + SAFRAN-lite DiffFractureSlabModel...", flush=True)
    bera_tfidf_dict: Optional[dict] = None
    if use_bera_text and docs_c2c is not None and docs_st is not None:
        all_docs = np.concatenate([docs_c2c, docs_st])
        all_y = np.concatenate([y_c2c, y_st])
        scorer_full, vec_full, _ = fit_bera_tfidf_scorer(all_docs, all_y, c_reg=0.10, min_df=30, max_features=800)
        bera_tfidf_dict = scorer_full.to_dict()
        # Use 5-fold out-of-fold TF-IDF scores for training final GBDTs to eliminate train/serve distribution skew
        M_all = vec_full.transform(all_docs)
        n_c = len(y_c2c)
        M_c_all, M_s_all = M_all[:n_c], M_all[n_c:]
        oof_tf_c = np.zeros(n_c, dtype=np.float32)
        oof_tf_s = np.zeros(len(y_st), dtype=np.float32)
        for b in range(5):
            mc_va = (np.arange(n_c) % 5) == b
            ms_va = (np.arange(len(y_st)) % 5) == b
            M_sub = vstack([M_c_all[~mc_va], M_s_all[~ms_va]])
            y_sub = np.concatenate([y_c2c[~mc_va], y_st[~ms_va]])
            lr_b = LogisticRegression(C=0.10, max_iter=200).fit(M_sub, y_sub)
            oof_tf_c[mc_va] = lr_b.decision_function(M_c_all[mc_va]).astype(np.float32)
            oof_tf_s[ms_va] = lr_b.decision_function(M_s_all[ms_va]).astype(np.float32)
        if Xtrd_c is not None and Xtrd_s is not None:
            Xb_c2c_final = np.column_stack([Xb_c2c_pre, oof_tf_c, Xtrd_c]).astype(np.float32)
            Xb_st_final = np.column_stack([Xb_st_pre, oof_tf_s, Xtrd_s]).astype(np.float32)
        else:
            Xb_c2c_final = np.column_stack([Xb_c2c_pre, oof_tf_c]).astype(np.float32)
            Xb_st_final = np.column_stack([Xb_st_pre, oof_tf_s]).astype(np.float32)
    else:
        Xb_c2c_final = Xb_c2c_pre
        Xb_st_final = Xb_st_pre

    assert Xb_c2c_final.shape[1] == n_feat_bra and Xb_st_final.shape[1] == n_feat_bra

    b8_gbdt = _make_v3_gbdt_0pct().fit(X0_c2c, y_c2c, sample_weight=sw_c2c)
    b9_gbdt = _make_v3_gbdt_bra().fit(Xb_c2c_final, y_c2c, sample_weight=sw_c2c)
    b8_gbdt_st = _make_st_gbdt().fit(X0_st, y_st, sample_weight=sw_st)
    b9_gbdt_st = _make_st_gbdt().fit(Xb_st_final, y_st, sample_weight=sw_st)

    prior_logit_c2c = _logit_scalar(float(y_c2c.mean()))
    prior_logit_st = _logit_scalar(float(y_st.mean()))
    b8_cal = PlattCalibrator.fit(oof_2a_0_c, y_c2c)
    b9_cal = PlattCalibrator.fit(oof_2a_b_c, y_c2c)

    if profs_c2c is not None:
        feats_c2c = _prepare_feature_arrays(df_c2c)
        phys_model, sc_tw = _train_physics_core(
            profs_c2c, feats_c2c, y_c2c, np.arange(len(y_c2c)), te_idx=None, epochs=35, seed=42
        )
        model_state = phys_model.state_dict()
        terrain_dim = int(feats_c2c["X_tw"].shape[1])
        scaler_mean = sc_tw.mean_.tolist()
        scaler_scale = sc_tw.scale_.tolist()
    else:
        prev_ck = torch.load(prev_ckpt_path, map_location="cpu", weights_only=False)
        assert int(prev_ck.get("n_train_c2c", -1)) == int(len(y_c2c)), "Cached checkpoint C2C size mismatch"
        model_state = prev_ck["model_state"]
        terrain_dim = int(prev_ck["terrain_dim"])
        scaler_mean = list(prev_ck["scaler_mean"])
        scaler_scale = list(prev_ck["scaler_scale"])
    b1_sc = StandardScaler().fit(Xb5_c2c)
    b1_lr = _make_logreg(alpha=1.0).fit(b1_sc.transform(Xb5_c2c), y_c2c)

    print("[5/5] Saving calibrated checkpoint & empirical report...", flush=True)
    extras = []
    if use_snowpack_dynamics:
        extras.append("SP dynamics")
    if use_bera_text:
        extras.append("BERA text")
    if use_bera_trends:
        extras.append("BERA trends")
    extra_s = (" + " + " + ".join(extras)) if extras else ""
    ver_label = (
        f"NivoDiff v5e (SAFRAN-lite ERA5/AROME + 27 Nivôses, 2100/2500/3000 m{extra_s})"
        if use_3band
        else f"NivoDiff v5e (SAFRAN-lite ERA5/AROME + 27 Nivôses{extra_s})"
    )
    report = {
        "version": ver_label,
        "forcing": "Open-Meteo ERA5-Seamless / AROME + 27 Météo-France Nivôses (0% NASA POWER)",
        "elevations_m": list(allowed_elevs),
        "nivose_ri_features": list(NIVOSE_RI_COLS),
        "snowpack_dynamics_features": list(dyn_cols),
        "bera_text_features": list(BERA_TEXT7_COLS) if use_bera_text else [],
        "bera_trend_features": list(BERA_TREND_COLS) if use_bera_trends else [],
        "n_features_0pct": int(X0_c2c.shape[1]),
        "n_features_bra": int(Xb_c2c_final.shape[1]),
        "n_eval_c2c": int(len(y_c2c)),
        "n_pos_c2c": int(y_c2c.sum()),
        "n_eval_skitour": int(len(y_st)),
        "n_pos_skitour": int(y_st.sum()),
        "n_total": int(len(y_c2c) + len(y_st)),
        "n_massifs": int(df_c2c["massif"].nunique()),
        "base_rate": round(float(y_c2c.mean()), 4),
        "weight_skitour": WEIGHT_SKITOUR,
        "prior_logit_c2c": round(prior_logit_c2c, 6),
        "prior_logit_skitour": round(prior_logit_st, 6),
        "c2c_metrics": {
            "exp1b_0pct_auc": _auc_ok(y_c2c, oof_1b_0_c),
            "exp1b_0pct_fom80": _fom80_ok(y_c2c, oof_1b_0_c),
            "exp1b_bra_auc": _auc_ok(y_c2c, oof_1b_b_c),
            "exp1b_bra_fom80": _fom80_ok(y_c2c, oof_1b_b_c),
            "exp2a_0pct_auc": _auc_ok(y_c2c, oof_2a_0_c),
            "exp2a_0pct_fom80": _fom80_ok(y_c2c, oof_2a_0_c),
            "exp2a_bra_auc": _auc_ok(y_c2c, oof_2a_b_c),
            "exp2a_bra_fom80": _fom80_ok(y_c2c, oof_2a_b_c),
            "exp2b_0pct_auc": _auc_ok(y_c2c, oof_2b_0_c),
            "exp2b_0pct_fom80": _fom80_ok(y_c2c, oof_2b_0_c),
            "exp2b_bra_auc": _auc_ok(y_c2c, oof_2b_b_c),
            "exp2b_bra_fom80": _fom80_ok(y_c2c, oof_2b_b_c),
        },
        "skitour_metrics": {
            "exp1b_0pct_auc": _auc_ok(y_st, oof_1b_0_s),
            "exp1b_bra_auc": _auc_ok(y_st, oof_1b_b_s),
            "exp1b_bra_fom80": _fom80_ok(y_st, oof_1b_b_s),
            "exp2a_0pct_auc": _auc_ok(y_st, oof_2a_0_s),
            "exp2a_bra_auc": _auc_ok(y_st, oof_2a_b_s),
            "exp2a_bra_fom80": _fom80_ok(y_st, oof_2a_b_s),
            "exp2b_0pct_auc": _auc_ok(y_st, oof_2b_0_s),
            "exp2b_bra_auc": _auc_ok(y_st, oof_2b_b_s),
            "exp2b_bra_fom80": _fom80_ok(y_st, oof_2b_b_s),
        },
        "calibration_nested_2a_bra": diag_cal_b9,
        "calibration_nested_2a_0pct": diag_cal_b8,
    }
    report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    ver_tag = "v5e_3band" if use_3band else "v5e"
    if use_snowpack_dynamics:
        ver_tag += "_spdyn"
    if use_bera_text:
        ver_tag += "_beratext"
    if use_bera_trends:
        ver_tag += "_beratrends"

    torch.save(
        {
            "version": ver_tag,
            "elevations_m": list(allowed_elevs),
            "calib_report": report,
            "model_state": model_state,
            "terrain_dim": terrain_dim,
            "n_quadrature": 5,
            "learn_terrain_variability": False,
            "use_overburden_sintering": False,
            "use_richter_fwl": True,
            "use_ski_penetration": True,
            "use_depth_window": True,
            "learn_cohesion_gate": True,
            "hidden_dim": 24,
            "max_abs_log_delta": 1.2,
            "scaler_mean": scaler_mean,
            "scaler_scale": scaler_scale,
            "b8_gbdt": b8_gbdt,
            "b9_gbdt": b9_gbdt,
            "b8_gbdt_skitour": b8_gbdt_st,
            "b9_gbdt_skitour": b9_gbdt_st,
            "b8_weight_skitour": WEIGHT_SKITOUR,
            "b9_weight_skitour": WEIGHT_SKITOUR,
            "prior_logit_c2c": prior_logit_c2c,
            "prior_logit_skitour": prior_logit_st,
            "uses_native_stability": True,
            "uses_surface_kinematics": True,
            "uses_weac3": True,
            "uses_nivose_ri": True,
            "uses_richter_in_analytical": False,
            "uses_snowpack_dynamics": use_snowpack_dynamics,
            "snowpack_dynamics_cols": list(dyn_cols),
            "uses_bera_text": use_bera_text,
            "uses_bera_trends": use_bera_trends,
            "bera_text_cols": list(BERA_TEXT7_COLS) if use_bera_text else [],
            "bera_trend_cols": list(BERA_TREND_COLS) if use_bera_trends else [],
            "bera_tfidf_scorer": bera_tfidf_dict,
            "nivose_ri_cols": list(NIVOSE_RI_COLS),
            "b1_scaler": b1_sc,
            "b1_logreg": b1_lr,
            "b8_calibrator": b8_cal.to_dict(),
            "b9_calibrator": b9_cal.to_dict(),
            "b8_weight_b4": 0.0,
            "b9_weight_bera": 0.50,
            "b9_weight_b4": 0.0,
            "n_train": int(len(y_c2c) + len(y_st)),
            "n_pos": int(y_c2c.sum() + y_st.sum()),
            "n_train_c2c": int(len(y_c2c)),
            "n_train_skitour": int(len(y_st)),
            "n_massifs": int(df_c2c["massif"].nunique()),
        },
        ckpt_out,
    )
    print(f"\n  Saved checkpoint -> {ckpt_out} ({ckpt_out.stat().st_size/1e3:.1f} KB)", flush=True)
    print(f"  Saved report     -> {report_out} (total {time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
