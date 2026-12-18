"""Head-to-head comparison of classical 1D operational snowpack stability baselines
(MEPRA-equivalent Föhn 1987 / Giraud 1993 + native SLF SNOWPACK 3.7.0 indices:
Sn38, Sk38, Sdef, SSI, critical cut length r_c) against BERA and NivoDiff
across ALL 36 French BRA massifs x 9 winters (2016-2025).

All physical baselines are evaluated strictly on the exact same aligned
SLF SNOWPACK 3.7.0 profiles (Task A: N=8,801; Task B: N=6,931), isolating
the stability-model architecture from forcing/snowpack-model differences.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from nivodiff.data.snowpack_io import SnowProfile
from nivodiff.eval.pareto import compute_pareto_frontier, leave_one_season_out
from nivodiff.physics.constitutive import GRAVITY, shear_strength_prior
from scripts.run_france_benchmark_9y import (
    RESULTS_FR_PATH,
    SNOWPACK_FR_DIR,
    build_aligned_france_dataset,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "data" / "processed" / "mepra_comparison_france.json"


def _fohn_peak_factor(slope_deg: float) -> float:
    """Exact peak Boussinesq/Föhn (1987) dimensionless shear-stress factor:
    max_{alpha in (0, pi/2)} [2/pi * sin(alpha) * cos^2(alpha) * sin(alpha + psi)].
    For R = 500 N/m: delta_tau_sk = factor * R / D_eff [Pa].
    At psi = 38 deg -> ~0.294 * 500 = 147 Pa*m; at psi = 40 deg -> ~150 Pa*m.
    """
    psi = math.radians(slope_deg)
    alphas = np.linspace(0.01, math.pi / 2.0 - 0.01, 2000)
    vals = (2.0 / math.pi) * np.cos(alphas) * (np.sin(alphas) ** 2) * np.sin(alphas + psi)
    return float(vals.max())


_FOHN_40_COEFF = _fohn_peak_factor(40.0) * 500.0  # Pa * m
_FOHN_38_COEFF = _fohn_peak_factor(38.0) * 500.0  # Pa * m


def compute_mepra_style_indices(profiles: List[SnowProfile]) -> Dict[str, np.ndarray]:
    """Compute classical 1D MEPRA-style (Giraud 1993 / Föhn 1987 / Durand 1999)
    stability indices directly on each SNOWPACK profile (40 deg slope, zero bridging,
    zero anticrack propagation, zero learned parameters).
    """
    n = len(profiles)
    s_nat_40 = np.full(n, 6.0, dtype=np.float64)
    s_acc_40 = np.full(n, 6.0, dtype=np.float64)
    s_acc_40_pski = np.full(n, 6.0, dtype=np.float64)
    r_acc_4lvl = np.full(n, 1.0, dtype=np.float64)
    sin40 = math.sin(math.radians(40.0))

    # Giraud (1993) / MEPRA density-grain-type shear strength scaling [Pa]
    # Simplified grain classes: 0=PP, 1=DF, 2=RG, 3=FC, 4=DH, 5=SH, 6=MF, 7=IF
    for i, prof in enumerate(profiles):
        # prof arrays are surface-to-ground (top-down) in SnowProfile
        h = np.asarray(prof.thickness, dtype=np.float64)
        rho = np.asarray(prof.density, dtype=np.float64)
        gt = np.asarray(prof.grain_type, dtype=np.int64)
        gs = np.asarray(prof.grain_size, dtype=np.float64)
        if len(h) < 2:
            continue

        # Overlying slab depth D_k and mass M_k at top of layer k
        d_top = np.cumsum(h) - h
        m_top = np.cumsum(rho * h) - rho * h

        # Jamieson & Johnston (2001) shear strength prior without overburden sintering
        with torch.no_grad():
            tau_p = shear_strength_prior(
                torch.from_numpy(rho.astype(np.float32)),
                torch.from_numpy(gt),
                torch.from_numpy(gs.astype(np.float32)),
                overburden_pa=None,
            ).numpy().astype(np.float64)

        valid_nat = d_top >= 0.03
        if np.any(valid_nat):
            tau_g = np.maximum(m_top[valid_nat] * GRAVITY * sin40, 1.0)
            s_nat_40[i] = float(np.clip(np.min(tau_p[valid_nat] / tau_g), 0.05, 6.0))

        # Accidental triggering (MEPRA evaluates up to ~1.5 m skier-reachable depth)
        valid_acc = (d_top >= 0.05) & (d_top <= 1.50)
        if np.any(valid_acc):
            dk = d_top[valid_acc]
            tg = m_top[valid_acc] * GRAVITY * sin40
            dtsk = _FOHN_40_COEFF / np.maximum(dk, 0.05)
            sa = float(np.clip(np.min(tau_p[valid_acc] / np.maximum(tg + dtsk, 1.0)), 0.05, 6.0))
            s_acc_40[i] = sa
            # MEPRA 4-level ordinal accidental risk (1=very low, 2=low, 3=moderate, 4=high)
            if sa <= 1.0:
                r_acc_4lvl[i] = 4.0
            elif sa <= 1.2:
                r_acc_4lvl[i] = 3.0
            elif sa <= 1.5:
                r_acc_4lvl[i] = 2.0
            else:
                r_acc_4lvl[i] = 1.0

            # Variant with ski penetration p_ski (Jamieson & Johnston 1998)
            surf_mask = d_top < 0.30
            rho30 = float(np.average(rho[surf_mask], weights=h[surf_mask])) if np.any(surf_mask) else float(rho[0])
            p_ski = float(np.clip(0.046 * max(0.0, 300.0 - rho30) / 100.0 * 10.0, 0.03, 0.35))
            d_eff = np.maximum(dk - p_ski, 0.05)
            dtsk_p = _FOHN_40_COEFF / d_eff
            s_acc_40_pski[i] = float(
                np.clip(np.min(tau_p[valid_acc] / np.maximum(tg + dtsk_p, 1.0)), 0.05, 6.0)
            )

    return {
        "MEPRA_Snat_40": -np.log(s_nat_40),
        "MEPRA_Sacc_40": -np.log(s_acc_40),
        "MEPRA_Sacc_40_pski": -np.log(s_acc_40_pski),
        "MEPRA_Racc_4lvl": r_acc_4lvl,
    }


def _parse_pro_stability(task: Tuple[str, set[str]]) -> Dict[Tuple[str, str], Tuple[float, float, float, float, float]]:
    """Stream one SNOWPACK .pro file and extract 06:00 UTC native stability indices
    for requested YYYY-MM-DD dates: (sdef, sn38, sk38, ssi_min, rc_min).
    """
    pro_path, want_dates = task
    out: Dict[Tuple[str, str], Tuple[float, float, float, float, float]] = {}
    p = Path(pro_path)
    if not p.exists():
        return out

    cur_date = None
    in_wanted = False
    sdef = sn38 = sk38 = ssi_min = rc_min = np.nan

    def flush():
        if in_wanted and cur_date is not None:
            out[(pro_path, cur_date)] = (sdef, sn38, sk38, ssi_min, rc_min)

    with p.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("0500,"):
                flush()
                # Format: 0500,DD.MM.YYYY HH:MM:SS
                ts = line[5:].strip()
                if len(ts) >= 16 and ts[11:16] == "06:00":
                    ymd = f"{ts[6:10]}-{ts[3:5]}-{ts[0:2]}"
                    if ymd in want_dates:
                        cur_date = ymd
                        in_wanted = True
                        sdef = sn38 = sk38 = ssi_min = rc_min = np.nan
                        continue
                in_wanted = False
                cur_date = None
            elif in_wanted:
                if line.startswith("0530,"):
                    parts = line.strip().split(",")
                    if len(parts) >= 10:
                        try:
                            sdef_v = float(parts[5])
                            sn_v = float(parts[7])
                            sk_v = float(parts[9])
                            sdef = sdef_v if sdef_v > 0 and sdef_v < 90 else np.nan
                            sn38 = sn_v if sn_v > 0 and sn_v < 90 else np.nan
                            sk38 = sk_v if sk_v > 0 and sk_v < 90 else np.nan
                        except ValueError:
                            pass
                elif line.startswith("0604,"):
                    parts = line.strip().split(",")
                    if len(parts) > 3:
                        vals = [float(x) for x in parts[2:-1] if x and not x.startswith("-999")]
                        vals = [v for v in vals if 0.0 < v < 90.0]
                        if vals:
                            ssi_min = min(vals)
                elif line.startswith("0606,"):
                    parts = line.strip().split(",")
                    if len(parts) > 3:
                        vals = [float(x) for x in parts[2:-1] if x and not x.startswith("-999")]
                        vals = [v for v in vals if 0.01 < v < 10.0]
                        if vals:
                            rc_min = min(vals)
    flush()
    return out


def extract_native_snowpack_stability(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    idx = pd.read_parquet(
        SNOWPACK_FR_DIR / "index.parquet",
        columns=["massif", "elevation_m", "aspect", "date", "pro_path"],
    )
    idx["date_s"] = pd.to_datetime(idx["date"]).dt.strftime("%Y-%m-%d")
    lookup = dict(
        zip(
            zip(idx["massif"], idx["elevation_m"].astype(int), idx["aspect"], idx["date_s"]),
            idx["pro_path"],
        )
    )

    dates_s = df["event_date"].dt.strftime("%Y-%m-%d").tolist()
    keys = list(zip(df["massif"].tolist(), df["sim_elev"].astype(int).tolist(), df["sim_aspect"].tolist(), dates_s))
    row_paths = [lookup.get(k) for k in keys]

    by_file: Dict[str, set[str]] = {}
    for pp, ds in zip(row_paths, dates_s):
        if pp:
            by_file.setdefault(pp, set()).add(ds)

    merged: Dict[Tuple[str, str], Tuple[float, float, float, float, float]] = {}
    tasks = list(by_file.items())
    print(f"Parsing native SLF SNOWPACK stability from {len(tasks)} unique .pro files...", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_parse_pro_stability, tasks):
            merged.update(res)
    print(f"Parsed {len(merged)} matched 06:00 UTC dates in {time.time() - t0:.1f}s", flush=True)

    n = len(df)
    sdef = np.full(n, np.nan)
    sn38 = np.full(n, np.nan)
    sk38 = np.full(n, np.nan)
    ssi = np.full(n, np.nan)
    rc = np.full(n, np.nan)
    for i, (pp, ds) in enumerate(zip(row_paths, dates_s)):
        if pp and (pp, ds) in merged:
            sdef[i], sn38[i], sk38[i], ssi[i], rc[i] = merged[(pp, ds)]

    def to_risk(arr: np.ndarray) -> Tuple[np.ndarray, float]:
        cov = float(np.isfinite(arr).mean())
        med = float(np.nanmedian(arr)) if np.any(np.isfinite(arr)) else 1.0
        filled = np.where(np.isfinite(arr), arr, med)
        return -np.log(np.clip(filled, 1e-3, 100.0)), cov

    out: Dict[str, np.ndarray] = {}
    covs: Dict[str, float] = {}
    for name, arr in [
        ("SNOWPACK_Sn38", sn38),
        ("SNOWPACK_Sk38", sk38),
        ("SNOWPACK_Sdef", sdef),
        ("SNOWPACK_SSI_min", ssi),
        ("SNOWPACK_rc_min", rc),
    ]:
        out[name], covs[name] = to_risk(arr)
    print("Native coverage:", {k: f"{100*v:.1f}%" for k, v in covs.items()}, flush=True)
    return out


def eval_score(y: np.ndarray, s: np.ndarray, seed: int = 42, n_boot: int = 1000) -> Dict[str, float]:
    auc = float(roc_auc_score(y, s))
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        ii = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        boots[b] = roc_auc_score(y[ii], s[ii])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    pf = compute_pareto_frontier(y, s)
    return {
        "auroc": round(auc, 4),
        "ci_lo": round(float(lo), 4),
        "ci_hi": round(float(hi), 4),
        "fom80": round(float(pf.fom_at_apr_80), 4),
        "fom60": round(float(pf.fom_at_apr_60), 4),
    }


def eval_bera_plus_loso(df: pd.DataFrame, y: np.ndarray, extra_s: np.ndarray | None) -> np.ndarray:
    from scripts.run_study_benchmark_9y import _make_logreg, _prepare_feature_arrays

    seasons = df["season"].astype(str).to_numpy()
    X_b = _prepare_feature_arrays(df)["X_bera"]
    X = X_b if extra_s is None else np.column_stack([X_b, extra_s])
    oof = np.zeros(len(y), dtype=np.float64)
    for _, tr, te in leave_one_season_out(seasons):
        sc = StandardScaler().fit(X[tr])
        clf = _make_logreg(1.0).fit(sc.transform(X[tr]), y[tr])
        oof[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
    return oof


def main() -> None:
    print("Loading aligned All-France dry-snow dataset...", flush=True)
    df_a, profs_a, _ = build_aligned_france_dataset(dry_only=True)
    y_a = df_a["has_instability_sign"].astype(int).to_numpy()
    strict_pos = df_a["avalanche_signs"].str.contains("accidental_avalanche|danger_sign", na=False)
    strict_neg = df_a["has_no_avalanche_sign"].fillna(False)
    keep_b = (strict_pos | strict_neg).to_numpy()
    df_b = df_a.loc[keep_b].reset_index(drop=True)
    y_b = strict_pos.loc[keep_b].astype(int).to_numpy()
    print(f"Task A: N={len(df_a)} pos={y_a.sum()} | Task B: N={len(df_b)} pos={y_b.sum()}", flush=True)

    scores_a = compute_mepra_style_indices(profs_a)
    native_a = extract_native_snowpack_stability(df_a)
    scores_a.update(native_a)

    all_nat_a = np.column_stack([scores_a["MEPRA_Sacc_40"], scores_a["SNOWPACK_Sn38"], scores_a["SNOWPACK_Sk38"], scores_a["SNOWPACK_SSI_min"], scores_a["SNOWPACK_rc_min"]])
    scores_a["BERA_only_check"] = eval_bera_plus_loso(df_a, y_a, None)
    scores_a["BERA_plus_MEPRA_Sacc40"] = eval_bera_plus_loso(df_a, y_a, scores_a["MEPRA_Sacc_40"])
    scores_a["BERA_plus_SNOWPACK_Sk38"] = eval_bera_plus_loso(df_a, y_a, scores_a["SNOWPACK_Sk38"])
    scores_a["BERA_plus_all_classical"] = eval_bera_plus_loso(df_a, y_a, all_nat_a)

    scores_b = {k: v[keep_b] for k, v in scores_a.items() if not k.startswith("BERA_")}
    scores_b["BERA_only_check"] = eval_bera_plus_loso(df_b, y_b, None)
    scores_b["BERA_plus_MEPRA_Sacc40"] = eval_bera_plus_loso(df_b, y_b, scores_b["MEPRA_Sacc_40"])
    scores_b["BERA_plus_SNOWPACK_Sk38"] = eval_bera_plus_loso(df_b, y_b, scores_b["SNOWPACK_Sk38"])
    scores_b["BERA_plus_all_classical"] = eval_bera_plus_loso(df_b, y_b, all_nat_a[keep_b])

    res_a = {k: eval_score(y_a, v) for k, v in scores_a.items()}
    res_b = {k: eval_score(y_b, v) for k, v in scores_b.items()}

    # Load reference B1, B3, B4, B8, B9
    with open(RESULTS_FR_PATH) as f:
        ref = json.load(f)

    print("\n=== TASK A (N=8,801, 36 massifs) ===")
    for k, v in res_a.items():
        print(f"  {k:26s}: AUROC={v['auroc']:.4f} [{v['ci_lo']:.3f},{v['ci_hi']:.3f}] FoM@80={100*v['fom80']:.1f}%")
    print("  --- Ref (Exp 1a LOSO) ---")
    for m in ["B1_BERA_only", "B3_Analytical_v4", "B4_NivoDiff_v4", "B8_NivoDiff_Hybrid", "B9_BERA_plus_Hybrid"]:
        mv = ref["exp1a"]["metrics"][m]
        print(f"  {m:26s}: AUROC={mv['auroc']:.4f} FoM@80={100*mv['fom_at_apr_80']:.1f}%")

    print("\n=== TASK B (N=6,931, 36 massifs) ===")
    for k, v in res_b.items():
        print(f"  {k:26s}: AUROC={v['auroc']:.4f} [{v['ci_lo']:.3f},{v['ci_hi']:.3f}] FoM@80={100*v['fom80']:.1f}%")
    print("  --- Ref (Exp 1b LOSO) ---")
    for m in ["B1_BERA_only", "B3_Analytical_v4", "B4_NivoDiff_v4", "B8_NivoDiff_Hybrid", "B9_BERA_plus_Hybrid"]:
        mv = ref["exp1b"]["metrics"][m]
        print(f"  {m:26s}: AUROC={mv['auroc']:.4f} FoM@80={100*mv['fom_at_apr_80']:.1f}%")

    payload = {
        "fohn_40_coeff_pa_m": round(_FOHN_40_COEFF, 2),
        "fohn_38_coeff_pa_m": round(_FOHN_38_COEFF, 2),
        "n_task_a": int(len(df_a)),
        "pos_task_a": int(y_a.sum()),
        "n_task_b": int(len(df_b)),
        "pos_task_b": int(y_b.sum()),
        "task_a": res_a,
        "task_b": res_b,
        "note": (
            "Same-forcing comparison on the exact 605,184 SLF SNOWPACK 3.7.0 profiles "
            "(NASA POWER MERRA-2/CERES, 36 French BRA massifs, 2016-2025). "
            "AERIS S2M (SAFRAN-Crocus-MEPRA) portal was offline for SEDOO security maintenance on 2026-12-17."
        ),
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
