"""Strict 6-massif Leave-One-Massif-Out (LOMO) component ablation study for NivoDiff v4.

Quantifies the out-of-sample contribution of each physical building block on Task B
(n=3,052 skier-proximal dry-slab observations across 9 winters, 6 massifs):
  1. Full NivoDiff v4 (all physical modules active)
  2. w/o Wind & Storm-Slab redistribution (use_wind_slab=False)
  3. w/o Thin-Spot Gauss-Hermite integration (n_quadrature=1, sigma=0)
  4. w/o Overburden Sintering (use_overburden_sintering=False)
  5. w/o Directional Winstral Sx (sx zeroed)
  6. w/o Learned Constitutive Residuals (pure lab priors, learnable_constitutive=False)
  7. Pure Analytical Physics (untrained B3, theta=0)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from nivodiff.data.snowpack_io import SnowProfile, collate_profiles
from nivodiff.eval.pareto import compute_pareto_frontier
from nivodiff.models.fracture_net import DiffFractureSlabModel
from scripts.run_study_benchmark_9y import (
    ROOT,
    _prepare_feature_arrays,
    build_aligned_9y_dataset,
    paired_bootstrap_ci,
)

OUT_PATH = ROOT / "data" / "processed" / "paper_ablations_v4.json"


from concurrent.futures import ThreadPoolExecutor


def run_ablation_variant(
    name: str,
    profiles: List[SnowProfile],
    feats: Dict[str, np.ndarray],
    y: np.ndarray,
    massifs: np.ndarray,
    *,
    use_wind_slab: bool = True,
    use_thin_spots: bool = True,
    use_overburden_sintering: bool = True,
    use_sx: bool = True,
    learnable_constitutive: bool = True,
    train_model: bool = True,
    epochs: int = 45,
    lr: float = 1.5e-2,
    lambda_physics: float = 0.08,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    unique_massifs = sorted(np.unique(massifs).tolist())
    oof_probs = np.zeros(len(y), dtype=np.float32)
    sx_arr = feats["sx"] if use_sx else np.zeros_like(feats["sx"])

    def _run_fold(args_f):
        m_idx, m_name = args_f
        te_idx = np.flatnonzero(massifs == m_name)
        tr_idx = np.flatnonzero(massifs != m_name)

        torch.manual_seed(42 + m_idx)
        sc_tw = StandardScaler()
        tw_tr = sc_tw.fit_transform(feats["X_tw"][tr_idx]).astype(np.float32)
        tw_te = sc_tw.transform(feats["X_tw"][te_idx]).astype(np.float32)
        if not use_sx:
            tw_tr[:, 13] = 0.0
            tw_te[:, 13] = 0.0

        tr_batch = collate_profiles([profiles[i] for i in tr_idx])
        te_batch = collate_profiles([profiles[i] for i in te_idx])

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
        tr_sx = torch.tensor(sx_arr[tr_idx], dtype=torch.float32)
        te_sx = torch.tensor(sx_arr[te_idx], dtype=torch.float32)
        y_tr = torch.tensor(y[tr_idx], dtype=torch.float32)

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
                pos_rate = float(np.clip(y[tr_idx].mean(), 0.02, 0.98))
                weights = torch.where(
                    y_tr > 0.5,
                    torch.tensor(0.5 / pos_rate),
                    torch.tensor(0.5 / (1.0 - pos_rate)),
                )
                opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-3)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
                n_tr = len(tr_idx)
                bsz = 512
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
                            sub_b,
                            tr_s[idx_m],
                            terrain_features=tr_t[idx_m],
                            wind_drift_raw=tr_w[idx_m],
                            lee_alignment=tr_lee[idx_m],
                            winstral_sx_deg=tr_sx[idx_m],
                            snow72_raw=tr_sn[idx_m],
                            override_sigma=ov_sigma,
                        )
                        losses = model.compute_loss(
                            pred, y_tr[idx_m], sub_b.mask, sample_weights=weights[idx_m], lambda_physics=lambda_physics
                        )
                        losses["loss"].backward()
                        torch.nn.utils.clip_grad_norm_(params, max_norm=2.0)
                        opt.step()
                    sched.step()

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
                override_sigma=ov_sigma,
            )
            return te_idx, te_pred.prob.numpy()

    with ThreadPoolExecutor(max_workers=6) as pool:
        for te_idx, probs in pool.map(_run_fold, list(enumerate(unique_massifs))):
            oof_probs[te_idx] = probs

    auroc = float(roc_auc_score(y, oof_probs))
    pf = compute_pareto_frontier(y, oof_probs)
    dt_s = time.perf_counter() - t0
    print(f"  [{name:<34}] AUROC={auroc:.4f} | FoM@80={pf.fom_at_apr_80:.4f} | {dt_s:.1f}s", flush=True)
    return {
        "name": name,
        "auroc": round(auroc, 4),
        "fom_at_apr_80": round(float(pf.fom_at_apr_80), 4),
        "fom_at_apr_60": round(float(pf.fom_at_apr_60), 4),
        "oof_probs": oof_probs,
    }


def main() -> None:
    print("Loading 9-winter x 6-massif Task B dataset for component ablation...", flush=True)
    df, profiles, snow_feats = build_aligned_9y_dataset(dry_only=True)
    strict_pos = df["avalanche_signs"].str.contains("accidental_avalanche|danger_sign", na=False)
    strict_neg = df["has_no_avalanche_sign"].fillna(False)
    keep = (strict_pos | strict_neg).to_numpy()
    idx_keep = np.flatnonzero(keep)

    df_b = df.loc[keep].reset_index(drop=True)
    profs_b = [profiles[i] for i in idx_keep]
    snow_b = snow_feats[keep]
    y_b = strict_pos.loc[keep].astype(np.int64).to_numpy()
    feats_b = _prepare_feature_arrays(df_b)
    massifs = df_b["massif"].to_numpy()

    print(f"Task B aligned: n={len(y_b)}, pos={int(y_b.sum())} ({100*y_b.mean():.1f}%)", flush=True)

    variants = [
        ("Full NivoDiff v4 (B4)", dict(use_wind_slab=True, use_thin_spots=True, use_overburden_sintering=True, use_sx=True, learnable_constitutive=True, train_model=True)),
        ("w/o Wind & Storm Slab", dict(use_wind_slab=False, use_thin_spots=True, use_overburden_sintering=True, use_sx=True, learnable_constitutive=True, train_model=True)),
        ("w/o Thin-Spot Quadrature", dict(use_wind_slab=True, use_thin_spots=False, use_overburden_sintering=True, use_sx=True, learnable_constitutive=True, train_model=True)),
        ("w/o Winstral Sx Shelter", dict(use_wind_slab=True, use_thin_spots=True, use_overburden_sintering=True, use_sx=False, learnable_constitutive=True, train_model=True)),
        ("w/o Overburden Sintering", dict(use_wind_slab=True, use_thin_spots=True, use_overburden_sintering=False, use_sx=True, learnable_constitutive=True, train_model=True)),
        ("w/o Learned Constitutive MLPs", dict(use_wind_slab=True, use_thin_spots=True, use_overburden_sintering=True, use_sx=True, learnable_constitutive=False, train_model=True)),
        ("Untrained Analytical Prior (B3)", dict(use_wind_slab=True, use_thin_spots=True, use_overburden_sintering=True, use_sx=True, learnable_constitutive=False, train_model=False)),
    ]

    raw_results = [run_ablation_variant(name, profs_b, feats_b, y_b, massifs, **kw) for name, kw in variants]
    full_oof = raw_results[0]["oof_probs"]

    summary: List[Dict[str, Any]] = []
    for r in raw_results:
        ci = paired_bootstrap_ci(y_b, r["oof_probs"], full_oof, n_boot=1000, seed=42)
        summary.append(
            {
                "name": r["name"],
                "auroc": r["auroc"],
                "delta_vs_full": round(r["auroc"] - raw_results[0]["auroc"], 4),
                "ci_lo": round(ci["auroc_ci_lo"], 4),
                "ci_hi": round(ci["auroc_ci_hi"], 4),
                "fom_at_apr_80": r["fom_at_apr_80"],
                "fom_at_apr_60": r["fom_at_apr_60"],
            }
        )

    out_obj = {"n": int(len(y_b)), "n_pos": int(y_b.sum()), "protocol": "6-fold LOMO (Task B)", "ablations": summary}
    OUT_PATH.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
