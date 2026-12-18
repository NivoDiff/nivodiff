"""Leak-free nested Leave-One-Season-Out stacking for fusing BERA with physical models."""

from __future__ import annotations

from typing import Callable, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from nivodiff.eval.pareto import leave_one_season_out


def safe_logit(p: np.ndarray, eps: float = 1.0e-4) -> np.ndarray:
    """Numerically safe log-odds transform."""
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def fit_nested_oof_logit_blend(
    seasons_train: np.ndarray,
    y_train: np.ndarray,
    p_base_tr_oof_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    p_phys_tr_oof_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    p_base_test: np.ndarray,
    p_phys_test: np.ndarray,
    l2_alpha: float = 2.0,
) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """Learn a leak-free calibrated logit blend of two predictors via inner LOSO CV.

    Both ``p_base_tr_oof_fn(inner_tr, inner_val)`` and ``p_phys_tr_oof_fn(inner_tr, inner_val)``
    are evaluated strictly out-of-fold across the training seasons, avoiding the classic
    in-sample stacking bias where a more flexible model gets overweighted.

    Returns:
        (p_blend_test, (w_base, w_phys, intercept))
    """
    n_tr = len(y_train)
    oof_base = np.zeros(n_tr, dtype=np.float64)
    oof_phys = np.zeros(n_tr, dtype=np.float64)
    covered = np.zeros(n_tr, dtype=bool)

    for _, in_tr, in_val in leave_one_season_out(seasons_train):
        oof_base[in_val] = p_base_tr_oof_fn(in_tr, in_val)
        oof_phys[in_val] = p_phys_tr_oof_fn(in_tr, in_val)
        covered[in_val] = True

    if not np.all(covered):
        raise ValueError("Inner Leave-One-Season-Out CV requires at least 2 distinct training seasons.")

    # Standardize logits strictly on inner-OOF training distribution so both predictors
    # share identical scale, then select non-negative convex weight lam in [0, 1] on inner OOF.
    # Constraining w_base = 1 - lam >= 0 and w_phys = lam >= 0 eliminates sign flips and
    # cross-season intercept drift on low-event-count subsets.
    from sklearn.metrics import roc_auc_score

    lb_tr = safe_logit(oof_base)
    lp_tr = safe_logit(oof_phys)
    lb_te = safe_logit(p_base_test)
    lp_te = safe_logit(p_phys_test)

    mb, sb = float(lb_tr.mean()), float(max(lb_tr.std(), 1e-6))
    mp, sp = float(lp_tr.mean()), float(max(lp_tr.std(), 1e-6))

    zb_tr = (lb_tr - mb) / sb
    zp_tr = (lp_tr - mp) / sp
    zb_te = (lb_te - mb) / sb
    zp_te = (lp_te - mp) / sp

    grid = np.linspace(0.0, 1.0, 21)
    best_lam = 0.5
    best_obj = -np.inf
    # Mild prior toward 0.5 controlled by l2_alpha to avoid noisy corner picks on small N
    prior_pen = 0.01 * max(float(l2_alpha), 0.0)
    for lam in grid:
        z_cand = (1.0 - lam) * zb_tr + lam * zp_tr
        auc = float(roc_auc_score(y_train, z_cand))
        obj = auc - prior_pen * (lam - 0.5) ** 2
        if obj > best_obj:
            best_obj = obj
            best_lam = float(lam)

    z_te = (1.0 - best_lam) * zb_te + best_lam * zp_te
    # Map standardized combined score cleanly back to (0, 1)
    p_test = 1.0 / (1.0 + np.exp(-np.clip(z_te, -10.0, 10.0)))
    return p_test, (float(1.0 - best_lam), float(best_lam), 0.0)
