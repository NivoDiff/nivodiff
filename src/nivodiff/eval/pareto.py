"""Evaluation utilities: SLABS Pareto frontier, calibration metrics, and season-block CV.

In backcountry avalanche forecasting (Degraeuwe et al., 2024, SLABS), the key
decision-theoretic metric is the trade-off between:
  - Accident Prevention Rate (APR = True Positive Rate): fraction of avalanche events avoided
    when skiing is avoided above risk threshold tau.
  - Freedom of Movement (FoM = True Negative Rate): fraction of safe ski-touring outings
    still permitted below risk threshold tau.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator, Sequence, Tuple

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score


@dataclass(frozen=True)
class ParetoSummary:
    """Summary of the SLABS Accident-Prevention vs. Freedom-of-Movement frontier."""

    auroc: float
    brier: float
    fom_at_apr_60: float
    fom_at_apr_80: float
    fom_at_apr_90: float
    apr_curve: np.ndarray
    fom_curve: np.ndarray
    thresholds: np.ndarray


def compute_pareto_frontier(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_thresholds: int = 200,
) -> ParetoSummary:
    """Compute APR vs. FoM Pareto curve and standard calibration/discrimination metrics."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)

    if len(np.unique(y_true)) < 2:
        raise ValueError("y_true must contain both positive (avalanche) and negative (safe tour) labels.")

    auroc = float(roc_auc_score(y_true, y_score))
    brier = float(brier_score_loss(y_true, np.clip(y_score, 0.0, 1.0)))

    qs = np.linspace(0.0, 1.0, n_thresholds)
    thresholds = np.unique(np.quantile(y_score, qs))

    pos = y_true == 1
    neg = y_true == 0
    n_pos = float(pos.sum())
    n_neg = float(neg.sum())

    apr = np.empty(len(thresholds), dtype=np.float64)
    fom = np.empty(len(thresholds), dtype=np.float64)
    for i, thr in enumerate(thresholds):
        # Avoid slope when y_score >= thr -> prevents events with score >= thr; allows safe tours with score < thr
        apr[i] = float((y_score[pos] >= thr).sum()) / n_pos
        fom[i] = float((y_score[neg] < thr).sum()) / n_neg

    def _fom_at_apr(target_apr: float) -> float:
        feasible = fom[apr >= target_apr]
        return float(feasible.max()) if len(feasible) > 0 else 0.0

    return ParetoSummary(
        auroc=auroc,
        brier=brier,
        fom_at_apr_60=_fom_at_apr(0.60),
        fom_at_apr_80=_fom_at_apr(0.80),
        fom_at_apr_90=_fom_at_apr(0.90),
        apr_curve=apr,
        fom_curve=fom,
        thresholds=thresholds,
    )


def winter_season_label(dates: Sequence[np.datetime64] | np.ndarray) -> np.ndarray:
    """Assign each date to its Alpine winter season (e.g., Nov 2023 .. Jun 2024 -> '2023-2024')."""
    ts = np.asarray(dates, dtype="datetime64[D]")
    years = ts.astype("datetime64[Y]").astype(int) + 1970
    months = (ts.astype("datetime64[M]").astype(int) % 12) + 1
    start_year = np.where(months >= 9, years, years - 1)
    return np.array([f"{y}-{y + 1}" for y in start_year], dtype=object)


def leave_one_season_out(seasons: np.ndarray) -> Iterator[Tuple[str, np.ndarray, np.ndarray]]:
    """Yield (held_out_season, train_idx, test_idx) preventing temporal snowpack leakage."""
    seasons = np.asarray(seasons)
    for s in sorted(np.unique(seasons)):
        test_mask = seasons == s
        train_idx = np.flatnonzero(~test_mask)
        test_idx = np.flatnonzero(test_mask)
        if len(train_idx) > 0 and len(test_idx) > 0:
            yield str(s), train_idx, test_idx


def stratified_pareto_by_danger(
    y_true: np.ndarray,
    y_score: np.ndarray,
    danger_levels: np.ndarray,
) -> Dict[int, ParetoSummary]:
    """Compute Pareto metrics separately per BERA danger level (1..4) where both classes exist."""
    out: Dict[int, ParetoSummary] = {}
    danger_levels = np.asarray(danger_levels)
    for lvl in sorted(np.unique(danger_levels)):
        m = danger_levels == lvl
        if len(np.unique(y_true[m])) == 2:
            out[int(lvl)] = compute_pareto_frontier(y_true[m], y_score[m])
    return out
