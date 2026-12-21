"""Empirical probability calibration (Platt/logit scaling), reliability diagnostics,
and Werner Munter 3x3 residual risk calculator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize


def _safe_logit(p: np.ndarray, eps: float = 1.0e-4) -> np.ndarray:
    p_c = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p_c / (1.0 - p_c))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_c))


@dataclass(frozen=True)
class PlattCalibrator:
    """Strictly monotonic 2-parameter logit-Platt calibrator mapping scores -> empirical P(Y=1).

    Formula:
        P_emp(s) = sigmoid(slope * logit(s) + intercept),   slope > 0

    Preserves AUROC identically (strictly increasing) while eliminating base-rate shift
    from class-balanced training and minimizing proper log-loss / Brier score.
    """

    slope: float = 1.0
    intercept: float = 0.0

    @classmethod
    def fit(cls, scores: np.ndarray, y: np.ndarray, l2_reg: float = 1.0e-4) -> "PlattCalibrator":
        z = _safe_logit(scores)
        y_f = np.asarray(y, dtype=np.float64)
        base_rate = float(np.clip(y_f.mean(), 1e-4, 1.0 - 1e-4))
        init_b = float(np.log(base_rate / (1.0 - base_rate)))

        def nll(params: np.ndarray) -> float:
            a, b = float(params[0]), float(params[1])
            logits = a * z + b
            # Numerically stable binary cross-entropy: max(l, 0) - l*y + log(1 + exp(-|l|))
            loss = np.maximum(logits, 0.0) - logits * y_f + np.log1p(np.exp(-np.abs(logits)))
            return float(loss.mean() + l2_reg * ((a - 1.0) ** 2 + b ** 2))

        res = minimize(
            nll,
            x0=np.array([1.0, init_b], dtype=np.float64),
            method="L-BFGS-B",
            bounds=[(0.05, 10.0), (-10.0, 10.0)],
        )
        return cls(slope=float(res.x[0]), intercept=float(res.x[1]))

    def predict(self, scores: np.ndarray) -> np.ndarray:
        z = _safe_logit(scores)
        return _sigmoid(self.slope * z + self.intercept)

    def to_dict(self) -> Dict[str, float]:
        return {"slope": round(self.slope, 6), "intercept": round(self.intercept, 6)}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PlattCalibrator":
        return cls(slope=float(d["slope"]), intercept=float(d["intercept"]))


def calibration_diagnostics(
    y: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 5,
) -> Dict[str, Any]:
    """Compute Brier score, ECE, and quantile-binned reliability curve (predicted vs observed)."""
    y_f = np.asarray(y, dtype=np.float64)
    p_f = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    brier = float(np.mean((p_f - y_f) ** 2))
    base_brier = float(np.mean((y_f.mean() - y_f) ** 2))
    bss = 1.0 - brier / max(base_brier, 1e-9)

    # Equal-count (quantile) bins so every bin has solid statistical support
    order = np.argsort(p_f)
    edges = np.linspace(0, len(p_f), n_bins + 1, dtype=int)
    bins: List[Dict[str, float]] = []
    ece = 0.0
    for b in range(n_bins):
        idx = order[edges[b] : edges[b + 1]]
        if len(idx) == 0:
            continue
        p_mean = float(p_f[idx].mean())
        y_mean = float(y_f[idx].mean())
        w = len(idx) / len(p_f)
        ece += w * abs(p_mean - y_mean)
        bins.append(
            {
                "bin": b + 1,
                "n": int(len(idx)),
                "pred_mean": round(p_mean, 4),
                "obs_rate": round(y_mean, 4),
                "pred_min": round(float(p_f[idx].min()), 4),
                "pred_max": round(float(p_f[idx].max()), 4),
            }
        )

    return {
        "brier": round(brier, 5),
        "brier_skill_score": round(bss, 4),
        "ece": round(float(ece), 5),
        "mean_pred": round(float(p_f.mean()), 4),
        "mean_obs": round(float(y_f.mean()), 4),
        "bins": bins,
    }


def slope_release_gate(slope_deg: np.ndarray | float) -> np.ndarray | float:
    """Physical dry-snow slab release gate as a function of local slope angle (degrees).

    Dry-snow slabs rarely initiate directly below ~28 deg (except remote triggering / runout),
    transitioning steeply between 28 deg and 34 deg (g(20)=0.02, g(30)=0.66, g(35)=0.95, g(38)=0.99).
    """
    s = np.asarray(slope_deg, dtype=np.float64)
    g = _sigmoid((s - 28.5) / 2.2)
    return float(g) if np.ndim(slope_deg) == 0 else g


# Werner Munter 3x3 Reduction Method (MRM)
_MUNTER_POTENTIAL = {1: 2.0, 2: 4.0, 3: 8.0, 4: 16.0, 5: 32.0}

# Empirical mean B9 probability per BERA danger level on 9-winter dry-snow dataset
# Used as denominator for within-BERA Bayesian odds-ratio modulation (M_local).
_BERA_LEVEL_REF_PROB = {1: 0.060, 2: 0.088, 3: 0.155, 4: 0.235, 5: 0.350}


def prior_shift_probability(
    p_source: np.ndarray | float,
    source_prior: float = 0.114,
    target_prior: float = 0.0185,
) -> np.ndarray | float:
    """Exact Bayesian prior-shift correction from biased sampling rate to real base rate.

    Given source probability p_source trained under base rate pi_s (e.g., 11.4% on filled
    Camptocamp Task B outings), maps via Bayes' theorem to target population base rate pi_t
    (e.g., 1.85% accidental avalanche rate across all 8,224 Camptocamp outings):
        odds_t = odds_s * [ (pi_t / (1 - pi_t)) / (pi_s / (1 - pi_s)) ]
    """
    p = np.clip(np.asarray(p_source, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    odds_s = p / (1.0 - p)
    prior_ratio = (target_prior / (1.0 - target_prior)) / (source_prior / (1.0 - source_prior))
    odds_t = odds_s * prior_ratio
    p_t = odds_t / (1.0 + odds_t)
    return float(p_t) if np.ndim(p_source) == 0 else p_t


def localized_danger_index(
    bera_danger: int,
    p_b9_emp: float,
    p_ref_override: float | None = None,
) -> Dict[str, Any]:
    """Compute Munter-consistent continuous localized danger index D_local in [1.0, 5.0].

    Uses the within-BERA Bayesian odds ratio M_local = odds(p_b9) / odds(p_ref(D_BERA)).
    Because Werner Munter's danger potential doubles with each +1 danger degree (PD = 2^D),
    adding log2(M_local) to D_BERA is exact and invariant to constant reporting bias:
        D_local = clip(D_BERA + log2(M_local), 1.0, 5.0)
        PD_local = 2^D_local = PD_Munter * M_local
    """
    lvl = int(np.clip(bera_danger, 1, 5))
    p_ref = float(p_ref_override if p_ref_override is not None else _BERA_LEVEL_REF_PROB[lvl])
    p_c = float(np.clip(p_b9_emp, 1e-4, 1.0 - 1e-4))
    odds_x = p_c / (1.0 - p_c)
    odds_ref = p_ref / (1.0 - p_ref)
    m_local = float(np.clip(odds_x / max(odds_ref, 1e-6), 0.45, 2.50))
    d_local_raw = float(lvl + np.log2(m_local))
    d_local = float(np.clip(d_local_raw, 1.0, 5.0))

    # SLF-style sub-level label (e.g. 1-, 2=, 2+, 5+) computed before [1, 5] floor/ceiling clamping
    base_int = int(np.clip(np.rint(d_local_raw), 1, 5))
    diff = d_local_raw - base_int
    sub = "+" if diff > 0.18 else ("-" if diff < -0.18 else "=")
    return {
        "bera_danger": lvl,
        "local_danger": round(d_local, 2),
        "local_danger_raw": round(d_local_raw, 2),
        "sub_level": f"{base_int}{sub}",
        "relative_multiplier": round(m_local, 2),
        "p_accidental_bayes": round(float(prior_shift_probability(p_c)), 4),
    }


def munter_residual_risk(
    danger_level: int,
    slope_deg: float,
    in_critical_aspect: bool,
    group_mode: str = "large_unspaced",
    tracked_slope: bool = False,
    p_nivodiff_emp: float | None = None,
    p_bera_ref: float | None = None,
) -> Dict[str, Any]:
    """Compute Werner Munter residual risk and Munter-consistent NivoDiff residual risk."""
    lvl = int(np.clip(danger_level, 1, 5))
    pd_val = _MUNTER_POTENTIAL[lvl]

    if slope_deg < 30.0:
        fr_slope = 8.0  # outside direct dry-slab initiation (<30 deg)
    elif slope_deg < 35.0:
        fr_slope = 4.0
    elif slope_deg < 40.0:
        fr_slope = 2.0
    else:
        fr_slope = 1.0

    fr_aspect = 1.0 if in_critical_aspect else 2.0

    if group_mode == "small_spaced":
        fr_group = 3.0
    elif group_mode in ("small_unspaced", "large_spaced"):
        fr_group = 2.0
    else:
        fr_group = 1.0

    fr_track = 1.5 if (tracked_slope and lvl in (2, 3)) else 1.0
    fr_total = fr_slope * fr_aspect * fr_group * fr_track
    rr_munter = pd_val / fr_total

    def _verdict(rr: float) -> Tuple[str, str]:
        if rr <= 1.0:
            return "acceptable", "Risque résiduel acceptable (Vert)"
        if rr <= 1.5:
            return "vigilance", "Zone grise — vigilance renforcée (Orange)"
        return "renoncer", "Risque résiduel trop élevé — adapter ou renoncer (Rouge)"

    # Munter-consistent NivoDiff local modulation via Bayesian within-BERA odds ratio
    if p_nivodiff_emp is not None:
        loc = localized_danger_index(lvl, p_nivodiff_emp, p_ref_override=p_bera_ref)
        ratio = loc["relative_multiplier"]
        local_danger = loc["local_danger"]
        sub_level = loc["sub_level"]
        rr_nivodiff = rr_munter * ratio
    else:
        ratio = 1.0
        local_danger = float(lvl)
        sub_level = f"{lvl}="
        rr_nivodiff = rr_munter

    v_m_code, v_m_label = _verdict(rr_munter)
    v_n_code, v_n_label = _verdict(rr_nivodiff)

    return {
        "danger_potential": pd_val,
        "fr_slope": fr_slope,
        "fr_aspect": fr_aspect,
        "fr_group": fr_group,
        "fr_track": fr_track,
        "fr_total": round(fr_total, 2),
        "rr_munter": round(rr_munter, 2),
        "verdict_munter": v_m_code,
        "verdict_munter_label": v_m_label,
        "local_danger": local_danger,
        "sub_level": sub_level,
        "nivodiff_ratio": round(ratio, 2),
        "rr_nivodiff": round(rr_nivodiff, 2),
        "verdict_nivodiff": v_n_code,
        "verdict_nivodiff_label": v_n_label,
    }
