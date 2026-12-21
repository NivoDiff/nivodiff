"""Unit tests for empirical probability calibration, Werner Munter risk, and 2D DEM terrain map."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from nivodiff.eval.calibration import (
    PlattCalibrator,
    calibration_diagnostics,
    localized_danger_index,
    munter_residual_risk,
    prior_shift_probability,
    slope_release_gate,
)
from nivodiff.live.terrain_map import compute_dem_grid_derivatives


def test_platt_calibrator_preserves_auroc_and_fixes_base_rate() -> None:
    """Logit-Platt calibration must preserve AUROC identically while slashing ECE and Brier score."""
    rng = np.random.default_rng(7)
    n = 1500
    x = rng.normal(0.0, 1.0, size=n)
    p_true = 1.0 / (1.0 + np.exp(-(0.9 * x - 2.1)))  # ~12% base rate
    y = rng.binomial(1, p_true)

    # Simulate class-balanced uncalibrated scores shifted around ~0.50
    raw_scores = 1.0 / (1.0 + np.exp(-(0.9 * x)))
    raw_diag = calibration_diagnostics(y, raw_scores, n_bins=5)

    cal = PlattCalibrator.fit(raw_scores[:1000], y[:1000])
    cal_probs = cal.predict(raw_scores[1000:])
    cal_auc = roc_auc_score(y[1000:], cal_probs)
    raw_test_auc = roc_auc_score(y[1000:], raw_scores[1000:])
    cal_diag = calibration_diagnostics(y[1000:], cal_probs, n_bins=5)

    assert cal.slope > 0.0
    assert abs(cal_auc - raw_test_auc) < 1e-9  # strict monotonicity preserves AUROC identically
    assert cal_diag["brier"] < raw_diag["brier"] * 0.5
    assert cal_diag["ece"] < 0.04
    assert abs(cal_diag["mean_pred"] - cal_diag["mean_obs"]) < 0.03

    # Roundtrip serialization
    cal2 = PlattCalibrator.from_dict(cal.to_dict())
    assert np.allclose(cal.predict(raw_scores[:10]), cal2.predict(raw_scores[:10]), atol=1e-6)


def test_bayesian_prior_shift_and_localized_danger() -> None:
    """Prior shift maps base rate exactly; doubling local odds adds +1.0 degree on Munter's 2^D scale."""
    assert abs(prior_shift_probability(0.114, source_prior=0.114, target_prior=0.0185) - 0.0185) < 1e-5
    assert prior_shift_probability(0.22) > prior_shift_probability(0.08)

    # At exact reference prob for Danger 2 -> local danger == 2.00 (2=), multiplier == 1.00
    loc_eq = localized_danger_index(bera_danger=2, p_b9_emp=0.088, p_ref_override=0.088)
    assert loc_eq["local_danger"] == 2.0
    assert loc_eq["sub_level"] == "2="
    assert loc_eq["relative_multiplier"] == 1.0

    # Doubling odds relative to p_ref = 0.10 (odds = 1/9 -> 2/9 -> p = 2/11 = 0.1818) -> +1.0 exact degree (2.0 -> 3.0)
    loc_2x = localized_danger_index(bera_danger=2, p_b9_emp=2.0 / 11.0, p_ref_override=0.10)
    assert abs(loc_2x["relative_multiplier"] - 2.0) < 0.01
    assert abs(loc_2x["local_danger"] - 3.0) < 0.01


def test_munter_residual_risk_and_nivodiff_modulation() -> None:
    """Verify exact Werner Munter 3x3 reduction formula (4 group options: 3/2/2/1) and Bayesian NivoDiff modulation."""
    # Danger 3 (PD=8), 32 deg (FR=4), critical aspect (FR=1), large spaced or small unspaced (FR=2) -> RR = 8 / 8 = 1.0
    res_ok = munter_residual_risk(
        danger_level=3,
        slope_deg=32.0,
        in_critical_aspect=True,
        group_mode="large_spaced",
        p_nivodiff_emp=0.155,
        p_bera_ref=0.155,
    )
    assert res_ok["danger_potential"] == 8.0
    assert res_ok["fr_total"] == 8.0
    assert res_ok["rr_munter"] == 1.0
    assert res_ok["local_danger"] == 3.0
    assert res_ok["verdict_munter"] == "acceptable"

    # Small unspaced has identical FR=2; small spaced has FR=3 -> fr_total = 12.0, RR = 8 / 12
    res_su = munter_residual_risk(danger_level=3, slope_deg=32.0, in_critical_aspect=True, group_mode="small_unspaced")
    assert res_su["fr_total"] == 8.0
    res_ss = munter_residual_risk(danger_level=3, slope_deg=32.0, in_critical_aspect=True, group_mode="small_spaced")
    assert res_ss["fr_total"] == 12.0
    assert res_ss["rr_munter"] == 0.67

    # Same slope (FR=2), but NivoDiff detects 2x odds lee pocket -> RR_nivodiff = 2.0 (renoncer), local_danger = 4.0
    p_double = (2.0 * (0.155 / 0.845)) / (1.0 + 2.0 * (0.155 / 0.845))
    res_trap = munter_residual_risk(
        danger_level=3,
        slope_deg=32.0,
        in_critical_aspect=True,
        group_mode="large_spaced",
        p_nivodiff_emp=p_double,
        p_bera_ref=0.155,
    )
    assert res_trap["rr_munter"] == 1.0
    assert abs(res_trap["rr_nivodiff"] - 2.0) < 0.02
    assert abs(res_trap["local_danger"] - 4.0) < 0.02
    assert res_trap["verdict_nivodiff"] == "renoncer"

    # Large unspaced (neutral FR=1) on 38 deg in Danger 3 -> RR = 8 / (2 * 1 * 1) = 4.0 (renoncer)
    res_bad = munter_residual_risk(danger_level=3, slope_deg=38.0, in_critical_aspect=True, group_mode="large_unspaced")
    assert res_bad["rr_munter"] == 4.0
    assert res_bad["verdict_munter"] == "renoncer"


def test_slope_release_gate_physical_bounds() -> None:
    """Flat slopes (<20 deg) must be gated near 0; steep slab slopes (>=38 deg) must be near 1."""
    assert slope_release_gate(18.0) < 0.02
    assert 0.60 < slope_release_gate(30.0) < 0.75
    assert slope_release_gate(38.0) > 0.98


def test_dem_grid_derivatives_plane_and_winstral_sx() -> None:
    """Verify exact slope/aspect on an analytical tilted plane and positive Sx behind a windward ridge."""
    ny, nx = 25, 25
    step_m = 50.0
    # 1. Pure North-facing 35 deg plane: elevation increases as we go South (row increases)
    rows = np.arange(ny, dtype=np.float64)[:, None]
    cols = np.arange(nx, dtype=np.float64)[None, :]
    z_plane = 2000.0 + rows * step_m * np.tan(np.deg2rad(35.0)) + 0.0 * cols
    d_plane = compute_dem_grid_derivatives(z_plane, step_m=step_m, wind_from_deg=180.0)
    assert abs(float(d_plane["slope_deg"][12, 12]) - 35.0) < 0.2
    # Steepest descent is North (0 deg / 360 deg)
    asp_center = float(d_plane["aspect_deg"][12, 12])
    assert asp_center < 2.0 or asp_center > 358.0

    # 2. East-West ridge at col=10 under West wind (270 deg):
    #    col=13 (leeward of ridge) must have strictly positive Winstral Sx (sheltered),
    #    while col=10 (ridge crest) must have negative/zero Sx (exposed).
    z_ridge = 2000.0 + 250.0 * np.exp(-((cols - 10.0) ** 2) / 6.0) + 0.0 * rows
    d_ridge = compute_dem_grid_derivatives(z_ridge, step_m=step_m, wind_from_deg=270.0)
    sx_crest = float(d_ridge["winstral_sx"][12, 10])
    sx_lee = float(d_ridge["winstral_sx"][12, 13])
    assert sx_lee > 15.0
    assert sx_crest <= 0.5
    assert sx_lee > sx_crest + 15.0
