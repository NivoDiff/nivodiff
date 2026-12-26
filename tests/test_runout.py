"""Unit tests for ridge-blocked, aspect-aligned overhead avalanche runout cones."""

from __future__ import annotations

import math

import numpy as np

from nivodiff.data.terrain import compute_runout_alpha_grid


def _make_blank(ny: int = 15, nx: int = 15, z_base: float = 1500.0):
    z = np.full((ny, nx), z_base, dtype=np.float32)
    sl = np.full((ny, nx), 10.0, dtype=np.float32)
    asp = np.full((ny, nx), 180.0, dtype=np.float32)  # facing South (toward higher row index)
    forest = np.zeros((ny, nx), dtype=np.float32)
    return z, sl, asp, forest


def test_open_slope_detects_runout_alpha():
    """A steep South-facing starting zone 300 m North and 200 m higher exposes the flat target."""
    z, sl, asp, forest = _make_blank(ny=15, nx=15, z_base=1500.0)
    # Ramp gently upward toward North (row 4 -> 2, monotonically increasing)
    z[4, 7] = 1560.0
    z[3, 7] = 1620.0
    z[2, 7] = 1700.0
    sl[2, 7] = 40.0
    asp[2, 7] = 180.0  # facing South, directly toward target (5, 7)

    out = compute_runout_alpha_grid(z, z, sl, asp, forest, step_y_m=100.0, step_x_m=100.0)
    # Target (5, 7): 300 m South of (2, 7), dz = 200 m -> alpha = atan2(200, 300) ≈ 33.7°
    assert 33.0 <= out[5, 7] <= 34.5


def test_intervening_ridge_blocks_runout():
    """A ridge crest higher than the intervening dip (> 15 m drop) must block a distant start zone."""
    z, sl, asp, forest = _make_blank(ny=15, nx=15, z_base=1500.0)
    # Target at (6, 7) = 1500 m, small ridge at (5, 7) = 1650 m, dip behind at (4, 7) = 1580 m (-70 m),
    # then huge steep peak at (3, 7) = 1900 m facing South.
    z[5, 7] = 1650.0
    z[4, 7] = 1580.0
    z[3, 7] = 1900.0
    sl[3, 7] = 42.0
    asp[3, 7] = 180.0

    out = compute_runout_alpha_grid(z, z, sl, asp, forest, step_y_m=100.0, step_x_m=100.0, max_drop_m=15.0)
    assert out[6, 7] == 0.0, f"Ridge should have blocked runout, got {out[6, 7]}"


def test_opposite_valley_wall_blocked():
    """A target on the opposite hillside separated by a lower valley floor is blocked."""
    z, sl, asp, forest = _make_blank(ny=15, nx=15, z_base=1500.0)
    z[6, 7] = 1620.0  # opposite hillside
    z[5, 7] = 1500.0  # valley floor (-120 m)
    z[4, 7] = 1650.0
    z[3, 7] = 1900.0  # steep slope facing South toward (6, 7)
    sl[3, 7] = 40.0
    asp[3, 7] = 180.0

    out = compute_runout_alpha_grid(z, z, sl, asp, forest, step_y_m=100.0, step_x_m=100.0, max_drop_m=15.0)
    assert out[6, 7] == 0.0, f"Valley floor should have blocked runout, got {out[6, 7]}"


def test_convex_rollover_not_blocked():
    """A convex slope (steeper mid-section, monotonic uphill) must NOT be falsely blocked."""
    z, sl, asp, forest = _make_blank(ny=15, nx=15, z_base=1500.0)
    z[4, 7] = 1750.0  # steep rollover
    z[3, 7] = 1850.0  # gentler upper start zone
    sl[3, 7] = 38.0
    asp[3, 7] = 180.0

    out = compute_runout_alpha_grid(z, z, sl, asp, forest, step_y_m=100.0, step_x_m=100.0)
    assert out[5, 7] > 50.0


def test_opposite_facing_start_zone_ignored():
    """A steep slope facing AWAY (North) from the target must not expose the South side."""
    z, sl, asp, forest = _make_blank(ny=15, nx=15, z_base=1500.0)
    z[4, 7] = 1600.0
    z[3, 7] = 1750.0
    sl[3, 7] = 40.0
    asp[3, 7] = 0.0  # facing North (away)

    out = compute_runout_alpha_grid(z, z, sl, asp, forest, step_y_m=100.0, step_x_m=100.0)
    assert out[5, 7] == 0.0


def test_extended_1200m_range_reached_for_large_avalanches():
    """A steep peak 1000 m away with 500 m drop (alpha ≈ 26.6°) is detected under max_dist_m=1250."""
    z, sl, asp, forest = _make_blank(ny=20, nx=10, z_base=1500.0)
    for r in range(15, 4, -1):
        z[r, 5] = 1500.0 + (15 - r) * 50.0  # monotonic +50 m per 100 m (26.6°)
    sl[5, 5] = 40.0
    asp[5, 5] = 180.0

    out_1250 = compute_runout_alpha_grid(z, z, sl, asp, forest, step_y_m=100.0, step_x_m=100.0, max_dist_m=1250.0)
    out_810 = compute_runout_alpha_grid(z, z, sl, asp, forest, step_y_m=100.0, step_x_m=100.0, max_dist_m=810.0)
    assert 26.0 <= out_1250[15, 5] <= 27.5
    assert out_810[15, 5] == 0.0


# --- Physical 2D Voellmy-Salm / Perla-Cheng-McClung propagation tests ---

from nivodiff.physics.voellmy_runout import (
    G_ACCEL,
    REGIME_BRA2,
    REGIME_BRA3,
    REGIME_BRA4,
    SCORE_THRESH_BRA2,
    SCORE_THRESH_BRA3,
    SCORE_THRESH_BRA4,
    compute_voellmy_runout_grid,
    propagate_voellmy_regime,
)


def _slope_and_aspect(z: np.ndarray, dy: float, dx: float):
    dz_dr, dz_dc = np.gradient(z.astype(np.float64), dy, dx)
    zx, zy = dz_dc, -dz_dr
    sl = np.degrees(np.arctan(np.hypot(zx, zy))).astype(np.float32)
    asp = ((np.degrees(np.arctan2(-zx, -zy)) + 360.0) % 360.0).astype(np.float32)
    return sl, asp


def test_voellmy_momentum_over_flat_and_regime_nesting():
    """On a 38° face transitioning onto a 0° flat, momentum carries flow across the flat with BRA2 < BRA3 < BRA4."""
    ny, nx = 40, 15
    dy = dx = 50.0
    z = np.full((ny, nx), 1500.0, dtype=np.float32)
    # Rows 2..10 descend South at ~38° (dz = 39 m per 50 m cell -> ~312 m vertical drop), then flat rows 11..39
    for r in range(2, 11):
        z[r, :] = 1500.0 + (11 - r) * 39.0
    sl, asp = _slope_and_aspect(z, dy, dx)
    forest = np.zeros((ny, nx), dtype=np.float32)

    score, det = compute_voellmy_runout_grid(z, sl, asp, forest, dy, dx, return_details=True)
    c = nx // 2
    # Reach on the flat section (rows >= 11)
    reach2 = int(np.sum(det["v_bra2"][11:, c] >= 1.5))
    reach3 = int(np.sum(det["v_bra3"][11:, c] >= 1.5))
    reach4 = int(np.sum(det["v_bra4"][11:, c] >= 1.5))
    assert reach2 >= 1, f"BRA2 should carry momentum onto the flat apron, got {reach2} cells"
    assert reach2 < reach3 < reach4, f"Expected strict nesting BRA2 < BRA3 < BRA4, got {reach2}, {reach3}, {reach4}"
    # Score nesting invariants
    assert score[11, c] >= SCORE_THRESH_BRA2
    assert score[11 + reach3 - 1, c] >= SCORE_THRESH_BRA3
    assert score[11 + reach4 - 1, c] >= SCORE_THRESH_BRA4
    assert score[ny - 1, c] == 0.0


def test_voellmy_dense_forest_brakes_runout_along_path():
    """A dense forest belt across the lower slope & apron significantly shortens Voellmy-Salm runout."""
    ny, nx = 40, 15
    dy = dx = 50.0
    z = np.full((ny, nx), 1500.0, dtype=np.float32)
    for r in range(2, 11):
        z[r, :] = 1500.0 + (11 - r) * 38.0  # steep release above
    for r in range(11, 25):
        z[r, :] = 1500.0 - (r - 11) * 14.0  # gentle ~15.6° runout apron
    z[25:, :] = z[24, :]
    sl, asp = _slope_and_aspect(z, dy, dx)

    f_open = np.zeros((ny, nx), dtype=np.float32)
    f_belt = np.zeros((ny, nx), dtype=np.float32)
    f_belt[10:25, :] = 1.0  # dense spruce forest belt below release zone

    _, det_open = compute_voellmy_runout_grid(z, sl, asp, f_open, dy, dx, return_details=True)
    _, det_belt = compute_voellmy_runout_grid(z, sl, asp, f_belt, dy, dx, return_details=True)
    c = nx // 2
    r_open = int(np.sum(det_open["v_bra3"][11:, c] >= 1.5))
    r_belt = int(np.sum(det_belt["v_bra3"][11:, c] >= 1.5))
    assert r_belt < r_open * 0.6, f"Dense forest belt should strongly brake BRA3 runout ({r_belt} vs {r_open})"


def test_voellmy_curved_couloir_channels_flow_and_blocks_ridge():
    """A V-shaped couloir curving from South to Southeast steers flow cleanly along its thalweg."""
    ny, nx = 30, 30
    dy = dx = 50.0
    # Thalweg center column shifts East below row 12 (bend toward SE)
    z = np.zeros((ny, nx), dtype=np.float32)
    for r in range(ny):
        c_center = 10.0 if r <= 12 else 10.0 + 0.9 * (r - 12)
        base_z = 2400.0 - r * 32.0  # ~32.6° along thalweg
        for c in range(nx):
            # V-shaped sidewalls rising +28 m per 50 m laterally
            z[r, c] = base_z + abs(c - c_center) * 28.0
    sl, asp = _slope_and_aspect(z, dy, dx)
    forest = np.zeros((ny, nx), dtype=np.float32)
    rel = np.zeros((ny, nx), dtype=bool)
    rel[2:6, 9:12] = True  # release at top of couloir

    v3 = propagate_voellmy_regime(z, asp, forest, rel, dy, dx, REGIME_BRA3)
    # At row 22, thalweg is at c=19 (curved SE), while straight-South column c=10 is high up on the sidewall
    assert v3[22, 19] > 10.0, f"Curved couloir thalweg should receive strong flow, got {v3[22, 19]}"
    assert v3[22, 4] == 0.0, f"High lateral ridge should not be reached, got {v3[22, 4]}"


def test_voellmy_short_counter_slope_runup_vs_tall_ridge_block():
    """High-speed flow runs up a small 10 m counter-bank along momentum, but stops before a tall 120 m ridge."""
    ny, nx = 25, 11
    dy = dx = 50.0
    z_small = np.full((ny, nx), 1500.0, dtype=np.float32)
    for r in range(2, 11):
        z_small[r, :] = 1500.0 + (11 - r) * 40.0
    z_small[12, :] = 1510.0  # small 10 m moraine / opposite bank
    z_small[13:, :] = 1510.0

    z_tall = z_small.copy()
    z_tall[12, :] = 1640.0  # tall 140 m ridge barrier
    z_tall[13:, :] = 1640.0

    sl_s, asp_s = _slope_and_aspect(z_small, dy, dx)
    sl_t, asp_t = _slope_and_aspect(z_tall, dy, dx)
    forest = np.zeros((ny, nx), dtype=np.float32)
    rel = np.zeros((ny, nx), dtype=bool)
    rel[2:10, 2:9] = True

    v_small = propagate_voellmy_regime(z_small, asp_s, forest, rel, dy, dx, REGIME_BRA3)
    v_tall = propagate_voellmy_regime(z_tall, asp_t, forest, rel, dy, dx, REGIME_BRA3)
    c = nx // 2
    assert v_small[12, c] > 5.0, f"Momentum should climb 10 m counter-bank, got {v_small[12, c]}"
    assert v_tall[12, c] == 0.0 and v_tall[14, c] == 0.0, "Tall 140 m ridge must completely block flow"


def test_voellmy_terminal_velocity_matches_analytical_solution():
    """On a long uniform 35° open slope, simulated speed converges near analytical v_inf = sqrt(xi_h*(sin t - mu cos t))."""
    ny, nx = 50, 9
    dy = dx = 50.0
    tan35 = math.tan(math.radians(35.0))
    z = np.zeros((ny, nx), dtype=np.float32)
    for r in range(ny):
        z[r, :] = 3500.0 - r * dy * tan35
    sl, asp = _slope_and_aspect(z, dy, dx)
    forest = np.zeros((ny, nx), dtype=np.float32)
    rel = np.zeros((ny, nx), dtype=bool)
    rel[1:3, 2:7] = True

    v3 = propagate_voellmy_regime(z, asp, forest, rel, dy, dx, REGIME_BRA3)
    v_inf = math.sqrt(REGIME_BRA3.xi_h * (math.sin(math.radians(35.0)) - REGIME_BRA3.mu * math.cos(math.radians(35.0))))
    v_sim = float(v3[35, nx // 2])
    assert abs(v_sim - v_inf) / v_inf < 0.08, f"Simulated terminal speed {v_sim:.2f} m/s vs analytical {v_inf:.2f} m/s"

