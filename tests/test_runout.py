"""Unit tests for ridge-blocked, aspect-aligned overhead avalanche runout cones."""

from __future__ import annotations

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
