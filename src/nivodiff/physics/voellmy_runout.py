"""2D terrain-routed Voellmy-Salm / Perla-Cheng-McClung physical avalanche runout propagation.

Replaces purely geometric straight-ray alpha-angle cones with an explicit physical kinetic-energy
wavefront solver (Voellmy 1955; Perla, Cheng & McClung 1980; Salm et al. 1990; D'Amboise et al.
2022 Flow-Py) across 2D DEMs + ESA WorldCover forest rasters:

  - Exact closed-form Voellmy-Salm / PCM integration of specific kinetic energy K = v^2 / 2
    over every terrain step ds = hypot(dh, dz):
        K_next = K_in * exp(-beta * ds) + (alpha_acc / beta) * (1 - exp(-beta * ds))
        alpha_acc = g * (sin(theta) - mu_eff * cos(theta)),   beta = 2 * g / (xi * h)_eff
  - Real 2D terrain channeling & momentum persistence: follows curved couloirs and valley
    thalwegs, carries momentum across flat valley floors and short counter-slopes along the
    incoming velocity vector, and blocks lateral uphill creep or cross-ridge jumps.
  - Energy-dependent forest braking & tree breakage (Bebi et al. 2009; Teich et al. 2014;
    Feistl et al. 2014): dense forest increases Coulomb friction (+Delta mu) and turbulent drag
    (lower xi*h), strongly stopping small/medium flows while yielding smoothly at extreme impact
    speeds (v_break ~ 22 m/s).
  - Three calibrated SLF / EAWS size regimes corresponding to BRA 2, BRA 3, and BRA 4-5,
    encoded into a continuous monotonic uint8 intensity score [0..100] compatible with smooth
    bilinear tile interpolation (thresholds: BRA 4-5 >= 24, BRA 3 >= 45, BRA 2 >= 70).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple

import numpy as np

G_ACCEL = 9.81

# 8-connected neighbor offsets in (drow, dcol) with row 0 = North, col 0 = West
_NEIGHBORS_8: Tuple[Tuple[int, int], ...] = (
    (-1, 0),   # N
    (-1, 1),   # NE
    (0, 1),    # E
    (1, 1),    # SE
    (1, 0),    # S
    (1, -1),   # SW
    (0, -1),   # W
    (-1, -1),  # NW
)


@dataclass(frozen=True)
class VoellmyRegime:
    """Physical Voellmy-Salm / PCM friction & forest-drag parameters for one avalanche size class."""

    name: str
    mu: float                  # Dry Coulomb friction coefficient (open terrain)
    xi_h: float                # Product xi * h [m^2/s^2] (= g * M/D) in open terrain
    v_max: float               # Physical upper speed cap [m/s]
    v_init: float = 2.5        # Initial release speed [m/s]
    v_stop: float = 1.5        # Stopping threshold speed [m/s]
    delta_mu_forest: float = 0.22  # Additional dry friction in 100% dense forest (low speed)
    forest_drag_c: float = 2.5     # Turbulent drag multiplier in 100% dense forest (xi_eff = xi / (1 + c*f*phi))
    v_tree_break: float = 22.0     # Characteristic tree-breakage speed [m/s] (Feistl et al. 2014)
    max_runout_m: float = 2600.0   # Maximum propagation path length [m]


# Calibrated SLF / EAWS regimes (Salm et al. 1990; Gruber & Bartelt 2007; Teich et al. 2014)
REGIME_BRA2 = VoellmyRegime(
    name="bra2",
    mu=0.36,       # ~19.8 deg Coulomb angle (small/medium slabs, Size 1-2)
    xi_h=1200.0,   # M/D ~ 122 m
    v_max=22.0,
    max_runout_m=1500.0,
)
REGIME_BRA3 = VoellmyRegime(
    name="bra3",
    mu=0.28,       # ~15.6 deg Coulomb angle (medium/large slabs, Size 2-3)
    xi_h=2200.0,   # M/D ~ 224 m
    v_max=32.0,
    max_runout_m=2400.0,
)
REGIME_BRA4 = VoellmyRegime(
    name="bra4",
    mu=0.21,       # ~11.9 deg Coulomb angle (large/very large avalanches, Size 3-4)
    xi_h=3800.0,   # M/D ~ 387 m
    v_max=45.0,
    max_runout_m=3600.0,
)

# Continuous score thresholds matching webapp/server.js & webapp/tile_renderer.js
SCORE_THRESH_BRA4 = 24.0
SCORE_THRESH_BRA3 = 45.0
SCORE_THRESH_BRA2 = 70.0


def build_release_mask(
    z: np.ndarray,
    slope_deg: np.ndarray,
    forest_frac: np.ndarray,
    *,
    sl_max_deg: Optional[np.ndarray] = None,
    domain_mask: Optional[np.ndarray] = None,
    start_slope_min_deg: float = 31.0,
    start_slope_max_deg: float = 65.0,
    start_elev_min_m: float = 1000.0,
    start_forest_max: float = 0.55,
    filter_isolated_pixels: bool = True,
) -> np.ndarray:
    """Identify potential dry-slab avalanche release zones (PRA) on a 2D DEM grid.

    Uses local mean slope (or sub-grid max slope when provided) bounded above by
    ``start_slope_max_deg`` (extreme cliffs sluff continuously), minimum mountain elevation,
    and open/sparse canopy cover (Bebi et al., 2009). Optionally removes isolated single-pixel
    DEM noise spikes that lack any steep neighbor.
    """
    z_a = np.asarray(z, dtype=np.float32)
    sl_a = np.asarray(slope_deg, dtype=np.float32)
    sl_eff = np.asarray(sl_max_deg, dtype=np.float32) if sl_max_deg is not None else sl_a
    f_a = np.asarray(forest_frac, dtype=np.float32)

    mask = (
        (sl_eff >= float(start_slope_min_deg))
        & (sl_a <= float(start_slope_max_deg))
        & (z_a >= float(start_elev_min_m))
        & (f_a < float(start_forest_max))
    )
    if domain_mask is not None:
        mask &= np.asarray(domain_mask, dtype=bool)

    if filter_isolated_pixels and mask.shape[0] >= 3 and mask.shape[1] >= 3:
        # Require at least one steep neighbor in the 3x3 neighborhood to eliminate 1-pixel DEM noise
        m_u8 = mask.astype(np.uint8)
        nb_cnt = np.zeros_like(m_u8)
        for dr, dc in _NEIGHBORS_8:
            r0 = max(0, -dr)
            r1 = mask.shape[0] - max(0, dr)
            c0 = max(0, -dc)
            c1 = mask.shape[1] - max(0, dc)
            nb_cnt[r0:r1, c0:c1] += m_u8[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        mask &= nb_cnt >= 1

    return mask


def propagate_voellmy_regime(
    z: np.ndarray,
    aspect_deg: np.ndarray,
    forest_frac: np.ndarray,
    release_mask: np.ndarray,
    step_y_m: float,
    step_x_m: float,
    regime: VoellmyRegime,
    *,
    domain_mask: Optional[np.ndarray] = None,
    slope_share: float = 0.45,
    uphill_min_cos: float = 0.65,
    inertia_min_cos: float = 0.72,
    tol_k: float = 0.35,
) -> np.ndarray:
    """Run vectorized 2D active-front Voellmy-Salm / PCM propagation for one avalanche regime.

    Returns ``v_flow`` (float32 array of shape ``z.shape``) giving the maximum physical avalanche
    speed [m/s] arriving from upstream release zones at every cell (0.0 where not reached).
    """
    z_a = np.asarray(z, dtype=np.float32)
    f_a = np.clip(np.asarray(forest_frac, dtype=np.float32), 0.0, 1.0)
    asp_rad = np.deg2rad(np.asarray(aspect_deg, dtype=np.float32))
    rel = np.asarray(release_mask, dtype=bool)
    ny, nx = z_a.shape
    n_tot = ny * nx

    if not np.any(rel):
        return np.zeros((ny, nx), dtype=np.float32)

    dy_m = float(step_y_m)
    dx_m = float(step_x_m)
    mean_step = 0.5 * (dy_m + dx_m)
    max_steps = max(6, int(math.ceil(regime.max_runout_m / max(min(dy_m, dx_m), 1.0))))

    k_init = float(0.5 * regime.v_init * regime.v_init)
    k_stop = float(0.5 * regime.v_stop * regime.v_stop)
    k_max = float(0.5 * regime.v_max * regime.v_max)
    inv_vbreak2 = 1.0 / max(float(regime.v_tree_break) ** 2, 1.0)

    z_flat = z_a.reshape(-1)
    f_flat = f_a.reshape(-1)
    dom_flat = np.asarray(domain_mask, dtype=bool).reshape(-1) if domain_mask is not None else None

    # K_state tracks best kinetic energy (including release init) for wavefront propagation;
    # K_flow tracks strictly propagated kinetic energy arriving from upstream cells.
    k_state = np.zeros(n_tot, dtype=np.float32)
    k_flow = np.zeros(n_tot, dtype=np.float32)
    ur = np.zeros(n_tot, dtype=np.float32)
    uc = np.zeros(n_tot, dtype=np.float32)

    active = np.flatnonzero(rel.reshape(-1)).astype(np.int32)
    k_state[active] = k_init
    # Steepest-descent unit vector in (row, col) coordinates (row 0 = North => u_r = -cos(asp))
    ur[active] = (-np.cos(asp_rad.reshape(-1)[active])).astype(np.float32)
    uc[active] = np.sin(asp_rad.reshape(-1)[active]).astype(np.float32)

    # Precompute neighbor geometry
    nb_geom = []
    for dr, dc in _NEIGHBORS_8:
        dh = math.hypot(dr * dy_m, dc * dx_m)
        er = (dr * dy_m) / dh
        ec = (dc * dx_m) / dh
        nb_geom.append((dr, dc, dr * nx + dc, np.float32(dh), np.float32(er), np.float32(ec)))

    # 22.5 deg deadzone before applying lateral deflection energy penalty
    cos_deadzone = float(math.cos(math.pi / 8.0))
    sin_deadzone = float(math.sin(math.pi / 8.0))
    mu0 = np.float32(regime.mu)
    dmu_f = np.float32(regime.delta_mu_forest)
    xih0 = np.float32(regime.xi_h)
    c_f = np.float32(regime.forest_drag_c)
    g32 = np.float32(G_ACCEL)
    two_g = np.float32(2.0 * G_ACCEL)
    k_stop32 = np.float32(k_stop)
    k_max32 = np.float32(k_max)
    tol32 = np.float32(tol_k)

    for _step in range(max_steps):
        if active.size == 0:
            break

        ar = active // nx
        ac = active - ar * nx
        ka = k_state[active]
        ura = ur[active]
        uca = uc[active]
        za = z_flat[active]
        fa = f_flat[active]

        # Tree-breakage factor phi_tree = 1 / (1 + v^2 / v_break^2) = 1 / (1 + 2*K / v_break^2)
        phi_tree = (1.0 / (1.0 + (2.0 * ka) * inv_vbreak2)).astype(np.float32)

        # Pass 1: steepest forward-hemisphere downhill slope at each active cell
        max_down_tan = np.zeros(active.size, dtype=np.float32)
        for dr, dc, d_idx, dh, er, ec in nb_geom:
            in_b = np.ones(active.size, dtype=bool)
            if dr < 0:
                in_b &= ar > 0
            elif dr > 0:
                in_b &= ar < (ny - 1)
            if dc < 0:
                in_b &= ac > 0
            elif dc > 0:
                in_b &= ac < (nx - 1)

            cos_g = ura * er + uca * ec
            cand_m = in_b & (cos_g >= 0.0)
            if not np.any(cand_m):
                continue
            sel = np.flatnonzero(cand_m)
            nb = active[sel] + d_idx
            dz = za[sel] - z_flat[nb]
            down = dz > 0.0
            if np.any(down):
                sel_d = sel[down]
                tan_s = dz[down] / dh
                np.maximum.at(max_down_tan, sel_d, tan_s)

        # Pass 2: Voellmy-Salm / PCM kinetic energy update across valid outgoing directions
        best_nb_list = []
        best_k_list = []
        best_ur_list = []
        best_uc_list = []

        for dr, dc, d_idx, dh, er, ec in nb_geom:
            in_b = np.ones(active.size, dtype=bool)
            if dr < 0:
                in_b &= ar > 0
            elif dr > 0:
                in_b &= ar < (ny - 1)
            if dc < 0:
                in_b &= ac > 0
            elif dc > 0:
                in_b &= ac < (nx - 1)

            cos_g = ura * er + uca * ec
            cand_m = in_b & (cos_g >= 0.0)
            if not np.any(cand_m):
                continue

            sel = np.flatnonzero(cand_m)
            nb = active[sel] + d_idx
            if dom_flat is not None:
                in_dom = dom_flat[nb]
                if not np.any(in_dom):
                    continue
                sel = sel[in_dom]
                nb = nb[in_dom]

            dz = za[sel] - z_flat[nb]
            cg = cos_g[sel]
            ka_s = ka[sel]
            tan_s = dz / dh

            # Downhill: terrain-channeled (within slope_share of steepest descent) or forward-inertial
            # Flat/uphill: strictly forward momentum only (prevents sideways contour creep / uphill climbing)
            down_ok = (dz > 0.0) & ((tan_s >= float(slope_share) * max_down_tan[sel]) | (cg >= float(inertia_min_cos)))
            flat_up_ok = (dz <= 0.0) & (cg >= float(uphill_min_cos)) & (ka_s >= np.float32(2.0 * k_stop))
            ok = down_ok | flat_up_ok
            if not np.any(ok):
                continue

            sel = sel[ok]
            nb = nb[ok]
            dz = dz[ok]
            cg = np.clip(cg[ok], 0.0, 1.0)
            ka_s = ka_s[ok]

            # Smooth cosine-squared turning penalty beyond 22.5 deg deadzone:
            # cos(gamma - pi/8) = cos(gamma)*cos(pi/8) + sin(gamma)*sin(pi/8)
            sin_g = np.sqrt(np.maximum(0.0, 1.0 - cg * cg))
            cos_eff = np.where(cg >= cos_deadzone, 1.0, cg * cos_deadzone + sin_g * sin_deadzone)
            k_in = ka_s * (cos_eff * cos_eff)

            # Exact Perla-Cheng-McClung / Voellmy-Salm integration over segment ds
            ds = np.sqrt(dh * dh + dz * dz)
            sin_t = dz / ds
            cos_t = dh / ds

            f_seg = np.float32(0.5) * (fa[sel] + f_flat[nb])
            f_eff = f_seg * phi_tree[sel]
            mu_eff = mu0 + dmu_f * f_eff
            xih_eff = xih0 / (np.float32(1.0) + c_f * f_eff)
            beta = two_g / xih_eff
            alpha_acc = g32 * (sin_t - mu_eff * cos_t)
            decay = np.exp(-beta * ds)
            k_next = k_in * decay + (alpha_acc / beta) * (np.float32(1.0) - decay)
            k_next = np.minimum(k_next, k_max32)

            # Keep transitions that remain above stopping velocity and strictly improve destination
            imp = (k_next >= k_stop32) & (k_next > k_state[nb] + tol32)
            if not np.any(imp):
                continue

            nb_i = nb[imp]
            kn_i = k_next[imp]
            sel_i = sel[imp]

            # Blend incoming momentum vector with step vector (higher weight on step when accelerating)
            w_mom = np.clip(np.sqrt(np.maximum(k_in[imp], 0.0)) / 20.0, 0.25, 0.70).astype(np.float32)
            nr = w_mom * ura[sel_i] + (np.float32(1.0) - w_mom) * er
            nc = w_mom * uca[sel_i] + (np.float32(1.0) - w_mom) * ec
            nrm = np.maximum(np.hypot(nr, nc), np.float32(1e-5))
            best_nb_list.append(nb_i)
            best_k_list.append(kn_i)
            best_ur_list.append(nr / nrm)
            best_uc_list.append(nc / nrm)

        if not best_nb_list:
            break

        all_nb = np.concatenate(best_nb_list)
        all_k = np.concatenate(best_k_list)
        all_ur = np.concatenate(best_ur_list)
        all_uc = np.concatenate(best_uc_list)

        # Atomic scatter-max across all candidate destination transitions
        np.maximum.at(k_state, all_nb, all_k)
        np.maximum.at(k_flow, all_nb, all_k)

        # Update velocity direction only for winning transitions matching the new maximum K
        winners = all_k >= (k_state[all_nb] - np.float32(1e-4))
        w_nb = all_nb[winners]
        ur[w_nb] = all_ur[winners]
        uc[w_nb] = all_uc[winners]

        active = np.unique(w_nb)

    v_flow = np.sqrt(np.maximum(0.0, 2.0 * k_flow)).reshape(ny, nx).astype(np.float32)
    return v_flow


def encode_voellmy_runout_score(
    v_bra2: np.ndarray,
    v_bra3: np.ndarray,
    v_bra4: np.ndarray,
    *,
    v_stop: float = 1.5,
) -> np.ndarray:
    """Encode 3 nested Voellmy-Salm regime speeds [m/s] into a smooth continuous score in [0..100].

    Mapping (strictly monotonic, safe for bilinear tile interpolation):
      - 0         : outside all physical Voellmy-Salm runout envelopes
      - 24 .. 44  : reached in BRA 4-5 (very large avalanches, mu=0.21)
      - 45 .. 69  : reached in BRA 3+  (large slabs, mu=0.28)
      - 70 .. 100 : reached in BRA 2+  (medium slabs, mu=0.36)
    """
    v2 = np.asarray(v_bra2, dtype=np.float32)
    v3 = np.asarray(v_bra3, dtype=np.float32)
    v4 = np.asarray(v_bra4, dtype=np.float32)

    score = np.zeros_like(v4, dtype=np.float32)
    m4 = v4 >= float(v_stop)
    m3 = v3 >= float(v_stop)
    m2 = v2 >= float(v_stop)

    if np.any(m4):
        score[m4] = SCORE_THRESH_BRA4 + 20.0 * np.clip((v4[m4] - float(v_stop)) / 28.5, 0.0, 1.0)
    if np.any(m3):
        score[m3] = SCORE_THRESH_BRA3 + 24.0 * np.clip((v3[m3] - float(v_stop)) / 23.5, 0.0, 1.0)
    if np.any(m2):
        score[m2] = SCORE_THRESH_BRA2 + 30.0 * np.clip((v2[m2] - float(v_stop)) / 18.5, 0.0, 1.0)

    return score


def compute_voellmy_runout_grid(
    z: np.ndarray,
    slope_deg: np.ndarray,
    aspect_deg: np.ndarray,
    forest_frac: np.ndarray,
    step_y_m: float,
    step_x_m: float,
    *,
    sl_max_deg: Optional[np.ndarray] = None,
    domain_mask: Optional[np.ndarray] = None,
    start_slope_min_deg: float = 31.0,
    start_slope_max_deg: float = 65.0,
    start_elev_min_m: float = 1000.0,
    start_forest_max: float = 0.55,
    filter_isolated_pixels: bool = True,
    return_details: bool = False,
) -> np.ndarray | Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Compute physical 3-regime 2D Voellmy-Salm avalanche runout score [0..100] on a DEM grid."""
    rel = build_release_mask(
        z=z,
        slope_deg=slope_deg,
        forest_frac=forest_frac,
        sl_max_deg=sl_max_deg,
        domain_mask=domain_mask,
        start_slope_min_deg=start_slope_min_deg,
        start_slope_max_deg=start_slope_max_deg,
        start_elev_min_m=start_elev_min_m,
        start_forest_max=start_forest_max,
        filter_isolated_pixels=filter_isolated_pixels,
    )
    v2 = propagate_voellmy_regime(
        z, aspect_deg, forest_frac, rel, step_y_m, step_x_m, REGIME_BRA2, domain_mask=domain_mask
    )
    v3 = propagate_voellmy_regime(
        z, aspect_deg, forest_frac, rel, step_y_m, step_x_m, REGIME_BRA3, domain_mask=domain_mask
    )
    v4 = propagate_voellmy_regime(
        z, aspect_deg, forest_frac, rel, step_y_m, step_x_m, REGIME_BRA4, domain_mask=domain_mask
    )
    score = encode_voellmy_runout_score(v2, v3, v4)
    if return_details:
        return score, {"release_mask": rel, "v_bra2": v2, "v_bra3": v3, "v_bra4": v4}
    return score


def _pool_velocity_to_target(v_hi: np.ndarray, out_ny: int, out_nx: int) -> np.ndarray:
    """Pool a higher-resolution velocity field onto `(out_ny, out_nx)` preserving narrow couloirs.

    Blends local 2x2 neighborhood mean and max (50/50) around each target cell center so narrow
    60 m avalanche couloirs remain visible on ~143 m grids without bleeding into safe flat valleys.
    """
    from scipy.ndimage import maximum_filter, uniform_filter

    hi_ny, hi_nx = v_hi.shape
    v_smooth = 0.5 * uniform_filter(v_hi, size=2, mode="nearest") + 0.5 * maximum_filter(v_hi, size=2, mode="nearest")
    rc = np.clip(((np.arange(out_ny) + 0.5) * hi_ny / out_ny).astype(int), 0, hi_ny - 1)
    cc = np.clip(((np.arange(out_nx) + 0.5) * hi_nx / out_nx).astype(int), 0, hi_nx - 1)
    return v_smooth[np.ix_(rc, cc)].astype(np.float32)


def compute_voellmy_runout_from_cop30(
    z30: np.ndarray,
    dy30_m: float,
    dx30_m: float,
    out_ny: int,
    out_nx: int,
    forest_target: np.ndarray,
    massif_idx_target: np.ndarray,
    *,
    pool_30m: int = 2,
    start_slope_min_deg: float = 34.0,
) -> np.ndarray:
    """Run 3-regime 2D Voellmy-Salm propagation at ~60 m (`2x2` Copernicus DEM) and pool to target grid.

    Returns a float32 score grid of shape ``(out_ny, out_nx)`` in ``[0, 100]`` with thresholds:
      - BRA 4-5 : >= 24
      - BRA 3   : >= 45
      - BRA 2   : >= 70
    """
    from scipy.ndimage import binary_dilation

    p = max(1, int(pool_30m))
    ny_hi = z30.shape[0] // p
    nx_hi = z30.shape[1] // p
    z_hi = z30[: ny_hi * p, : nx_hi * p].reshape(ny_hi, p, nx_hi, p).mean(axis=(1, 3)).astype(np.float32)
    dy_hi = float(dy30_m) * p
    dx_hi = float(dx30_m) * p

    dz_dr, dz_dc = np.gradient(z_hi.astype(np.float64), dy_hi, dx_hi)
    zx, zy = dz_dc, -dz_dr
    sl_hi = np.degrees(np.arctan(np.hypot(zx, zy))).astype(np.float32)
    asp_hi = ((np.degrees(np.arctan2(-zx, -zy)) + 360.0) % 360.0).astype(np.float32)

    # Preserve sub-grid 30 m steepness for narrow couloir release zones
    dz30_dr, dz30_dc = np.gradient(z30.astype(np.float64), float(dy30_m), float(dx30_m))
    sl30 = np.degrees(np.arctan(np.hypot(dz30_dc, -dz30_dr))).astype(np.float32)
    sl_max_hi = sl30[: ny_hi * p, : nx_hi * p].reshape(ny_hi, p, nx_hi, p).max(axis=(1, 3))

    ry = np.clip((np.arange(ny_hi) * out_ny) // ny_hi, 0, out_ny - 1)
    cx = np.clip((np.arange(nx_hi) * out_nx) // nx_hi, 0, out_nx - 1)
    forest_hi = np.asarray(forest_target, dtype=np.float32)[np.ix_(ry, cx)]

    # Simulate only inside French massifs plus a ~2.5 km border buffer
    dom_target = binary_dilation(np.asarray(massif_idx_target) < 255, iterations=18)
    dom_hi = dom_target[np.ix_(ry, cx)]

    _, det = compute_voellmy_runout_grid(
        z=z_hi,
        slope_deg=sl_hi,
        aspect_deg=asp_hi,
        forest_frac=forest_hi,
        step_y_m=dy_hi,
        step_x_m=dx_hi,
        sl_max_deg=sl_max_hi,
        domain_mask=dom_hi,
        start_slope_min_deg=start_slope_min_deg,
        return_details=True,
    )

    v2_out = _pool_velocity_to_target(det["v_bra2"], out_ny, out_nx)
    v3_out = _pool_velocity_to_target(det["v_bra3"], out_ny, out_nx)
    v4_out = _pool_velocity_to_target(det["v_bra4"], out_ny, out_nx)
    return encode_voellmy_runout_score(v2_out, v3_out, v4_out)

