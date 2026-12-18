"""Layered slab mechanics: composite-beam bending stiffness, slab bridging, and skier stress.

Implements:
- Exact composite-beam flexural rigidity B_k and equivalent homogeneous elastic modulus E_eff,k
  for an arbitrary N-layer slab above candidate weak layer k (Monti et al., 2016).
- Föhn (1987) Boussinesq skier line-load shear stress with stiffness-based slab bridging.
- Differentiable skier stability index S_sk and natural stability index S_nat.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from nivodiff.physics.constitutive import GRAVITY, POISSON_SLAB

# Standard Föhn (1987) / Jamieson & Johnston (1998) skier line-load parameters:
# 80 kg skier + gear (~800 N) distributed along ~1.6 m ski contact -> 500 N m^-1
SKIER_LINE_LOAD = 500.0  # N m^-1
# Reference elastic modulus for bridging normalization (~235 kg m^-3 medium cohesive slab)
E_BRIDGE_REF = 5.0e6  # Pa


@dataclass
class SlabMechanicsOutputs:
    """Slab mechanical state evaluated for every candidate weak layer k in [0, N-1]."""

    slab_depth: torch.Tensor  # [..., N] m (D_k)
    slab_mass: torch.Tensor  # [..., N] kg m^-2 (M_k)
    slab_mean_density: torch.Tensor  # [..., N] kg m^-3
    flexural_rigidity: torch.Tensor  # [..., N] N m (B_k)
    effective_modulus: torch.Tensor  # [..., N] Pa (E_eff,k = 12 B_k / D_k^3)
    plane_strain_modulus: torch.Tensor  # [..., N] Pa (E'_eff,k)
    effective_bridging_depth: torch.Tensor  # [..., N] m (D_eff,k)
    normal_stress: torch.Tensor  # [..., N] Pa (sigma_n,k)
    shear_stress_slab: torch.Tensor  # [..., N] Pa (tau_g,k)
    shear_stress_skier: torch.Tensor  # [..., N] Pa (Delta tau_skier,k)
    skier_stability: torch.Tensor  # [..., N] dimensionless (S_sk,k)
    natural_stability: torch.Tensor  # [..., N] dimensionless (S_nat,k)
    valid_weak_layer: torch.Tensor  # [..., N] bool (True where k >= 1 and valid)


def fohn_angular_factor(slope_rad: torch.Tensor) -> torch.Tensor:
    """Maximum Boussinesq angular shear-stress factor along a weak layer on slope psi.

    From Föhn (1987):
        Delta tau(alpha) = (2 * R / (pi * D)) * cos(alpha) * sin^2(alpha) * sin(alpha + psi)
    We evaluate on a fine fixed angular grid alpha in (0, pi/2) to remain exact and
    smoothly differentiable w.r.t. slope_rad without numerical root-finding instability.
    """
    alphas = torch.linspace(0.05, 1.52, 64, device=slope_rad.device, dtype=slope_rad.dtype)
    # Broadcast slope_rad [..., 1] against alphas [64]
    psi = slope_rad.unsqueeze(-1)
    vals = torch.cos(alphas) * torch.sin(alphas).pow(2) * torch.sin(alphas + psi)
    # Smooth maximum (exact within <0.2% of analytical optimum)
    return torch.max(vals, dim=-1).values.clamp(min=1e-4)


def compute_ski_penetration_depth(
    thickness: torch.Tensor,  # [..., N] m (top-to-bottom)
    density: torch.Tensor,  # [..., N] kg m^-3
    mask: torch.Tensor,  # [..., N] bool
) -> torch.Tensor:
    """Ski penetration depth P_k = 34.6 / rho_30 [m] (Schweizer et al., 2006, CRST)."""
    dtype = thickness.dtype
    device = thickness.device
    h = thickness * mask.to(dtype)
    rho = density * mask.to(dtype)
    z_bot = torch.cumsum(h, dim=-1)
    z_top = z_bot - h
    cap = torch.tensor(0.30, device=device, dtype=dtype)
    w30 = torch.clamp(torch.minimum(z_bot, cap) - torch.minimum(z_top, cap), min=0.0)
    rho_30 = (w30 * rho).sum(dim=-1, keepdim=True) / torch.clamp(w30.sum(dim=-1, keepdim=True), min=1.0e-3)
    return torch.clamp(34.6 / torch.clamp(rho_30, min=50.0), min=0.02, max=0.50)


def compute_layered_slab_mechanics(
    thickness: torch.Tensor,  # [..., N] m
    density: torch.Tensor,  # [..., N] kg m^-3
    elastic_modulus: torch.Tensor,  # [..., N] Pa
    shear_strength: torch.Tensor,  # [..., N] Pa
    mask: torch.Tensor,  # [..., N] bool
    slope_deg: torch.Tensor,  # [...] degrees
    thickness_scale: torch.Tensor | float = 1.0,  # broadcastable to [..., 1] or [..., N]
    use_ski_penetration: bool = False,
    use_depth_window: bool = False,
) -> SlabMechanicsOutputs:
    """Compute layered slab mechanics for all candidate weak layers k simultaneously.

    Supports arbitrary leading batch/quadrature dimensions (e.g., [B, N] or [B, Q, N]).
    Layer index 0 is the snow surface; layers j < k form the overlying slab for weak layer k.
    """
    n_layers = thickness.shape[-1]
    dtype = thickness.dtype
    device = thickness.device
    mask_f = mask.to(dtype)

    # Apply spatial thickness perturbation factor m (for thin-spot quadrature) to slab layers
    h_scaled = thickness * thickness_scale * mask_f  # [..., N]
    rho = density * mask_f
    e_mod = elastic_modulus * mask_f

    # Strictly preceding prefix sum helper: out[..., k] = sum_{j < k} x[..., j]
    def _exclusive_cumsum(x: torch.Tensor) -> torch.Tensor:
        return torch.cumsum(x, dim=-1) - x

    # Depth of each layer's center from snow surface: z_bar[j] = sum_{l < j} h[l] + 0.5 * h[j]
    z_top = _exclusive_cumsum(h_scaled)
    z_mid = z_top + 0.5 * h_scaled  # [..., N]

    # Overlying slab depth D_k and mass M_k in O(N)
    slab_depth = z_top  # [..., N]
    slab_mass = _exclusive_cumsum(rho * h_scaled)  # [..., N]
    safe_depth = torch.clamp(slab_depth, min=1.0e-3)
    slab_mean_density = slab_mass / safe_depth

    pk = compute_ski_penetration_depth(h_scaled, density, mask) if (use_ski_penetration or use_depth_window) else None

    # Composite-beam neutral axis & exact flexural rigidity in O(N) via parallel-axis identity:
    #   sum_{j<k} E_j h_j (z_j - z0_k)^2 = sum_{j<k} E_j h_j z_j^2 - z0_k^2 * sum_{j<k} E_j h_j
    eh = e_mod * h_scaled  # [..., N]
    sum_eh = _exclusive_cumsum(eh)
    sum_ehz = _exclusive_cumsum(eh * z_mid)
    sum_ehz2 = _exclusive_cumsum(eh * z_mid.pow(2))
    sum_eh3 = _exclusive_cumsum(e_mod * h_scaled.pow(3))

    z0 = sum_ehz / torch.clamp(sum_eh, min=1.0e-6)  # [..., N]
    parallel_axis = torch.clamp(sum_ehz2 - sum_eh * z0.pow(2), min=0.0)
    flexural_rigidity = torch.clamp(sum_eh3 / 12.0 + parallel_axis, min=1.0e-6)  # [..., N]

    # Equivalent homogeneous elastic modulus matching bending stiffness (exact for uniform slab)
    effective_modulus = torch.clamp(12.0 * flexural_rigidity / safe_depth.pow(3), min=1.0e3)
    plane_strain_modulus = effective_modulus / (1.0 - POISSON_SLAB**2)

    # Slope stresses (normal & slope-parallel shear)
    psi = torch.deg2rad(torch.clamp(slope_deg, min=0.0, max=65.0))
    sin_psi = torch.sin(psi).unsqueeze(-1)
    cos_psi = torch.cos(psi).unsqueeze(-1)

    normal_stress = torch.clamp(slab_mass * GRAVITY * cos_psi, min=1.0)
    shear_stress_slab = slab_mass * GRAVITY * sin_psi

    # Monti et al. (2016) stiffness-adjusted slab bridging depth (with optional Schweizer 2006 P_k)
    bridge_raw = torch.pow(torch.clamp(effective_modulus / E_BRIDGE_REF, min=0.05, max=40.0), 1.0 / 3.0)
    if use_ski_penetration and pk is not None:
        bridge_factor = torch.clamp(bridge_raw, min=0.65, max=2.2)
        d_below_ski = torch.clamp(safe_depth - pk, min=0.05)
        effective_bridging_depth = torch.clamp(d_below_ski * bridge_factor, min=0.05)
    else:
        bridge_factor = torch.clamp(bridge_raw, min=0.55, max=2.8)
        effective_bridging_depth = torch.clamp(safe_depth * bridge_factor, min=0.05)

    # Föhn (1987) skier-induced shear stress at weak-layer depth
    ang_factor = fohn_angular_factor(psi).unsqueeze(-1)
    shear_stress_skier = (2.0 * SKIER_LINE_LOAD / torch.pi) * ang_factor / effective_bridging_depth

    # Stability indices
    skier_stability = shear_strength / torch.clamp(shear_stress_slab + shear_stress_skier, min=1.0)
    natural_stability = shear_strength / torch.clamp(shear_stress_slab, min=1.0)

    # Valid candidate weak layers
    layer_idx = torch.arange(n_layers, device=device)
    base_valid = mask & (layer_idx >= 1)
    if use_depth_window and pk is not None:
        win = base_valid & (slab_depth >= torch.clamp(pk, min=0.05)) & (slab_depth <= pk + 1.05)
        has_win = win.any(dim=-1, keepdim=True)
        valid_weak_layer = torch.where(has_win, win, base_valid & (slab_depth > 0.02))
    else:
        valid_weak_layer = base_valid & (slab_depth > 0.02)

    return SlabMechanicsOutputs(
        slab_depth=slab_depth,
        slab_mass=slab_mass,
        slab_mean_density=slab_mean_density,
        flexural_rigidity=flexural_rigidity,
        effective_modulus=effective_modulus,
        plane_strain_modulus=plane_strain_modulus,
        effective_bridging_depth=effective_bridging_depth,
        normal_stress=normal_stress,
        shear_stress_slab=shear_stress_slab,
        shear_stress_skier=shear_stress_skier,
        skier_stability=skier_stability,
        natural_stability=natural_stability,
        valid_weak_layer=valid_weak_layer,
    )
