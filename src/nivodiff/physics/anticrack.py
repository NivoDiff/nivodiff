"""Anticrack critical crack length (Gaume et al., 2017; Richter et al., 2019) in PyTorch.

Computes:
1. Characteristic elastic length scale Lambda_k = sqrt(E'_eff,k * D_k * C_wl,k)
   where C_wl,k = D_wl,eff / G_wl is the weak-layer elastic compliance.
2. Closed-form sloped critical crack length a_c,k (Gaume et al., 2017, Eq. 9):
       a_c = Lambda * [ -tau_g / sigma_n + sqrt( (tau_g / sigma_n)^2 + 2 * (tau_p - tau_g) / sigma_n ) ]
   using a smooth softplus on (tau_p - tau_g) to guarantee finite gradients when tau_g >= tau_p
   (natural release regime where a_c -> 0).
3. Slab cohesion propagation gate reflecting that uncohesive low-density new snow (very low E_eff)
   cannot sustain elastic bending / anticrack propagation across a slope.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from nivodiff.physics.slab_mechanics import SlabMechanicsOutputs


@dataclass
class AnticrackOutputs:
    """Crack propagation physics diagnostics per candidate weak layer k."""

    elastic_length_lambda: torch.Tensor  # [..., N] m
    critical_crack_length: torch.Tensor  # [..., N] m (a_c,k)
    slab_cohesion_gate: torch.Tensor  # [..., N] in (0, 1)


def compute_critical_crack_length(
    slab: SlabMechanicsOutputs,
    shear_strength: torch.Tensor,  # [..., N] Pa
    wl_compliance: torch.Tensor,  # [..., N] m Pa^-1  (= D_wl / G_wl)
    min_cohesive_modulus: float = 4.5e5,  # Pa (~140 kg/m^3 cohesive threshold)
    cohesion_sharpness: float = 2.0,
) -> AnticrackOutputs:
    """Compute Gaume et al. (2017) closed-form critical crack length a_c and cohesion gate."""
    # Characteristic elastic length Lambda = sqrt(E'_eff * D_sl * (D_wl / G_wl))
    lam_sq = torch.clamp(slab.plane_strain_modulus * slab.slab_depth * wl_compliance, min=1.0e-6)
    lam = torch.sqrt(lam_sq)

    sigma_n = torch.clamp(slab.normal_stress, min=10.0)
    tau_g = slab.shear_stress_slab

    # Smooth non-negative reserve shear strength (tau_p - tau_g)+
    # Beta=0.05 Pa^-1 gives smooth transition within ~20 Pa of natural failure
    reserve_shear = F.softplus(shear_strength - tau_g, beta=0.05)

    slope_ratio = tau_g / sigma_n
    radicand = slope_ratio.pow(2) + 2.0 * reserve_shear / sigma_n
    a_c = lam * (-slope_ratio + torch.sqrt(torch.clamp(radicand, min=1.0e-12)))
    a_c = torch.clamp(a_c, min=1.0e-3, max=10.0)

    # Physical slab-cohesion gate: soft uncohesive powder (E_eff << 0.5 MPa) fractures locally
    # (sluffing / en-bloc arrest) instead of transmitting a sustained slab anticrack.
    log_e_ratio = torch.log(torch.clamp(slab.effective_modulus, min=1.0e3) / min_cohesive_modulus)
    slab_cohesion_gate = torch.sigmoid(cohesion_sharpness * log_e_ratio)

    return AnticrackOutputs(
        elastic_length_lambda=lam,
        critical_crack_length=a_c,
        slab_cohesion_gate=slab_cohesion_gate,
    )
