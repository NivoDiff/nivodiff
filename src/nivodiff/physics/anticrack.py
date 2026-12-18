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
    min_cohesive_modulus: float | torch.Tensor = 4.5e5,  # Pa (~140 kg/m^3 cohesive threshold)
    cohesion_sharpness: float | torch.Tensor = 2.0,
) -> AnticrackOutputs:
    """Compute Gaume et al. (2017) closed-form critical crack length a_c and cohesion gate."""
    # Characteristic elastic length Lambda = sqrt(E'_eff * D_sl * (D_wl / G_wl))
    lam_sq = torch.clamp(slab.plane_strain_modulus * slab.slab_depth * wl_compliance, min=1.0e-8)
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

    # Physical slab-cohesion gate: soft uncohesive powder fractures locally
    # (sluffing / en-bloc arrest) instead of transmitting a sustained slab anticrack.
    log_e = torch.log(torch.clamp(slab.effective_modulus, min=1.0e3))
    log_e_min = (
        torch.log(torch.clamp(min_cohesive_modulus, min=1.0e3))
        if isinstance(min_cohesive_modulus, torch.Tensor)
        else float(torch.log(torch.tensor(float(min_cohesive_modulus))).item())
    )
    slab_cohesion_gate = torch.sigmoid(cohesion_sharpness * (log_e - log_e_min))

    return AnticrackOutputs(
        elastic_length_lambda=lam,
        critical_crack_length=a_c,
        slab_cohesion_gate=slab_cohesion_gate,
    )


def compute_weac_mixed_mode_features(
    profiles: list,
    slopes_deg,
):
    """Compute 3 closed-form Timoshenko / Winkler mixed-mode anticrack & tensile-arrest features.

    Based on Rosendahl & Weißgraeber (2020, TC 14:115, 131), Richter et al. (2019),
    and Sigrist (2006). Returns an ``(N, 3)`` float32 array with columns:
      0. ``log1p(G_tot)``: mixed-mode crack-tip energy release rate proxy [J m^-2]
      1. ``log1p(eta_tim)``: Timoshenko transverse-shear-to-bending deflection ratio
      2. ``log(tens_margin)``: Sigrist (2006) slab tensile strength / bending stress ratio
    """
    import numpy as np
    from nivodiff.physics.constitutive import GRAVITY, RHO_ICE

    n = len(profiles)
    out = np.full((n, 3), np.nan, dtype=np.float32)
    kappa = 5.0 / 6.0
    nu = 0.25

    for i, prof in enumerate(profiles):
        if prof is None:
            continue
        h = prof.thickness.astype(np.float64)
        rho = prof.density.astype(np.float64)
        gs = np.clip(prof.grain_size.astype(np.float64), 1e-4, 2e-2)
        if len(h) < 2:
            continue

        z_bot = np.cumsum(h)
        z_top = z_bot - h
        w30 = np.clip(np.minimum(z_bot, 0.30) - np.minimum(z_top, 0.30), 0.0, 0.30)
        rho_30 = float(np.sum(w30 * rho) / max(np.sum(w30), 1e-3)) if np.sum(w30) > 1e-3 else float(rho[0])
        pk = float(np.clip(34.6 / max(rho_30, 50.0), 0.02, 0.50))

        slab_d = np.maximum(z_top, 1e-3)
        slab_mass = np.cumsum(rho * h) - rho * h
        rho_sl = slab_mass / slab_d

        e_layer = 5.07e9 * (np.clip(rho / RHO_ICE, 0.04, 1.0) ** 5.13)
        e_sl = 5.07e9 * (np.clip(rho_sl / RHO_ICE, 0.04, 1.0) ** 5.13)
        g_sl = e_sl / (2.0 * (1.0 + nu))

        z_mid = z_top + 0.5 * h
        eh = e_layer * h
        s_eh = np.cumsum(eh) - eh
        s_ehz = np.cumsum(eh * z_mid) - eh * z_mid
        s_ehz2 = np.cumsum(eh * z_mid * z_mid) - eh * z_mid * z_mid
        s_eh3 = np.cumsum(e_layer * (h ** 3)) - e_layer * (h ** 3)
        z0 = s_ehz / np.maximum(s_eh, 1e-6)
        d11 = np.maximum(s_eh3 / 12.0 + np.maximum(s_ehz2 - s_eh * z0 * z0, 0.0), 1e-6)

        arg = np.clip((rho / RHO_ICE) * (gs / 1.25e-3), 0.01, 5.0)
        f_wl = 4.66e-9 * (arg ** -2.12)
        k_t = 1.0 / np.maximum(f_wl, 1e-12)
        k_n = k_t * 2.0 * (1.0 + nu)

        l_b = np.power(np.maximum(4.0 * d11 / k_n, 1e-12), 0.25)
        l_s = np.sqrt(np.maximum(s_eh / k_t, 1e-12))
        eta_tim = d11 / np.maximum(kappa * g_sl * slab_d * l_b * l_b, 1e-6)

        psi = np.deg2rad(np.clip(float(slopes_deg[i]), 0.0, 65.0))
        q_n = slab_mass * GRAVITY * np.cos(psi)
        q_t = slab_mass * GRAVITY * np.sin(psi)

        a_ref = np.clip(l_b, 0.05, 1.5)
        sig_tip = q_n * (1.0 + 0.5 * (a_ref / np.maximum(l_b, 0.02)) ** 2) * np.sqrt(1.0 + eta_tim)
        tau_tip = q_t * (1.0 + a_ref / np.maximum(l_s, 0.02))
        g_tot = np.maximum(0.5 * (sig_tip ** 2) / k_n + 0.5 * (tau_tip ** 2) / k_t, 1e-9)

        sigma_t = 2.4e5 * (np.clip(rho_sl / RHO_ICE, 0.04, 1.0) ** 2.44)
        sigma_bend = 3.0 * q_n * (a_ref ** 2) / np.maximum(slab_d ** 2, 1e-4)
        tens_margin = sigma_t / np.maximum(sigma_bend, 1.0)

        valid = (np.arange(len(h)) >= 1) & (slab_d >= max(0.05, pk)) & (slab_d <= pk + 1.05)
        if not np.any(valid):
            valid = (np.arange(len(h)) >= 1) & (slab_d > 0.02)
            if not np.any(valid):
                continue

        k_star = int(np.argmax(np.where(valid, g_tot, -1.0)))
        out[i] = [
            float(np.log1p(g_tot[k_star])),
            float(np.log1p(eta_tim[k_star])),
            float(np.log(max(tens_margin[k_star], 1e-3))),
        ]
    return out
