"""Stochastic spatial thin-spot integration via exact 1D Gauss-Hermite quadrature.

Models local slope-scale slab thickness variability around the 1D snowpack column:
    D_local = m * D_1D,   log(m) ~ Normal(mu(u, W), sigma(u, W)^2)
where u encodes DEM terrain features (slope, curvature, wind shelter Sx, roughness)
and W encodes recent wind transport.

Key physical insight (Danger 1-3 persistent slabs):
- Skier failure *initiation* is integrated over local thin spots m < 1:
      E_m [ P_init(psi, m * D_k) ]
- Dynamic crack *propagation* into the surrounding slope uses ambient slab stiffness (m = 1):
      P_prop(psi, D_k)
- All candidate weak layers k in the snowpack are aggregated via mesh-invariant
  thickness-weighted Boltzmann smooth-max pooling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nivodiff.data.snowpack_io import SnowProfileBatch
from nivodiff.physics.anticrack import compute_critical_crack_length
from nivodiff.physics.constitutive import ConstitutiveOutputs
from nivodiff.physics.slab_mechanics import compute_layered_slab_mechanics


@dataclass
class ThinSpotTriggerOutputs:
    """Physically interpretable slope-scale triggering outputs."""

    p_slab: torch.Tensor  # [B] total dry-slab release probability
    p_skier_slab: torch.Tensor  # [B] skier-triggered slab probability
    p_natural_slab: torch.Tensor  # [B] spontaneous natural release probability
    p_init_layer: torch.Tensor  # [B, N] thin-spot-integrated initiation prob per layer
    p_init_mean_depth: torch.Tensor  # [B, N] initiation prob at mean depth (m=1) per layer
    p_prop_layer: torch.Tensor  # [B, N] propagation propensity per layer
    p_trigger_layer: torch.Tensor  # [B, N] combined trigger prob per layer
    skier_stability_mean: torch.Tensor  # [B, N] S_sk at m=1
    critical_crack_length: torch.Tensor  # [B, N] a_c at m=1 (m)
    dominant_layer_idx: torch.Tensor  # [B] index of most critical weak layer
    thin_spot_sigma: torch.Tensor  # [B] spatial log-thickness std dev sigma_m


class ThinSpotIntegrator(nn.Module):
    """Differentiable Gauss-Hermite spatial thin-spot integrator and mesh-invariant layer aggregator."""

    def __init__(
        self,
        terrain_dim: int = 0,
        n_quadrature: int = 9,
        base_sigma: float = 0.25,
        learn_terrain_variability: bool = True,
        use_ski_penetration: bool = False,
        use_depth_window: bool = False,
        learn_cohesion_gate: bool = False,
        gamma_thin_init: float = 0.65,
    ) -> None:
        super().__init__()
        self.terrain_dim = terrain_dim
        self.n_quadrature = n_quadrature
        self.learn_terrain_variability = learn_terrain_variability and terrain_dim > 0
        self.use_ski_penetration = use_ski_penetration
        self.use_depth_window = use_depth_window
        self.learn_cohesion_gate = learn_cohesion_gate

        # Precompute Gauss-Hermite nodes x_q and normalized weights w_q for Z ~ N(0, 1):
        #   E[g(Z)] = sum_q w_q * g(sqrt(2) * x_q),  w_q = weight_GH / sqrt(pi)
        nodes, weights = np.polynomial.hermite.hermgauss(n_quadrature)
        z_nodes = torch.tensor(np.sqrt(2.0) * nodes, dtype=torch.float32)
        z_weights = torch.tensor(weights / np.sqrt(np.pi), dtype=torch.float32)
        self.register_buffer("z_nodes", z_nodes)  # [Q]
        self.register_buffer("z_weights", z_weights)  # [Q]

        # Learnable calibration scalars for smooth physical transition thresholds
        self.alpha_init = nn.Parameter(torch.tensor(3.5))
        self.c_init = nn.Parameter(torch.tensor(0.10))
        self.alpha_prop = nn.Parameter(torch.tensor(3.2))
        self.log_ac_crit = nn.Parameter(torch.tensor(float(np.log(0.38))))
        self.alpha_nat = nn.Parameter(torch.tensor(4.5))
        self.c_nat = nn.Parameter(torch.tensor(0.0))

        # Sharpness of mesh-invariant thickness-weighted logit Boltzmann smooth-max pooling
        self.beta_pool = nn.Parameter(torch.tensor(4.0))

        # Base log-thickness spatial variability sigma (e.g., 0.25 -> ~25% slab depth CV)
        self.base_log_sigma = nn.Parameter(torch.tensor(float(np.log(base_sigma))))
        # Overburden-sintering spatial coupling exponent gamma_thin (set 0 when overburden sintering
        # is already active in constitutive.py to avoid double-counting).
        self.gamma_thin = nn.Parameter(torch.tensor(float(gamma_thin_init)))

        if self.learn_cohesion_gate:
            self.log_min_cohesive_e = nn.Parameter(torch.tensor(float(np.log(4.5e5))))
            self.cohesion_sharpness = nn.Parameter(torch.tensor(1.5))
        else:
            self.log_min_cohesive_e = None
            self.cohesion_sharpness = None

        if self.learn_terrain_variability:
            self.terrain_net = nn.Sequential(
                nn.Linear(terrain_dim, 16),
                nn.SiLU(),
                nn.Linear(16, 2),  # outputs [mu_m, delta_log_sigma]
            )
            nn.init.zeros_(self.terrain_net[-1].weight)
            nn.init.zeros_(self.terrain_net[-1].bias)
        else:
            self.terrain_net = None

    @staticmethod
    def _pool_layer_probs(
        p_layer: torch.Tensor,
        thickness: torch.Tensor,
        valid_mask: torch.Tensor,
        beta_pool: torch.Tensor,
    ) -> torch.Tensor:
        """Mesh-invariant thickness-weighted Boltzmann smooth-max pooling over weak layers.

        Splitting any physical layer of thickness h_k into M identical sublayers of thickness h_k/M
        preserves sum_j (h_k/M) exp(beta * logit(p_k)) = h_k exp(beta * logit(p_k)) identically,
        eliminating numerical Noisy-OR inflation with deep snowpacks or fine finite-element meshes.
        """
        eps = 1.0e-6
        p_safe = torch.clamp(p_layer, min=eps, max=1.0 - eps)
        logit_p = torch.log(p_safe) - torch.log(1.0 - p_safe)
        log_h = torch.log(torch.clamp(thickness, min=1.0e-4))
        score = beta_pool * logit_p + log_h
        score = score.masked_fill(~valid_mask, -1.0e9)
        weights = F.softmax(score, dim=-1)
        has_valid = valid_mask.any(dim=-1)
        pooled = torch.sum(weights * p_layer, dim=-1)
        return torch.where(has_valid, pooled, torch.zeros_like(pooled))

    def _variability_params(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        terrain_features: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        base_sig = torch.exp(torch.clamp(self.base_log_sigma, min=-3.0, max=-0.2))
        if self.terrain_net is not None and terrain_features is not None:
            out = self.terrain_net(terrain_features)
            mu = 0.35 * torch.tanh(out[:, 0])  # bounded mean wind-loading shift
            sigma = torch.clamp(base_sig * torch.exp(0.6 * torch.tanh(out[:, 1])), min=0.03, max=0.75)
            return mu, sigma
        mu = torch.zeros(batch_size, device=device, dtype=dtype)
        sigma = base_sig.expand(batch_size).to(device=device, dtype=dtype)
        return mu, sigma

    def forward(
        self,
        batch: SnowProfileBatch,
        constit: ConstitutiveOutputs,
        slope_deg: torch.Tensor,  # [B] degrees
        terrain_features: Optional[torch.Tensor] = None,  # [B, terrain_dim]
        override_sigma: Optional[torch.Tensor | float] = None,
    ) -> ThinSpotTriggerOutputs:
        bsz, n_layers = batch.thickness.shape
        device, dtype = batch.thickness.device, batch.thickness.dtype

        # 1. Ambient (mean-depth, m=1) slab mechanics & anticrack propagation
        slab_ambient = compute_layered_slab_mechanics(
            thickness=batch.thickness,
            density=batch.density,
            elastic_modulus=constit.elastic_modulus,
            shear_strength=constit.shear_strength,
            mask=batch.mask,
            slope_deg=slope_deg,
            thickness_scale=1.0,
            use_ski_penetration=self.use_ski_penetration,
            use_depth_window=self.use_depth_window,
        )
        if self.log_min_cohesive_e is not None and self.cohesion_sharpness is not None:
            min_e: float | torch.Tensor = torch.exp(torch.clamp(self.log_min_cohesive_e, min=8.0, max=17.0))
            c_sharp: float | torch.Tensor = torch.clamp(self.cohesion_sharpness, min=0.1, max=6.0)
        else:
            min_e = 4.5e5
            c_sharp = 2.0
        anticrack = compute_critical_crack_length(
            slab=slab_ambient,
            shear_strength=constit.shear_strength,
            wl_compliance=constit.wl_compliance,
            min_cohesive_modulus=min_e,
            cohesion_sharpness=c_sharp,
        )

        alpha_init = torch.clamp(self.alpha_init, min=0.5, max=12.0)
        alpha_prop = torch.clamp(self.alpha_prop, min=0.5, max=12.0)
        alpha_nat = torch.clamp(self.alpha_nat, min=0.5, max=12.0)

        # Ambient initiation (m=1) for diagnostics
        log_ssk_ambient = torch.log(torch.clamp(slab_ambient.skier_stability, min=1.0e-4))
        p_init_ambient = torch.sigmoid(-alpha_init * (log_ssk_ambient - self.c_init))

        # Propagation propensity in the ambient slab: low a_c AND cohesive slab
        log_ac = torch.log(torch.clamp(anticrack.critical_crack_length, min=1.0e-3))
        p_prop = torch.sigmoid(-alpha_prop * (log_ac - self.log_ac_crit)) * anticrack.slab_cohesion_gate

        # Natural spontaneous release probability (dominant on Danger 4 heavy loading cycles)
        log_snat = torch.log(torch.clamp(slab_ambient.natural_stability, min=1.0e-4))
        p_nat_init = torch.sigmoid(-alpha_nat * (log_snat - self.c_nat))
        p_nat_layer = p_nat_init * p_prop

        # 2. Spatial thin-spot quadrature for skier initiation: E_m[P_init(psi, m * D_k)]
        mu, sigma = self._variability_params(bsz, device, dtype, terrain_features)
        if override_sigma is not None:
            if isinstance(override_sigma, (int, float)):
                sigma = torch.full((bsz,), float(override_sigma), device=device, dtype=dtype)
            else:
                sigma = override_sigma.to(device=device, dtype=dtype)

        # Quadrature thickness multipliers m_{b,q} = exp(mu_b + sigma_b * z_q)  -> [B, Q]
        z_nodes = self.z_nodes.to(device=device, dtype=dtype)
        z_weights = self.z_weights.to(device=device, dtype=dtype)
        m_nodes = torch.exp(mu.unsqueeze(-1) + sigma.unsqueeze(-1) * z_nodes.unsqueeze(0))
        m_nodes = torch.clamp(m_nodes, min=0.15, max=3.5)

        gamma_thin = torch.clamp(self.gamma_thin, min=0.0, max=1.5)
        tau_q = constit.shear_strength.unsqueeze(1) * torch.pow(m_nodes.unsqueeze(-1), gamma_thin)

        q_pts = self.n_quadrature
        # Broadcast profiles from [B, N] -> [B, Q, N]
        slab_q = compute_layered_slab_mechanics(
            thickness=batch.thickness.unsqueeze(1).expand(bsz, q_pts, n_layers),
            density=batch.density.unsqueeze(1).expand(bsz, q_pts, n_layers),
            elastic_modulus=constit.elastic_modulus.unsqueeze(1).expand(bsz, q_pts, n_layers),
            shear_strength=tau_q,
            mask=batch.mask.unsqueeze(1).expand(bsz, q_pts, n_layers),
            slope_deg=slope_deg.unsqueeze(1).expand(bsz, q_pts),
            thickness_scale=m_nodes.unsqueeze(-1),  # [B, Q, 1]
            use_ski_penetration=self.use_ski_penetration,
        )

        log_ssk_q = torch.log(torch.clamp(slab_q.skier_stability, min=1.0e-4))
        p_init_q = torch.sigmoid(-alpha_init * (log_ssk_q - self.c_init))  # [B, Q, N]
        # Exact Gauss-Hermite expectation over Q nodes
        p_init_thin = torch.einsum("q,bqn->bn", z_weights, p_init_q)

        # Mask out invalid layers (surface layer k=0 or padded entries)
        valid_mask = slab_ambient.valid_weak_layer
        valid_f = valid_mask.to(dtype)
        p_init_thin = p_init_thin * valid_f
        p_init_ambient = p_init_ambient * valid_f
        p_prop = p_prop * valid_f
        p_nat_layer = p_nat_layer * valid_f

        # Skier-triggered slab probability per weak layer: Initiation(thin spots) * Propagation(ambient)
        p_skier_layer = p_init_thin * p_prop

        # Combined trigger per layer (skier OR natural)
        p_trigger_layer = 1.0 - (1.0 - p_skier_layer) * (1.0 - p_nat_layer)

        # Mesh-invariant thickness-weighted logit Boltzmann smooth-max across candidate weak layers
        beta_pool = torch.clamp(self.beta_pool, min=1.5, max=12.0)
        p_skier_slab = self._pool_layer_probs(p_skier_layer, batch.thickness, valid_mask, beta_pool)
        p_natural_slab = self._pool_layer_probs(p_nat_layer, batch.thickness, valid_mask, beta_pool)
        p_slab = self._pool_layer_probs(p_trigger_layer, batch.thickness, valid_mask, beta_pool)

        masked_trig = p_trigger_layer.masked_fill(~valid_mask, -1.0)
        dominant_layer_idx = torch.where(
            valid_mask.any(dim=-1),
            torch.argmax(masked_trig, dim=-1),
            torch.zeros(bsz, dtype=torch.long, device=device),
        )

        return ThinSpotTriggerOutputs(
            p_slab=p_slab,
            p_skier_slab=p_skier_slab,
            p_natural_slab=p_natural_slab,
            p_init_layer=p_init_thin,
            p_init_mean_depth=p_init_ambient,
            p_prop_layer=p_prop,
            p_trigger_layer=p_trigger_layer,
            skier_stability_mean=slab_ambient.skier_stability,
            critical_crack_length=anticrack.critical_crack_length,
            dominant_layer_idx=dominant_layer_idx,
            thin_spot_sigma=sigma,
        )
