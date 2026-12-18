"""End-to-end differentiable dry-snow slab fracture model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn

from nivodiff.data.snowpack_io import SnowProfileBatch
from nivodiff.physics.constitutive import ConstitutiveOutputs, SnowConstitutiveModel
from nivodiff.physics.thin_spots import ThinSpotIntegrator, ThinSpotTriggerOutputs
from nivodiff.physics.wind_slab import DifferentiableWindSlab, WindSlabOutputs


@dataclass
class FracturePrediction:
    """Full differentiable forward output combining mechanical diagnostics and risk scores."""

    wind_slab: WindSlabOutputs
    constitutive: ConstitutiveOutputs
    trigger: ThinSpotTriggerOutputs

    @property
    def prob(self) -> torch.Tensor:
        return self.trigger.p_slab


class DiffFractureSlabModel(nn.Module):
    """Hybrid differentiable physics-ML model for dry-snow slab avalanche triggering.

    Architecture:
      1. ``DifferentiableWindSlab``: Surface wind-packing densification and lee-slope slab
         loading driven by recent snowfall & wind transport (exact identity if omitted).
      2. ``SnowConstitutiveModel``: Known lab snow mechanics (Scapozza E0, Jamieson-Johnston tau_p0
         with overburden pressure sintering, Richter compliance C_wl0) multiplied by
         zero-initialized, L2-regularized neural residuals.
      3. ``ThinSpotIntegrator``: Layered composite-beam slab bridging (Monti 2016) + Föhn skier
         stress + Gaume (2017) critical crack length a_c + 1D Gauss-Hermite thin-spot quadrature
         + mesh-invariant thickness-weighted Boltzmann smooth-max across weak layers.

    Set ``learnable_constitutive=False`` for the pure analytical fracture-mechanics baseline (B3).
    """

    def __init__(
        self,
        terrain_dim: int = 0,
        n_quadrature: int = 9,
        base_sigma: float = 0.25,
        learnable_constitutive: bool = True,
        learn_terrain_variability: bool = True,
        use_wind_slab: bool = True,
        use_overburden_sintering: bool = True,
        use_richter_fwl: bool = True,
        use_ski_penetration: bool = False,
        use_depth_window: bool = False,
        learn_cohesion_gate: bool = False,
        hidden_dim: int = 32,
        max_abs_log_delta: float = 1.5,
    ) -> None:
        super().__init__()
        self.use_wind_slab = use_wind_slab
        self.wind_slab = DifferentiableWindSlab(
            wind_context_dim=terrain_dim,
            learnable=learnable_constitutive,
        )
        self.constitutive = SnowConstitutiveModel(
            learnable=learnable_constitutive,
            hidden_dim=hidden_dim,
            max_abs_log_delta=max_abs_log_delta,
            use_overburden_sintering=use_overburden_sintering,
            use_richter_fwl=use_richter_fwl,
        )
        self.integrator = ThinSpotIntegrator(
            terrain_dim=terrain_dim,
            n_quadrature=n_quadrature,
            base_sigma=base_sigma,
            learn_terrain_variability=learn_terrain_variability,
            use_ski_penetration=use_ski_penetration,
            use_depth_window=use_depth_window,
            learn_cohesion_gate=learn_cohesion_gate,
            gamma_thin_init=0.0 if use_overburden_sintering else 0.65,
        )

    def forward(
        self,
        batch: SnowProfileBatch,
        slope_deg: torch.Tensor,
        terrain_features: Optional[torch.Tensor] = None,
        wind_drift_raw: Optional[torch.Tensor] = None,
        lee_alignment: Optional[torch.Tensor] = None,
        winstral_sx_deg: Optional[torch.Tensor] = None,
        snow72_raw: Optional[torch.Tensor] = None,
        override_sigma: Optional[torch.Tensor | float] = None,
    ) -> FracturePrediction:
        wind_out = self.wind_slab(
            batch=batch,
            wind_drift_raw=wind_drift_raw if self.use_wind_slab else None,
            wind_context=terrain_features,
            lee_alignment=lee_alignment,
            winstral_sx_deg=winstral_sx_deg,
            snow72_raw=snow72_raw if self.use_wind_slab else None,
        )
        eff_batch = wind_out.batch
        constit = self.constitutive(eff_batch, slope_deg=slope_deg)
        trigger = self.integrator(
            batch=eff_batch,
            constit=constit,
            slope_deg=slope_deg,
            terrain_features=terrain_features,
            override_sigma=override_sigma,
        )
        return FracturePrediction(wind_slab=wind_out, constitutive=constit, trigger=trigger)

    def compute_loss(
        self,
        pred: FracturePrediction,
        targets: torch.Tensor,
        mask: torch.Tensor,
        sample_weights: Optional[torch.Tensor] = None,
        lambda_physics: float = 0.05,
        use_skier_only: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Compute exposure-weighted binary cross-entropy + L2 physics-prior regularization."""
        p = pred.trigger.p_skier_slab if use_skier_only else pred.trigger.p_slab
        p_clamped = torch.clamp(p, min=1.0e-6, max=1.0 - 1.0e-6)
        y = targets.to(p.dtype)

        bce = -(y * torch.log(p_clamped) + (1.0 - y) * torch.log(1.0 - p_clamped))
        if sample_weights is not None:
            w = sample_weights.to(p.dtype)
            data_loss = (bce * w).sum() / torch.clamp(w.sum(), min=1.0e-6)
        else:
            data_loss = bce.mean()

        phys_reg = self.constitutive.regularization_loss(pred.constitutive, mask)
        total = data_loss + lambda_physics * phys_reg
        return {"loss": total, "bce": data_loss, "phys_reg": phys_reg}
