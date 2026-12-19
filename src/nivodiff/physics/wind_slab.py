"""Differentiable directional wind-slab deposition, scouring, and wind-packing physics.

1D snowpack models (SNOWPACK, Crocus) forced by reanalysis/NWP fields do not resolve
sub-grid lee-slope snow drift, windward scouring, or rapid mechanical wind-packing of
surface precipitation particles (PP/DF). In the French Alps (Belledonne, Aravis,
Mont-Blanc), >50% of winter days feature wind-drifted slabs (BERA SAT1 = 2).

This module combines:
  - Physical 72h snow-transport magnitude ``wind_drift_raw`` (>= 0)
  - Directional leeward alignment ``lee_alignment = -cos(aspect - wind_from)`` in [-1, +1]
    (+1 = pure lee slope / deposition; -1 = pure windward slope / scouring)
  - Topographic wind-shelter index ``winstral_sx_deg`` (Winstral et al., 2002; >0 = sheltered
    behind an upwind crest -> snow deposition; <0 = exposed crest -> wind erosion)

Physics applied to the upper snowpack (surface-decaying over depth z_wind ~ 0.45 m):
  1. Surface wind-packing densification (predominantly on leeward / sheltered slabs):
         rho_eff(z) = rho(z) + delta_rho_max * decay(z) * w_grain * I_lee
  2. Lee-slope deposition vs. windward scouring of surface thickness:
         h_eff(z) = h(z) * (1 + load_gain * decay(z) * I_lee - scour_gain * decay(z) * I_scour)
     where leeward slopes thicken and stiffen into propagating wind slabs while windward
     exposed ridges thin out.

When ``wind_drift_raw`` is None or zero, the transformation is an exact identity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from nivodiff.data.snowpack_io import SnowProfileBatch

# Relative susceptibility of each grain class to mechanical wind-packing densification:
# PP (0) and DF (1) pack strongly under wind; already-sintered RG (2) packs mildly;
# buried FC/DH/SH/MF/IF are unaffected by surface wind-packing.
_WIND_PACK_SUSCEPTIBILITY = (1.0, 0.80, 0.25, 0.05, 0.0, 0.0, 0.0, 0.0)


@dataclass
class WindSlabOutputs:
    """Wind-modified snowpack batch and interpretable directional wind-slab diagnostics."""

    batch: SnowProfileBatch
    wind_intensity: torch.Tensor  # [B] lee-deposition intensity in [0, 1]
    scour_intensity: torch.Tensor  # [B] windward-scouring intensity in [0, 1]
    lee_factor: torch.Tensor  # [B] directional topographic lee factor (>1 lee, <1 windward)
    mean_surface_delta_rho: torch.Tensor  # [B] kg m^-3 added to top 50 cm
    surface_load_multiplier: torch.Tensor  # [B] dimensionless (>1 loaded, <1 scoured)


class DifferentiableWindSlab(nn.Module):
    """Physics-constrained directional wind-slab densification, lee loading, and windward scouring."""

    def __init__(
        self,
        wind_context_dim: int = 0,
        z_wind_m: float = 0.45,
        max_delta_rho: float = 140.0,  # kg m^-3 (e.g. 95 -> 235 kg/m^3 cohesive wind slab)
        max_load_gain: float = 0.65,  # up to +65% lee-slope surface slab thickness
        max_scour_loss: float = 0.35,  # up to -35% windward surface snow erosion
        drift_scale: float = 15.0,  # physical half-saturation scale of wind_drift_idx
        max_storm_delta_rho: float = 65.0,  # kg m^-3 low-wind storm-slab settling cohesion
        max_storm_load_gain: float = 0.40,  # up to +40% isotropic storm-slab loading
        storm_scale_mm: float = 20.0,  # mm SWE 72h half-saturation scale
        learnable: bool = True,
    ) -> None:
        super().__init__()
        self.wind_context_dim = wind_context_dim
        self.z_wind_m = float(z_wind_m)
        self.max_delta_rho = float(max_delta_rho)
        self.max_load_gain = float(max_load_gain)
        self.max_scour_loss = float(max_scour_loss)
        self.max_storm_delta_rho = float(max_storm_delta_rho)
        self.max_storm_load_gain = float(max_storm_load_gain)
        self.learnable = learnable

        # Learnable physical sensitivity scalars (initialized to realistic alpine values)
        init_scale = float(torch.log(torch.tensor(drift_scale)))
        init_storm_scale = float(torch.log(torch.tensor(storm_scale_mm)))
        if learnable:
            self.log_drift_scale = nn.Parameter(torch.tensor(init_scale))
            self.logit_pack_strength = nn.Parameter(torch.tensor(0.0))  # sigmoid(0)=0.5 -> ~70 kg/m3
            self.logit_load_strength = nn.Parameter(torch.tensor(-0.4))
            self.logit_scour_strength = nn.Parameter(torch.tensor(-0.6))
            # Low-wind storm-slab parameters (heavy snowfall cycles like 2017-2018 & maritime Pyrenees)
            self.log_storm_scale = nn.Parameter(torch.tensor(init_storm_scale))
            self.logit_storm_pack = nn.Parameter(torch.tensor(-0.2))
            self.logit_storm_load = nn.Parameter(torch.tensor(-0.3))
            # Positive directional sensitivities (via softplus) to lee_alignment and Winstral Sx
            self.raw_align_weight = nn.Parameter(torch.tensor(0.65))
            self.raw_sx_weight = nn.Parameter(torch.tensor(0.55))
        else:
            self.register_buffer("log_drift_scale", torch.tensor(init_scale))
            self.register_buffer("logit_pack_strength", torch.tensor(0.0))
            self.register_buffer("logit_load_strength", torch.tensor(-0.4))
            self.register_buffer("logit_scour_strength", torch.tensor(-0.6))
            self.register_buffer("log_storm_scale", torch.tensor(init_storm_scale))
            self.register_buffer("logit_storm_pack", torch.tensor(-0.2))
            self.register_buffer("logit_storm_load", torch.tensor(-0.3))
            self.register_buffer("raw_align_weight", torch.tensor(0.65))
            self.register_buffer("raw_sx_weight", torch.tensor(0.55))

        if learnable and wind_context_dim > 0:
            self.exposure_net = nn.Sequential(
                nn.Linear(wind_context_dim, 16),
                nn.SiLU(),
                nn.Linear(16, 1),
            )
            nn.init.zeros_(self.exposure_net[-1].weight)
            nn.init.zeros_(self.exposure_net[-1].bias)
        else:
            self.exposure_net = None

    def forward(
        self,
        batch: SnowProfileBatch,
        wind_drift_raw: Optional[torch.Tensor] = None,  # [B] >= 0
        wind_context: Optional[torch.Tensor] = None,  # [B, wind_context_dim]
        lee_alignment: Optional[torch.Tensor] = None,  # [B] in [-1, +1] (+1 lee, -1 windward)
        winstral_sx_deg: Optional[torch.Tensor] = None,  # [B] degrees (+ sheltered, - exposed)
        snow72_raw: Optional[torch.Tensor] = None,  # [B] >= 0 (mm SWE over 72h for low-wind storm slabs)
    ) -> WindSlabOutputs:
        bsz = batch.thickness.shape[0]
        device, dtype = batch.thickness.device, batch.thickness.dtype

        if wind_drift_raw is None and snow72_raw is None:
            zeros = torch.zeros(bsz, device=device, dtype=dtype)
            ones = torch.ones(bsz, device=device, dtype=dtype)
            return WindSlabOutputs(
                batch=batch,
                wind_intensity=zeros,
                scour_intensity=zeros,
                lee_factor=ones,
                mean_surface_delta_rho=zeros,
                surface_load_multiplier=ones,
            )

        # 1. Base isotropic wind-drift saturation I_0 in [0, 1), strictly 0 when drift == 0
        if wind_drift_raw is not None:
            drift = torch.clamp(wind_drift_raw.to(device=device, dtype=dtype), min=0.0)
            scale = torch.exp(torch.clamp(self.log_drift_scale, min=-1.0, max=5.0))
            base_intensity = drift / (drift + scale)
        else:
            base_intensity = torch.zeros(bsz, device=device, dtype=dtype)

        # 1b. Low-wind storm-slab saturation I_storm in [0, 1), strictly 0 when snow72 == 0
        if snow72_raw is not None:
            snow72 = torch.clamp(snow72_raw.to(device=device, dtype=dtype), min=0.0)
            storm_scale = torch.exp(torch.clamp(self.log_storm_scale, min=0.5, max=5.0))
            storm_intensity = snow72 / (snow72 + storm_scale)
        else:
            storm_intensity = torch.zeros(bsz, device=device, dtype=dtype)

        # 2. Directional leeward + Winstral Sx topographic modulation (strictly physical!)
        w_align = F.softplus(self.raw_align_weight)  # > 0
        w_sx = F.softplus(self.raw_sx_weight)  # > 0

        dir_score = torch.zeros(bsz, device=device, dtype=dtype)
        if lee_alignment is not None:
            dir_score = dir_score + w_align * torch.clamp(lee_alignment.to(device=device, dtype=dtype), -1.0, 1.0)
        if winstral_sx_deg is not None:
            sx_norm = torch.tanh(winstral_sx_deg.to(device=device, dtype=dtype) / 15.0)
            dir_score = dir_score + w_sx * sx_norm

        if self.exposure_net is not None and wind_context is not None:
            dir_score = dir_score + 0.5 * torch.tanh(self.exposure_net(wind_context).squeeze(-1))

        # Smooth positive lee factor: >1 on sheltered lee slopes, <1 on exposed windward slopes
        # Bounded to [0.25, 2.2] so neutral slopes (dir_score=0) give lee_factor = 1.0
        lee_factor = torch.exp(torch.clamp(dir_score, min=-1.4, max=0.8))

        # Lee deposition intensity (peaks on leeward sheltered slopes) vs windward scouring
        # (active when dir_score < 0 on windward exposed crests)
        wind_intensity = torch.clamp(base_intensity * lee_factor, min=0.0, max=1.0)
        scour_gate = torch.sigmoid(-2.5 * dir_score) * torch.clamp(-dir_score, min=0.0, max=1.5)
        scour_intensity = torch.clamp(base_intensity * scour_gate, min=0.0, max=1.0)

        # 3. Apply surface-decaying wind packing, storm settling & deposition/scouring to upper snowpack
        mask_f = batch.mask.to(dtype)
        h_masked = batch.thickness * mask_f
        z_top = torch.cumsum(h_masked, dim=-1) - h_masked
        z_mid = z_top + 0.5 * h_masked
        decay = torch.exp(-z_mid / self.z_wind_m) * mask_f  # [B, N]

        susc_tbl = torch.tensor(_WIND_PACK_SUSCEPTIBILITY, device=device, dtype=dtype)
        susc = susc_tbl[batch.grain_type.clamp(0, len(_WIND_PACK_SUSCEPTIBILITY) - 1)]

        pack_gain = self.max_delta_rho * torch.sigmoid(self.logit_pack_strength)
        load_gain = self.max_load_gain * torch.sigmoid(self.logit_load_strength)
        scour_gain = self.max_scour_loss * torch.sigmoid(self.logit_scour_strength)
        storm_pack_gain = self.max_storm_delta_rho * torch.sigmoid(self.logit_storm_pack)
        storm_load_gain = self.max_storm_load_gain * torch.sigmoid(self.logit_storm_load)

        w_i = wind_intensity.unsqueeze(-1)
        s_i = scour_intensity.unsqueeze(-1)
        st_i = storm_intensity.unsqueeze(-1)

        delta_rho = decay * susc * (pack_gain * w_i + storm_pack_gain * st_i)
        packed_density = torch.clamp(batch.density + delta_rho, min=30.0, max=550.0)
        new_density = torch.maximum(batch.density, packed_density)
        new_density = torch.where(batch.mask, new_density, batch.density)

        # Net surface thickness multiplier: leeward wind deposition + isotropic storm loading - windward scouring
        load_mult = torch.clamp(
            1.0 + decay * (load_gain * w_i + storm_load_gain * st_i - scour_gain * s_i),
            min=0.45,
            max=2.1,
        )
        new_thickness = torch.where(batch.mask, batch.thickness * load_mult, batch.thickness)

        # Diagnostic summaries over top 50 cm (thickness-weighted for mesh invariance)
        surf_mask = batch.mask & (z_mid <= 0.50)
        surf_w = batch.thickness * surf_mask.to(dtype)
        denom = torch.clamp(surf_w.sum(dim=-1), min=1.0e-4)
        mean_drho = (delta_rho * surf_w).sum(dim=-1) / denom
        mean_lmult = (load_mult * surf_w).sum(dim=-1) / denom
        mean_lmult = torch.where(surf_mask.any(dim=-1), mean_lmult, torch.ones_like(mean_lmult))

        mod_batch = SnowProfileBatch(
            thickness=new_thickness,
            density=new_density,
            temperature=batch.temperature,
            grain_size=batch.grain_size,
            grain_type=batch.grain_type,
            lwc=batch.lwc,
            mask=batch.mask,
        )
        return WindSlabOutputs(
            batch=mod_batch,
            wind_intensity=wind_intensity,
            scour_intensity=scour_intensity,
            lee_factor=lee_factor,
            mean_surface_delta_rho=mean_drho,
            surface_load_multiplier=mean_lmult,
        )
