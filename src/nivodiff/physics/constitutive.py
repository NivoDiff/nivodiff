"""Snow constitutive priors (Scapozza 2004, Jamieson & Johnston 2001, Richter 2019)
with learnable, physics-regularized PyTorch residual corrections.

At initialization all residual heads output exact zeros, so the model reduces
strictly to classical analytical snow mechanics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from nivodiff.data.snowpack_io import NUM_GRAIN_TYPES, SnowProfileBatch

RHO_ICE = 917.0  # kg m^-3
GRAVITY = 9.81  # m s^-2
POISSON_SLAB = 0.20  # Gaume et al. (2017), Richter et al. (2019)
G_WL_REF = 2.0e5  # Pa (0.2 MPa reference weak-layer shear modulus, Gaume 2017)

# Jamieson & Johnston (2001) / SNOWPACK-calibrated shear-strength power-law priors:
#   tau_p0 = a_type * (rho / rho_ice) ** b_type   [Pa]
# Indexed by simplified grain_type: 0=PP, 1=DF, 2=RG, 3=FC, 4=DH, 5=SH, 6=MF, 7=IF
# Typical values: SH(140) ~ 700 Pa, FC(170) ~ 1050 Pa, DH(230) ~ 1850 Pa, RG(300) ~ 4600 Pa
_TAU_A_BY_TYPE = (16.0e3, 24.0e3, 42.0e3, 24.0e3, 27.0e3, 22.0e3, 55.0e3, 90.0e3)
_TAU_B_BY_TYPE = (1.70, 1.85, 1.95, 1.85, 1.90, 1.75, 1.85, 1.80)

# Relative grain-type compliance multiplier for weak-layer elastic length Lambda
# Persistent weak layers (FC, DH, SH) are more compliant (lower effective G_wl) than sintered RG/MF
_WL_COMPLIANCE_BY_TYPE = (0.85, 0.90, 0.45, 1.25, 1.45, 1.65, 0.35, 0.20)


# Pressure-sintering strengthening under overburden normal stress (Jamieson & Johnston 1999 / Lehning 2004):
#   tau_p_sintered = tau_p0 * (1 + c_sint * sigma_n / sigma_ref) ** beta_sint
# Stronger sintering effect on buried persistent layers (FC/DH/SH) that survive under 1-3 m slabs
_SINTER_REF_PA = 1000.0  # Pa (~40 cm medium-density slab)
_SINTER_C_BY_TYPE = (0.15, 0.20, 0.25, 0.35, 0.55, 0.30, 0.20, 0.10)
_SINTER_BETA_DEFAULT = 0.65


def overburden_normal_stress(
    thickness: torch.Tensor,
    density: torch.Tensor,
    mask: torch.Tensor,
    slope_deg: torch.Tensor | float = 38.0,
) -> torch.Tensor:
    """Compute overlying slab normal stress sigma_n,k [Pa] above each layer k (O(N) prefix sum)."""
    mask_f = mask.to(thickness.dtype)
    mass_layers = density * thickness * mask_f
    overburden_mass = torch.cumsum(mass_layers, dim=-1) - mass_layers
    if isinstance(slope_deg, (int, float)):
        cos_psi = torch.cos(torch.deg2rad(torch.tensor(float(slope_deg), device=thickness.device, dtype=thickness.dtype)))
    else:
        cos_psi = torch.cos(torch.deg2rad(torch.clamp(slope_deg.to(thickness.dtype), min=0.0, max=65.0))).unsqueeze(-1)
    return torch.clamp(overburden_mass * GRAVITY * cos_psi, min=0.0)


# Effective physical weak-layer collapse-zone thickness (Richter et al., 2019):
# fixed physical scale decoupled from numerical finite-element splitting (HEIGHT_NEW_ELEM).
D_WL_REF = 0.03  # m (3 cm physical collapse zone)

# Thermal slab softening near 0 deg C (Schweizer & Camponovo, 2002):
# warming from -10 deg C to -0.5 deg C lowers elastic modulus E by ~35-40%, reducing slab bridging.
_TEMP_SOFT_K = 271.15  # -2.0 deg C midpoint
_TEMP_SOFT_SCALE_K = 1.5
_TEMP_SOFT_COEFF = 0.42


def elastic_modulus_prior(
    density: torch.Tensor,
    temperature: torch.Tensor | None = None,
) -> torch.Tensor:
    """Scapozza (2004) / Gaume et al. (2017) slab elastic modulus prior E0 [Pa] with thermal softening."""
    rel_rho = torch.clamp(density / RHO_ICE, min=0.04, max=1.0)
    e_cold = 5.07e9 * torch.pow(rel_rho, 5.13)
    if temperature is None:
        return e_cold
    warm_gate = torch.sigmoid((temperature - _TEMP_SOFT_K) / _TEMP_SOFT_SCALE_K)
    return e_cold * (1.0 - _TEMP_SOFT_COEFF * warm_gate)


def shear_strength_prior(
    density: torch.Tensor,
    grain_type: torch.Tensor,
    grain_size: torch.Tensor,
    overburden_pa: torch.Tensor | None = None,
    sinter_beta: torch.Tensor | float = _SINTER_BETA_DEFAULT,
) -> torch.Tensor:
    """Grain-type power-law weak-layer shear strength prior tau_p0 [Pa] with overburden sintering."""
    device, dtype = density.device, density.dtype
    a_tbl = torch.tensor(_TAU_A_BY_TYPE, device=device, dtype=dtype)
    b_tbl = torch.tensor(_TAU_B_BY_TYPE, device=device, dtype=dtype)

    gt = grain_type.clamp(0, NUM_GRAIN_TYPES - 1)
    a = a_tbl[gt]
    b = b_tbl[gt]
    rel_rho = torch.clamp(density / RHO_ICE, min=0.04, max=1.0)
    # Mild inverse grain-size weakening for large faceted/hoar crystals (reference 1 mm)
    gs_factor = torch.pow(torch.clamp(grain_size / 1.0e-3, min=0.2, max=10.0), -0.25)
    tau_base = torch.clamp(a * torch.pow(rel_rho, b) * gs_factor, min=80.0)

    if overburden_pa is not None:
        c_tbl = torch.tensor(_SINTER_C_BY_TYPE, device=device, dtype=dtype)
        c_sint = c_tbl[gt]
        beta = sinter_beta if isinstance(sinter_beta, torch.Tensor) else torch.tensor(float(sinter_beta), device=device, dtype=dtype)
        sinter_mult = torch.pow(1.0 + c_sint * torch.clamp(overburden_pa, min=0.0) / _SINTER_REF_PA, beta)
        return tau_base * sinter_mult
    return tau_base


def richter_weak_layer_compliance(
    density: torch.Tensor,
    grain_size: torch.Tensor,
) -> torch.Tensor:
    """Richter et al. (2019, The Cryosphere 13, 3353-3366) weak-layer factor F_wl [m Pa^-1].

    Calibrated on 157 PSTs (reducing NRMSE from 1.80 to 0.28):
        F_wl = 4.66e-9 * ((rho_wl / rho_ice) * (gs_wl / gs_0))^(-2.12)
    with rho_ice = 917 kg m^-3 and gs_0 = 0.00125 m (1.25 mm). Larger faceted/hoar grains
    yield smaller F_wl and thus shorter critical crack length a_c (easier propagation).
    """
    arg = torch.clamp((density / RHO_ICE) * (grain_size / 1.25e-3), min=0.01, max=5.0)
    return 4.66e-9 * torch.pow(arg, -2.12)


def weak_layer_compliance_prior(
    thickness: torch.Tensor,
    density: torch.Tensor,
    grain_type: torch.Tensor,
    grain_size: torch.Tensor,
    use_richter_fwl: bool = True,
) -> torch.Tensor:
    """Effective weak-layer compliance C_wl0 = D_wl_ref / G_wl [m Pa^-1].

    Defaults to the empirical Richter et al. (2019) parameterization (``use_richter_fwl=True``),
    which is decoupled from numerical element mesh thickness. Set ``use_richter_fwl=False`` only
    for loading legacy v2 checkpoints.
    """
    del thickness  # intentionally decoupled from numerical element mesh thickness
    if use_richter_fwl:
        return richter_weak_layer_compliance(density, grain_size)
    device, dtype = density.device, density.dtype
    c_tbl = torch.tensor(_WL_COMPLIANCE_BY_TYPE, device=device, dtype=dtype)
    gt = grain_type.clamp(0, NUM_GRAIN_TYPES - 1)

    gs_ratio = torch.pow(torch.clamp(grain_size / 1.0e-3, min=0.3, max=8.0), 0.35)
    rel_rho = torch.clamp(density / 180.0, min=0.35, max=3.0)
    g_wl_eff = G_WL_REF * torch.pow(rel_rho, 0.6) / (c_tbl[gt] * gs_ratio)
    return D_WL_REF / torch.clamp(g_wl_eff, min=3.0e4, max=5.0e6)


@dataclass
class ConstitutiveOutputs:
    """Layer-wise snow mechanical properties and learned log-residuals."""

    elastic_modulus: torch.Tensor  # [B, N] Pa
    shear_strength: torch.Tensor  # [B, N] Pa
    wl_compliance: torch.Tensor  # [B, N] m Pa^-1  (D_wl / G_wl)
    delta_log_E: torch.Tensor  # [B, N]
    delta_log_tau: torch.Tensor  # [B, N]
    delta_log_cwl: torch.Tensor  # [B, N]


class ResidualMLP(nn.Module):
    """Zero-initialized bounded residual network for log-constitutive corrections."""

    def __init__(self, in_dim: int, hidden_dim: int = 32, max_abs_log: float = 1.5) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        # Exact zero initialization on final layer -> pure analytical physics at epoch 0
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.max_abs_log = float(max_abs_log)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.net(x).squeeze(-1)
        return self.max_abs_log * torch.tanh(raw / self.max_abs_log)


class SnowConstitutiveModel(nn.Module):
    """Physics-anchored constitutive laws with optional learnable neural residuals.

    Set ``learnable=False`` to obtain the exact analytical physics baseline.
    """

    def __init__(
        self,
        learnable: bool = True,
        hidden_dim: int = 32,
        max_abs_log_delta: float = 1.5,
        use_overburden_sintering: bool = True,
        use_richter_fwl: bool = True,
    ) -> None:
        super().__init__()
        self.learnable = learnable
        self.use_overburden_sintering = use_overburden_sintering
        self.use_richter_fwl = use_richter_fwl
        if learnable:
            self.sinter_beta = nn.Parameter(torch.tensor(_SINTER_BETA_DEFAULT))
        else:
            self.register_buffer("sinter_beta", torch.tensor(_SINTER_BETA_DEFAULT))

        # Mesh-invariant input features per layer:
        #   [log(rho/250), (T-268)/10, log(gs/1mm), log1p(z_top/0.30), lwc, log1p(sigma_n/1000), one_hot(grain_type)]
        in_dim = 6 + NUM_GRAIN_TYPES
        if learnable:
            self.res_E = ResidualMLP(in_dim, hidden_dim=hidden_dim, max_abs_log=max_abs_log_delta)
            self.res_tau = ResidualMLP(in_dim, hidden_dim=hidden_dim, max_abs_log=max_abs_log_delta)
            self.res_cwl = ResidualMLP(in_dim, hidden_dim=hidden_dim, max_abs_log=max_abs_log_delta)
        else:
            self.res_E = None
            self.res_tau = None
            self.res_cwl = None

    def _build_layer_features(self, batch: SnowProfileBatch, overburden_pa: torch.Tensor) -> torch.Tensor:
        log_rho = torch.log(torch.clamp(batch.density, min=30.0) / 250.0)
        temp_norm = (batch.temperature - 268.15) / 10.0
        log_gs = torch.log(torch.clamp(batch.grain_size, min=1.0e-4) / 1.0e-3)
        h_masked = batch.thickness * batch.mask.to(batch.thickness.dtype)
        z_top = torch.cumsum(h_masked, dim=-1) - h_masked
        log_depth = torch.log1p(torch.clamp(z_top, min=0.0) / 0.30)
        lwc = torch.clamp(batch.lwc, min=0.0, max=0.2) * 10.0
        log_overburden = torch.log1p(torch.clamp(overburden_pa, min=0.0) / _SINTER_REF_PA)
        gt_oh = F.one_hot(batch.grain_type.clamp(0, NUM_GRAIN_TYPES - 1), num_classes=NUM_GRAIN_TYPES).to(
            batch.density.dtype
        )
        cont = torch.stack([log_rho, temp_norm, log_gs, log_depth, lwc, log_overburden], dim=-1)
        return torch.cat([cont, gt_oh], dim=-1)

    def forward(
        self,
        batch: SnowProfileBatch,
        slope_deg: torch.Tensor | float = 38.0,
    ) -> ConstitutiveOutputs:
        overburden_pa = overburden_normal_stress(batch.thickness, batch.density, batch.mask, slope_deg=slope_deg)
        sinter_beta = torch.clamp(self.sinter_beta, min=0.0, max=1.5)

        e0 = elastic_modulus_prior(batch.density, temperature=batch.temperature)
        tau0 = shear_strength_prior(
            batch.density,
            batch.grain_type,
            batch.grain_size,
            overburden_pa=overburden_pa if self.use_overburden_sintering else None,
            sinter_beta=sinter_beta,
        )
        cwl0 = weak_layer_compliance_prior(
            batch.thickness, batch.density, batch.grain_type, batch.grain_size,
            use_richter_fwl=self.use_richter_fwl,
        )

        if self.learnable and self.res_E is not None:
            feats = self._build_layer_features(batch, overburden_pa)
            dE = self.res_E(feats)
            dtau = self.res_tau(feats)
            dcwl = self.res_cwl(feats)
            mask_f = batch.mask.to(e0.dtype)
            dE = dE * mask_f
            dtau = dtau * mask_f
            dcwl = dcwl * mask_f
        else:
            zeros = torch.zeros_like(e0)
            dE, dtau, dcwl = zeros, zeros, zeros

        return ConstitutiveOutputs(
            elastic_modulus=e0 * torch.exp(dE),
            shear_strength=tau0 * torch.exp(dtau),
            wl_compliance=cwl0 * torch.exp(dcwl),
            delta_log_E=dE,
            delta_log_tau=dtau,
            delta_log_cwl=dcwl,
        )

    @staticmethod
    def regularization_loss(out: ConstitutiveOutputs, mask: torch.Tensor) -> torch.Tensor:
        """Mean squared log-residual across valid layers to anchor physics priors."""
        mask_f = mask.to(out.delta_log_E.dtype)
        denom = torch.clamp(mask_f.sum(), min=1.0)
        sq = (out.delta_log_E.pow(2) + out.delta_log_tau.pow(2) + out.delta_log_cwl.pow(2)) * mask_f
        return sq.sum() / denom
