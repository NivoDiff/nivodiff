"""Strict physical monotonicity, identity, and differentiability tests."""

from __future__ import annotations

import numpy as np
import torch

from nivodiff.data.snowpack_io import SnowProfile, collate_profiles, make_archetype_profile
from nivodiff.models.fracture_net import DiffFractureSlabModel
from nivodiff.physics.anticrack import compute_critical_crack_length
from nivodiff.physics.constitutive import SnowConstitutiveModel
from nivodiff.physics.slab_mechanics import compute_layered_slab_mechanics


def test_uniform_slab_composite_beam_identity() -> None:
    """For a uniform-density slab split into arbitrary sublayers, E_eff must equal E exactly."""
    p = SnowProfile(
        thickness=np.array([0.12, 0.18, 0.25, 0.05]),
        density=np.array([280.0, 280.0, 280.0, 140.0]),
        temperature=np.full(4, 268.0),
        grain_size=np.array([0.5e-3, 0.5e-3, 0.5e-3, 3.0e-3]),
        grain_type=np.array([2, 2, 2, 5]),
        lwc=np.zeros(4),
    )
    batch = collate_profiles([p])
    constit = SnowConstitutiveModel(learnable=False)(batch)
    slab = compute_layered_slab_mechanics(
        thickness=batch.thickness,
        density=batch.density,
        elastic_modulus=constit.elastic_modulus,
        shear_strength=constit.shear_strength,
        mask=batch.mask,
        slope_deg=torch.tensor([35.0]),
    )
    # Weak layer at index 3 sits below 3 identical layers of density 280
    e_true = constit.elastic_modulus[0, 0].item()
    e_eff = slab.effective_modulus[0, 3].item()
    assert abs(e_eff - e_true) / e_true < 1e-4


def test_slope_monotonicity_decreases_stability_and_ac() -> None:
    """Increasing slope angle (25 -> 35 -> 45 deg) must reduce S_sk and critical crack length a_c."""
    p = make_archetype_profile("persistent_slab")
    batch = collate_profiles([p, p, p])
    slopes = torch.tensor([25.0, 35.0, 45.0])

    constit = SnowConstitutiveModel(learnable=False)(batch)
    slab = compute_layered_slab_mechanics(
        batch.thickness, batch.density, constit.elastic_modulus, constit.shear_strength, batch.mask, slopes
    )
    ac = compute_critical_crack_length(slab, constit.shear_strength, constit.wl_compliance)

    # Weak layer is at index 2 (SH)
    ssk = slab.skier_stability[:, 2]
    ac_wl = ac.critical_crack_length[:, 2]
    assert ssk[0] > ssk[1] > ssk[2]
    assert ac_wl[0] > ac_wl[1] > ac_wl[2]


def test_archetype_physical_ordering_and_thin_spot_trap() -> None:
    """Verify canonical dry-snow archetypes behave according to snow fracture physics."""
    names = ["persistent_slab", "deep_bridged_slab", "soft_loose_over_facets", "well_bonded_spring_dry"]
    batch = collate_profiles([make_archetype_profile(n) for n in names])
    slopes = torch.full((4,), 38.0)

    model = DiffFractureSlabModel(learnable_constitutive=False, n_quadrature=9)
    with torch.no_grad():
        pred_unif = model(batch, slopes, override_sigma=0.01)
        pred_var = model(batch, slopes, override_sigma=0.40)

    # 1. Persistent slab must have much higher release probability than well-bonded snow
    assert pred_var.trigger.p_slab[0] > pred_var.trigger.p_slab[3] + 0.3

    # 2. Soft loose snow over facets must have lower propagation propensity than cohesive persistent slab
    p_prop_pers = pred_var.trigger.p_prop_layer[0, 2]
    p_prop_soft = pred_var.trigger.p_prop_layer[2, 2]
    assert p_prop_pers > p_prop_soft

    # 3. Thin-spot effect on deep bridged slab (index 1, DH at layer 3):
    #    higher spatial thickness variance increases initiation & slab risk
    assert pred_var.trigger.p_init_layer[1, 3] > pred_unif.trigger.p_init_layer[1, 3]
    assert pred_var.trigger.p_slab[1] > pred_unif.trigger.p_slab[1]


def test_zero_init_matches_pure_analytical_physics() -> None:
    """Learnable constitutive model must exactly match pure physics prior before training."""
    batch = collate_profiles([make_archetype_profile("persistent_slab"), make_archetype_profile("deep_bridged_slab")])
    slopes = torch.tensor([36.0, 38.0])

    m_phys = DiffFractureSlabModel(learnable_constitutive=False)
    m_learn = DiffFractureSlabModel(learnable_constitutive=True)
    with torch.no_grad():
        p_phys = m_phys(batch, slopes).prob
        p_learn = m_learn(batch, slopes).prob
    assert torch.allclose(p_phys, p_learn, atol=1e-6)


def test_overburden_sintering_strengthens_deep_weak_layers() -> None:
    """A deep basal DH layer under 2.0 m overburden must be stronger than under 0.4 m overburden."""
    shallow = SnowProfile(
        thickness=np.array([0.40, 0.06, 0.30]),
        density=np.array([280.0, 180.0, 350.0]),
        temperature=np.full(3, 269.0),
        grain_size=np.array([0.6e-3, 3.5e-3, 1.0e-3]),
        grain_type=np.array([2, 4, 2]),
        lwc=np.zeros(3),
    )
    deep = SnowProfile(
        thickness=np.array([2.00, 0.06, 0.30]),
        density=np.array([280.0, 180.0, 350.0]),
        temperature=np.full(3, 269.0),
        grain_size=np.array([0.6e-3, 3.5e-3, 1.0e-3]),
        grain_type=np.array([2, 4, 2]),
        lwc=np.zeros(3),
    )
    batch = collate_profiles([shallow, deep])
    constit = SnowConstitutiveModel(learnable=False, use_overburden_sintering=True)(batch, slope_deg=35.0)
    tau_shallow = constit.shear_strength[0, 1].item()
    tau_deep = constit.shear_strength[1, 1].item()
    assert tau_deep > tau_shallow * 1.4


def test_wind_slab_physics_identity_and_cohesive_transition() -> None:
    """Zero wind drift must be exact identity; strong wind drift turns soft PP/DF over FC into a propagating wind slab."""
    soft = make_archetype_profile("soft_loose_over_facets")
    batch = collate_profiles([soft, soft])
    slopes = torch.tensor([38.0, 38.0])

    model = DiffFractureSlabModel(terrain_dim=2, learnable_constitutive=True, use_wind_slab=True)
    terrain = torch.zeros((2, 2))

    # 1. Zero drift == None (exact identity)
    with torch.no_grad():
        p_none = model(batch, slopes, terrain_features=terrain, wind_drift_raw=None).prob
        p_zero = model(batch, slopes, terrain_features=terrain, wind_drift_raw=torch.zeros(2)).prob
    assert torch.allclose(p_none, p_zero, atol=1e-6)

    # 2. Strong wind drift packs surface PP/DF -> increases density, propagation propensity, and slab hazard
    pred = model(batch, slopes, terrain_features=terrain, wind_drift_raw=torch.tensor([0.0, 45.0]))
    assert pred.wind_slab.mean_surface_delta_rho[1] > pred.wind_slab.mean_surface_delta_rho[0] + 20.0
    assert pred.trigger.p_prop_layer[1, 2] > pred.trigger.p_prop_layer[0, 2] + 0.1
    assert pred.trigger.p_slab[1] > pred.trigger.p_slab[0]

    # 3. Gradients flow cleanly through wind-slab parameters
    loss = pred.trigger.p_slab.sum()
    loss.backward()
    assert model.wind_slab.logit_pack_strength.grad is not None
    assert torch.isfinite(model.wind_slab.logit_pack_strength.grad)


def test_directional_lee_and_winstral_sx_contrast() -> None:
    """Under identical snowfall + wind, a sheltered leeward slope must load/pack more than an exposed windward slope."""
    soft = make_archetype_profile("soft_loose_over_facets")
    batch = collate_profiles([soft, soft])
    slopes = torch.tensor([38.0, 38.0])
    drift = torch.tensor([35.0, 35.0])
    # Sample 0: windward exposed ridge (lee=-1, Sx=-15 deg); Sample 1: sheltered lee bowl (lee=+1, Sx=+18 deg)
    lee = torch.tensor([-1.0, 1.0])
    sx = torch.tensor([-15.0, 18.0])

    model = DiffFractureSlabModel(terrain_dim=0, learnable_constitutive=True, use_wind_slab=True)
    pred = model(batch, slopes, wind_drift_raw=drift, lee_alignment=lee, winstral_sx_deg=sx)

    # Sheltered lee slope gets higher lee factor, higher surface densification, thicker loaded slab, and higher risk
    assert pred.wind_slab.lee_factor[1] > pred.wind_slab.lee_factor[0]
    assert pred.wind_slab.mean_surface_delta_rho[1] > pred.wind_slab.mean_surface_delta_rho[0]
    assert pred.wind_slab.surface_load_multiplier[1] > 1.0
    assert pred.wind_slab.surface_load_multiplier[1] > pred.wind_slab.surface_load_multiplier[0]
    assert pred.trigger.p_slab[1] > pred.trigger.p_slab[0]

    # Gradients flow into directional weights raw_align_weight & raw_sx_weight
    pred.trigger.p_slab.sum().backward()
    assert model.wind_slab.raw_align_weight.grad is not None
    assert model.wind_slab.raw_sx_weight.grad is not None
    assert torch.isfinite(model.wind_slab.raw_sx_weight.grad)


def _split_profile(p: SnowProfile, factor: int) -> SnowProfile:
    """Subdivide every physical snow layer into `factor` identical sublayers."""
    return SnowProfile(
        thickness=np.repeat(p.thickness / factor, factor),
        density=np.repeat(p.density, factor),
        temperature=np.repeat(p.temperature, factor),
        grain_size=np.repeat(p.grain_size, factor),
        grain_type=np.repeat(p.grain_type, factor),
        lwc=np.repeat(p.lwc, factor),
    )


def test_mesh_refinement_invariance() -> None:
    """Splitting every layer into 4x identical sublayers must leave P_slab nearly unchanged."""
    p_deep = make_archetype_profile("deep_bridged_slab")
    p_pers = make_archetype_profile("persistent_slab")
    batch = collate_profiles([p_deep, _split_profile(p_deep, 4), p_pers, _split_profile(p_pers, 4)])
    slopes = torch.full((4,), 38.0)

    model = DiffFractureSlabModel(learnable_constitutive=False, n_quadrature=9)
    with torch.no_grad():
        probs = model(batch, slopes, override_sigma=0.30).prob.numpy()

    assert abs(float(probs[0] - probs[1])) < 0.025, f"Deep slab mesh drift: {probs[0]:.4f} vs {probs[1]:.4f}"
    assert abs(float(probs[2] - probs[3])) < 0.025, f"Persistent slab mesh drift: {probs[2]:.4f} vs {probs[3]:.4f}"


def test_storm_slab_low_wind_loading() -> None:
    """Heavy 72h snowfall with zero wind must still settle/load surface PP/DF and increase slab risk."""
    soft = make_archetype_profile("soft_loose_over_facets")
    batch = collate_profiles([soft, soft])
    slopes = torch.tensor([38.0, 38.0])

    model = DiffFractureSlabModel(terrain_dim=0, learnable_constitutive=True, use_wind_slab=True)
    pred = model(
        batch,
        slopes,
        wind_drift_raw=torch.zeros(2),
        snow72_raw=torch.tensor([0.0, 40.0]),
    )
    assert pred.wind_slab.mean_surface_delta_rho[1] > pred.wind_slab.mean_surface_delta_rho[0] + 10.0
    assert pred.wind_slab.surface_load_multiplier[1] > 1.05
    assert pred.trigger.p_slab[1] > pred.trigger.p_slab[0]

    pred.trigger.p_slab.sum().backward()
    assert model.wind_slab.logit_storm_pack.grad is not None
    assert model.wind_slab.logit_storm_load.grad is not None
    assert torch.isfinite(model.wind_slab.logit_storm_pack.grad)
    assert torch.isfinite(model.wind_slab.logit_storm_load.grad)


def test_thermal_softening_near_zero_c() -> None:
    """Warming a slab from -10 deg C to -0.5 deg C must lower E0 and reduce bridging (lower S_sk)."""
    cold = make_archetype_profile("persistent_slab")
    warm = SnowProfile(
        thickness=cold.thickness.copy(),
        density=cold.density.copy(),
        temperature=np.full_like(cold.temperature, 272.65),  # -0.5 deg C
        grain_size=cold.grain_size.copy(),
        grain_type=cold.grain_type.copy(),
        lwc=cold.lwc.copy(),
    )
    batch = collate_profiles([cold, warm])
    constit = SnowConstitutiveModel(learnable=False)(batch, slope_deg=38.0)
    slab = compute_layered_slab_mechanics(
        batch.thickness, batch.density, constit.elastic_modulus, constit.shear_strength, batch.mask, torch.tensor([38.0, 38.0])
    )
    # Warm slab has strictly lower elastic modulus E and lower skier stability S_sk at weak layer (index 2)
    assert constit.elastic_modulus[1, 1] < constit.elastic_modulus[0, 1] * 0.80
    assert slab.skier_stability[1, 2] < slab.skier_stability[0, 2]


def test_richter_2019_fwl_grain_size_monotonicity() -> None:
    """Larger weak-layer grains must decrease Richter (2019) F_wl and critical crack length a_c."""
    from nivodiff.physics.constitutive import richter_weak_layer_compliance

    rho = torch.tensor([180.0, 180.0, 180.0])
    gs = torch.tensor([0.5e-3, 1.25e-3, 3.0e-3])
    fwl = richter_weak_layer_compliance(rho, gs)
    assert fwl[0] > fwl[1] > fwl[2]
    assert fwl[2] < 0.05 * fwl[0]
    assert abs(float(fwl[1]) - 1.47e-7) / 1.47e-7 < 0.05


def test_ski_penetration_and_weac3_and_v3_core() -> None:
    """Verify Schweizer (2006) P_k, WEAC3 mixed-mode features, and v3 DiffFractureSlabModel gradients."""
    from nivodiff.physics.anticrack import compute_weac_mixed_mode_features
    from nivodiff.physics.slab_mechanics import compute_ski_penetration_depth

    soft = make_archetype_profile("soft_loose_over_facets")
    hard = make_archetype_profile("well_bonded_spring_dry")
    batch = collate_profiles([soft, hard])
    pk = compute_ski_penetration_depth(batch.thickness, batch.density, batch.mask)
    assert pk[0, 0] > pk[1, 0] + 0.05

    weac3 = compute_weac_mixed_mode_features([soft, hard], np.array([38.0, 38.0]))
    assert weac3.shape == (2, 3)
    assert np.isfinite(weac3).all()

    m_v3 = DiffFractureSlabModel(
        terrain_dim=4,
        n_quadrature=5,
        learnable_constitutive=True,
        learn_terrain_variability=False,
        use_overburden_sintering=False,
        use_richter_fwl=True,
        use_ski_penetration=True,
        use_depth_window=True,
        learn_cohesion_gate=True,
        hidden_dim=16,
    )
    pred = m_v3(batch, torch.tensor([38.0, 38.0]), terrain_features=torch.zeros((2, 4)))
    assert torch.isfinite(pred.prob).all()
    assert (pred.prob >= 0.0).all() and (pred.prob <= 1.0).all()
    pred.prob.sum().backward()
    assert m_v3.integrator.log_min_cohesive_e is not None
    assert m_v3.integrator.log_min_cohesive_e.grad is not None



