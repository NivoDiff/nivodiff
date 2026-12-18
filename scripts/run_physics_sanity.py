"""Physical sanity-check and end-to-end differentiable calibration demo for NivoDiff."""

from __future__ import annotations

import numpy as np
import torch

from nivodiff.data.snowpack_io import GRAIN_TYPES, collate_profiles, make_archetype_profile
from nivodiff.models.fracture_net import DiffFractureSlabModel


def main() -> None:
    torch.manual_seed(42)
    archetypes = [
        "persistent_slab",
        "deep_bridged_slab",
        "soft_loose_over_facets",
        "well_bonded_spring_dry",
    ]
    profiles = [make_archetype_profile(a) for a in archetypes]
    batch = collate_profiles(profiles)
    slope_deg = torch.full((len(profiles),), 38.0)

    # Pure analytical physics (zero-initialized residuals)
    model = DiffFractureSlabModel(terrain_dim=0, n_quadrature=9, base_sigma=0.25, learnable_constitutive=True)
    model.eval()

    with torch.no_grad():
        pred_uniform = model(batch, slope_deg=slope_deg, override_sigma=0.01)
        pred_variable = model(batch, slope_deg=slope_deg, override_sigma=0.35)

    print("=== NivoDiff Analytical Physics Sanity Check (38 deg slope) ===")
    header = (
        f"{'Archetype':<25} | {'Dom WL':<6} | {'S_sk':>5} | {'a_c (m)':>7} | "
        f"{'P_init(m=1)':>11} | {'P_init(thin)':>12} | {'P_prop':>6} | {'P_slab(var)':>11}"
    )
    print(header)
    print("-" * len(header))
    for i, name in enumerate(archetypes):
        k = int(pred_variable.trigger.dominant_layer_idx[i].item())
        gt = GRAIN_TYPES[int(batch.grain_type[i, k].item())]
        ssk = pred_variable.trigger.skier_stability_mean[i, k].item()
        ac = pred_variable.trigger.critical_crack_length[i, k].item()
        p_init_1 = pred_uniform.trigger.p_init_layer[i, k].item()
        p_init_var = pred_variable.trigger.p_init_layer[i, k].item()
        p_prop = pred_variable.trigger.p_prop_layer[i, k].item()
        p_slab = pred_variable.trigger.p_slab[i].item()
        print(
            f"{name:<25} | {gt:<6} | {ssk:5.2f} | {ac:7.3f} | "
            f"{p_init_1:11.3f} | {p_init_var:12.3f} | {p_prop:6.3f} | {p_slab:11.3f}"
        )

    # Verify gradients flow cleanly through Gauss-Hermite quadrature + anticrack mechanics
    model.train()
    targets = torch.tensor([1.0, 1.0, 0.0, 0.0])
    pred = model(batch, slope_deg=slope_deg)
    losses = model.compute_loss(pred, targets, batch.mask, lambda_physics=0.05)
    losses["loss"].backward()

    grad_norms = {
        name: float(p.grad.norm().item())
        for name, p in model.named_parameters()
        if p.grad is not None
    }
    print(f"\nBackward pass OK! Loss={losses['loss'].item():.4f}, active gradient tensors={len(grad_norms)}")
    print(f"Max grad norm={max(grad_norms.values()):.4e}, any NaN={any(np.isnan(v) for v in grad_norms.values())}")


if __name__ == "__main__":
    main()
