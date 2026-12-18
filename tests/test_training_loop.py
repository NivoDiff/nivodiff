"""End-to-end differentiable calibration and SLABS Pareto evaluation tests."""

from __future__ import annotations

import numpy as np
import torch

from nivodiff.data.snowpack_io import SnowProfile, collate_profiles
from nivodiff.eval.pareto import compute_pareto_frontier, leave_one_season_out, winter_season_label
from nivodiff.models.fracture_net import DiffFractureSlabModel


def _make_synthetic_dataset(n: int = 80, seed: int = 7):
    rng = np.random.default_rng(seed)
    profiles = []
    slopes = []
    terrain = []
    labels = []
    for _ in range(n):
        is_unstable = rng.random() < 0.45
        if is_unstable:
            h_slab = rng.uniform(0.30, 0.70)
            rho_slab = rng.uniform(220.0, 320.0)
            wl_type = int(rng.choice([3, 4, 5]))
            rho_wl = rng.uniform(115.0, 175.0)
            slope = rng.uniform(34.0, 44.0)
            rough = rng.uniform(0.3, 1.0)
        else:
            h_slab = rng.uniform(0.35, 0.90)
            rho_slab = rng.uniform(250.0, 380.0)
            wl_type = int(rng.choice([2, 6]))
            rho_wl = rng.uniform(280.0, 400.0)
            slope = rng.uniform(25.0, 36.0)
            rough = rng.uniform(-0.8, 0.2)

        profiles.append(
            SnowProfile(
                thickness=np.array([h_slab * 0.4, h_slab * 0.6, 0.05, 0.55]),
                density=np.array([rho_slab * 0.85, rho_slab, rho_wl, 350.0]),
                temperature=np.array([265.0, 267.0, 269.0, 271.0]),
                grain_size=np.array([0.5e-3, 0.6e-3, 3.0e-3 if is_unstable else 0.9e-3, 1.0e-3]),
                grain_type=np.array([1, 2, wl_type, 2]),
                lwc=np.zeros(4),
            )
        )
        slopes.append(slope)
        terrain.append([rough, rng.normal(0.0, 0.5)])
        labels.append(1.0 if is_unstable else 0.0)

    return (
        collate_profiles(profiles),
        torch.tensor(slopes, dtype=torch.float32),
        torch.tensor(terrain, dtype=torch.float32),
        torch.tensor(labels, dtype=torch.float32),
    )


def test_end_to_end_differentiable_calibration_and_pareto() -> None:
    torch.manual_seed(0)
    batch, slopes, terrain, y = _make_synthetic_dataset(n=80)
    model = DiffFractureSlabModel(terrain_dim=2, n_quadrature=7, learnable_constitutive=True)
    opt = torch.optim.Adam(model.parameters(), lr=2e-2)

    initial_loss = None
    final_loss = None
    for step in range(25):
        opt.zero_grad()
        pred = model(batch, slopes, terrain_features=terrain)
        losses = model.compute_loss(pred, y, batch.mask, lambda_physics=0.05)
        if step == 0:
            initial_loss = float(losses["loss"].item())
        losses["loss"].backward()
        opt.step()
        final_loss = float(losses["loss"].item())

    assert initial_loss is not None and final_loss is not None
    assert final_loss < initial_loss

    model.eval()
    with torch.no_grad():
        probs = model(batch, slopes, terrain_features=terrain).prob.numpy()
    summary = compute_pareto_frontier(y.numpy(), probs)
    assert summary.auroc > 0.90
    assert summary.fom_at_apr_80 > 0.70


def test_leave_one_season_out_no_temporal_leakage() -> None:
    dates = np.array(["2022-12-15", "2023-02-10", "2023-11-20", "2024-03-05", "2025-01-12"], dtype="datetime64[D]")
    seasons = winter_season_label(dates)
    assert list(seasons) == ["2022-2023", "2022-2023", "2023-2024", "2023-2024", "2024-2025"]

    splits = list(leave_one_season_out(seasons))
    assert len(splits) == 3
    for held_out, tr, te in splits:
        assert set(tr).isdisjoint(set(te))
        assert all(seasons[i] == held_out for i in te)
        assert all(seasons[i] != held_out for i in tr)


def test_nested_oof_logit_blend_avoids_overfitting_bias() -> None:
    """Verify nested OOF stacking down-weights an uninformative signal and preserves informative signal."""
    from nivodiff.eval.stacking import fit_nested_oof_logit_blend

    rng = np.random.default_rng(123)
    seasons_tr = np.repeat(["2021-2022", "2022-2023", "2023-2024"], 40)
    y_tr = rng.integers(0, 2, size=len(seasons_tr))
    # Informative base score correlated with y_tr; pure noise phys score
    base_scores = np.clip(0.2 + 0.6 * y_tr + rng.normal(0.0, 0.15, size=len(y_tr)), 0.02, 0.98)
    noise_scores = rng.uniform(0.1, 0.9, size=len(y_tr))

    y_te = rng.integers(0, 2, size=40)
    base_te = np.clip(0.2 + 0.6 * y_te + rng.normal(0.0, 0.15, size=40), 0.02, 0.98)
    noise_te = rng.uniform(0.1, 0.9, size=40)

    p_blend, (w_base, w_phys, _) = fit_nested_oof_logit_blend(
        seasons_train=seasons_tr,
        y_train=y_tr,
        p_base_tr_oof_fn=lambda _tr, val: base_scores[val],
        p_phys_tr_oof_fn=lambda _tr, val: noise_scores[val],
        p_base_test=base_te,
        p_phys_test=noise_te,
    )
    assert w_base > abs(w_phys) * 2.0
    assert compute_pareto_frontier(y_te, p_blend).auroc > 0.90

