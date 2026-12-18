"""Unit tests for live daily forecaster utilities (meteo summary & checkpoint load)."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from nivodiff.live.forecaster import compute_recent_meteo_summary


def test_compute_recent_meteo_summary_wind_direction() -> None:
    times = pd.date_range("2026-12-14 00:00", periods=96, freq="1h", tz="UTC")
    # Constant West wind (270 deg) at 10 m/s with 1 mm/h cold snowfall (-5 C)
    df = pd.DataFrame(
        {
            "time": times,
            "TA": np.full(96, 268.15),
            "RH": np.full(96, 0.85),
            "PSUM": np.full(96, 0.5),
            "VW": np.full(96, 10.0),
            "DW": np.full(96, 270.0),
            "ISWR": np.zeros(96),
            "P": np.full(96, 78000.0),
            "ILWR": np.full(96, 250.0),
        }
    )
    out = compute_recent_meteo_summary(df, dt.date(2026, 12, 17))
    assert abs(out["snow24_mm"] - 12.0) < 1e-3
    assert abs(out["snow72_mm"] - 36.0) < 1e-3
    assert abs(out["wind72_dir_from_deg"] - 270.0) < 1.0
    assert out["wind_drift_idx"] > 30.0


def test_load_calibrated_v4_checkpoint_and_inference(tmp_path) -> None:
    """Ensure saved v4 DiffFractureSlabModel checkpoint round-trips cleanly through load_calibrated_model."""
    import torch

    from nivodiff.data.snowpack_io import collate_profiles, make_archetype_profile
    from nivodiff.live.forecaster import load_calibrated_model
    from nivodiff.models.fracture_net import DiffFractureSlabModel

    model = DiffFractureSlabModel(
        terrain_dim=15,
        n_quadrature=5,
        base_sigma=0.25,
        learnable_constitutive=True,
        learn_terrain_variability=True,
        use_wind_slab=True,
        use_overburden_sintering=True,
        hidden_dim=24,
        max_abs_log_delta=1.2,
    )
    ckpt_file = tmp_path / "test_v4.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "terrain_dim": 15,
            "scaler_mean": [0.0] * 15,
            "scaler_scale": [1.0] * 15,
        },
        ckpt_file,
    )
    loaded, sc_mean, sc_scale = load_calibrated_model(ckpt_file)
    assert sc_mean.shape == (15,) and sc_scale.shape == (15,)

    batch = collate_profiles([make_archetype_profile("persistent_slab")])
    with torch.no_grad():
        pred = loaded(
            batch,
            torch.tensor([38.0]),
            terrain_features=torch.zeros((1, 15)),
            wind_drift_raw=torch.tensor([10.0]),
            lee_alignment=torch.tensor([0.8]),
            winstral_sx_deg=torch.tensor([12.0]),
            snow72_raw=torch.tensor([25.0]),
        )
    p_val = float(pred.prob[0].item())
    assert 0.0 < p_val < 1.0


def test_hybrid_live_bundle_b4_b8_b9_inference(tmp_path) -> None:
    """Verify live HybridLiveBundle outputs finite calibrated B4, B8 (0% BERA), and B9 (BERA + Hybrid)."""
    import torch
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from nivodiff.data.snowpack_io import make_archetype_profile
    from nivodiff.live.forecaster import load_hybrid_live_bundle
    from nivodiff.models.fracture_net import DiffFractureSlabModel

    rng = np.random.default_rng(0)
    X_fake_hyb = rng.normal(size=(80, 41)).astype(np.float32)
    y_fake = (X_fake_hyb[:, 0] > 0.0).astype(int)
    b8_gbdt = HistGradientBoostingClassifier(max_depth=2, max_iter=15, min_samples_leaf=10, random_state=0).fit(
        X_fake_hyb, y_fake
    )

    X_fake_bera = np.column_stack([rng.integers(1, 5, size=80), rng.integers(0, 2, size=80), rng.integers(0, 5, size=80)])
    b1_scaler = StandardScaler().fit(X_fake_bera)
    b1_logreg = LogisticRegression(class_weight="balanced", max_iter=200).fit(b1_scaler.transform(X_fake_bera), y_fake)

    model = DiffFractureSlabModel(
        terrain_dim=15,
        n_quadrature=5,
        base_sigma=0.25,
        learnable_constitutive=True,
        learn_terrain_variability=True,
        use_wind_slab=True,
        use_overburden_sintering=True,
        hidden_dim=24,
        max_abs_log_delta=1.2,
    )
    ckpt_file = tmp_path / "test_hybrid_v4.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "terrain_dim": 15,
            "scaler_mean": [0.0] * 15,
            "scaler_scale": [1.0] * 15,
            "b8_gbdt": b8_gbdt,
            "b1_scaler": b1_scaler,
            "b1_logreg": b1_logreg,
            "b8_weight_b4": 0.30,
            "b9_weight_bera": 0.50,
        },
        ckpt_file,
    )

    bundle = load_hybrid_live_bundle(ckpt_file)
    profs = [make_archetype_profile("persistent_slab"), make_archetype_profile("well_bonded_spring_dry")]
    out = bundle.predict_grid(
        profiles=profs,
        slopes=np.array([38.0, 32.0], dtype=np.float32),
        X_tw_raw=np.zeros((2, 15), dtype=np.float32),
        wind_drift_raw=np.array([15.0, 0.0], dtype=np.float32),
        lee=np.array([0.8, -0.5], dtype=np.float32),
        sx=np.array([12.0, -8.0], dtype=np.float32),
        snow72_raw=np.array([25.0, 0.0], dtype=np.float32),
        X_bera_raw=np.array([[3.0, 1.0, 3.0], [2.0, 0.0, 0.0]], dtype=np.float32),
    )
    for k in ("p_b4", "p_b8", "p_b9", "p_b1"):
        arr = out[k]
        assert arr is not None and arr.shape == (2,)
        assert np.all((arr > 0.0) & (arr < 1.0))
    # Verify exact convex B9 = 0.5 * B1 + 0.5 * B8 identity
    assert np.allclose(out["p_b9"], 0.5 * out["p_b1"] + 0.5 * out["p_b8"], atol=1e-6)


