"""Comprehensive unit & parity tests for NivoDiff v5e (SAFRAN-lite OI + 8 range-invariant Nivôse features)."""

from __future__ import annotations

import datetime as dt
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

from nivodiff.data.safran_lite import (
    NIVOSE_RI_COLS,
    SafranLiteOI,
    _parse_year_span_from_hor_key,
    causal_antirime_wind,
    eval_nivose_ri_pixels,
)
from nivodiff.data.snowpack_io import make_archetype_profile
from nivodiff.eval.calibration import PlattCalibrator
from nivodiff.live.forecaster import load_hybrid_live_bundle
from nivodiff.models.fracture_net import DiffFractureSlabModel
from nivodiff.models.hybrid import HybridLiveBundle


def _make_synthetic_oi_inputs(n_days: int = 8) -> tuple[pd.DatetimeIndex, dict, dict, dict]:
    grid_ts = pd.date_range("2026-12-10T00:00:00Z", periods=n_days * 24, freq="h", tz="UTC")
    hrs = np.arange(len(grid_ts), dtype=np.float64)
    diurnal = np.sin(2.0 * np.pi * (hrs % 24 - 8.0) / 24.0)
    iswr = np.clip(450.0 * np.sin(np.pi * np.clip((hrs % 24 - 7.0) / 10.0, 0.0, 1.0)), 0.0, 600.0)

    def _syn_df(t_base: float, rh_base: float = 80.0, vw_base: float = 2.0) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "timestamp": grid_ts,
                "temperature_c": t_base + 3.0 * diurnal,
                "rh_pct": np.clip(rh_base - 10.0 * diurnal, 20.0, 100.0),
                "precip_mm": np.where((hrs >= 48) & (hrs < 72), 1.0, 0.0),
                "VW": np.full(len(grid_ts), vw_base),
                "DW": np.full(len(grid_ts), 270.0),
                "iswr_wm2": iswr,
                "cloud_pct": np.full(len(grid_ts), 40.0),
                "pressure_hpa": np.full(len(grid_ts), 785.0),
            }
        )

    # 3 stations near Belledonne spanning 1325 m (Col de Porte), 2240 m (Aigleton), 2970 m (Les Ecrins)
    niv_dfs = {}
    era_st_dfs = {}
    for sid, t_obs, hs0, hs_gain, vw_obs in (
        ("38472403", 1.5, 0.50, 0.15, 2.0),   # Col de Porte 1325 m
        ("38005402", -3.8, 1.20, 0.35, 6.5),  # Aigleton 2240 m
        ("38375402", -8.0, 1.80, 0.40, 8.0),  # Les Ecrins 2970 m
    ):
        hs_vec = hs0 + np.clip((hrs - 48.0) / 24.0, 0.0, 1.0) * hs_gain
        niv_dfs[sid] = pd.DataFrame(
            {
                "timestamp": grid_ts,
                "hs_m": hs_vec,
                "hs_clean_m": hs_vec,
                "t_c": t_obs + 2.5 * diurnal,
                "rh_pct": np.clip(65.0 - 8.0 * diurnal, 15.0, 95.0),
                "ff_ms": np.full(len(grid_ts), vw_obs),
                "dd_deg": np.full(len(grid_ts), 270.0),
            }
        )
        # ERA5 artificially -4 °C cold-biased at station
        era_st_dfs[sid] = _syn_df(t_obs - 4.0, rh_base=85.0, vw_base=1.8)

    era_m_dfs = {"belledonne": _syn_df(-7.0, rh_base=88.0, vw_base=1.9)}
    return grid_ts, niv_dfs, era_st_dfs, era_m_dfs


def test_parse_hor_year_span_handles_2027_rollover() -> None:
    assert _parse_year_span_from_hor_key("H_38_latest-2025-2026.csv.gz") == (2025, 2026)
    assert _parse_year_span_from_hor_key("H_38_latest-2026-2027.csv.gz") == (2026, 2027)
    assert _parse_year_span_from_hor_key("H_73_previous-2020-2025.csv.gz") == (2020, 2025)
    assert _parse_year_span_from_hor_key("H_73_2010-2019.csv.gz") == (2010, 2019)
    assert _parse_year_span_from_hor_key("invalid.txt") is None


def test_causal_antirime_wind_blocks_frozen_anemometer() -> None:
    ff = np.array([4.0, 2.0] + [0.0] * 14 + [5.5], dtype=np.float64)
    cleaned = causal_antirime_wind(ff, rime_hours=12)
    assert cleaned[0] == 4.0 and cleaned[1] == 2.0
    # First 11 zeros remain valid calm wind; 12th..14th consecutive zeros are flagged frozen (NaN)
    assert np.all(cleaned[2:13] == 0.0)
    assert np.all(np.isnan(cleaned[13:16]))
    # Immediate recovery once anemometer unfreezes
    assert cleaned[16] == 5.5


def test_safran_lite_oi_debiases_cold_pool_and_handles_missing_nivose() -> None:
    grid_ts, niv_dfs, era_st_dfs, era_m_dfs = _make_synthetic_oi_inputs(n_days=6)
    oi = SafranLiteOI(grid_ts=grid_ts, nivose_dfs=niv_dfs, era_station_dfs=era_st_dfs, era_massif_dfs=era_m_dfs)
    df_2100 = oi.build_massif_hourly("belledonne", 2100)
    df_2500 = oi.build_massif_hourly("belledonne", 2500)

    # All SMET columns finite and physically bounded
    for col in ("TA", "RH", "VW", "DW", "ISWR", "ILWR", "PSUM", "P"):
        assert np.all(np.isfinite(df_2100[col].to_numpy())), f"Non-finite {col}"
        assert np.all(np.isfinite(df_2500[col].to_numpy())), f"Non-finite {col}"

    # Cold-pool debiasing lifts -7 °C ERA5 close to real ~-3 °C Belledonne 2100m, and 2500m is colder than 2100m
    assert -4.5 < float(df_2100["temperature_c"].mean()) < -1.5
    assert float(df_2500["temperature_c"].mean()) < float(df_2100["temperature_c"].mean()) - 1.5
    # Orographic precipitation scaling increases precipitation at 2500m vs 2100m
    assert float(df_2500["PSUM"].sum()) > float(df_2100["PSUM"].sum())

    # Graceful fallback when all Nivôses are missing/NaN (e.g. telemetry outage) -> zero NaNs!
    oi_empty = SafranLiteOI(grid_ts=grid_ts, nivose_dfs={}, era_station_dfs=era_st_dfs, era_massif_dfs=era_m_dfs)
    df_fb = oi_empty.build_massif_hourly("belledonne", 2100)
    for col in ("TA", "RH", "VW", "DW", "ISWR", "ILWR", "PSUM", "P"):
        assert np.all(np.isfinite(df_fb[col].to_numpy())), f"Fallback non-finite {col}"


def test_train_vs_live_nivose_ri_exact_parity() -> None:
    """Verify training `compute_nivose_ri_for_dataframe` and live `eval_nivose_ri_pixels` match identically."""
    grid_ts, niv_dfs, era_st_dfs, era_m_dfs = _make_synthetic_oi_inputs(n_days=7)
    oi = SafranLiteOI(grid_ts=grid_ts, nivose_dfs=niv_dfs, era_station_dfs=era_st_dfs, era_massif_dfs=era_m_dfs)

    target_day = dt.date(2026, 12, 14)
    df_pts = pd.DataFrame(
        {
            "massif": ["belledonne", "belledonne", "belledonne"],
            "event_date": [pd.Timestamp("2026-12-14")] * 3,
            "elevation_max": [1800.0, 2240.0, 2850.0],
            "dem_elevation_m": [1800.0, 2240.0, 2850.0],
            "dem_slope_deg": [28.0, 36.0, 41.0],
            "lee_alignment": [-0.5, 0.85, 0.30],
        }
    )

    X_train = oi.compute_nivose_ri_for_dataframe(df_pts)
    live_states = oi.compute_live_morning_states(target_day, massifs=["belledonne"])
    X_live = eval_nivose_ri_pixels(
        live_states["belledonne"],
        z_m=df_pts["elevation_max"].to_numpy(),
        slope_deg=df_pts["dem_slope_deg"].to_numpy(),
        lee_alignment=df_pts["lee_alignment"].to_numpy(),
        is_d3=False,
    )

    assert X_train.shape == (3, len(NIVOSE_RI_COLS))
    assert X_live.shape == (3, len(NIVOSE_RI_COLS))
    assert np.allclose(X_train, X_live, atol=1e-3), f"Train vs live mismatch:\n{X_train}\nvs\n{X_live}"
    # Physical checks: leeward steep slope has strictly higher lee_drift (col 5) than windward slope
    assert X_live[1, 5] > X_live[2, 5] > X_live[0, 5] == 0.0
    # Higher altitude is strictly colder at 06:00 UTC (col 7)
    assert X_live[0, 7] > X_live[1, 7] > X_live[2, 7]


def test_v5e_hybrid_bundle_59_64_roundtrip(tmp_path) -> None:
    """Verify v5e HybridLiveBundle (uses_nivose_ri=True) saves, loads, and predicts with 59/64 features."""
    rng = np.random.default_rng(7)
    X_hyb_59 = rng.normal(size=(100, 59)).astype(np.float32)
    X_b5 = rng.integers(1, 5, size=(100, 5)).astype(np.float32)
    y = (X_hyb_59[:, 0] + 0.5 * X_hyb_59[:, 56] + 0.3 * X_b5[:, 0] > 0.5).astype(int)

    b8_c = HistGradientBoostingClassifier(max_depth=2, max_iter=15, min_samples_leaf=10, random_state=0).fit(X_hyb_59, y)
    b8_s = HistGradientBoostingClassifier(max_depth=2, max_iter=15, min_samples_leaf=10, random_state=1).fit(X_hyb_59, y)
    X_64 = np.hstack([X_hyb_59, X_b5])
    b9_c = HistGradientBoostingClassifier(max_depth=2, max_iter=15, min_samples_leaf=10, random_state=0).fit(X_64, y)
    b9_s = HistGradientBoostingClassifier(max_depth=2, max_iter=15, min_samples_leaf=10, random_state=1).fit(X_64, y)

    model = DiffFractureSlabModel(
        terrain_dim=15,
        n_quadrature=5,
        learnable_constitutive=True,
        learn_terrain_variability=False,
        use_wind_slab=True,
        use_overburden_sintering=False,
        use_richter_fwl=True,
        use_ski_penetration=True,
        use_depth_window=True,
        learn_cohesion_gate=True,
        hidden_dim=24,
    )
    ckpt_path = tmp_path / "test_v5e.pt"
    torch.save(
        {
            "version": "v5e",
            "model_state": model.state_dict(),
            "terrain_dim": 15,
            "learn_terrain_variability": False,
            "use_overburden_sintering": False,
            "use_richter_fwl": True,
            "use_ski_penetration": True,
            "use_depth_window": True,
            "learn_cohesion_gate": True,
            "scaler_mean": [0.0] * 15,
            "scaler_scale": [1.0] * 15,
            "b8_gbdt": b8_c,
            "b9_gbdt": b9_c,
            "b8_gbdt_skitour": b8_s,
            "b9_gbdt_skitour": b9_s,
            "b8_weight_skitour": 0.30,
            "b9_weight_skitour": 0.30,
            "uses_native_stability": True,
            "uses_surface_kinematics": True,
            "uses_weac3": True,
            "uses_nivose_ri": True,
            "b8_calibrator": PlattCalibrator(1.0, -0.4).to_dict(),
            "b9_calibrator": PlattCalibrator(1.0, -0.2).to_dict(),
            "b8_weight_b4": 0.0,
            "b9_weight_b4": 0.0,
        },
        ckpt_path,
    )

    bundle = load_hybrid_live_bundle(ckpt_path)
    assert isinstance(bundle, HybridLiveBundle)
    assert bundle.uses_nivose_ri is True

    profs = [make_archetype_profile("persistent_slab"), make_archetype_profile("well_bonded_spring_dry")]
    out = bundle.predict_grid(
        profiles=profs,
        slopes=np.array([38.0, 32.0], dtype=np.float32),
        X_tw_raw=np.zeros((2, 15), dtype=np.float32),
        wind_drift_raw=np.array([25.0, 0.0], dtype=np.float32),
        lee=np.array([0.8, -0.5], dtype=np.float32),
        sx=np.array([10.0, -4.0], dtype=np.float32),
        snow72_raw=np.array([35.0, 0.0], dtype=np.float32),
        X_bera_raw=np.array([[3.0, 1.0, 3.0, 3.0, 0.0], [1.0, 0.0, 0.0, 1.0, 0.0]], dtype=np.float32),
        X_nivose_raw=np.array(
            [[0.25, 0.45, 0.35, 0.0, 4.5, 0.40, -2.0, -6.0], [0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 2.0, 1.0]],
            dtype=np.float32,
        ),
    )
    for k in ("p_b4", "p_b8", "p_b8_emp", "p_b9", "p_b9_emp"):
        assert np.all(np.isfinite(out[k])) and np.all((out[k] > 0.0) & (out[k] < 1.0))

    # Omitting X_nivose_raw must fall back cleanly to zeros without raising
    out_fb = bundle.predict_grid(
        profiles=profs,
        slopes=np.array([38.0, 32.0], dtype=np.float32),
        X_tw_raw=np.zeros((2, 15), dtype=np.float32),
        wind_drift_raw=np.array([25.0, 0.0], dtype=np.float32),
        lee=np.array([0.8, -0.5], dtype=np.float32),
        sx=np.array([10.0, -4.0], dtype=np.float32),
        snow72_raw=np.array([35.0, 0.0], dtype=np.float32),
        X_bera_raw=np.array([[3.0, 1.0, 3.0, 3.0, 0.0], [1.0, 0.0, 0.0, 1.0, 0.0]], dtype=np.float32),
    )
    assert np.all(np.isfinite(out_fb["p_b9_emp"]))


def test_three_band_adaptive_elevations_and_vertical_weights() -> None:
    """Verify 3-band dry-slab adaptive elevations (2100/2500/[3000]), optional low band, and vertical weights."""
    from nivodiff.data.massifs import ALL_FRANCE_MASSIFS
    from nivodiff.data.snowpack_runner import (
        massif_elevations_m,
        nearest_massif_elevation_m,
        vertical_band_weights,
    )

    # Default dry-slab 3-band mode: Prealps / Basque / Corsica stay 2-band; 26 high massifs get 3000 m
    assert massif_elevations_m("chartreuse") == (2100, 2500)
    assert massif_elevations_m("vercors") == (2100, 2500)
    assert massif_elevations_m("pays_basque") == (2100, 2500)
    assert massif_elevations_m("mont_blanc") == (2100, 2500, 3000)
    assert massif_elevations_m("oisans") == (2100, 2500, 3000)
    assert massif_elevations_m("haute_bigorre") == (2100, 2500, 3000)
    n_high = sum(1 for mk in ALL_FRANCE_MASSIFS if 3000 in massif_elevations_m(mk))
    assert n_high == 26
    assert massif_elevations_m("mont_blanc", include_high_band=False) == (2100, 2500)
    # Optional low band reserved for future wet-snow modeling
    assert massif_elevations_m("chartreuse", include_low_band=True) == (1700, 2100, 2500)
    assert massif_elevations_m("mont_blanc", include_low_band=True) == (1700, 2100, 2500, 3000)

    # Nearest elevation snapping
    assert nearest_massif_elevation_m("mont_blanc", 1800) == 2100
    assert nearest_massif_elevation_m("mont_blanc", 2299) == 2100
    assert nearest_massif_elevation_m("mont_blanc", 2600) == 2500
    assert nearest_massif_elevation_m("mont_blanc", 2800) == 3000
    assert nearest_massif_elevation_m("chartreuse", 2800) == 2500

    # Piecewise-linear vertical weights across 3 bands (2100, 2500, 3000)
    z = np.array([1500.0, 2100.0, 2300.0, 2500.0, 2750.0, 3000.0, 3800.0])
    w = vertical_band_weights(z, [2100, 2500, 3000])
    assert w.shape == (len(z), 3)
    assert np.allclose(w.sum(axis=1), 1.0, atol=1e-6)
    assert np.allclose(w[0], [1.0, 0.0, 0.0])
    assert np.allclose(w[1], [1.0, 0.0, 0.0])
    assert np.allclose(w[2], [0.5, 0.5, 0.0])
    assert np.allclose(w[3], [0.0, 1.0, 0.0])
    assert np.allclose(w[4], [0.0, 0.5, 0.5])
    assert np.allclose(w[5], [0.0, 0.0, 1.0])
    assert np.allclose(w[6], [0.0, 0.0, 1.0])

    # Single-band & 2-band compatibility
    w1 = vertical_band_weights(z, [2500])
    assert np.allclose(w1, 1.0)
    w2 = vertical_band_weights(np.array([1800.0, 2300.0, 3100.0]), [2100, 2500])
    assert np.allclose(w2, [[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])

