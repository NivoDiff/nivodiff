"""Unit & strict-causality tests for temporal SNOWPACK 24h-7d dynamics extraction."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from nivodiff.data.bera_text import compute_bera_trend_from_history_map
from nivodiff.data.snowpack_dynamics import (
    SNOWPACK_DYNAMICS_ALL_COLS,
    SNOWPACK_DYNAMICS_TOP6_COLS,
    compute_dynamics_for_date,
    extract_snowpack_dynamics_matrix,
    parse_pro_daily_summaries,
    select_dynamics_cols,
)


def _write_synthetic_pro(path: Path, blocks: list[tuple[str, list[float], list[float], list[float], float, float]]) -> None:
    lines = ["[STATION_PARAMETERS]", "StationName=TEST", "[DATA]"]
    for ts, heights_cm, rhos, temps_c, sn38, sk38 in blocks:
        n = len(rhos)
        lines.append(f"0500,{ts}")
        lines.append("0501," + str(len(heights_cm)) + "," + ",".join(f"{h:.1f}" for h in heights_cm))
        lines.append("0502," + str(n) + "," + ",".join(f"{r:.1f}" for r in rhos))
        lines.append("0503," + str(n) + "," + ",".join(f"{t:.1f}" for t in temps_c))
        lines.append("0506," + str(n) + "," + ",".join("0.0" for _ in range(n)))
        lines.append("0513," + str(n + 1) + "," + ",".join("440" for _ in range(n)) + ",0")
        lines.append(f"0530,8,0,0,0,2.5,0,{sn38:.3f},0,{sk38:.3f}")
        lines.append("0606," + str(n + 1) + "," + ",".join("0.40" for _ in range(n)) + ",0")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_snowpack_dynamics_strict_causality_and_storm_vs_settlement(tmp_path: Path) -> None:
    pro = tmp_path / "test_station.pro"
    # Day 1..3: stable 60 cm pack (SWE = 120 kg/m^2, rho=200, Sn38=4.0, Sk38=3.0)
    # Day 4 (2025-01-13): big storm adds +30 cm fresh snow (rho=120 -> +36 kg/m^2 SWE, Sn38=1.2, Sk38=0.8)
    # Day 5 (2025-01-14, FUTURE relative to Day 4): massive melt/reset — MUST NOT leak into Day 4!
    blocks = [
        ("10.01.2025 06:00:00", [0.0, 30.0, 60.0], [200.0, 200.0], [-2.0, -8.0], 4.0, 3.0),
        ("11.01.2025 06:00:00", [0.0, 30.0, 60.0], [200.0, 200.0], [-2.0, -8.0], 4.0, 3.0),
        ("12.01.2025 06:00:00", [0.0, 30.0, 60.0], [200.0, 200.0], [-2.0, -8.0], 4.0, 3.0),
        ("13.01.2025 06:00:00", [0.0, 30.0, 60.0, 90.0], [200.0, 200.0, 120.0], [-2.0, -5.0, -10.0], 1.2, 0.8),
        ("14.01.2025 06:00:00", [0.0, 10.0], [450.0], [0.0], 9.0, 9.0),
    ]
    _write_synthetic_pro(pro, blocks)
    daily_full = parse_pro_daily_summaries(pro)
    dyn_with_future = compute_dynamics_for_date(daily_full, "2025-01-13")

    # Truncated file without Day 5 must give BIT-IDENTICAL result for Day 4 (zero future leakage!)
    pro_trunc = tmp_path / "test_station_trunc.pro"
    _write_synthetic_pro(pro_trunc, blocks[:4])
    dyn_causal = compute_dynamics_for_date(parse_pro_daily_summaries(pro_trunc), "2025-01-13")
    assert np.allclose(dyn_with_future, dyn_causal, atol=1e-6)

    idx = {c: i for i, c in enumerate(SNOWPACK_DYNAMICS_ALL_COLS)}
    assert abs(float(dyn_causal[idx["sp_d_hs_1d"]]) - 0.30) < 1e-4
    assert abs(float(dyn_causal[idx["sp_d_hs_3d"]]) - 0.30) < 1e-4
    assert float(dyn_causal[idx["sp_d_swe_3d"]]) > 0.25  # +36 / 120 = +0.30
    assert float(dyn_causal[idx["sp_days_since_load"]]) == 0.0  # storm happened today!
    assert float(dyn_causal[idx["sp_d_sn38_3d"]]) > 1.0  # risk jumped (-log(1.2) - -log(4.0) = +1.20)
    assert float(dyn_causal[idx["sp_d_rho_top30_3d"]]) < -50.0  # fresh light snow dropped surface density
    assert float(dyn_causal[idx["sp_tg_mean_7d"]]) > 5.0  # ~9.5 K/m gradient

    # Matrix API + top6 slicer parity
    mat = extract_snowpack_dynamics_matrix([str(pro)], ["2025-01-13"], max_workers=1)
    assert mat.shape == (1, 13)
    assert np.allclose(mat[0], dyn_causal, atol=1e-6)
    sub = select_dynamics_cols(mat, SNOWPACK_DYNAMICS_TOP6_COLS)
    assert sub.shape == (1, 6)


def test_python_bera_trend_from_history_map_matches_node_and_gap_safety() -> None:
    hist = {"2025-01-10": 2, "2025-01-11": 3, "2025-01-12": 4}
    t1, t3, m3, g7 = compute_bera_trend_from_history_map(hist, "2025-01-12", 4.0)
    assert t1 == 1.0
    assert abs(t3 - 1.5) < 1e-6
    assert m3 == 4.0
    assert abs(g7 - (2.0 / 3.0)) < 1e-6

    # 10-day gap resets causal trends cleanly
    t1g, t3g, m3g, g7g = compute_bera_trend_from_history_map(hist, "2025-01-22", 2.0)
    assert (t1g, t3g, m3g, g7g) == (0.0, 0.0, 2.0, 0.0)


def test_hybrid_live_bundle_column_order_dynamics_and_bera_trends() -> None:
    """Verify HybridLiveBundle.predict_grid exact column layout:
    [X_51, X_niv(8), X_sp_dyn(k), X_bera(5), X_bera_text7(7), X_bera_trends(4)].
    """
    from nivodiff.data.snowpack_io import SnowProfile
    from nivodiff.models.fracture_net import DiffFractureSlabModel
    from nivodiff.models.hybrid import HybridLiveBundle

    captured: dict[str, np.ndarray] = {}

    class _RecordingGBDT:
        def __init__(self, key: str, n_features: int) -> None:
            self.key = key
            self.n_features_in_ = n_features

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            captured[self.key] = np.asarray(X, dtype=np.float32).copy()
            p = np.full(len(X), 0.25, dtype=np.float64)
            return np.column_stack([1.0 - p, p])

    prof = SnowProfile(
        thickness=np.array([0.20, 0.05, 0.40], dtype=np.float32),
        density=np.array([180.0, 140.0, 280.0], dtype=np.float32),
        grain_type=np.array([1, 4, 2], dtype=np.int64),
        grain_size=np.array([0.5, 1.5, 0.8], dtype=np.float32),
        lwc=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        temperature=np.array([-6.0, -5.0, -3.0], dtype=np.float32),
    )
    b4 = DiffFractureSlabModel(terrain_dim=15, n_quadrature=5, use_richter_fwl=True, use_ski_penetration=True, use_depth_window=True)
    b4.eval()
    dyn_cols = ("sp_d_sn38_3d", "sp_d_rc_3d")
    bundle = HybridLiveBundle(
        b4_model=b4,
        scaler_mean=np.zeros(15, dtype=np.float32),
        scaler_scale=np.ones(15, dtype=np.float32),
        b8_gbdt=_RecordingGBDT("b8", 59 + len(dyn_cols)),
        b9_gbdt=_RecordingGBDT("b9", 59 + len(dyn_cols) + 5 + 7 + 4),
        uses_native_stability=True,
        uses_surface_kinematics=True,
        uses_weac3=True,
        uses_nivose_ri=True,
        uses_snowpack_dynamics=True,
        snowpack_dynamics_cols=dyn_cols,
        uses_bera_text=True,
        uses_bera_trends=True,
        b8_weight_b4=0.0,
        b9_weight_b4=0.0,
    )

    x_niv = np.full((1, 8), 11.0, dtype=np.float32)
    x_dyn = np.array([[1.25, -0.75]], dtype=np.float32)
    x_bera = np.array([[3.0, 1.0, 3.0, 3.0, 0.0]], dtype=np.float32)
    x_btxt = np.array([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.77]], dtype=np.float32)
    x_btrd = np.array([[1.0, 1.5, 4.0, 0.67]], dtype=np.float32)

    bundle.predict_grid(
        profiles=[prof],
        slopes=np.array([35.0], dtype=np.float32),
        X_tw_raw=np.zeros((1, 15), dtype=np.float32),
        wind_drift_raw=np.array([5.0], dtype=np.float32),
        lee=np.array([0.5], dtype=np.float32),
        sx=np.array([4.0], dtype=np.float32),
        snow72_raw=np.array([15.0], dtype=np.float32),
        X_bera_raw=x_bera,
        X_native_raw=np.zeros((1, 5), dtype=np.float32),
        X_kin_raw=np.zeros((1, 2), dtype=np.float32),
        X_nivose_raw=x_niv,
        X_bera_text_raw=x_btxt,
        X_sp_dynamics_raw=x_dyn,
        X_bera_trends_raw=x_btrd,
    )

    assert captured["b8"].shape == (1, 61)
    assert captured["b9"].shape == (1, 77)
    assert np.allclose(captured["b8"][:, 51:59], x_niv)
    assert np.allclose(captured["b8"][:, 59:61], x_dyn)
    assert np.allclose(captured["b9"][:, 59:61], x_dyn)
    assert np.allclose(captured["b9"][:, 61:66], x_bera)
    assert np.allclose(captured["b9"][:, 66:73], x_btxt)
    assert np.allclose(captured["b9"][:, 73:77], x_btrd)

