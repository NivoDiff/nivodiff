"""Strict causality and physical sanity unit tests for nivose_recal.py (NivoDiff v5)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nivodiff.data.massifs import ALL_FRANCE_MASSIFS
from nivodiff.data.nivose_recal import (
    MASSIF_TO_NIVOSE,
    NIVOSE_STATIONS,
    apply_causal_temperature_recal,
    apply_nivose_wind_recal_hourly,
    compute_causal_precip_factor,
    despike_nivose_causal,
    pro_timestamp_to_ymd,
    transfer_forcing_to_elevation,
)


def test_all_36_massifs_mapped_to_valid_nivose_stations() -> None:
    assert set(MASSIF_TO_NIVOSE.keys()) == set(ALL_FRANCE_MASSIFS.keys())
    for mk, sid in MASSIF_TO_NIVOSE.items():
        assert sid in NIVOSE_STATIONS, f"Massif {mk} mapped to unknown station {sid}"


def test_pro_timestamp_to_ymd() -> None:
    assert pro_timestamp_to_ymd("08.02.2023 06:00:00") == "2023-02-08"
    assert pro_timestamp_to_ymd("2024-12-22T06:00:00Z") == "2024-12-22"


def test_strict_causality_no_future_leakage() -> None:
    """Perturbing future Nivôse observations on day >= T must NEVER change outputs on day < T."""
    hours = pd.date_range("2024-12-01", periods=240, freq="h", tz="UTC")
    meteo = pd.DataFrame(
        {
            "timestamp": hours,
            "temperature_c": np.linspace(-5.0, -1.0, len(hours)),
            "precip_mm": np.full(len(hours), 0.5),
            "pressure_hpa": np.full(len(hours), 780.0),
        }
    )
    niv1 = pd.DataFrame(
        {
            "timestamp": hours,
            "hs_m": np.linspace(0.5, 1.2, len(hours)),
            "t_c": np.linspace(-3.0, 0.5, len(hours)),
            "rh_pct": np.full(len(hours), 75.0),
            "ff_ms": np.full(len(hours), 3.0),
            "dd_deg": np.full(len(hours), 270.0),
        }
    )
    niv2 = niv1.copy()
    # Massively perturb future hours >= 120 (day 6 onward)
    niv2.loc[120:, "t_c"] += 15.0
    niv2.loc[120:, "hs_m"] = 3.5

    qc1 = despike_nivose_causal(niv1)
    qc2 = despike_nivose_causal(niv2)
    assert np.allclose(qc1["hs_clean_m"].iloc[:120], qc2["hs_clean_m"].iloc[:120], equal_nan=True)

    _, dt1 = apply_causal_temperature_recal(meteo, qc1)
    _, dt2 = apply_causal_temperature_recal(meteo, qc2)
    # Because dT is shifted by 1h, even hour 120 itself must remain identical!
    assert np.allclose(dt1.iloc[:121], dt2.iloc[:121], atol=1e-12)

    # Daily k_p(d) strict causality check
    days = pd.date_range("2024-12-01", periods=30, freq="D").strftime("%Y-%m-%d")
    sim0 = pd.Series(np.linspace(0.3, 1.0, 30), index=days)
    obs1 = pd.Series(np.linspace(0.4, 1.3, 30), index=days)
    obs2 = obs1.copy()
    obs2.iloc[15:] = 2.8  # massive future jump on day index 15

    k1 = compute_causal_precip_factor(obs1, sim0)
    k2 = compute_causal_precip_factor(obs2, sim0)
    # Day 15 itself must NOT see obs2[15] because k_p shifts by 1 day!
    assert np.allclose(k1.iloc[:16], k2.iloc[:16], atol=1e-12)
    assert k1.min() >= 0.35 and k1.max() <= 2.40


def test_despike_removes_isolated_ultrasonic_glitch() -> None:
    hours = pd.date_range("2025-01-10", periods=12, freq="h", tz="UTC")
    hs = np.full(12, 1.10)
    hs[6] = 2.50  # isolated +140 cm ultrasonic spike
    df = pd.DataFrame(
        {"timestamp": hours, "hs_m": hs, "t_c": -4.0, "rh_pct": 80.0, "ff_ms": 2.0, "dd_deg": 180.0}
    )
    qc = despike_nivose_causal(df)
    assert abs(float(qc["hs_clean_m"].iloc[6]) - 1.10) < 0.05


def test_elevation_transfer_physics() -> None:
    hours = pd.date_range("2025-01-10", periods=6, freq="h", tz="UTC")
    df = pd.DataFrame(
        {
            "timestamp": hours,
            "temperature_c": -2.0,
            "TA": 271.15,
            "RH": 0.75,
            "cloud_pct": 50.0,
            "ILWR": 240.0,
            "precip_mm": 2.0,
            "PSUM": 2.0,
            "pressure_hpa": 780.0,
            "P": 78000.0,
        }
    )
    hi = transfer_forcing_to_elevation(df, z_niv_m=2000.0, z_target_m=2500.0)
    assert np.allclose(hi["temperature_c"], -5.0)
    assert np.allclose(hi["TA"], 268.15)
    assert float(hi["PSUM"].iloc[0]) > 2.0
    assert np.allclose(hi["PSUM"], hi["precip_mm"])
    assert float(hi["P"].iloc[0]) < 78000.0
    assert float(hi["ILWR"].iloc[0]) != 240.0


def test_nivose_wind_recal_strict_causality_and_antirime() -> None:
    hours = pd.date_range("2024-12-01", periods=240, freq="h", tz="UTC")
    rng = np.random.default_rng(42)
    vw_era = np.clip(1.2 + 0.4 * rng.standard_normal(len(hours)), 0.3, 4.0)
    meteo = pd.DataFrame(
        {
            "timestamp": hours,
            "VW": vw_era,
            "wind_speed_ms": vw_era,
            "temperature_c": -3.0,
            "TA": 270.15,
            "RH": 0.75,
            "cloud_pct": 50.0,
            "ILWR": 240.0,
            "precip_mm": 0.5,
            "PSUM": 0.5,
            "pressure_hpa": 780.0,
            "P": 78000.0,
        }
    )
    ff1 = np.clip(2.4 * np.power(vw_era, 1.15), 0.2, 20.0)
    # Inject a 15-hour rimed-anemometer outage (exact 0.0 m/s) starting at hour 72 and a NaN gap at hour 96..100
    ff1[72:87] = 0.0
    ff1[96:101] = np.nan
    niv1 = pd.DataFrame({"timestamp": hours, "ff_ms": ff1})

    niv2 = niv1.copy()
    # Massively perturb future hours >= 120 (day 6 onward)
    niv2.loc[120:, "ff_ms"] = 18.0

    out1 = apply_nivose_wind_recal_hourly(meteo, niv1, rime_hours=12)
    out2 = apply_nivose_wind_recal_hourly(meteo, niv2, rime_hours=12)

    # 1) Strict causality: hours < 120 must be bit-for-bit identical despite massive future perturbation
    assert np.allclose(out1["VW"].iloc[:120], out2["VW"].iloc[:120], atol=1e-12)
    assert np.allclose(out1["VW"], out1["wind_speed_ms"], atol=1e-12)

    # 2) Anti-riming: first 11 zeros (hours 72..82) stay 0.0 (could be genuine calm),
    #    while hour 83..86 (>= 12th consecutive zero) are replaced by positive causal ERA5 power-law!
    assert np.allclose(out1["VW"].iloc[72:83], 0.0)
    assert float(out1["VW"].iloc[83:87].min()) > 0.5

    # 3) Missing hours 96..100 are cleanly gap-filled (no NaNs)
    assert np.all(np.isfinite(out1["VW"]))
    assert float(out1["VW"].iloc[96:101].min()) > 0.5

    # 4) Elevation transfer with orog_wind_per_km scales VW and wind_speed_ms consistently
    hi = transfer_forcing_to_elevation(out1, z_niv_m=2000.0, z_target_m=2500.0, orog_wind_per_km=0.10)
    assert np.allclose(hi["VW"], np.clip(out1["VW"] * 1.05, 0.0, 25.0))
    assert np.allclose(hi["VW"], hi["wind_speed_ms"])
