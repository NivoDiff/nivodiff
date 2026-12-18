"""Unit tests for SLF SNOWPACK 3.7.0 runner, .pro parsing, and CSR archive loader."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from nivodiff.data.snowpack_io import parse_snowpack_pro
from nivodiff.data.snowpack_runner import (
    SimulationResult,
    SnowpackArchive,
    build_snowpack_archive,
    compute_ilwr_konzelmann,
    open_meteo_to_dataframe,
    summarize_archive,
    utm_zone_for_lon_lat,
    write_bare_ground_sno_files,
    write_smet_file,
    write_snowpack_ini,
)


def test_compute_ilwr_konzelmann_physics() -> None:
    ta = np.array([258.15, 268.15, 268.15, 273.15])
    rh = np.array([0.60, 0.70, 0.70, 0.90])
    cc = np.array([0.0, 0.0, 1.0, 1.0])
    ilwr = compute_ilwr_konzelmann(ta, rh, cc)
    # Cold clear night should radiate below 200 W/m^2 (enabling radiative cooling & faceting)
    assert 130.0 < ilwr[0] < 190.0
    # Overcast must emit strictly more longwave than clear sky at the same TA/RH
    assert ilwr[2] > ilwr[1] + 50.0
    # Warmer humid overcast near 0 C should be ~295-315 W/m^2
    assert 285.0 < ilwr[3] < 325.0


def test_parse_snowpack_pro_real_370_format_and_edge_cases(tmp_path: Path) -> None:
    """Verify parser handles 0513 having n_elem+1, negative soil heights, missing 0506, and -999."""
    pro_text = """[STATION_PARAMETERS]
StationName= Belledonne_2500m_N
[DATA]
0500,01.10.2023 06:00:00
0501,1,0
0500,15.02.2024 06:00:00
0501,5,-20.0,-5.0,30.0,35.0,85.0
0502,5,1600.0,1500.0,340.0,150.0,260.0
0503,5,0.5,0.1,-1.0,-4.5,-8.0
0512,5,-999,-999,1.2,3.2,0.5
0513,6,-999,-999,772,440,330,0
"""
    p = tmp_path / "real370.pro"
    p.write_text(pro_text, encoding="utf-8")
    profs = parse_snowpack_pro(p)
    # Bare-ground record on 01.10.2023 is skipped; 15.02.2024 has 3 snow layers above 2 soil layers
    assert len(profs) == 1
    prof = profs[0]
    assert prof.num_layers == 3
    assert prof.timestamp == "15.02.2024 06:00:00"
    # Top-to-bottom thicknesses: top slab 0.50m (85-35), middle FC 0.05m (35-30), base MF 0.30m (30-0)
    assert np.allclose(prof.thickness, [0.50, 0.05, 0.30], atol=1e-4)
    assert np.allclose(prof.density, [260.0, 150.0, 340.0], atol=1e-3)
    assert np.allclose(prof.lwc, [0.0, 0.0, 0.0], atol=1e-6)  # missing 0506 defaults to 0
    # Grain types top-to-bottom: 330->RG(2), 440->FC(3), 772->MF(6)
    assert prof.grain_type.tolist() == [2, 3, 6]


def test_smet_sno_ini_generation_and_archive_roundtrip(tmp_path: Path) -> None:
    payload = {
        "hourly": {
            "time": ["2024-01-01T00:00", "2024-01-01T01:00", "2024-01-01T02:00"],
            "temperature_2m": [-6.0, -6.5, -7.0],
            "relative_humidity_2m": [80, 82, 85],
            "precipitation": [0.0, 1.2, 0.5],
            "wind_speed_10m": [2.5, 3.0, 2.0],
            "wind_direction_10m": [270, 280, 290],
            "shortwave_radiation": [0.0, 0.0, 0.0],
            "cloud_cover": [50, 90, 10],
            "surface_pressure": [750.0, 749.5, 750.2],
        }
    }
    df = open_meteo_to_dataframe(payload)
    assert len(df) == 3
    assert np.allclose(df["TA"].to_numpy(), [267.15, 266.65, 266.15])
    assert np.allclose(df["P"].to_numpy(), [75000.0, 74950.0, 75020.0])

    in_dir = tmp_path / "input"
    out_dir = tmp_path / "output"
    smet = write_smet_file(df, in_dir / "BEL2500.smet", "BEL2500", "Belledonne_2500m", 45.3, 6.05, 2500.0)
    snos = write_bare_ground_sno_files(in_dir, "BEL2500", "Belledonne_2500m", 45.3, 6.05, 2500.0, "2024-01-01T00:00")
    ini = write_snowpack_ini(tmp_path / "run.ini", in_dir, out_dir, "BEL2500", "test", utm_zone_for_lon_lat(6.05, 45.3))
    assert smet.exists()
    assert len(snos) == 5
    assert ini.exists()
    assert "NUMBER_SLOPES = 5" in ini.read_text(encoding="utf-8")

    # Build a synthetic .pro and test CSR archive packing + lookup
    pro_path = out_dir / "BEL25001_test.pro"
    pro_path.write_text(
        "[DATA]\n"
        "0500,15.02.2024 06:00:00\n"
        "0501,3,40.0,45.0,95.0\n"
        "0502,3,320.0,160.0,250.0\n"
        "0503,3,-1.5,-4.0,-7.0\n"
        "0506,3,0.0,0.0,0.0\n"
        "0512,3,1.0,2.5,0.5\n"
        "0513,4,330,440,220,0\n",
        encoding="utf-8",
    )
    sim_res = SimulationResult(
        massif="belledonne",
        elevation_m=2500,
        season="2023-2024",
        station_id="BEL2500",
        pro_files={"N": pro_path},
        returncode=0,
        duration_s=1.0,
        stdout="",
        stderr="",
    )
    archive_dir = tmp_path / "archive"
    idx_df, idx_path, npz_path = build_snowpack_archive([sim_res], out_dir=archive_dir)
    assert len(idx_df) == 1
    assert idx_path.exists() and npz_path.exists()

    archive = SnowpackArchive(archive_dir=archive_dir)
    prof = archive.get_profile("belledonne", 2500, "N", "2024-02-15")
    assert prof is not None
    assert prof.num_layers == 3
    assert abs(prof.total_depth - 0.95) < 1e-4
    assert prof.grain_type.tolist() == [1, 3, 2]  # DF, FC, RG top-to-bottom

    batch, keys = archive.get_profiles_batch([("belledonne", 2500, "N", "2024-02-15")])
    assert len(keys) == 1
    assert batch.thickness.shape == (1, 3)

    stats = summarize_archive(archive)
    assert stats["num_profiles"] == 1
    assert stats["pct_profiles_with_pwl"] == 100.0
