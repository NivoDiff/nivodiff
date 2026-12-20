"""Unit & contract tests for AERIS S2M NetCDF ingestion, SAFRAN->SNOWPACK bridge, and REST client."""

from __future__ import annotations

from pathlib import Path
import struct
import zipfile

import netCDF4 as nc
import numpy as np
import pandas as pd
import pytest

from nivodiff.data.massifs import ALL_FRANCE_MASSIFS
from nivodiff.data.s2m import (
    KEY_TO_S2M_MASSIF_NUM,
    S2M_MASSIF_NUM_TO_KEY,
    discover_s2m_files,
    extract_s2m_pro_for_outings,
    extract_safran_hourly,
    safran_hourly_to_daily_features,
)
from nivodiff.data.snowpack_runner import write_smet_file
import sys

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scripts.s2m_aeris_client import (
    build_benchmark_batches,
    normalize_download_url,
    summarize_inventory,
    _safe_extract_zip,
)


def _write_synthetic_forcing_nc(path: Path, n_hours: int = 96) -> None:
    """Create a synthetic S2M FORCING_*.nc matching Vernay et al. (2022) Table 2 & 3."""
    with nc.Dataset(path, "w") as ds:
        ds.createDimension("time", n_hours)
        ds.createDimension("Number_of_points", 3)

        t = ds.createVariable("time", "f8", ("time",))
        t.units = "hours since 2023-01-10 06:00:00"
        t.calendar = "standard"
        t[:] = np.arange(n_hours, dtype=np.float64)

        m = ds.createVariable("massif_number", "i4", ("Number_of_points",))
        m[:] = [8, 8, 66]  # Belledonne (2100, 2400), Haute-Bigorre (2100)
        zs = ds.createVariable("ZS", "f4", ("Number_of_points",))
        zs[:] = [2100.0, 2400.0, 2100.0]
        sl = ds.createVariable("slope", "f4", ("Number_of_points",))
        sl[:] = [0.0, 0.0, 0.0]
        asp = ds.createVariable("aspect", "f4", ("Number_of_points",))
        asp[:] = [-1.0, -1.0, -1.0]

        def _v(name: str, val: float) -> None:
            v = ds.createVariable(name, "f4", ("time", "Number_of_points"))
            v[:, :] = val

        _v("Tair", 270.15)  # -3 C
        _v("HUMREL", 80.0)
        _v("PSurf", 76000.0)
        _v("Wind", 6.0)
        _v("Wind_DIR", 270.0)
        _v("DIR_SWdown", 120.0)
        _v("SCA_SWdown", 40.0)
        _v("LWdown", 245.0)
        _v("NEB", 0.6)
        _v("Rainf", 0.0)
        # 1 mm/h snowfall -> 1/3600 kg m^-2 s^-1
        _v("Snowf", 1.0 / 3600.0)
        _v("isoZeroAltitude", 1800.0)
        _v("rainSnowLimit", 1500.0)


def _write_synthetic_pro_nc(path: Path, n_days: int = 5) -> None:
    """Create a synthetic S2M allslopes PRO_*.nc matching Vernay et al. (2022) Tables 2, 4, 7."""
    # Points: Belledonne (8) at 2100m & 2400m, slope=40, aspects N(0) & S(180), plus slope=20
    pts = [
        (8, 2100.0, 40.0, 0.0),    # idx 0: Belledonne 2100 N 40°
        (8, 2100.0, 40.0, 180.0),  # idx 1: Belledonne 2100 S 40°
        (8, 2400.0, 40.0, 0.0),    # idx 2: Belledonne 2400 N 40°
        (8, 2400.0, 40.0, 180.0),  # idx 3: Belledonne 2400 S 40°
        (8, 2400.0, 20.0, 0.0),    # idx 4: Belledonne 2400 N 20° (not 40°)
    ]
    with nc.Dataset(path, "w") as ds:
        ds.createDimension("time", n_days)
        ds.createDimension("Number_of_points", len(pts))

        t = ds.createVariable("time", "f8", ("time",))
        t.units = "days since 2023-01-10 06:00:00"
        t.calendar = "standard"
        t[:] = np.arange(n_days, dtype=np.float64)

        ds.createVariable("massif_num", "i4", ("Number_of_points",))[:] = [p[0] for p in pts]
        ds.createVariable("ZS", "f4", ("Number_of_points",))[:] = [p[1] for p in pts]
        ds.createVariable("slope", "f4", ("Number_of_points",))[:] = [p[2] for p in pts]
        ds.createVariable("aspect", "f4", ("Number_of_points",))[:] = [p[3] for p in pts]

        acc = ds.createVariable("ACC_LEV", "f4", ("time", "Number_of_points"))
        acc[:, :] = [[1, 1, 3, 2, 4]] * n_days  # 4 = no-snow sentinel in S2M
        ds.createDimension("Number_of_Patches", 1)
        nat = ds.createVariable("NAT_LEV", "f4", ("time", "Number_of_Patches", "Number_of_points"))
        nat[:, 0, :] = [[1, 0, 3, 1, 6]] * n_days  # 6 = no-snow sentinel in S2M
        dsn = ds.createVariable("DSN_T_ISBA", "f4", ("time", "Number_of_points"))
        dsn[:, :] = [[1.2, 0.9, 1.8, 1.3, 0.0]] * n_days
        sd3 = ds.createVariable("SD_3DY_ISBA", "f4", ("time", "Number_of_points"))
        sd3[:, :] = [[0.25, 0.20, 0.45, 0.30, 0.0]] * n_days
        dep = ds.createVariable("DEP_HIG", "f4", ("time", "Number_of_points"))
        dep[:, :] = [[1e20, 1e20, 0.35, 1e20, 1e20]] * n_days  # sentinel 1e20 test


def test_massif_mapping_matches_all_36_french_bra_massifs():
    assert len(S2M_MASSIF_NUM_TO_KEY) == 36
    assert len(KEY_TO_S2M_MASSIF_NUM) == 36
    assert S2M_MASSIF_NUM_TO_KEY[8] == "belledonne"
    assert S2M_MASSIF_NUM_TO_KEY[40] == "cinto_rotondo"
    assert S2M_MASSIF_NUM_TO_KEY[66] == "haute_bigorre"
    for key, cfg in ALL_FRANCE_MASSIFS.items():
        assert KEY_TO_S2M_MASSIF_NUM[key] == cfg.bera_code

    # If official AERIS shapefiles were downloaded locally, verify 1:1 coverage
    dbf_dir = Path(__file__).resolve().parents[1] / "data" / "raw" / "s2m" / "shapefiles" / "massifs"
    if dbf_dir.is_dir():
        found_nums: set[int] = set()
        for dbf in dbf_dir.glob("*.dbf"):
            with dbf.open("rb") as f:
                numrec, lenheader, lenrec = struct.unpack("<4xLHH20x", f.read(32))
                fields = []
                while f.tell() < lenheader - 1:
                    hdr = f.read(32)
                    if not hdr or hdr[0] == 0x0D:
                        break
                    fields.append((hdr[:11].split(b"\x00")[0].decode("latin1"), hdr[16]))
                f.seek(lenheader)
                for _ in range(numrec):
                    rec = f.read(lenrec)
                    pos = 1
                    for name, flen in fields:
                        val = rec[pos : pos + flen].decode("utf-8", errors="replace").strip()
                        if name == "massif_num" and val.isdigit():
                            found_nums.add(int(val))
                        pos += flen
        assert set(S2M_MASSIF_NUM_TO_KEY.keys()).issubset(found_nums)


def test_discover_and_safran_hourly_to_smet_and_daily(tmp_path: Path):
    f_nc = tmp_path / "FORCING_2022080106_2023080106.nc"
    p_nc = tmp_path / "PRO_2022080106_2023080106.nc"
    _write_synthetic_forcing_nc(f_nc, n_hours=96)
    _write_synthetic_pro_nc(p_nc, n_days=5)

    inv = discover_s2m_files(tmp_path)
    assert inv.forcing_flat == (f_nc,)
    assert inv.pro_allslopes == (p_nc,)
    assert inv.forcing_allslopes == ()
    assert inv.pro_flat == ()

    # Request 2500m -> snaps to nearest available 2400m band in Belledonne
    hourly, zs = extract_safran_hourly(inv.forcing_flat, "belledonne", 2500)
    assert zs == pytest.approx(2400.0)
    assert len(hourly) == 96
    assert hourly["TA"].iloc[0] == pytest.approx(270.15)
    assert hourly["ILWR"].iloc[0] == pytest.approx(245.0)
    assert hourly["ISWR"].iloc[0] == pytest.approx(160.0)
    assert hourly["PSUM"].iloc[0] == pytest.approx(1.0, rel=1e-4)
    assert hourly["snow_mm"].iloc[0] == pytest.approx(1.0, rel=1e-4)

    # Confirm drop-in compatibility with SLF SNOWPACK SMET writer
    smet_out = write_smet_file(hourly, tmp_path / "BEL2400.smet", "BEL2400", "Belledonne_2400m", 45.3, 6.05, 2400.0)
    assert smet_out.exists()
    text = smet_out.read_text(encoding="utf-8")
    assert "SMET 1.1 ASCII" in text and "[DATA]" in text

    daily = safran_hourly_to_daily_features(hourly, "belledonne", 2400, zs)
    required_cols = {
        "date", "ta24_mean", "ta24_max", "snow24_mm", "precip24_mm",
        "vw24_mean", "vw24_max", "snow72_mm", "snow7d_mm",
        "vw72_max", "vw72_mean", "wind_drift_idx", "wind72_dir_from_deg",
        "massif", "sim_elev", "safran_zs_m",
    }
    assert required_cols.issubset(set(daily.columns))
    # Full 24h day (2023-01-11) should accumulate 24 mm snow
    d11 = daily.loc[daily["date"] == pd.Timestamp("2023-01-11")].iloc[0]
    assert d11["snow24_mm"] == pytest.approx(24.0, rel=1e-3)
    assert d11["wind72_dir_from_deg"] == pytest.approx(270.0, abs=1.0)


def test_extract_s2m_pro_for_outings_aspect_and_sentinel(tmp_path: Path):
    p_nc = tmp_path / "PRO_2022080106_2023080106.nc"
    _write_synthetic_pro_nc(p_nc, n_days=5)

    outings = pd.DataFrame(
        {
            "massif": ["belledonne", "belledonne", "belledonne"],
            "elevation_max": [2480.0, 2480.0, 2050.0],
            "eff_aspect_deg": [10.0, 175.0, 355.0],  # snaps to 0 (N), 180 (S), 0 (N)
            "event_date": pd.to_datetime(["2023-01-12", "2023-01-12", "2023-01-12"]),
        }
    )
    res = extract_s2m_pro_for_outings([p_nc], outings, target_slope=40.0)
    assert res["s2m_matched"].all()
    # Row 0: 2400m N 40° -> ACC_LEV=3, NAT_LEV=3, DEP_HIG=0.35
    assert res["s2m_zs_m"].iloc[0] == pytest.approx(2400.0)
    assert res["s2m_ACC_LEV"].iloc[0] == pytest.approx(3.0)
    assert res["s2m_NAT_LEV"].iloc[0] == pytest.approx(3.0)
    assert res["s2m_DEP_HIG"].iloc[0] == pytest.approx(0.35)
    # Row 1: 2400m S 40° -> ACC_LEV=2, max_aspect=3, DEP_HIG=1e20 -> NaN
    assert res["s2m_ACC_LEV"].iloc[1] == pytest.approx(2.0)
    assert res["s2m_ACC_LEV_max_aspect"].iloc[1] == pytest.approx(3.0)
    assert np.isnan(res["s2m_DEP_HIG"].iloc[1])
    # Row 2: 2100m N 40° -> ACC_LEV=1, DSN=1.2
    assert res["s2m_zs_m"].iloc[2] == pytest.approx(2100.0)
    assert res["s2m_ACC_LEV"].iloc[2] == pytest.approx(1.0)
    assert res["s2m_DSN_T_ISBA"].iloc[2] == pytest.approx(1.2)


def test_s2m_aeris_client_helpers(tmp_path: Path):
    batches = build_benchmark_batches(["2016", "2017"], preset="benchmark")
    assert len(batches) == 3
    assert set(batches[0][1].keys()) == {"alp_flat", "pyr_flat", "cor_flat"}
    assert set(batches[1][1].keys()) == {"alp_allslopes"}
    assert set(batches[2][1].keys()) == {"pyr_allslopes", "cor_allslopes"}

    assert normalize_download_url("abc.tar").endswith("/data/download/abc.tar")
    assert normalize_download_url("https://example.org/x.zip") == "https://example.org/x.zip"

    inv = {
        "data": [
            {
                "originName": "alp_flat",
                "variables": {
                    "meteo": {"files": {"2016": 10 * 1024 * 1024, "2017": 20 * 1024 * 1024}},
                },
            }
        ]
    }
    assert summarize_inventory(inv, ["2016", "2017"]) == {"alp_flat": {"meteo": 30.0}}

    # Zip-slip path traversal must be rejected
    bad_zip = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", "nope")
    with zipfile.ZipFile(bad_zip, "r") as zf:
        with pytest.raises(ValueError, match="Unsafe zip member path"):
            _safe_extract_zip(zf, tmp_path / "dest")
