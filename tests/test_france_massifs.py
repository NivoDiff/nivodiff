"""Regression tests for the All-France 36-massif catalog, BRA aliases, station IDs, and EAWS polygons."""

from __future__ import annotations

import numpy as np

from nivodiff.data.bera import _to_canonical_key
from nivodiff.data.massif_polygons import assign_massif_points
from nivodiff.data.massifs import ALL_FRANCE_MASSIFS
from nivodiff.data.snowpack_runner import station_id_for


def test_all_36_france_massifs_defined_and_unique():
    assert len(ALL_FRANCE_MASSIFS) == 36
    codes = [m.bera_code for m in ALL_FRANCE_MASSIFS.values()]
    assert len(set(codes)) == 36
    ranges = {m.mountain for m in ALL_FRANCE_MASSIFS.values()}
    assert ranges == {"Alpes du Nord", "Alpes du Sud", "Pyrénées", "Corse"}


def test_station_ids_collision_free_across_all_36_massifs():
    for elev in (2100, 2500):
        sids = [station_id_for(k, elev) for k in ALL_FRANCE_MASSIFS]
        assert len(set(sids)) == 36, f"Collision detected in SNOWPACK station IDs at {elev}m!"


def test_historical_and_modern_bera_aliases():
    assert _to_canonical_key("EMBRUNAIS-PARPAILLON") == "embrunais_parpaillon"
    assert _to_canonical_key("Embrunnais Parpaillon") == "embrunais_parpaillon"
    assert _to_canonical_key("ANDORRE") == "andorre"
    assert _to_canonical_key("Andorre (massif)") == "andorre"
    assert _to_canonical_key("ORLU__ST_BARTHELEMY") == "orlu_st_barthelemy"
    assert _to_canonical_key("Orlu St-Barthelemy") == "orlu_st_barthelemy"
    assert _to_canonical_key("HAUT-VAR_HAUT-VERDON") == "haut_var_haut_verdon"
    assert _to_canonical_key("Devoluy") == "devoluy"
    assert _to_canonical_key("Dévoluy") == "devoluy"


def test_official_eaws_polygons_assign_all_36_centroids():
    from pathlib import Path
    import pytest

    geojson = Path(__file__).resolve().parents[1] / "data" / "raw" / "terrain" / "FR_micro-regions.geojson"
    if not geojson.exists():
        pytest.skip("Optional EAWS FR_micro-regions.geojson cache not present in clean clone")
    keys = list(ALL_FRANCE_MASSIFS.keys())
    lons = np.array([ALL_FRANCE_MASSIFS[k].lon_center for k in keys], dtype=np.float64)
    lats = np.array([ALL_FRANCE_MASSIFS[k].lat_center for k in keys], dtype=np.float64)
    assigned = assign_massif_points(lons, lats, era="current", max_fallback_km=0.0)
    assert assigned == keys
