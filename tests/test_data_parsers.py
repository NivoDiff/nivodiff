"""Unit tests for BERA XML, Camptocamp normalization, and SNOWPACK .pro parsing."""

from __future__ import annotations

from pathlib import Path

from nivodiff.data.bera import parse_bera_xml
from nivodiff.data.camptocamp import (
    outings_to_dataframe,
    webmercator_to_wgs84,
    xreports_to_dataframe,
)
from nivodiff.data.snowpack_io import parse_snowpack_pro
from nivodiff.data.terrain import compute_stencil_terrain

SAMPLE_BERA_XML = """<?xml version="1.0" encoding="UTF-8"?>
<BULLETINS_NEIGE_AVALANCHE TYPEBULLETIN="BRA" ID="8" MASSIF="Belledonne"
  DATEBULLETIN="2025-01-18T16:00:00" DATEVALIDITE="2025-01-19T18:00:00">
  <CARTOUCHERISQUE>
    <RISQUE RISQUE1="2" LOC1="&lt;2200" ALTITUDE="2200" RISQUE2="3" LOC2="&gt;2200"
            RISQUEMAXI="3" RISQUEMAXIJ2="3"/>
    <PENTE N="true" NE="true" E="false" SE="false" S="false" SW="false" W="false" NW="true"/>
    <ACCIDENTEL>Plaques à vent sur sous-couche fragile persistante.</ACCIDENTEL>
    <NATUREL>Peu probables.</NATUREL>
  </CARTOUCHERISQUE>
  <STABILITE>
    <SitAvalTyp SAT1="3" SAT2="2"/>
    <TEXTE>Couche fragile enfouie en versants nord au-dessus de 2200 m.</TEXTE>
  </STABILITE>
  <ENNEIGEMENT LimiteNord="1200" LimiteSud="1500"/>
</BULLETINS_NEIGE_AVALANCHE>
"""

SAMPLE_LEGACY_BERA_XML = """<?xml version="1.0" encoding="utf-8"?>
<Bulletins nombre="1">
  <BULLETINS_NEIGE_AVALANCHE TYPEBULLETIN="BRA" ID="8" MASSIF="BELLEDONNE"
    DATEBULLETIN="2022-01-15T16:00:00" DATEVALIDITE="2022-01-16T18:00:00">
    <CARTOUCHERISQUE>
      <RISQUE RISQUE1="3" LOC1="" ALTITUDE="" RISQUE2="" LOC2="" RISQUEMAXI="3"/>
      <PENTE N="true" NE="true" E="false" SE="false" S="false" SW="false" W="false" NW="true"/>
      <ACCIDENTEL>Plaques en altitude.</ACCIDENTEL>
      <NATUREL>Rares.</NATUREL>
    </CARTOUCHERISQUE>
    <STABILITE>
      <TEXTE>PLAQUES INSTABLES
Situation avalancheuse typique : Neige ventée, sous-couche fragile persistante.
Details...</TEXTE>
    </STABILITE>
    <ENNEIGEMENT LimiteNord="1100" LimiteSud="1400"/>
  </BULLETINS_NEIGE_AVALANCHE>
</Bulletins>
"""


def test_parse_bera_xml_and_danger_at() -> None:
    rec = parse_bera_xml(SAMPLE_BERA_XML)
    assert rec.massif_id == 8
    assert rec.massif_name == "Belledonne"
    assert rec.risque_maxi == 3
    assert rec.sat_1 == 3
    assert rec.sat_2 == 2
    assert rec.danger_at(2500, "N") == (3, True)
    assert rec.danger_at(1900, "S") == (2, False)


def test_parse_legacy_wrapped_bera_xml() -> None:
    rec = parse_bera_xml(SAMPLE_LEGACY_BERA_XML)
    assert rec.massif_id == 8
    assert rec.massif_name == "Belledonne"
    assert rec.massif_key == "belledonne"
    assert rec.risque_maxi == 3
    assert rec.sat_1 == 2  # neige_ventee
    assert rec.sat_2 == 3  # sous_couche_fragile_persistante
    assert rec.danger_at(2400, "NW") == (3, True)


def test_bera_study_massifs_and_filename_matching() -> None:
    from nivodiff.data.bera import _extract_xml_massif_token, _normalize_massif_token, canonical_massif

    assert canonical_massif(10, "VANOISE") == ("vanoise", "Vanoise")
    assert canonical_massif(15, "OISANS") == ("oisans", "Oisans")
    assert canonical_massif(66, "HAUTE-BIGORRE") == ("haute_bigorre", "Haute-Bigorre")
    assert canonical_massif(-1, "Haute_Bigorre") == ("haute_bigorre", "Haute-Bigorre")
    assert canonical_massif(-1, "Haute%20Bigorre") == ("haute_bigorre", "Haute-Bigorre")

    target = _normalize_massif_token("Haute-Bigorre")
    for fname in (
        "HAUTE-BIGORRE_20170115143547.xml",
        "Haute-Bigorre_20240115153948.xml",
        "Haute_Bigorre_20240115153948.xml",
        "Haute%20Bigorre_20190115144314.xml",
    ):
        assert _extract_xml_massif_token(fname) == target



def test_camptocamp_projection_and_dataframe() -> None:
    # Belledonne sample coordinate from live API
    lon, lat = webmercator_to_wgs84(671362.71, 5657294.58)
    assert 5.8 < lon < 6.4
    assert 45.0 < lat < 45.5

    docs = [
        {
            "document_id": 1001,
            "date_start": "2025-01-19",
            "date_end": "2025-01-19",
            "elevation_max": 2550,
            "avalanche_signs": ["whumpf", "cracking"],
            "associations": {"routes": [{"document_id": 55, "orientations": ["N", "NE"]}]},
            "geometry": {"geom": '{"type":"Point","coordinates":[671362.71,5657294.58]}', "has_geom_detail": True},
            "locales": [{"lang": "fr", "title": "Grand Colon"}],
        },
        {
            "document_id": 1002,
            "date_start": "2025-01-19",
            "date_end": "2025-01-19",
            "elevation_max": 2100,
            "avalanche_signs": ["no"],
            "geometry": {"geom": '{"type":"Point","coordinates":[671362.71,5657294.58]}', "has_geom_detail": False},
            "locales": [{"lang": "fr", "title": "Croix de Chamrousse"}],
        },
    ]
    df = outings_to_dataframe(docs, massif_key="belledonne")
    assert len(df) == 2
    assert bool(df.loc[0, "has_instability_sign"]) is True
    assert bool(df.loc[1, "has_instability_sign"]) is False
    assert bool(df.loc[1, "has_no_avalanche_sign"]) is True
    assert df.loc[0, "orientations"] == "N,NE"
    assert df.loc[0, "primary_orientation"] == "N"

    xdocs = [
        {
            "document_id": 2001,
            "date": "2022-04-10",
            "elevation": 2465,
            "event_type": "avalanche",
            "avalanche_level": "level_3",
            "avalanche_slope": "slope_gt_45",
            "associations": {"routes": [{"document_id": 99, "orientations": ["NW"]}]},
            "geometry": {"geom": '{"type":"Point","coordinates":[670517.5,5653913.8]}'},
            "locales": [{"lang": "fr", "title": "Incident test"}],
        }
    ]
    xdf = xreports_to_dataframe(xdocs, massif_key="belledonne")
    assert len(xdf) == 1
    assert bool(xdf.loc[0, "is_avalanche"]) is True
    assert xdf.loc[0, "avalanche_slope"] == "slope_gt_45"
    assert xdf.loc[0, "primary_orientation"] == "NW"


def test_terrain_stencil_slope_aspect_curvature() -> None:
    # Planar 45-degree north-facing slope: drops 30m going 30m North, rises 30m going 30m South
    tf_n = compute_stencil_terrain(z_c=2000.0, z_n=1970.0, z_s=2030.0, z_e=2000.0, z_w=2000.0, step_m=30.0)
    assert abs(tf_n.dem_slope_deg - 45.0) < 1e-2
    assert tf_n.dem_aspect_8 == "N"
    assert abs(tf_n.dem_curvature) < 1e-9

    # East-facing slope: drops going East, rises going West
    tf_e = compute_stencil_terrain(z_c=2000.0, z_n=2000.0, z_s=2000.0, z_e=1985.0, z_w=2015.0, step_m=30.0)
    assert tf_e.dem_aspect_8 == "E"
    assert abs(tf_e.dem_aspect_deg - 90.0) < 1e-2

    # Convex crest (center higher than all neighbors) -> positive curvature
    tf_conv = compute_stencil_terrain(z_c=2010.0, z_n=2000.0, z_s=2000.0, z_e=2000.0, z_w=2000.0, step_m=30.0)
    assert tf_conv.dem_curvature > 0.0

    # Concave bowl (center lower than all neighbors) -> negative curvature
    tf_conc = compute_stencil_terrain(z_c=1990.0, z_n=2000.0, z_s=2000.0, z_e=2000.0, z_w=2000.0, step_m=30.0)
    assert tf_conc.dem_curvature < 0.0


def test_parse_snowpack_pro_ordering_and_units(tmp_path: Path) -> None:
    pro_text = """[STATION_PARAMETERS]
StationName=Belledonne_2400N
[DATA]
0500,19.01.2025 06:00:00
0501,4,0.0,60.0,65.0,110.0
0502,3,320.0,140.0,260.0
0503,3,-1.5,-4.0,-6.5
0506,3,0.0,0.0,0.0
0512,3,1.2,3.5,0.6
0513,3,330,660,330
"""
    p = tmp_path / "test.pro"
    p.write_text(pro_text, encoding="utf-8")
    profs = parse_snowpack_pro(p)
    assert len(profs) == 1
    prof = profs[0]
    assert prof.num_layers == 3
    # Top-to-bottom order: top slab 0.45 m (260 kg/m3), middle SH 0.05 m (140 kg/m3), base 0.60 m (320 kg/m3)
    assert abs(prof.thickness[0] - 0.45) < 1e-4
    assert abs(prof.thickness[1] - 0.05) < 1e-4
    assert abs(prof.thickness[2] - 0.60) < 1e-4
    assert prof.grain_type[1] == 5  # 660 -> SH -> class 5


def test_winstral_sx_and_lee_alignment() -> None:
    from nivodiff.data.terrain import (
        compute_horizon_ring_features,
        compute_lee_alignment,
        compute_winstral_sx,
    )

    # Synthetic East-facing bowl sheltered by a high ridge to the West (270 deg)
    # 1 center + 8 points at 100 m + 8 points at 300 m (N, NE, E, SE, S, SW, W, NW)
    z_c = 2200.0
    ring_100 = [2200.0, 2180.0, 2160.0, 2180.0, 2200.0, 2230.0, 2260.0, 2230.0]
    ring_300 = [2200.0, 2140.0, 2100.0, 2140.0, 2200.0, 2280.0, 2380.0, 2280.0]
    feats = compute_horizon_ring_features([z_c] + ring_100 + ring_300, radii_m=(100.0, 300.0))
    horizons = [feats[f"horizon_{a}"] for a in ("N", "NE", "E", "SE", "S", "SW", "W", "NW")]

    # Wind from West (270 deg): ridge is upwind -> strongly sheltered (positive Sx)
    sx_west_wind = compute_winstral_sx(horizons, wind_from_deg=270.0)
    # Wind from East (90 deg): valley is upwind -> exposed (negative Sx)
    sx_east_wind = compute_winstral_sx(horizons, wind_from_deg=90.0)
    assert sx_west_wind > 20.0
    assert sx_east_wind < -10.0

    # Directional lee alignment: West wind (270) loads East slope (90) and scours West slope (270)
    assert abs(compute_lee_alignment(aspect_deg=90.0, wind_from_deg=270.0) - 1.0) < 1e-6
    assert abs(compute_lee_alignment(aspect_deg=270.0, wind_from_deg=270.0) - (-1.0)) < 1e-6
    assert abs(compute_lee_alignment(aspect_deg=0.0, wind_from_deg=270.0)) < 1e-6


