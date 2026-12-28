"""Unit tests for unified Camptocamp Sérac & authorized Data-Avalanche ingestion and deduplication."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nivodiff.data.avalanche_events import (
    AVALANCHE_EVENT_COLUMNS,
    classify_event_regime,
    classify_event_trigger,
    deduplicate_events_against_outings,
    lambert93_to_wgs84,
    load_data_avalanche_export,
    normalize_aspect,
    parse_slope_deg,
    serac_docs_to_events_df,
)


def test_lambert93_to_wgs84_accuracy() -> None:
    """Verify closed-form Lambert-93 (EPSG:2154) -> WGS84 inverse around Chamrousse / Belledonne."""
    # Chamrousse / Croix de Chamrousse (~5.9022 E, 45.1257 N -> L93 X~928080, Y~6451470)
    lon, lat = lambert93_to_wgs84(928_080.0, 6_451_470.0)
    assert 5.85 < lon < 5.95
    assert 45.10 < lat < 45.16


def test_aspect_slope_trigger_and_regime_parsing() -> None:
    assert normalize_aspect("NO") == ("NW", 315.0)
    assert normalize_aspect("O") == ("W", 270.0)
    assert normalize_aspect("SO") == ("SW", 225.0)
    assert normalize_aspect("Nord-Est") == ("NE", 45.0)
    assert normalize_aspect("182°")[0] == "S"

    assert parse_slope_deg("slope_35_40") == pytest.approx(37.5)
    assert parse_slope_deg("35-45°") == pytest.approx(40.0)
    assert parse_slope_deg("38") == pytest.approx(38.0)

    assert classify_event_regime("Plaque à vent friable sur face plane") == "dry"
    assert classify_event_regime("Coulée de neige humide lourde de printemps") == "wet"
    assert classify_event_regime("Avalanche de fond par reptation", "humide") == "wet"

    assert classify_event_trigger("Déclenchement par un skieur à la descente") == "skier"
    assert classify_event_trigger("Départ spontané sous corniche") == "natural"
    assert classify_event_trigger("PIDA gazex secteur station") == "artificial"


def test_load_data_avalanche_csv_lambert93_and_french_aliases(tmp_path: Path) -> None:
    csv_path = tmp_path / "data_avalanche_sample.csv"
    csv_path.write_text(
        "id;date_evenement;x_l93;y_l93;altitude_depart;orientation;pente_depart;declenchement;type_avalanche;taille;risque;emportes;titre\n"
        "DA-001;14/02/2024;928080;6451470;2250;NO;35-40;Skieur;Plaque à vent;2;3;1;Plaque sous la Croix\n"
        "DA-002;18/04/2024;928100;6451500;2100;S;32;Naturel;Neige humide;3;2;0;Coulée de fonte\n",
        encoding="utf-8",
    )
    df = load_data_avalanche_export(csv_path)
    assert list(df.columns) == list(AVALANCHE_EVENT_COLUMNS)
    assert len(df) == 2
    assert df.loc[0, "event_id"] == "data_avalanche:DA-001"
    assert df.loc[0, "massif"] == "belledonne"
    assert df.loc[0, "season"] == "2023-2024"
    assert df.loc[0, "aspect"] == "NW"
    assert df.loc[0, "slope_deg"] == pytest.approx(37.5)
    assert df.loc[0, "trigger"] == "skier"
    assert df.loc[0, "regime"] == "dry"
    assert df.loc[0, "size"] == pytest.approx(2.0)
    assert df.loc[0, "avalanche_level"] == 3

    assert df.loc[1, "regime"] == "wet"
    assert df.loc[1, "trigger"] == "natural"


def test_load_data_avalanche_geojson_polygon_and_json_wrapper(tmp_path: Path) -> None:
    gj_path = tmp_path / "da.geojson"
    gj = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": 991,
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[6.86, 45.88], [6.87, 45.88], [6.87, 45.89], [6.86, 45.89], [6.86, 45.88]]],
                },
                "properties": {
                    "date": "2024-01-20",
                    "altitude": 2750,
                    "orientation": "N",
                    "pente": 38,
                    "declenchement": "accidentel",
                    "type": "plaque sèche",
                },
            }
        ],
    }
    gj_path.write_text(json.dumps(gj), encoding="utf-8")
    df_gj = load_data_avalanche_export(gj_path)
    assert len(df_gj) == 1
    assert df_gj.loc[0, "massif"] == "mont_blanc"
    assert df_gj.loc[0, "regime"] == "dry"
    assert df_gj.loc[0, "trigger"] == "skier"

    js_path = tmp_path / "da.json"
    js_path.write_text(
        json.dumps(
            {
                "avalanches": [
                    {
                        "avalanche_id": "A42",
                        "date": "2023-03-05",
                        "lon": 6.865,
                        "lat": 45.885,
                        "altitude": 2600,
                        "orientation": "NE",
                        "titre": "Plaque déclenchée à la montée par skieur",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    df_js = load_data_avalanche_export(js_path)
    assert len(df_js) == 1
    assert df_js.loc[0, "event_id"] == "data_avalanche:A42"
    assert df_js.loc[0, "massif"] == "mont_blanc"


def test_serac_parser_and_strict_deduplication() -> None:
    docs = [
        {
            "document_id": 1001,
            "date": "2024-01-15",
            "elevation": 2400,
            "event_type": "avalanche",
            "avalanche_slope": "slope_35_40",
            "avalanche_level": "level_3",
            "nb_impacted": 1,
            "geometry": {"geom": json.dumps({"type": "Point", "coordinates": [657000.0, 5642000.0]})},
            "associations": {"outings": [{"document_id": 555}], "routes": [{"document_id": 10, "orientations": ["N"]}]},
            "locales": [{"lang": "fr", "title": "Plaque à ski", "description": "Déclenchée par un skieur"}],
        },
        {
            "document_id": 1002,
            "date": "2024-01-16",
            "elevation": 2450,
            "event_type": "avalanche",
            "avalanche_slope": "slope_30_35",
            "avalanche_level": "level_3",
            "geometry": {"geom": json.dumps({"type": "Point", "coordinates": [657000.0, 5642000.0]})},
            "associations": {"outings": [], "routes": []},
            "locales": [{"lang": "fr", "title": "Plaque friable en face nord"}],
        },
        {
            "document_id": 1003,
            "date": "2024-01-16",
            "elevation": 2455,
            "event_type": "avalanche",
            "geometry": {"geom": json.dumps({"type": "Point", "coordinates": [657100.0, 5642100.0]})},
            "locales": [{"lang": "fr", "title": "Doublon interne même jour"}],
        },
        {
            "document_id": 1004,
            "date": "2024-01-16",
            "event_type": "person_fall",
            "geometry": {"geom": json.dumps({"type": "Point", "coordinates": [657000.0, 5642000.0]})},
            "locales": [{"lang": "fr", "title": "Chute hors avalanche"}],
        },
    ]
    ev = serac_docs_to_events_df(docs)
    # person_fall excluded -> 3 avalanche rows
    assert len(ev) == 3
    assert ev.loc[0, "associated_outing_ids"] == "555"

    c2c = pd.DataFrame(
        [
            {"document_id": 555, "date_start": "2024-01-15", "lon": ev.loc[0, "lon"], "lat": ev.loc[0, "lat"]},
            {"document_id": 556, "date_start": "2024-01-20", "lon": ev.loc[1, "lon"], "lat": ev.loc[1, "lat"]},
        ]
    )
    ded = deduplicate_events_against_outings(ev, c2c_df=c2c, c2c_pos_mask=np.array([True, True]))
    assert bool(ded.loc[0, "is_c2c_linked_outing"]) is True
    assert bool(ded.loc[0, "is_c2c_pos_dup"]) is True
    assert bool(ded.loc[1, "is_c2c_pos_dup"]) is False
    assert bool(ded.loc[1, "is_internal_dup"]) is False
    assert bool(ded.loc[2, "is_internal_dup"]) is True
