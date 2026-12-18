"""Unit tests for the Skitour.fr avalanche-sign parser and conservative API rate limiter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nivodiff.data.skitour import (
    SkitourClient,
    SkitourQuotaError,
    extract_nivo_section,
    parse_skitour_avalanche_signs,
    skitour_outings_to_dataframe,
)


def _wrap_cond(nivo: str) -> str:
    return (
        "Météo/températures : Grand beau<br>"
        "Conditions pour le ski : Poudre<br><br>"
        f"Conditions nivo et activité avalancheuse : {nivo}"
    )


def test_extract_nivo_section_handles_html_entities():
    raw = _wrap_cond("RAS&nbsp;aucune&nbsp;activit&eacute; observ&eacute;e.")
    assert extract_nivo_section(raw) == "RAS aucune activité observée."
    assert extract_nivo_section("Météo : beau<br>Activité avalancheuse observée : RAS") == "RAS"
    assert extract_nivo_section("Ski : bon<br>Activité avalancheuse : 1 whumpf en N") == "1 whumpf en N"


def test_parse_explicit_ras_and_negations():
    for text in [
        "ras",
        "RAS.",
        "Rien à signaler, manteau bien stabilisé.",
        "RAS au moment de la course - pas de grosses avalanches le long de l'itinéraire",
        "Aucun whumpf, aucune fissure, pas de plaque observée.",
        "Néant, calme plat.",
    ]:
        res = parse_skitour_avalanche_signs(_wrap_cond(text))
        assert res["avalanche_signs"] == "no", f"Failed on: {text!r} -> {res}"
        assert res["has_no_avalanche_sign"] is True
        assert res["has_instability_sign"] is False


def test_parse_ras_followed_by_exception():
    text = "RAS avant que ça chauffe, puis deux plaques déclenchées en allant à la selle du Puy Gris."
    res = parse_skitour_avalanche_signs(_wrap_cond(text))
    assert res["has_accidental_avalanche"] is True
    assert res["has_no_avalanche_sign"] is False


def test_parse_whumpf_and_shooting_cracks():
    r1 = parse_skitour_avalanche_signs(_wrap_cond("Plusieurs gros woumf en face N vers 2400m."))
    assert r1["has_danger_sign"] is True
    assert r1["has_instability_sign"] is True

    r2 = parse_skitour_avalanche_signs(_wrap_cond("La neige sonne creux, belles fissures sous les skis."))
    assert r2["has_danger_sign"] is True

    # Glide crack on wet/glacier should NOT be tagged as dry-slab danger sign
    r3 = parse_skitour_avalanche_signs(_wrap_cond("Gueule de baleine et fissure de glissement humide."))
    assert r3["has_danger_sign"] is False


def test_parse_excludes_pida_and_old_from_accidental():
    r_pida = parse_skitour_avalanche_signs(
        _wrap_cond("RAS, plusieurs plaques déclenchées par les pisteurs lors du PIDA ce matin.")
    )
    assert r_pida["has_accidental_avalanche"] is False

    r_old = parse_skitour_avalanche_signs(
        _wrap_cond("RAS, purges déjà faites les jours précédents, anciennes plaques recouverte.")
    )
    assert r_old["has_accidental_avalanche"] is False
    assert r_old["has_danger_sign"] is False


def test_parse_wet_sluff_vs_slab():
    r_wet = parse_skitour_avalanche_signs(
        _wrap_cond("Neige lourde et humide, petite coulée partie sous les skis à 12h.")
    )
    assert r_wet["has_accidental_avalanche"] is False
    assert r_wet["is_wet_mention"] is True


def test_parse_ambiguous_snow_note_stays_unlabeled():
    r = parse_skitour_avalanche_signs(
        _wrap_cond("Neige plutôt tassée sous 2000m, transfo sympa à skier.")
    )
    assert r["avalanche_signs"] is None
    assert r["avalanche_signs_reported"] is False


def test_parse_spotcheck_regressions():
    # False positives that must NOT be classified as accidental_avalanche or danger_sign
    for text in [
        "1 plaque partie sous corniche en versant SE de Pierre Grosse",
        "Nombreuses plaques parties en orientation différente dans les pentes raides.",
        "plaque partie juste sous le sommet",
        "des traces de plaques parties il y a pas mal de temps déjà.",
        "RAS; mais de nombreuses plaques parties les jours précédents.",
    ]:
        res = parse_skitour_avalanche_signs(_wrap_cond(text))
        assert res["has_accidental_avalanche"] is False, f"False accidental on: {text!r}"
        assert res["has_instability_sign"] is True  # still recorded as recent_avalanche

    r_rep = parse_skitour_avalanche_signs(
        _wrap_cond("Partout des fissures de reptation en versants SE / S.")
    )
    assert r_rep["has_danger_sign"] is False
    assert r_rep["is_wet_mention"] is True

    # True positives that MUST remain detected
    for text in [
        "On a déclenché une petite plaque à la montée de la pointe du Sciallet.",
        "de grosses plaques parties cote pra par déclenchement, rupture sur un bon 50cm.",
        "Une plaque est partie sous les skis du premier.",
    ]:
        res = parse_skitour_avalanche_signs(_wrap_cond(text))
        assert res["has_accidental_avalanche"] is True, f"Missed accidental on: {text!r}"

    r_crack = parse_skitour_avalanche_signs(
        _wrap_cond("Ca fissure parfois dans les conversions, sans propager.")
    )
    assert r_crack["has_danger_sign"] is True


def test_outings_to_dataframe_selects_highest_summit():
    docs = [
        {
            "id": "185720",
            "titre": "Grands Moulins",
            "orientation": "SW",
            "denivele": "1508",
            "dif_ski": "4.1",
            "skiabilite": "4",
            "date": "1741388400",
            "cond": _wrap_cond("RAS"),
            "massif": {"id": "12", "nom": "Belledonne"},
            "auteur": {"id": "1", "pseudo": "tester"},
            "depart": {"altitude_dep": "1400", "lat": "45.42", "lng": "6.16"},
            "sommets": [
                {"sommet": "Bas", "altitude": "2000", "lat": "45.41", "lng": "6.18"},
                {"sommet": "Haut", "altitude": "2495", "lat": "45.40", "lng": "6.19"},
            ],
            "gpx": "/sorties/gpx/185720.gpx",
        }
    ]
    df = skitour_outings_to_dataframe(docs)
    assert len(df) == 1
    assert df.loc[0, "elevation_max"] == 2495.0
    assert df.loc[0, "lat"] == 45.40
    assert df.loc[0, "season"] == "2024-2025"
    assert df.loc[0, "has_no_avalanche_sign"] == True  # noqa: E712
    assert df.loc[0, "has_geom_detail"] == True  # noqa: E712


def test_client_enforces_daily_cap_without_http(tmp_path: Path):
    client = SkitourClient(api_key="dummy", cache_dir=tmp_path, max_daily_requests=10, max_run_requests=50)
    today = client._today_key()
    (tmp_path / "api_usage.json").write_text(json.dumps({today: 10}), encoding="utf-8")
    with pytest.raises(SkitourQuotaError):
        client.fetch_sorties_page(massif_id=12, season_year=2025, page=1)
