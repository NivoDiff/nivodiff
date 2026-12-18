"""Skitour.fr API client, conservative rate limiter, and French avalanche-sign parser.

Fetches ski-touring outings from the official Skitour API (https://skitour.fr/api/)
with strict respect for its documented rate limits (60 req/min, 1,000 req/24h):
  - Sequential requests only (no concurrency)
  - Minimum 1.6 s interval between HTTP requests (~37 req/min max)
  - Persistent daily counter (``api_usage.json``) with a hard safety cap
  - Per-(massif, season, page) JSON disk cache so resumed runs make zero duplicate calls

License note:
  Skitour outing texts and photos are licensed under CC-BY-NC-ND 4.0 (while the
  collaborative topoguide is CC-BY-SA 4.0). Raw downloaded files MUST remain local
  under ``data/raw/skitour/`` (excluded by ``.gitignore``) and must NOT be
  redistributed. Obtain explicit permission from Skitour before publishing or
  deploying model weights trained on Skitour outing data under AGPL-3.0.
"""

from __future__ import annotations

from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Sequence
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

SKITOUR_API_BASE = "https://skitour.fr/api"
DEFAULT_KEY_PATH = Path.home() / ".config" / "nivodiff" / "skitour.key"

# All 32 Skitour French alpine, Pyrenean, and Corsican massif IDs
# (filtered strictly to official 36 BRA polygons afterwards via massif_polygons.py).
SKITOUR_FRANCE_MASSIF_IDS: List[int] = [
    1, 2, 3, 4, 5, 33,             # Alpes du Sud - Corse
    22, 23, 24, 25,                # Haute Savoie
    6, 7, 8, 14,                   # Hautes Alpes
    9, 10, 11, 12, 13,             # Isère
    34, 35, 36, 63, 94, 95, 97,    # Pyrénées
    15, 17, 18, 19, 20, 21,        # Savoie
]

# Skitour season parameter `a` = ending year (e.g. a=2025 -> 2024-2025).
SKITOUR_STUDY_SEASONS: List[int] = list(range(2017, 2026))  # 2016-2017 .. 2024-2025

_VALID_ASPECTS = {"N", "NE", "E", "SE", "S", "SW", "W", "NW"}
_FR_TO_EN_ASPECT = {
    "N": "N", "NE": "NE", "E": "E", "SE": "SE",
    "S": "S", "SO": "SW", "SW": "SW", "O": "W", "W": "W",
    "NO": "NW", "NW": "NW", "T": None, "ALL": None,
}

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_NIVO_HEADER_RE = re.compile(
    r"(?:Conditions\s+nivo(?:logiques)?(?:\s+et\s+activit[ée]\s+avalancheuse)?|"
    r"Activit[ée]\s+avalancheuse(?:\s+observ[ée]e?)?)\s*:\s*(.*)",
    re.IGNORECASE | re.DOTALL,
)
_NEXT_SECTION_RE = re.compile(
    r"\n\s*(?:M[ée]t[ée]o|Conditions\s+d['’]acc[èe]s|Altitude\s+de\s+chaussage|"
    r"Conditions\s+pour\s+le\s+ski|Itin[ée]raire|Horaires|Photos?)\s*:",
    re.IGNORECASE,
)

# Split into logical clauses so "RAS, sauf 2 plaques" or "pas de coulée mais 1 whumpf"
# are evaluated independently without negation leaking across clauses.
_CLAUSE_SPLIT_RE = re.compile(
    r"[.!?\n;]+|\b(?:mais|par\s+contre|sauf|cependant|en\s+revanche|toutefois|puis|hormis|except[ée])\b",
    re.IGNORECASE,
)

# Negation cues suppressing positive matches within the same clause (up to ~48 chars ahead).
_NEGATION_RE = re.compile(
    r"\b(?:pas\s+(?:de|d['’]|vu|observ[ée]s?|entendu|constat[ée]|remarqu[ée]|trop\s+de|beaucoup\s+de|grand[- ]chose)|"
    r"aucun(?:e|s|es)?|ni\b|sans\b|z[ée]ro|rien\s+(?:vu|observ[ée]|entendu|not[ée]|[àa]\s+signaler|ne\s+bouge|n['’]a\s+boug[ée])|"
    r"ne\s+bouge\s+pas|n['’]a\s+pas\s+boug[ée]|n['’]avons\s+pas|n['’]ai\s+pas|non\s+observ[ée]|"
    r"gu[èe]re|peu\s+de\s+signes?)",
    re.IGNORECASE,
)

_EXPLICIT_CLEAN_RE = re.compile(
    r"\b(?:r\.?\s*a\.?\s*s\.?|rien\s+[àa]\s+signaler|rien\s+de\s+sp[ée]cial|"
    r"rien\s+vu|rien\s+observ[ée]|rien\s+de\s+r[ée]cent|n[ée]ant|"
    r"aucun(?:e)?\s+(?:signe|activit[ée]|avalanch|plaque|coul[ée]e|wh?ou?mp?f|indice|d[ée]clenchement|mouvement)|"
    r"pas\s+d['’]activit[ée]|pas\s+de\s+(?:signe|plaque|coul[ée]e|avalanch|d[ée]clenchement|mouvement|wh?ou?mp?f)|"
    r"sans\s+(?:signe|activit[ée]|histoire|probl[èe]me)|"
    r"calme\s+plat|tout\s+est\s+stable|manteau\s+(?:tr[èe]s\s+)?stable|bien\s+stabilis[ée]|"
    r"rien\s+ne\s+bouge|rien\s+n['’]a\s+boug[ée])\b",
    re.IGNORECASE,
)

# Artificial/preventive avalanche control — NOT a backcountry skier trigger.
_PIDA_RE = re.compile(
    r"\b(?:pida|gazex|catex|minage|min[ée]s?|pisteurs?|tirs?\s+(?:d['’]explosif|de\s+mine|pr[ée]ventif)|"
    r"d[ée]clenchement[s]?\s+(?:pr[ée]ventif|artificiel)|artificiellement)\b",
    re.IGNORECASE,
)

# Old/stale activity — do NOT count as direct skier trigger.
_OLD_RE = re.compile(
    r"\b(?:ancien(?:ne)?s?|vieill(?:e|es)|vieux|d[ée]j[àa]\s+(?:fait|faites?|parti|parties?|purg[ée]|tomb[ée]|recouvert|l[àa])|"
    r"dat(?:ant|[ée]e?s?)|(?:des|les)\s+jours?\s+pr[ée]c[ée]dents?|la\s+veille|de\s+la\s+semaine|cette\s+semaine|"
    r"avant[- ]hier|pas\s+r[ée]cent(?:e|es)?|plus\s+t[ôo]t\s+dans\s+la\s+semaine|"
    r"il\s+y\s+a\s+(?:quelques|plusieurs|pas\s+mal|longtemps|un\s+moment|\d+\s+jours?))\b",
    re.IGNORECASE,
)

# Wet-snow cues (helps separate dry-slab triggers from wet spring sluffs).
_WET_RE = re.compile(
    r"\b(?:humid(?:e|it[ée]|ifi[ée]s?)|mouill[ée]s?|lourd(?:e|s)|pourri(?:e|s)|"
    r"pluie|printemps|printani[èe]re?s?|d[ée]caill[ée]|isotherme|neige\s+de\s+fonte|fonte|escargots?|boulettes?|"
    r"de\s+glissement|gueule\s+de\s+baleine|reptations?|fond)\b",
    re.IGNORECASE,
)

# 1. Direct dry-slab danger signs (whumpfs, shooting cracks, hollow snowpack).
_WHUMPF_RE = re.compile(
    r"\b(?:wh?ou?mp?f+s?|wo+mp?f+s?|w[ou]mp?f+s?|w[ou]mf+s?|bruit[s]?\s+de\s+tassement|tassement[s]?\s+brusque)\b",
    re.IGNORECASE,
)
_CRACK_RE = re.compile(
    r"\b(?:fissur(?:e|es|ation|ations|ant|[ée]e?s?)|qui\s+sonne\s+creux|sonn(?:e|ait|aient)\s+creux)\b",
    re.IGNORECASE,
)
_NON_SLAB_CRACK_RE = re.compile(
    r"\b(?:fissur\w*\s+de\s+(?:glissement|reptation)|reptations?|glacier|crevasse|gueule\s+de\s+baleine|rocher|glace)\b",
    re.IGNORECASE,
)

# Natural cornice/solar triggers and explicit human actor cue (for disambiguation).
_NATURAL_TRIGGER_RE = re.compile(
    r"\b(?:corniches?|chute\s+de\s+pierre|par\s+le\s+soleil|par\s+la\s+chaleur|par\s+le\s+vent|"
    r"d[ée]clenchement[s]?\s+(?:spontan[ée]|naturel))\b",
    re.IGNORECASE,
)
_HUMAN_ACTOR_RE = re.compile(
    r"\b(?:skieurs?|surfeurs?|randonneurs?|nous|moi|nos\s+skis?|mes\s+skis?|les\s+skis?|"
    r"sous\s+la\s+botte|sous\s+le\s+pied|au\s+passage|[àa]\s+distance|avons|ai)\b",
    re.IGNORECASE,
)

# 2. Direct skier/human-triggered avalanche or slab (requires explicit trigger cue, not bare 'plaque partie').
_ACCIDENTAL_RE = re.compile(
    r"\b(?:"
    r"d[ée]clench[ée]e?s?\s+(?:par\s+(?:un|des|les|nos|deux|trois|\d+)\s+)?(?:skieurs?|surfeurs?|randonneurs?|nous|moi|nos\s+skis?|mes\s+skis?|les\s+skis?|[àa]\s+distance|sous\s+les\s+skis?)|"
    r"d[ée]clenchement[s]?\s+(?:[àa]\s+distance|skieur|skieurs|accidentel|sous\s+les\s+skis?|provoqu[ée])|"
    r"par\s+d[ée]clenchement|"
    r"(?:avons|ai|ont|a)\s+d[ée]clench[ée]|"
    r"d[ée]clench[ée]e?s?\s+(?:une?|des|deux|trois|\d+|de\s+petites?)?\s*(?:plaque|avalanche|coul[ée]e)|"
    r"plaque[s]?\s+(?:qui\s+part(?:ent)?|parti(?:e|es))\s+(?:sous\s+(?:les|nos|mes|ses|un)\s+skis?|sous\s+la\s+botte|sous\s+le\s+pied|devant\s+nous|[àa]\s+distance|au\s+passage|par\s+(?:un|des|les|nos|deux|trois|\d+)?\s*(?:skieurs?|surfeurs?|randonneurs?|nous|moi|d[ée]clenchement))|"
    r"plaque[s]?\s+d[ée]clench[ée]e?s?(?!\s+par\s+(?:le|la|un|une)\s+(?:soleil|chaleur|vent|corniche))|"
    r"parti(?:e|es|s)?\s+(?:sous\s+(?:les|nos|mes|ses|un)\s+skis?|sous\s+la\s+botte|sous\s+le\s+pied|[àa]\s+distance|au\s+passage\s+d)|"
    r"fait\s+partir\s+(?:une?|des|deux|trois|\d+|plusieurs|quelques)?\s*(?:petites?|belles?|grosses?)?\s*(?:plaque|avalanche|coul[ée]e)|"
    r"(?:un|des|le|deux|\d+)\s+skieurs?\s+(?:a|ont)\s+d[ée]clench[ée]|"
    r"emport[ée]e?s?\s+par|"
    r"avalanch[ée]e?s?\s+(?:un|des)\s+skieurs?|"
    r"plaque[s]?\s+d[ée]croch[ée]e?s?\s+au\s+passage"
    r")\b",
    re.IGNORECASE,
)

# Generic slab/avalanche mention inside a trigger/fresh clause.
_SLAB_KEYWORD_RE = re.compile(
    r"\b(?:plaques?(?:\s+[àa]\s+vent|\s+friable|\s+dure|\s+de\s+neige)?|cassures?)\b",
    re.IGNORECASE,
)
_AVAL_KEYWORD_RE = re.compile(r"\bavalanches?\b", re.IGNORECASE)
_SLUFF_KEYWORD_RE = re.compile(r"\b(?:coul[ée]es?|purges?|escargots?)\b", re.IGNORECASE)
_SPONTANEOUS_RE = re.compile(
    r"\b(?:spontan[ée]e?s?|naturell?e?s?|en\s+direct|devant\s+nous|sous\s+nos\s+yeux|purg(?:e|es|eaient))\b",
    re.IGNORECASE,
)

# "Petite coulée" alone under skis in wet snow is excluded from accidental dry-slab.
_TINY_SLUFF_RE = re.compile(
    r"\b(?:petite?s?\s+coul[ée]es?|quelques\s+coul[ée]es?|coul[ée]e\s+de\s+surface|sluff|micro[- ]coul[ée]e)\b",
    re.IGNORECASE,
)


def load_skitour_api_key(key_path: Path = DEFAULT_KEY_PATH) -> str:
    """Load the Skitour API key from ``SKITOUR_API_KEY`` or ``~/.config/nivodiff/skitour.key``."""
    env_key = os.environ.get("SKITOUR_API_KEY", "").strip()
    if env_key:
        return env_key
    if key_path.exists():
        val = key_path.read_text(encoding="utf-8").strip()
        if val:
            return val
    raise RuntimeError(
        "Skitour API key not found. Set SKITOUR_API_KEY or create ~/.config/nivodiff/skitour.key."
    )


def _strip_html(raw: Optional[str]) -> str:
    if not raw:
        return ""
    txt = re.sub(r"<br\s*/?>", "\n", raw, flags=re.IGNORECASE)
    txt = re.sub(r"</(?:div|p|li)>", "\n", txt, flags=re.IGNORECASE)
    txt = _TAG_RE.sub(" ", txt)
    txt = html.unescape(txt).replace("\xa0", " ")
    # Normalize spaces on each line while keeping newlines for clause splitting.
    lines = [_WS_RE.sub(" ", ln).strip() for ln in txt.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def extract_nivo_section(cond_html: Optional[str]) -> str:
    """Extract the 'Conditions nivo et activité avalancheuse' section from Skitour ``cond`` HTML."""
    clean = _strip_html(cond_html)
    if not clean:
        return ""
    m = _NIVO_HEADER_RE.search(clean)
    if not m:
        return ""
    rest = m.group(1).strip()
    nxt = _NEXT_SECTION_RE.search(rest)
    if nxt:
        rest = rest[: nxt.start()].strip()
    return rest


def _is_negated_before(clause: str, match_start: int, window: int = 50) -> bool:
    prefix = clause[max(0, match_start - window) : match_start]
    return bool(_NEGATION_RE.search(prefix))


def parse_skitour_avalanche_signs(cond_html: Optional[str]) -> Dict[str, Any]:
    """Parse a Skitour outing's ``cond`` HTML into Camptocamp-compatible avalanche-sign flags.

    Returns a dict with:
      - ``nivo_text``: extracted plain-text nivo section
      - ``avalanche_signs``: comma-separated sorted labels or ``None`` (unreported/ambiguous)
      - ``avalanche_signs_reported``: bool (True if explicit positive sign or explicit clean/RAS)
      - ``has_instability_sign``: bool (any of accidental, danger_sign, natural, recent)
      - ``has_accidental_avalanche``: bool
      - ``has_danger_sign``: bool (whumpf / shooting crack / hollow snow)
      - ``has_no_avalanche_sign``: bool (explicit RAS/no sign and no positive sign)
      - ``is_wet_mention``: bool (wet-snow keywords in the nivo section)
    """
    nivo_text = extract_nivo_section(cond_html)
    if not nivo_text or nivo_text in ("-", "--", "...", "/", "?"):
        return {
            "nivo_text": nivo_text,
            "avalanche_signs": None,
            "avalanche_signs_reported": False,
            "has_instability_sign": False,
            "has_accidental_avalanche": False,
            "has_danger_sign": False,
            "has_no_avalanche_sign": False,
            "is_wet_mention": False,
        }

    is_wet = bool(_WET_RE.search(nivo_text))
    signs: set[str] = set()
    has_clean_clause = False

    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(nivo_text) if c.strip()]
    for clause in clauses:
        if _EXPLICIT_CLEAN_RE.search(clause):
            has_clean_clause = True

        # Ignore artificial preventive blasting (PIDA / Gazex) when looking for skier triggers.
        clause_is_pida = bool(_PIDA_RE.search(clause))
        clause_is_old = bool(_OLD_RE.search(clause))
        clause_is_wet = bool(_WET_RE.search(clause))

        # 1. Danger signs: whumpf, shooting crack, hollow snow
        for m in _WHUMPF_RE.finditer(clause):
            if not _is_negated_before(clause, m.start()):
                signs.add("danger_sign")
                break
        if "danger_sign" not in signs and not _NON_SLAB_CRACK_RE.search(clause):
            for m in _CRACK_RE.finditer(clause):
                if not _is_negated_before(clause, m.start()) and not clause_is_wet:
                    signs.add("danger_sign")
                    break

        # 2. Accidental (human/skier-triggered) avalanche/slab
        if not clause_is_pida and not clause_is_old:
            if not (_NATURAL_TRIGGER_RE.search(clause) and not _HUMAN_ACTOR_RE.search(clause)):
                for m in _ACCIDENTAL_RE.finditer(clause):
                    if _is_negated_before(clause, m.start()):
                        continue
                    # Exclude minor wet surface sluffs unless a slab ("plaque"/"cassure") is named
                    if (clause_is_wet or _TINY_SLUFF_RE.search(clause)) and not _SLAB_KEYWORD_RE.search(clause):
                        signs.add("recent_avalanche")
                    else:
                        signs.add("accidental_avalanche")
                    break

        # 3. Spontaneous / natural activity
        if not clause_is_pida and not clause_is_old and _SPONTANEOUS_RE.search(clause):
            for m in list(_AVAL_KEYWORD_RE.finditer(clause)) + list(_SLAB_KEYWORD_RE.finditer(clause)) + list(_SLUFF_KEYWORD_RE.finditer(clause)):
                if not _is_negated_before(clause, m.start()):
                    signs.add("natural_avalanche")
                    break

        # 4. General observed slab / avalanche / sluff -> recent_avalanche
        for m in list(_SLAB_KEYWORD_RE.finditer(clause)) + list(_AVAL_KEYWORD_RE.finditer(clause)) + list(_SLUFF_KEYWORD_RE.finditer(clause)):
            if not _is_negated_before(clause, m.start()):
                if not clause_is_pida:
                    signs.add("recent_avalanche")
                break

    if signs:
        return {
            "nivo_text": nivo_text,
            "avalanche_signs": ",".join(sorted(signs)),
            "avalanche_signs_reported": True,
            "has_instability_sign": True,
            "has_accidental_avalanche": "accidental_avalanche" in signs,
            "has_danger_sign": "danger_sign" in signs,
            "has_no_avalanche_sign": False,
            "is_wet_mention": is_wet,
        }

    if has_clean_clause:
        return {
            "nivo_text": nivo_text,
            "avalanche_signs": "no",
            "avalanche_signs_reported": True,
            "has_instability_sign": False,
            "has_accidental_avalanche": False,
            "has_danger_sign": False,
            "has_no_avalanche_sign": True,
            "is_wet_mention": is_wet,
        }

    # Ambiguous snow-quality note without explicit RAS or avalanche sign -> leave unlabeled.
    return {
        "nivo_text": nivo_text,
        "avalanche_signs": None,
        "avalanche_signs_reported": False,
        "has_instability_sign": False,
        "has_accidental_avalanche": False,
        "has_danger_sign": False,
        "has_no_avalanche_sign": False,
        "is_wet_mention": is_wet,
    }


def _normalize_aspect(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    s = str(raw).strip().upper()
    if s in _FR_TO_EN_ASPECT:
        return _FR_TO_EN_ASPECT[s]
    if s in _VALID_ASPECTS:
        return s
    return None


def skitour_outings_to_dataframe(docs: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    """Convert raw Skitour ``/api/sorties?c=1`` dicts to a DataFrame compatible with NivoDiff."""
    rows: List[Dict[str, Any]] = []
    for doc in docs:
        sid = doc.get("id")
        ts = doc.get("date")
        if not sid or not ts:
            continue
        try:
            dt = datetime.fromtimestamp(int(ts), tz=timezone.utc)
        except Exception:
            continue

        # Season label "YYYY-YYYY" (Dec -> next year; Jan-Aug -> prev year)
        yr = dt.year
        season = f"{yr}-{yr + 1}" if dt.month >= 9 else f"{yr - 1}-{yr}"

        # Coordinates: prefer the highest listed summit (matches Camptocamp summit convention)
        lon = lat = elev_max = elev_min = np.nan
        sommets = doc.get("sommets") or []
        best_s = None
        best_alt = -1e9
        for s in sommets:
            if not isinstance(s, dict):
                continue
            try:
                slat = float(s.get("lat")) if s.get("lat") not in (None, "", "0") else np.nan
                slon = float(s.get("lng")) if s.get("lng") not in (None, "", "0") else np.nan
                salt = float(s.get("altitude")) if s.get("altitude") not in (None, "") else -1e8
            except Exception:
                continue
            if np.isfinite(slat) and np.isfinite(slon) and salt > best_alt:
                best_alt = salt
                best_s = (slon, slat, salt if salt > -1e7 else np.nan)
        if best_s is not None:
            lon, lat, elev_max = best_s

        depart = doc.get("depart")
        if isinstance(depart, dict):
            try:
                if depart.get("altitude_dep") not in (None, ""):
                    elev_min = float(depart["altitude_dep"])
                if not np.isfinite(lon) and depart.get("lat") not in (None, "", "0") and depart.get("lng") not in (None, "", "0"):
                    lat = float(depart["lat"])
                    lon = float(depart["lng"])
            except Exception:
                pass

        try:
            dplus = float(doc["denivele"]) if doc.get("denivele") not in (None, "") else np.nan
        except Exception:
            dplus = np.nan

        if not np.isfinite(elev_max) and np.isfinite(elev_min) and np.isfinite(dplus):
            elev_max = elev_min + dplus

        asp = _normalize_aspect(doc.get("orientation"))
        parsed = parse_skitour_avalanche_signs(doc.get("cond"))
        auteur = doc.get("auteur")
        author_pseudo = auteur.get("pseudo") if isinstance(auteur, dict) else None
        massif_info = doc.get("massif")
        st_massif_id = int(massif_info["id"]) if isinstance(massif_info, dict) and massif_info.get("id") else -1

        # Negative/offset document_id ensures zero collision with Camptocamp IDs
        rows.append(
            {
                "document_id": 100_000_000 + int(sid),
                "skitour_id": int(sid),
                "skitour_massif_id": st_massif_id,
                "source": "skitour",
                "massif": None,
                "date_start": pd.Timestamp(dt.date()),
                "date_end": pd.Timestamp(dt.date()),
                "season": season,
                "elevation_max": elev_max,
                "elevation_min": elev_min,
                "height_diff_up": dplus,
                "lon": lon,
                "lat": lat,
                "condition_rating": doc.get("skiabilite"),
                "ski_rating": doc.get("dif_ski"),
                "snow_quality": None,
                "avalanche_signs": parsed["avalanche_signs"],
                "avalanche_signs_reported": parsed["avalanche_signs_reported"],
                "has_instability_sign": parsed["has_instability_sign"],
                "has_accidental_avalanche": parsed["has_accidental_avalanche"],
                "has_danger_sign": parsed["has_danger_sign"],
                "has_no_avalanche_sign": parsed["has_no_avalanche_sign"],
                "is_wet_mention": parsed["is_wet_mention"],
                "nivo_text": parsed["nivo_text"],
                "orientations": asp,
                "primary_orientation": asp,
                "route_id": None,
                "has_geom_detail": bool(doc.get("gpx") or doc.get("encoded")),
                "title": html.unescape(str(doc.get("titre") or "")).strip(),
                "author_pseudo": author_pseudo,
            }
        )
    return pd.DataFrame(rows)


class SkitourQuotaError(RuntimeError):
    """Raised when the local conservative daily/run request cap is reached."""


class SkitourClient:
    """Sequential, strictly rate-limited client for the official Skitour.fr API."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        cache_dir: Path = Path("data/raw/skitour"),
        min_interval_s: float = 1.6,
        max_daily_requests: int = 800,
        max_run_requests: int = 450,
        timeout_s: float = 45.0,
    ) -> None:
        self.api_key = api_key or load_skitour_api_key()
        self.cache_dir = Path(cache_dir)
        self.pages_dir = self.cache_dir / "pages"
        self.pages_dir.mkdir(parents=True, exist_ok=True)
        self.usage_path = self.cache_dir / "api_usage.json"
        self.min_interval_s = max(1.1, float(min_interval_s))  # always < 55 req/min
        self.max_daily_requests = min(900, int(max_daily_requests))  # always < 1000 req/24h
        self.max_run_requests = int(max_run_requests)
        self.timeout_s = float(timeout_s)
        self._last_req_ts: float = 0.0
        self.run_requests: int = 0
        self.cache_hits: int = 0

    def _today_key(self) -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def get_daily_usage(self) -> int:
        if not self.usage_path.exists():
            return 0
        try:
            data = json.loads(self.usage_path.read_text(encoding="utf-8"))
            return int(data.get(self._today_key(), 0))
        except Exception:
            return 0

    def _increment_usage(self) -> int:
        data: Dict[str, int] = {}
        if self.usage_path.exists():
            try:
                data = json.loads(self.usage_path.read_text(encoding="utf-8"))
            except Exception:
                data = {}
        k = self._today_key()
        data[k] = int(data.get(k, 0)) + 1
        self.usage_path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        return data[k]

    def _get_json(self, endpoint: str, params: Dict[str, Any]) -> Any:
        if self.run_requests >= self.max_run_requests:
            raise SkitourQuotaError(
                f"Stopped cleanly at local run cap ({self.run_requests}/{self.max_run_requests} requests)."
            )
        daily = self.get_daily_usage()
        if daily >= self.max_daily_requests:
            raise SkitourQuotaError(
                f"Stopped cleanly at daily safety cap ({daily}/{self.max_daily_requests} requests today UTC)."
            )

        qs = urllib.parse.urlencode(params)
        url = f"{SKITOUR_API_BASE}{endpoint}?{qs}" if qs else f"{SKITOUR_API_BASE}{endpoint}"

        for attempt in range(3):
            wait = self.min_interval_s - (time.monotonic() - self._last_req_ts)
            if wait > 0:
                time.sleep(wait)
            self._last_req_ts = time.monotonic()
            self.run_requests += 1
            self._increment_usage()

            req = urllib.request.Request(
                url,
                headers={
                    "cle": self.api_key,
                    "User-Agent": "nivodiff-research/1.0 (https://github.com/NivoDiff/nivodiff)",
                    "Accept": "application/json",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    payload = resp.read().decode("utf-8", errors="replace")
                data = json.loads(payload)
                if isinstance(data, dict) and "ERROR" in data:
                    raise RuntimeError(f"Skitour API error for {endpoint}?{qs}: {data['ERROR']}")
                return data
            except urllib.error.HTTPError as exc:
                if exc.code == 429:
                    backoff = 15.0 * (attempt + 1)
                    if attempt == 2:
                        raise SkitourQuotaError(f"HTTP 429 rate limit on {url}; aborting safely.") from exc
                    time.sleep(backoff)
                elif exc.code >= 500 and attempt < 2:
                    time.sleep(4.0 * (attempt + 1))
                else:
                    raise
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                if attempt == 2:
                    raise
                time.sleep(3.0 * (attempt + 1))
        raise RuntimeError(f"Unreachable retry loop for {url}")

    def fetch_sorties_page(
        self,
        massif_id: int,
        season_year: int,
        page: int = 1,
        limit: int = 1000,
    ) -> List[Dict[str, Any]]:
        """Fetch one cached page of detailed Skitour outings (``c=1``)."""
        cache_file = self.pages_dir / f"m{massif_id}_a{season_year}_p{page}.json"
        if cache_file.exists() and cache_file.stat().st_size >= 2:
            self.cache_hits += 1
            return json.loads(cache_file.read_text(encoding="utf-8"))

        data = self._get_json(
            "/sorties",
            {"m": massif_id, "a": season_year, "c": 1, "l": limit, "p": page},
        )
        if not isinstance(data, list):
            data = []
        # Strip heavy photo metadata arrays (we never use photos, saves disk & IO)
        cleaned = []
        for item in data:
            if isinstance(item, dict):
                item_copy = {k: v for k, v in item.items() if k != "photos"}
                cleaned.append(item_copy)
        cache_file.write_text(json.dumps(cleaned, ensure_ascii=False), encoding="utf-8")
        return cleaned

    def fetch_massif_season(
        self,
        massif_id: int,
        season_year: int,
        limit: int = 1000,
        max_pages: int = 5,
    ) -> List[Dict[str, Any]]:
        """Fetch all pages of a (massif_id, season_year) pair, stopping as soon as len < limit."""
        all_docs: List[Dict[str, Any]] = []
        seen_ids: set[str] = set()
        for page in range(1, max_pages + 1):
            batch = self.fetch_sorties_page(massif_id, season_year, page=page, limit=limit)
            new_in_batch = 0
            for doc in batch:
                did = str(doc.get("id", ""))
                if did and did not in seen_ids:
                    seen_ids.add(did)
                    all_docs.append(doc)
                    new_in_batch += 1
            if len(batch) < limit or new_in_batch == 0:
                break
        return all_docs
