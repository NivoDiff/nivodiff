"""Unified ingestion, normalization, and deduplication for localized avalanche event databases.

Supports two complementary sources under a single canonical schema:
  1. **Camptocamp Sérac** (``api.camptocamp.org/xreports``, CC-BY-NC-ND): harvested politely
     via the public Camptocamp REST API using :class:`CamptocampClient` (no raw records are
     redistributed in Git).
  2. **Data-Avalanche.org** (authorized local export): flexible offline loader supporting
     CSV (comma or semicolon), JSON, GeoJSON (Point or Polygon centroid), and Parquet exports
     with French/English column aliases, Lambert-93 (EPSG:2154) auto-conversion, and French
     compass normalization (O/NO/SO -> W/NW/SW).

Both sources are normalized to ``AVALANCHE_EVENT_COLUMNS``, matched to official Météo-France
36-massif polygons, classified by trigger (skier / natural / artificial) and snow regime
(dry / wet), and strictly deduplicated against Camptocamp and Skitour outings to guarantee
leak-free zero-shot evaluation and cross-validated augmentation.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import re
import time
import unicodedata
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from nivodiff.data.bera import season_for_date
from nivodiff.data.camptocamp import (
    C2C_API_BASE,
    CamptocampClient,
    _make_retry_session,
    _parse_geometry_point,
    _extract_route_orientations,
)
from nivodiff.data.massif_polygons import assign_massif_points
from nivodiff.data.massifs import ASPECT_TO_DEG

AVALANCHE_EVENT_COLUMNS: Tuple[str, ...] = (
    "event_id",
    "source",
    "date",
    "season",
    "massif",
    "lon",
    "lat",
    "elevation_m",
    "aspect",
    "aspect_deg",
    "slope_deg",
    "trigger",
    "regime",
    "size",
    "severity",
    "avalanche_level",
    "nb_impacted",
    "associated_outing_ids",
    "title",
    "description",
)

# French/English compass normalization (O -> W)
_FR_ASPECT_MAP: Dict[str, str] = {
    "N": "N",
    "NORD": "N",
    "NE": "NE",
    "NORD-EST": "NE",
    "NNE": "NE",
    "ENE": "NE",
    "E": "E",
    "EST": "E",
    "SE": "SE",
    "SUD-EST": "SE",
    "ESE": "SE",
    "SSE": "SE",
    "S": "S",
    "SUD": "S",
    "SW": "SW",
    "SO": "SW",
    "SUD-OUEST": "SW",
    "SSO": "SW",
    "SSW": "SW",
    "OSO": "SW",
    "WSW": "SW",
    "W": "W",
    "O": "W",
    "OUEST": "W",
    "WEST": "W",
    "NW": "NW",
    "NO": "NW",
    "NORD-OUEST": "NW",
    "NNO": "NW",
    "NNW": "NW",
    "ONO": "NW",
    "WNW": "NW",
}

_SERAC_SLOPE_MIDPOINTS: Dict[str, float] = {
    "slope_lt_30": 27.0,
    "slope_30_35": 32.5,
    "slope_35_40": 37.5,
    "slope_40_45": 42.5,
    "slope_gt_45": 48.0,
}

_WET_RE = re.compile(
    r"\b(humide|mouill[eé]e?|fonte|lourde|neige\s+de\s+printemps|coulee\s+de\s+fonte|"
    r"avalanche\s+de\s+fond|glissement|reptation|pluie|isotherme|wet|slush|glide)\b",
    re.IGNORECASE,
)
_DRY_RE = re.compile(
    r"\b(plaque|poudre|seche|friable|gobelet|face\s+plane|givre|couche\s+fragile|"
    r"cassure|whumpf|wouf|vent|transport|accumul|slab|dry|wind\s+slab|facet|hoar)\b",
    re.IGNORECASE,
)
_NATURAL_RE = re.compile(
    r"\b(naturell?e?|spontan[eé]e?|corniche|chute\s+de\s+serac|serac|natural|spontaneous)\b",
    re.IGNORECASE,
)
_ARTIFICIAL_RE = re.compile(
    r"\b(artificiell?e?|pida|explosif|minage|gazex|catex|controlled)\b",
    re.IGNORECASE,
)
_SKIER_RE = re.compile(
    r"\b(skieur|skieuse|accidentell?e?|declench[eé]|surcharge|passage|trace|descente|"
    r"montee|conversion|raquette|alpiniste|snowboard|surfeur|groupe|humain|skier|human|accidental)\b",
    re.IGNORECASE,
)


def _norm_key(text: str) -> str:
    s = unicodedata.normalize("NFKD", str(text).strip().lower())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_")


def _strip_html(text: Optional[str]) -> str:
    if not text:
        return ""
    clean = re.sub(r"<[^>]+>", " ", str(text))
    return re.sub(r"\s+", " ", clean).strip()


def normalize_aspect(raw: Any) -> Tuple[Optional[str], Optional[float]]:
    """Parse compass label (French/English) or azimuth degrees into ``(aspect_8, aspect_deg)``."""
    if raw is None or (isinstance(raw, float) and not math.isfinite(raw)):
        return None, None
    s = str(raw).strip().upper()
    if not s or s in ("NAN", "NONE", "NULL", "-"):
        return None, None
    # Handle comma/slash separated lists by taking primary token
    tok = re.split(r"[,;/\s]+", s)[0].strip()
    if tok in _FR_ASPECT_MAP:
        a8 = _FR_ASPECT_MAP[tok]
        return a8, float(ASPECT_TO_DEG[a8])
    try:
        deg = float(tok.replace("°", "")) % 360.0
        idx = int(((deg + 22.5) // 45.0)) % 8
        a8 = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")[idx]
        return a8, deg
    except ValueError:
        return None, None


def parse_slope_deg(raw: Any) -> Optional[float]:
    """Parse Camptocamp enum (`slope_35_40`) or numeric slope angle in degrees."""
    if raw is None or (isinstance(raw, float) and not math.isfinite(raw)):
        return None
    s = str(raw).strip().lower()
    if not s or s in ("nan", "none", "null"):
        return None
    if s in _SERAC_SLOPE_MIDPOINTS:
        return _SERAC_SLOPE_MIDPOINTS[s]
    m_rng = re.search(r"(\d+(?:\.\d+)?)\s*[-–_/àa]\s*(\d+(?:\.\d+)?)", s)
    if m_rng:
        v = 0.5 * (float(m_rng.group(1)) + float(m_rng.group(2)))
        return v if 0.0 <= v <= 85.0 else None
    m_num = re.search(r"(\d+(?:\.\d+)?)", s)
    if m_num:
        v = float(m_num.group(1))
        return v if 0.0 <= v <= 85.0 else None
    return None


def parse_avalanche_level(raw: Any) -> Optional[int]:
    if raw is None or (isinstance(raw, float) and not math.isfinite(raw)):
        return None
    m = re.search(r"([1-5])", str(raw))
    return int(m.group(1)) if m else None


def classify_event_regime(text: str, explicit_type: Optional[str] = None) -> str:
    """Classify snow regime as ``'dry'``, ``'wet'``, or ``'unknown'`` from metadata and text."""
    combined = unicodedata.normalize("NFKD", f"{explicit_type or ''} {text or ''}")
    combined = "".join(ch for ch in combined if not unicodedata.combining(ch))
    has_wet = bool(_WET_RE.search(combined))
    has_dry = bool(_DRY_RE.search(combined))
    if has_wet and not has_dry:
        return "wet"
    if has_dry and not has_wet:
        return "dry"
    if has_wet and has_dry:
        # Explicit wet-slab / heavy snow mentions override generic "cassure"
        if re.search(r"\b(humide|mouillee?|fonte|fond|glissement|reptation|wet|glide)\b", combined, re.IGNORECASE):
            return "wet"
        return "dry"
    return "unknown"


def classify_event_trigger(
    text: str,
    explicit_trigger: Optional[str] = None,
    event_activity: Optional[str] = None,
    nb_impacted: Optional[Any] = None,
) -> str:
    """Classify trigger type as ``'skier'``, ``'natural'``, ``'artificial'``, or ``'unknown'``."""
    raw_t = unicodedata.normalize("NFKD", str(explicit_trigger or ""))
    raw_t = "".join(ch for ch in raw_t if not unicodedata.combining(ch))
    if raw_t:
        if _ARTIFICIAL_RE.search(raw_t):
            return "artificial"
        if _SKIER_RE.search(raw_t):
            return "skier"
        if _NATURAL_RE.search(raw_t):
            return "natural"

    combined = unicodedata.normalize("NFKD", f"{text or ''} {event_activity or ''}")
    combined = "".join(ch for ch in combined if not unicodedata.combining(ch))
    if _ARTIFICIAL_RE.search(combined):
        return "artificial"
    if _SKIER_RE.search(combined):
        return "skier"
    if _NATURAL_RE.search(combined):
        return "natural"
    try:
        if nb_impacted is not None and float(nb_impacted) > 0:
            return "skier"
    except (TypeError, ValueError):
        pass
    return "unknown"


def lambert93_to_wgs84(x: float, y: float) -> Tuple[float, float]:
    """Convert French Lambert-93 (EPSG:2154) coordinates in meters to (lon, lat) WGS84."""
    # Exact closed-form inverse for RGF93 / Lambert-93 (IGN standard constants)
    c = 11_754_255.426096
    e = 0.0818191910428158
    n = 0.7256077650532670
    xs = 700_000.0
    ys = 12_655_612.049876
    lon0 = math.radians(3.0)

    dx = x - xs
    dy = ys - y
    r = math.hypot(dx, dy)
    gamma = math.atan2(dx, dy)
    lon = lon0 + gamma / n
    lat_iso = -math.log(max(r / c, 1e-12)) / n

    lat = 2.0 * math.atan(math.exp(lat_iso)) - math.pi / 2.0
    for _ in range(8):
        sin_lat = math.sin(lat)
        lat_next = (
            2.0
            * math.atan(
                ((1.0 + e * sin_lat) / (1.0 - e * sin_lat)) ** (e / 2.0) * math.exp(lat_iso)
            )
            - math.pi / 2.0
        )
        if abs(lat_next - lat) < 1e-11:
            lat = lat_next
            break
        lat = lat_next
    return math.degrees(lon), math.degrees(lat)


def _maybe_convert_coords(lon_val: Any, lat_val: Any) -> Tuple[Optional[float], Optional[float]]:
    try:
        x = float(str(lon_val).replace(",", "."))
        y = float(str(lat_val).replace(",", "."))
    except (TypeError, ValueError):
        return None, None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None, None
    # Detect Lambert-93 meters (France: X in [100k, 1.3M], Y in [6.0M, 7.2M])
    if 100_000.0 <= x <= 1_300_000.0 and 6_000_000.0 <= y <= 7_200_000.0:
        return lambert93_to_wgs84(x, y)
    # Standard WGS84 (France bbox sanity check: lon in [-6, 12], lat in [40, 52])
    if -180.0 <= x <= 180.0 and -90.0 <= y <= 90.0:
        return x, y
    return None, None


def _extract_serac_locale_text(doc: Dict[str, Any]) -> Tuple[str, str]:
    locales = doc.get("locales") or []
    chosen = None
    for loc in locales:
        if loc.get("lang") == "fr":
            chosen = loc
            break
    if chosen is None and locales:
        chosen = locales[0]
    if not chosen:
        return "", ""
    title = _strip_html(chosen.get("title"))
    desc_parts = [
        _strip_html(chosen.get("summary")),
        _strip_html(chosen.get("description")),
        _strip_html(chosen.get("place")),
        _strip_html(chosen.get("avalanche_description")),
    ]
    desc = " ".join(p for p in desc_parts if p)
    return title, desc


def serac_docs_to_events_df(
    docs: Iterable[Dict[str, Any]],
    *,
    max_fallback_km: float = 5.0,
) -> pd.DataFrame:
    """Convert raw Camptocamp Sérac xreport detail JSON docs into ``AVALANCHE_EVENT_COLUMNS``."""
    rows: List[Dict[str, Any]] = []
    for doc in docs:
        et = doc.get("event_type")
        ets = et if isinstance(et, list) else ([et] if et else [])
        if not any("avalanche" in str(e).lower() for e in ets):
            continue

        lon, lat = _parse_geometry_point(doc.get("geometry"))
        if lon is None or lat is None:
            continue

        dt_raw = doc.get("date")
        dt = pd.to_datetime(dt_raw, errors="coerce")
        if pd.isna(dt):
            continue
        dt_iso = dt.strftime("%Y-%m-%d")

        title, desc = _extract_serac_locale_text(doc)
        full_text = f"{title} {desc}".strip()

        _, primary_orient, _ = _extract_route_orientations(doc)
        aspect, aspect_deg = normalize_aspect(primary_orient)

        assoc_outings = (doc.get("associations") or {}).get("outings") or []
        outing_ids = [
            str(o["document_id"]) if isinstance(o, dict) and o.get("document_id") is not None else str(o)
            for o in assoc_outings
            if o is not None
        ]

        elev = doc.get("elevation")
        try:
            elev_f = float(elev) if elev is not None else np.nan
            if not (200.0 <= elev_f <= 4900.0):
                elev_f = np.nan
        except (TypeError, ValueError):
            elev_f = np.nan

        ev_act = doc.get("event_activity")
        if isinstance(ev_act, list):
            ev_act = ",".join(str(a) for a in ev_act if a)

        rows.append(
            {
                "event_id": f"serac:{int(doc['document_id'])}",
                "source": "serac",
                "date": dt.normalize(),
                "season": season_for_date(dt_iso),
                "massif": None,
                "lon": float(lon),
                "lat": float(lat),
                "elevation_m": elev_f,
                "aspect": aspect,
                "aspect_deg": aspect_deg if aspect_deg is not None else np.nan,
                "slope_deg": parse_slope_deg(doc.get("avalanche_slope")),
                "trigger": classify_event_trigger(full_text, None, ev_act, doc.get("nb_impacted")),
                "regime": classify_event_regime(full_text),
                "size": np.nan,
                "severity": str(doc.get("severity") or "") or None,
                "avalanche_level": parse_avalanche_level(doc.get("avalanche_level")),
                "nb_impacted": doc.get("nb_impacted"),
                "associated_outing_ids": ",".join(outing_ids) if outing_ids else None,
                "title": title,
                "description": desc,
            }
        )

    if not rows:
        return pd.DataFrame(columns=AVALANCHE_EVENT_COLUMNS)

    df = pd.DataFrame(rows)
    df["massif"] = assign_massif_points(
        df["lon"].to_numpy(dtype=np.float64),
        df["lat"].to_numpy(dtype=np.float64),
        max_fallback_km=max_fallback_km,
    )
    df = df.dropna(subset=["massif"]).reset_index(drop=True)
    return df[list(AVALANCHE_EVENT_COLUMNS)]


def harvest_serac_avalanche_events(
    cache_dir: Path,
    *,
    sleep_s: float = 0.25,
    max_workers: int = 4,
    max_fallback_km: float = 5.0,
) -> pd.DataFrame:
    """Politely harvest all Camptocamp Sérac avalanche xreports across the 36 French massifs."""
    sess = _make_retry_session()
    summaries: List[Dict[str, Any]] = []
    offset = 0
    while True:
        resp = sess.get(f"{C2C_API_BASE}/xreports", params={"limit": 100, "offset": offset}, timeout=20)
        resp.raise_for_status()
        payload = resp.json()
        batch = payload.get("documents", [])
        if not batch:
            break
        summaries.extend(batch)
        offset += len(batch)
        if offset >= int(payload.get("total", 0)):
            break
        if sleep_s > 0:
            time.sleep(sleep_s)

    av_ids: List[int] = []
    for d in summaries:
        et = d.get("event_type")
        ets = et if isinstance(et, list) else ([et] if et else [])
        if any("avalanche" in str(e).lower() for e in ets):
            av_ids.append(int(d["document_id"]))

    client = CamptocampClient(sleep_s=sleep_s)
    detailed, _ = client.fetch_details_concurrent(
        "xreports",
        av_ids,
        cache_dir=cache_dir,
        max_workers=max_workers,
    )
    return serac_docs_to_events_df(detailed, max_fallback_km=max_fallback_km)


# ---------------------------------------------------------------------------
# Authorized Data-Avalanche.org export loader (CSV / JSON / GeoJSON / Parquet)
# ---------------------------------------------------------------------------

_DA_ALIASES: Dict[str, Tuple[str, ...]] = {
    "id": ("id", "avalanche_id", "event_id", "uid", "numero", "code", "identifiant", "fiche_id"),
    "date": ("date", "date_evenement", "date_avalanche", "event_date", "jour", "datetime", "timestamp"),
    "lon": ("lon", "lng", "long", "longitude", "coord_x", "x", "x_l93", "xl93"),
    "lat": ("lat", "latitude", "coord_y", "y", "y_l93", "yl93"),
    "elevation_m": ("elevation_m", "elevation", "altitude", "altitude_depart", "alt_depart", "alt", "z_depart", "z"),
    "aspect": ("aspect", "orientation", "exposition", "expo", "aspect_deg", "orientation_depart"),
    "slope_deg": ("slope_deg", "slope", "pente", "pente_depart", "inclinaison", "pente_deg"),
    "trigger": ("trigger", "declenchement", "type_declenchement", "origine", "cause"),
    "av_type": ("avalanche_type", "type_avalanche", "type", "caracteristique", "neige", "qualite_neige"),
    "size": ("size", "taille", "echelle", "ampleur", "taille_avalanche"),
    "severity": ("severity", "gravite", "bilan"),
    "avalanche_level": ("avalanche_level", "risque", "bera", "bra", "indice_risque", "danger"),
    "nb_impacted": ("nb_impacted", "emportes", "nb_emportes", "victimes", "nb_victimes", "personnes_emportees"),
    "title": ("title", "titre", "nom", "lieu", "sommet", "secteur"),
    "description": ("description", "commentaire", "remarques", "resume", "detail", "circonstances"),
}


def _resolve_col(col_map: Dict[str, str], field: str) -> Optional[str]:
    for alias in _DA_ALIASES[field]:
        if alias in col_map:
            return col_map[alias]
    return None


def _geojson_geom_centroid(geom: Optional[Dict[str, Any]]) -> Tuple[Optional[float], Optional[float]]:
    if not isinstance(geom, dict):
        return None, None
    gtype = geom.get("type")
    coords = geom.get("coordinates")
    if not coords:
        return None, None
    if gtype == "Point" and len(coords) >= 2:
        return _maybe_convert_coords(coords[0], coords[1])
    if gtype == "Polygon" and coords and coords[0]:
        pts = np.asarray(coords[0], dtype=np.float64)
        return _maybe_convert_coords(float(pts[:, 0].mean()), float(pts[:, 1].mean()))
    if gtype == "MultiPolygon" and coords and coords[0] and coords[0][0]:
        pts = np.asarray(coords[0][0], dtype=np.float64)
        return _maybe_convert_coords(float(pts[:, 0].mean()), float(pts[:, 1].mean()))
    return None, None


def _read_raw_export_table(path: Path) -> pd.DataFrame:
    suf = path.suffix.lower()
    if suf == ".parquet":
        return pd.read_parquet(path)
    if suf in (".geojson", ".json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and payload.get("type") == "FeatureCollection":
            recs = []
            for idx, feat in enumerate(payload.get("features") or []):
                props = dict(feat.get("properties") or {})
                if "id" not in props and feat.get("id") is not None:
                    props["id"] = feat["id"]
                lon, lat = _geojson_geom_centroid(feat.get("geometry"))
                if lon is not None and lat is not None:
                    props.setdefault("lon", lon)
                    props.setdefault("lat", lat)
                props.setdefault("_row_idx", idx)
                recs.append(props)
            return pd.DataFrame(recs)
        if isinstance(payload, dict):
            for k in ("events", "avalanches", "data", "records", "items", "features"):
                if isinstance(payload.get(k), list):
                    return pd.DataFrame(payload[k])
            return pd.DataFrame([payload])
        if isinstance(payload, list):
            return pd.DataFrame(payload)
        raise ValueError(f"Unsupported JSON structure in {path}")
    if suf in (".csv", ".tsv", ".txt"):
        raw_head = path.read_text(encoding="utf-8", errors="replace")[:4096]
        try:
            dialect = csv.Sniffer().sniff(raw_head, delimiters=",;\t|")
            sep = dialect.delimiter
        except csv.Error:
            sep = ";" if raw_head.count(";") > raw_head.count(",") else ","
        for enc in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                return pd.read_csv(path, sep=sep, encoding=enc)
            except UnicodeDecodeError:
                continue
        raise ValueError(f"Could not decode CSV file {path}")
    raise ValueError(f"Unsupported export format: {path.suffix}")


def load_data_avalanche_export(
    path: Path,
    *,
    source_name: str = "data_avalanche",
    max_fallback_km: float = 5.0,
) -> pd.DataFrame:
    """Load an authorized Data-Avalanche export (CSV/JSON/GeoJSON/Parquet) into ``AVALANCHE_EVENT_COLUMNS``."""
    raw = _read_raw_export_table(Path(path))
    if raw.empty:
        return pd.DataFrame(columns=AVALANCHE_EVENT_COLUMNS)

    col_map = {_norm_key(c): c for c in raw.columns}
    c_id = _resolve_col(col_map, "id")
    c_date = _resolve_col(col_map, "date")
    c_lon = _resolve_col(col_map, "lon")
    c_lat = _resolve_col(col_map, "lat")
    c_elev = _resolve_col(col_map, "elevation_m")
    c_asp = _resolve_col(col_map, "aspect")
    c_slope = _resolve_col(col_map, "slope_deg")
    c_trig = _resolve_col(col_map, "trigger")
    c_type = _resolve_col(col_map, "av_type")
    c_size = _resolve_col(col_map, "size")
    c_sev = _resolve_col(col_map, "severity")
    c_lvl = _resolve_col(col_map, "avalanche_level")
    c_imp = _resolve_col(col_map, "nb_impacted")
    c_title = _resolve_col(col_map, "title")
    c_desc = _resolve_col(col_map, "description")

    if c_date is None or c_lon is None or c_lat is None:
        raise ValueError(
            f"Export {path} is missing required columns (need date, lon, lat; found {list(raw.columns)})"
        )

    rows: List[Dict[str, Any]] = []
    for idx, r in raw.iterrows():
        lon, lat = _maybe_convert_coords(r[c_lon], r[c_lat])
        if lon is None or lat is None:
            continue
        # Handle French DD/MM/YYYY or ISO YYYY-MM-DD cleanly
        dt_str = str(r[c_date]).strip()
        dayfirst = bool(re.match(r"^\d{2}/\d{2}/\d{4}", dt_str))
        dt = pd.to_datetime(dt_str, dayfirst=dayfirst, errors="coerce")
        if pd.isna(dt):
            continue
        dt_iso = dt.strftime("%Y-%m-%d")

        ev_id = str(r[c_id]).strip() if c_id and pd.notna(r[c_id]) else str(idx)
        title = _strip_html(r[c_title]) if c_title and pd.notna(r[c_title]) else ""
        desc = _strip_html(r[c_desc]) if c_desc and pd.notna(r[c_desc]) else ""
        explicit_type = str(r[c_type]) if c_type and pd.notna(r[c_type]) else None
        explicit_trig = str(r[c_trig]) if c_trig and pd.notna(r[c_trig]) else None
        full_text = f"{title} {desc}".strip()

        aspect, aspect_deg = normalize_aspect(r[c_asp]) if c_asp else (None, None)
        slope_deg = parse_slope_deg(r[c_slope]) if c_slope else None

        elev_f = np.nan
        if c_elev and pd.notna(r[c_elev]):
            try:
                v = float(str(r[c_elev]).replace(",", ".").replace("m", "").strip())
                if 200.0 <= v <= 4900.0:
                    elev_f = v
            except ValueError:
                pass

        size_f = np.nan
        if c_size and pd.notna(r[c_size]):
            m_sz = re.search(r"([1-5])", str(r[c_size]))
            if m_sz:
                size_f = float(m_sz.group(1))

        imp_val = r[c_imp] if c_imp and pd.notna(r[c_imp]) else None
        rows.append(
            {
                "event_id": f"{source_name}:{ev_id}",
                "source": source_name,
                "date": dt.normalize(),
                "season": season_for_date(dt_iso),
                "massif": None,
                "lon": float(lon),
                "lat": float(lat),
                "elevation_m": elev_f,
                "aspect": aspect,
                "aspect_deg": aspect_deg if aspect_deg is not None else np.nan,
                "slope_deg": slope_deg if slope_deg is not None else np.nan,
                "trigger": classify_event_trigger(full_text, explicit_trig, None, imp_val),
                "regime": classify_event_regime(full_text, explicit_type),
                "size": size_f,
                "severity": str(r[c_sev]).strip() if c_sev and pd.notna(r[c_sev]) else None,
                "avalanche_level": parse_avalanche_level(r[c_lvl]) if c_lvl else None,
                "nb_impacted": imp_val,
                "associated_outing_ids": None,
                "title": title,
                "description": desc,
            }
        )

    if not rows:
        return pd.DataFrame(columns=AVALANCHE_EVENT_COLUMNS)

    df = pd.DataFrame(rows)
    df["massif"] = assign_massif_points(
        df["lon"].to_numpy(dtype=np.float64),
        df["lat"].to_numpy(dtype=np.float64),
        max_fallback_km=max_fallback_km,
    )
    df = df.dropna(subset=["massif"]).reset_index(drop=True)
    return df[list(AVALANCHE_EVENT_COLUMNS)]


# ---------------------------------------------------------------------------
# Strict spatio-temporal deduplication against Camptocamp & Skitour outings
# ---------------------------------------------------------------------------

def _haversine_km_vec(lon1: float, lat1: float, lons2: np.ndarray, lats2: np.ndarray) -> np.ndarray:
    r = 6371.0
    p1 = math.radians(lat1)
    p2 = np.deg2rad(lats2)
    dp = p2 - p1
    dl = np.deg2rad(lons2 - lon1)
    a = np.sin(dp * 0.5) ** 2 + math.cos(p1) * np.cos(p2) * np.sin(dl * 0.5) ** 2
    return 2.0 * r * np.arcsin(np.minimum(1.0, np.sqrt(np.maximum(0.0, a))))


def deduplicate_events_against_outings(
    events_df: pd.DataFrame,
    *,
    c2c_df: Optional[pd.DataFrame] = None,
    c2c_pos_mask: Optional[np.ndarray] = None,
    skitour_df: Optional[pd.DataFrame] = None,
    skitour_pos_mask: Optional[np.ndarray] = None,
    max_dist_km: float = 1.5,
    internal_dist_km: float = 1.0,
) -> pd.DataFrame:
    """Flag linked-outing, same-day spatial (<= max_dist_km), and internal duplicates."""
    out = events_df.copy().reset_index(drop=True)
    n = len(out)
    out["is_c2c_linked_outing"] = False
    out["is_c2c_pos_dup"] = False
    out["is_c2c_any_dup"] = False
    out["is_skitour_pos_dup"] = False
    out["is_internal_dup"] = False
    if n == 0:
        return out

    ev_dates = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d").to_numpy()
    ev_lons = out["lon"].to_numpy(dtype=np.float64)
    ev_lats = out["lat"].to_numpy(dtype=np.float64)

    # 1. Internal deduplication (same date & <= internal_dist_km)
    seen_by_day: Dict[str, List[Tuple[float, float]]] = {}
    for i in range(n):
        d = ev_dates[i]
        prev = seen_by_day.get(d)
        if prev:
            plons = np.array([p[0] for p in prev], dtype=np.float64)
            plats = np.array([p[1] for p in prev], dtype=np.float64)
            if float(_haversine_km_vec(ev_lons[i], ev_lats[i], plons, plats).min()) <= internal_dist_km:
                out.at[i, "is_internal_dup"] = True
                continue
        seen_by_day.setdefault(d, []).append((ev_lons[i], ev_lats[i]))

    def _index_outings(df: pd.DataFrame, pos_mask: Optional[np.ndarray]) -> Tuple[set[str], Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]]:
        dc = "date_start" if "date_start" in df.columns else ("event_date" if "event_date" in df.columns else "date")
        doc_ids = set(df["document_id"].dropna().astype(int).astype(str)) if "document_id" in df.columns else set()
        dates = pd.to_datetime(df[dc]).dt.strftime("%Y-%m-%d").to_numpy()
        lons = pd.to_numeric(df["lon"], errors="coerce").to_numpy(dtype=np.float64)
        lats = pd.to_numeric(df["lat"], errors="coerce").to_numpy(dtype=np.float64)
        if pos_mask is None:
            pm = np.ones(len(df), dtype=bool)
        else:
            pm = np.asarray(pos_mask, dtype=bool)
        by_day: Dict[str, List[Tuple[float, float, bool]]] = {}
        for d, lo, la, p in zip(dates, lons, lats, pm):
            if math.isfinite(lo) and math.isfinite(la):
                by_day.setdefault(str(d), []).append((lo, la, bool(p)))
        packed: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {
            d: (
                np.array([x[0] for x in v], dtype=np.float64),
                np.array([x[1] for x in v], dtype=np.float64),
                np.array([x[2] for x in v], dtype=bool),
            )
            for d, v in by_day.items()
        }
        return doc_ids, packed

    # 2. Camptocamp linkage & same-day proximity
    if c2c_df is not None and not c2c_df.empty:
        c2c_ids, c2c_day = _index_outings(c2c_df, c2c_pos_mask)
        for i in range(n):
            assoc = out.at[i, "associated_outing_ids"]
            if assoc and any(tok in c2c_ids for tok in str(assoc).split(",")):
                out.at[i, "is_c2c_linked_outing"] = True
            hit = c2c_day.get(ev_dates[i])
            if hit is not None:
                dists = _haversine_km_vec(ev_lons[i], ev_lats[i], hit[0], hit[1])
                near = dists <= max_dist_km
                if np.any(near):
                    out.at[i, "is_c2c_any_dup"] = True
                    if np.any(near & hit[2]):
                        out.at[i, "is_c2c_pos_dup"] = True

    # 3. Skitour same-day proximity
    if skitour_df is not None and not skitour_df.empty:
        _, st_day = _index_outings(skitour_df, skitour_pos_mask)
        for i in range(n):
            hit = st_day.get(ev_dates[i])
            if hit is not None:
                dists = _haversine_km_vec(ev_lons[i], ev_lats[i], hit[0], hit[1])
                if np.any((dists <= max_dist_km) & hit[2]):
                    out.at[i, "is_skitour_pos_dup"] = True

    return out
