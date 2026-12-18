"""Camptocamp public API client for exposure-calibrated ski-touring outings and SERAC incidents."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
import math
from pathlib import Path
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from nivodiff.data.bera import season_for_date

C2C_API_BASE = "https://api.camptocamp.org"
USER_AGENT = "nivodiff-open-research/0.1 (avalanche fracture mechanics research)"

# Camptocamp avalanche_signs vocabulary that indicates field instability / skier trigger
# Note: in Camptocamp v6 API, whumpfs and shooting cracks are encoded as "danger_sign".
INSTABILITY_SIGNS = frozenset(
    {
        "danger_sign",
        "whumpf",
        "cracking",
        "recent_avalanche",
        "accidental_avalanche",
        "natural_avalanche",
        "remote_trigger",
    }
)


def _make_retry_session(retries: int = 4, backoff_factor: float = 0.6) -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    retry = Retry(
        total=retries,
        connect=retries,
        read=retries,
        status=retries,
        status_forcelist=(429, 500, 502, 503, 504),
        backoff_factor=backoff_factor,
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def webmercator_to_wgs84(x: float, y: float) -> Tuple[float, float]:
    """Convert EPSG:3857 (Web Mercator, used by Camptocamp API) to (lon, lat) EPSG:4326."""
    lon = (x / 20037508.34) * 180.0
    lat = (y / 20037508.34) * 180.0
    lat = 180.0 / math.pi * (2.0 * math.atan(math.exp(lat * math.pi / 180.0)) - math.pi / 2.0)
    return lon, lat


def _parse_geometry_point(geom_obj: Optional[Dict[str, Any]]) -> Tuple[Optional[float], Optional[float]]:
    if not geom_obj or not geom_obj.get("geom"):
        return None, None
    try:
        gj = json.loads(geom_obj["geom"]) if isinstance(geom_obj["geom"], str) else geom_obj["geom"]
        if gj.get("type") == "Point" and len(gj.get("coordinates", [])) >= 2:
            x, y = float(gj["coordinates"][0]), float(gj["coordinates"][1])
            return webmercator_to_wgs84(x, y)
    except Exception:
        return None, None
    return None, None


def _extract_title(doc: Dict[str, Any]) -> str:
    title = ""
    for loc in doc.get("locales") or []:
        if loc.get("lang") == "fr" and loc.get("title"):
            title = str(loc["title"])
            break
    if not title and (doc.get("locales") or []):
        title = str(doc["locales"][0].get("title") or "")
    return title


def _extract_route_orientations(doc: Dict[str, Any]) -> Tuple[Optional[str], Optional[str], Optional[int]]:
    """Extract (comma_joined_orientations, primary_orientation, route_id) from primary associated route."""
    routes = (doc.get("associations") or {}).get("routes") or []
    route_id: Optional[int] = None
    orients: List[str] = []
    if routes:
        r0 = routes[0]
        if r0.get("document_id") is not None:
            route_id = int(r0["document_id"])
        raw_o = r0.get("orientations") or []
        orients = [str(o).strip().upper() for o in raw_o if o]
    if not orients and doc.get("orientations"):
        orients = [str(o).strip().upper() for o in (doc.get("orientations") or []) if o]
    if not orients:
        return None, None, route_id
    return ",".join(orients), orients[0], route_id


@dataclass
class CamptocampClient:
    """Polite rate-limited client for the public Camptocamp v6 REST API."""

    timeout: float = 20.0
    sleep_s: float = 0.25

    def __post_init__(self) -> None:
        self._session = _make_retry_session()

    def fetch_outings(
        self,
        area_id: int,
        date_min: str,
        date_max: str,
        activity: str = "skitouring",
        max_docs: int = 500,
        page_size: int = 100,
    ) -> List[Dict[str, Any]]:
        """Fetch paginated ski-touring outing summaries for a Camptocamp massif area."""
        docs: List[Dict[str, Any]] = []
        offset = 0
        while len(docs) < max_docs:
            limit = min(page_size, max_docs - len(docs))
            params = {
                "a": str(area_id),
                "act": activity,
                "date": f"{date_min},{date_max}",
                "limit": limit,
                "offset": offset,
            }
            resp = self._session.get(f"{C2C_API_BASE}/outings", params=params, timeout=self.timeout)
            resp.raise_for_status()
            payload = resp.json()
            batch = payload.get("documents", [])
            if not batch:
                break
            docs.extend(batch)
            offset += len(batch)
            if offset >= int(payload.get("total", 0)):
                break
            if self.sleep_s > 0:
                time.sleep(self.sleep_s)
        return docs

    def fetch_outing_detail(
        self,
        document_id: int,
        session: Optional[requests.Session] = None,
    ) -> Dict[str, Any]:
        """Fetch full outing metadata (including avalanche_signs, snow_quality, routes)."""
        sess = session or self._session
        resp = sess.get(f"{C2C_API_BASE}/outings/{document_id}", timeout=self.timeout)
        resp.raise_for_status()
        if self.sleep_s > 0:
            time.sleep(self.sleep_s)
        return resp.json()

    def fetch_xreports(
        self,
        area_id: int,
        activity: str = "skitouring",
        max_docs: int = 200,
        page_size: int = 100,
    ) -> List[Dict[str, Any]]:
        """Fetch SERAC incident/accident reports for a Camptocamp massif area."""
        docs: List[Dict[str, Any]] = []
        offset = 0
        while len(docs) < max_docs:
            limit = min(page_size, max_docs - len(docs))
            params = {
                "a": str(area_id),
                "act": activity,
                "limit": limit,
                "offset": offset,
            }
            resp = self._session.get(f"{C2C_API_BASE}/xreports", params=params, timeout=self.timeout)
            resp.raise_for_status()
            payload = resp.json()
            batch = payload.get("documents", [])
            if not batch:
                break
            docs.extend(batch)
            offset += len(batch)
            if offset >= int(payload.get("total", 0)):
                break
            if self.sleep_s > 0:
                time.sleep(self.sleep_s)
        return docs

    def fetch_xreport_detail(
        self,
        document_id: int,
        session: Optional[requests.Session] = None,
    ) -> Dict[str, Any]:
        """Fetch full SERAC xreport detail (avalanche_slope, avalanche_level, associations, etc.)."""
        sess = session or self._session
        resp = sess.get(f"{C2C_API_BASE}/xreports/{document_id}", timeout=self.timeout)
        resp.raise_for_status()
        if self.sleep_s > 0:
            time.sleep(self.sleep_s)
        return resp.json()

    def fetch_details_concurrent(
        self,
        endpoint: str,
        document_ids: Sequence[int],
        cache_dir: Optional[Path] = None,
        max_workers: int = 6,
    ) -> Tuple[List[Dict[str, Any]], List[int]]:
        """Concurrently fetch detailed documents for ``endpoint`` ('outings' or 'xreports') with JSON disk cache."""
        if endpoint not in ("outings", "xreports"):
            raise ValueError(f"Unsupported Camptocamp endpoint: {endpoint}")
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)

        thread_local = threading.local()

        def _get_session() -> requests.Session:
            sess = getattr(thread_local, "session", None)
            if sess is None:
                sess = _make_retry_session()
                thread_local.session = sess
            return sess

        def _fetch_one(doc_id: int) -> Tuple[int, Optional[Dict[str, Any]]]:
            cache_path = (cache_dir / f"{doc_id}.json") if cache_dir is not None else None
            if cache_path is not None and cache_path.exists() and cache_path.stat().st_size > 2:
                try:
                    return doc_id, json.loads(cache_path.read_text(encoding="utf-8"))
                except Exception:
                    pass
            sess = _get_session()
            for attempt in range(3):
                try:
                    if endpoint == "outings":
                        payload = self.fetch_outing_detail(doc_id, session=sess)
                    else:
                        payload = self.fetch_xreport_detail(doc_id, session=sess)
                    if cache_path is not None:
                        cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                    return doc_id, payload
                except Exception:
                    if attempt == 2:
                        return doc_id, None
                    time.sleep(0.6 * (attempt + 1))
            return doc_id, None

        results: Dict[int, Dict[str, Any]] = {}
        failed: List[int] = []
        unique_ids = list(dict.fromkeys(int(i) for i in document_ids))
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = [ex.submit(_fetch_one, did) for did in unique_ids]
            for fut in as_completed(futures):
                did, data = fut.result()
                if data is not None:
                    results[did] = data
                else:
                    failed.append(did)

        ordered = [results[did] for did in unique_ids if did in results]
        return ordered, failed


def outings_to_dataframe(docs: Iterable[Dict[str, Any]], massif_key: str) -> pd.DataFrame:
    """Normalize Camptocamp outing JSON documents (summary or detail) into a tidy DataFrame."""
    rows: List[Dict[str, Any]] = []
    for doc in docs:
        lon, lat = _parse_geometry_point(doc.get("geometry"))
        signs = doc.get("avalanche_signs") or []
        signs_set = {str(s).strip() for s in signs if s}
        has_instability_sign = bool(signs_set & INSTABILITY_SIGNS)
        has_accidental_avalanche = "accidental_avalanche" in signs_set
        has_no_avalanche_sign = ("no" in signs_set) and not has_instability_sign
        orientations_str, primary_orientation, route_id = _extract_route_orientations(doc)

        date_start = doc.get("date_start")
        rows.append(
            {
                "document_id": int(doc["document_id"]),
                "massif": massif_key,
                "date_start": date_start,
                "date_end": doc.get("date_end"),
                "season": season_for_date(date_start),
                "elevation_max": doc.get("elevation_max"),
                "elevation_min": doc.get("elevation_min"),
                "height_diff_up": doc.get("height_diff_up"),
                "lon": lon,
                "lat": lat,
                "condition_rating": doc.get("condition_rating"),
                "ski_rating": doc.get("ski_rating"),
                "snow_quality": doc.get("snow_quality"),
                "avalanche_signs": ",".join(sorted(signs_set)) if signs_set else None,
                "avalanche_signs_reported": bool(signs_set),
                "has_instability_sign": has_instability_sign,
                "has_accidental_avalanche": has_accidental_avalanche,
                "has_no_avalanche_sign": has_no_avalanche_sign,
                "orientations": orientations_str,
                "primary_orientation": primary_orientation,
                "route_id": route_id,
                "has_geom_detail": bool((doc.get("geometry") or {}).get("has_geom_detail")),
                "title": _extract_title(doc),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df["date_start"] = pd.to_datetime(df["date_start"], errors="coerce")
        df["date_end"] = pd.to_datetime(df["date_end"], errors="coerce")
    return df


def xreports_to_dataframe(docs: Iterable[Dict[str, Any]], massif_key: str) -> pd.DataFrame:
    """Normalize Camptocamp SERAC incident reports (summary or detail) into a tidy DataFrame."""
    rows: List[Dict[str, Any]] = []
    for doc in docs:
        lon, lat = _parse_geometry_point(doc.get("geometry"))
        event_types = doc.get("event_type")
        if isinstance(event_types, list):
            event_str = ",".join(sorted(str(e) for e in event_types if e))
        else:
            event_str = str(event_types) if event_types is not None else None
        orientations_str, primary_orientation, route_id = _extract_route_orientations(doc)
        dt = doc.get("date")
        rows.append(
            {
                "document_id": int(doc["document_id"]),
                "massif": massif_key,
                "date": dt,
                "season": season_for_date(dt),
                "elevation": doc.get("elevation"),
                "lon": lon,
                "lat": lat,
                "event_type": event_str,
                "event_activity": doc.get("event_activity"),
                "is_avalanche": bool(event_str and "avalanche" in event_str.lower()),
                "severity": doc.get("severity"),
                "avalanche_level": doc.get("avalanche_level"),
                "avalanche_slope": doc.get("avalanche_slope"),
                "orientations": orientations_str,
                "primary_orientation": primary_orientation,
                "route_id": route_id,
                "nb_impacted": doc.get("nb_impacted"),
                "nb_participants": doc.get("nb_participants"),
                "rescue": doc.get("rescue"),
                "title": _extract_title(doc),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def save_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)

