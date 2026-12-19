"""Parser and archive client for Météo-France BERA (BRA) XML bulletins."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
import re
import threading
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import unicodedata
from urllib.parse import unquote
import xml.etree.ElementTree as ET

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from nivodiff.data.massifs import ASPECTS_8, STUDY_MASSIFS

BRA_ARCHIVE_BASE = "https://files.data.gouv.fr/meteofrance/data/BULLETIN/BRA"
USER_AGENT = "nivodiff-open-research/0.1"

# Canonical 4-winter pilot definitions: (season_label, start_date, end_date)
WINTER_SEASONS: Tuple[Tuple[str, str, str], ...] = (
    ("2021-2022", "2021-12-01", "2022-04-30"),
    ("2022-2023", "2022-12-01", "2023-04-30"),
    ("2023-2024", "2023-12-01", "2024-04-30"),
    ("2024-2025", "2024-12-01", "2025-04-30"),
)

# Full 9-winter study definitions (2016-2017 through 2024-2025, Dec 1 – Apr 30)
STUDY_WINTER_SEASONS: Tuple[Tuple[str, str, str], ...] = (
    ("2016-2017", "2016-12-01", "2017-04-30"),
    ("2017-2018", "2017-12-01", "2018-04-30"),
    ("2018-2019", "2018-12-01", "2019-04-30"),
    ("2019-2020", "2019-12-01", "2020-04-30"),
    ("2020-2021", "2020-12-01", "2021-04-30"),
    *WINTER_SEASONS,
)

# Official EAWS / Météo-France Situation Avalancheuse Typique (SAT) codes
SAT_LABELS: Dict[int, str] = {
    1: "neige_fraiche",
    2: "neige_ventee",
    3: "sous_couche_fragile_persistante",
    4: "neige_humide",
    5: "avalanches_de_fond",
    6: "pas_de_situation_typique",
}


def _strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def _normalize_massif_token(text: str) -> str:
    """Normalize massif names/filename prefixes across hyphens, spaces, %20, accents, and case."""
    clean = _strip_accents(unquote(text)).strip().lower()
    return re.sub(r"[^a-z0-9]+", "_", clean).strip("_")


def _extract_xml_massif_token(filename: str) -> str:
    """Extract normalized massif prefix from a BRA XML filename (e.g. HAUTE-BIGORRE_20170115143547.xml)."""
    stem = unquote(filename).rsplit(".", 1)[0]
    m = re.match(r"^(.+?)_\d{8,14}$", stem)
    prefix = m.group(1) if m else stem.split("_", 1)[0]
    return _normalize_massif_token(prefix)


_MASSIF_ID_TO_CFG = {cfg.bera_code: cfg for cfg in STUDY_MASSIFS.values()}
_MASSIF_NORM_TO_CFG: Dict[str, object] = {}
for _cfg in STUDY_MASSIFS.values():
    _MASSIF_NORM_TO_CFG[_cfg.key] = _cfg
    _MASSIF_NORM_TO_CFG[_normalize_massif_token(_cfg.name)] = _cfg
    for _al in _cfg.bera_aliases:
        _MASSIF_NORM_TO_CFG[_normalize_massif_token(_al)] = _cfg


_SAT_PATTERNS: Tuple[Tuple[int, str], ...] = (
    (3, r"sous[-\s]*couche\s+fragile|couche\s+fragile\s+persistante"),
    (2, r"neige\s+ventee"),
    (1, r"neige\s+fraiche"),
    (4, r"neige\s+humide"),
    (5, r"avalanches?\s+de\s+fond|glissement"),
    (6, r"pas\s+de\s+situation\s+typique"),
)


def _to_int(val: Optional[str]) -> Optional[int]:
    if val is None:
        return None
    s = val.strip()
    if not s:
        return None
    try:
        return int(float(s))
    except ValueError:
        return None


def _to_bool(val: Optional[str]) -> bool:
    return (val or "").strip().lower() == "true"


def canonical_massif(massif_id: int, raw_name: str) -> Tuple[str, str]:
    """Return (massif_key, canonical_massif_name) from BERA ID or raw MASSIF string."""
    if massif_id in _MASSIF_ID_TO_CFG:
        cfg = _MASSIF_ID_TO_CFG[massif_id]
        return cfg.key, cfg.name
    norm = _normalize_massif_token(raw_name)
    if norm in _MASSIF_NORM_TO_CFG:
        cfg = _MASSIF_NORM_TO_CFG[norm]
        return cfg.key, cfg.name
    return norm, raw_name.strip()


def infer_sat_from_text(texte_stabilite: str) -> Tuple[Optional[int], Optional[int]]:
    """Infer up to two EAWS SAT codes from pre-2024 BERA STABILITE text."""
    if not texte_stabilite:
        return None, None
    norm = _strip_accents(texte_stabilite).lower()
    # Prefer the dedicated "Situation (avalancheuse) typique : ..." line if present
    m = re.search(r"situation\s+(?:avalancheuse\s+)?typique\s*:\s*([^\n]+)", norm)
    target = m.group(1) if m else norm[:300]
    found: List[Tuple[int, int]] = []
    for code, pat in _SAT_PATTERNS:
        hit = re.search(pat, target)
        if hit:
            found.append((hit.start(), code))
    found.sort(key=lambda pair: pair[0])
    codes = [code for _, code in found]
    sat_1 = codes[0] if len(codes) >= 1 else None
    sat_2 = codes[1] if len(codes) >= 2 else None
    return sat_1, sat_2


def season_for_date(dt: date | pd.Timestamp | str | None) -> Optional[str]:
    """Return winter season label 'YYYY-(YYYY+1)' (Nov–Jun belong to that winter)."""
    if dt is None or pd.isna(dt):
        return None
    if isinstance(dt, str):
        ts = pd.to_datetime(dt, errors="coerce")
        if pd.isna(ts):
            return None
        y, m = int(ts.year), int(ts.month)
    else:
        y, m = int(dt.year), int(dt.month)
    if m >= 10:
        return f"{y}-{y + 1}"
    return f"{y - 1}-{y}"


@dataclass(frozen=True)
class BeraRecord:
    """Structured daily Météo-France BERA (BRA) bulletin."""

    massif_id: int
    massif_name: str
    date_bulletin: str
    date_validite: str
    risque_maxi: Optional[int]
    risque_1: Optional[int]
    risque_2: Optional[int]
    altitude_limit: Optional[int]
    loc_1: str
    loc_2: str
    risque_j2: Optional[int]
    sat_1: Optional[int]
    sat_2: Optional[int]
    aspects: Dict[str, bool]
    limite_neige_nord: Optional[int]
    limite_neige_sud: Optional[int]
    texte_accidentel: str
    texte_naturel: str
    texte_stabilite: str
    evol_1: Optional[int] = None
    evol_2: Optional[int] = None

    @property
    def massif_key(self) -> str:
        key, _ = canonical_massif(self.massif_id, self.massif_name)
        return key

    def danger_at(self, elevation_m: float, aspect: Optional[str] = None) -> Tuple[Optional[int], bool]:
        """Return (danger_level, in_critical_aspect) for a given elevation and aspect."""
        if self.altitude_limit is not None and self.risque_1 is not None and self.risque_2 is not None:
            l1 = (self.loc_1 or "").lower()
            l2 = (self.loc_2 or "").lower()
            l1_below = ("<" in l1) or ("dessous" in l1)
            l2_above = (">" in l2) or ("dessus" in l2)
            l1_above = (">" in l1) or ("dessus" in l1)
            l2_below = ("<" in l2) or ("dessous" in l2)
            if l1_above and l2_below:
                danger = self.risque_1 if elevation_m >= self.altitude_limit else self.risque_2
            elif l1_below and l2_above:
                danger = self.risque_1 if elevation_m < self.altitude_limit else self.risque_2
            elif not l1 and not l2:
                danger = self.risque_1 if elevation_m < self.altitude_limit else self.risque_2
            else:
                danger = self.risque_maxi if self.risque_maxi is not None else max(self.risque_1, self.risque_2)
        else:
            peaks = [v for v in (self.risque_maxi, self.risque_1, self.evol_1) if v is not None]
            danger = max(peaks) if peaks else None

        crit = bool(self.aspects.get(aspect.upper(), False)) if aspect else False
        return danger, crit

    def to_dict(self) -> Dict[str, object]:
        massif_key, _ = canonical_massif(self.massif_id, self.massif_name)
        valid_date = self.date_validite[:10] if self.date_validite else (self.date_bulletin[:10] if self.date_bulletin else None)
        row: Dict[str, object] = {
            "massif": massif_key,
            "massif_id": self.massif_id,
            "massif_name": self.massif_name,
            "date_bulletin": self.date_bulletin,
            "date_validite": self.date_validite,
            "valid_date": valid_date,
            "season": season_for_date(valid_date),
            "risque_maxi": self.risque_maxi,
            "risque_1": self.risque_1,
            "risque_2": self.risque_2,
            "altitude_limit": self.altitude_limit,
            "loc_1": self.loc_1,
            "loc_2": self.loc_2,
            "risque_j2": self.risque_j2,
            "sat_1": self.sat_1,
            "sat_2": self.sat_2,
            "sat_1_label": SAT_LABELS.get(self.sat_1 or -1),
            "sat_2_label": SAT_LABELS.get(self.sat_2 or -1),
            "limite_neige_nord": self.limite_neige_nord,
            "limite_neige_sud": self.limite_neige_sud,
            "texte_accidentel": self.texte_accidentel,
            "texte_naturel": self.texte_naturel,
            "texte_stabilite": self.texte_stabilite,
        }
        for asp in ASPECTS_8:
            row[f"aspect_{asp}"] = self.aspects.get(asp, False)
        return row


def _to_danger(val: Optional[str]) -> Optional[int]:
    v = _to_int(val)
    return v if (v is not None and 1 <= v <= 5) else None


def parse_bera_xml(xml_bytes: bytes | str) -> BeraRecord:
    """Parse a Météo-France BRA/BERA XML bulletin into a structured BeraRecord.

    Handles both modern root ``<BULLETINS_NEIGE_AVALANCHE>`` (2024+) and legacy
    ``<Bulletins><BULLETINS_NEIGE_AVALANCHE>`` (2021–2023) wrappers.
    """
    if isinstance(xml_bytes, str):
        parsed = ET.fromstring(xml_bytes.encode("utf-8"))
    else:
        parsed = ET.fromstring(xml_bytes)

    if parsed.tag == "BULLETINS_NEIGE_AVALANCHE":
        root = parsed
    else:
        candidates = parsed.findall(".//BULLETINS_NEIGE_AVALANCHE")
        if not candidates:
            raise ValueError(f"No BULLETINS_NEIGE_AVALANCHE element found under <{parsed.tag}>")
        root = candidates[-1]

    massif_id = _to_int(root.attrib.get("ID")) or -1
    raw_massif_name = root.attrib.get("MASSIF", "").strip()
    _, massif_name = canonical_massif(massif_id, raw_massif_name)
    date_bulletin = root.attrib.get("DATEBULLETIN", "").strip()
    date_validite = root.attrib.get("DATEVALIDITE", root.attrib.get("DATEECHEANCE", "")).strip()
    if not date_validite:
        dv_el = root.find("DateValidite")
        if dv_el is not None and dv_el.text:
            date_validite = dv_el.text.strip()

    cartouche = root.find("CARTOUCHERISQUE")
    risque_el = cartouche.find("RISQUE") if cartouche is not None else None
    pente_el = cartouche.find("PENTE") if cartouche is not None else None

    risque_maxi = _to_danger(risque_el.attrib.get("RISQUEMAXI")) if risque_el is not None else None
    risque_1 = _to_danger(risque_el.attrib.get("RISQUE1")) if risque_el is not None else None
    risque_2 = _to_danger(risque_el.attrib.get("RISQUE2")) if risque_el is not None else None
    evol_1 = _to_danger(risque_el.attrib.get("EVOLURISQUE1")) if risque_el is not None else None
    evol_2 = _to_danger(risque_el.attrib.get("EVOLURISQUE2")) if risque_el is not None else None
    alt_raw = _to_int(risque_el.attrib.get("ALTITUDE")) if risque_el is not None else None
    altitude_limit = alt_raw if (alt_raw is not None and alt_raw > 0) else None
    loc_1 = (risque_el.attrib.get("LOC1", "") if risque_el is not None else "").strip()
    loc_2 = (risque_el.attrib.get("LOC2", "") if risque_el is not None else "").strip()
    risque_j2 = _to_danger(risque_el.attrib.get("RISQUEMAXIJ2")) if risque_el is not None else None

    aspects: Dict[str, bool] = {}
    for asp in ASPECTS_8:
        aspects[asp] = _to_bool(pente_el.attrib.get(asp)) if pente_el is not None else False

    acc_el = cartouche.find("ACCIDENTEL") if cartouche is not None else None
    nat_el = cartouche.find("NATUREL") if cartouche is not None else None

    stab = root.find("STABILITE")
    sat_el = stab.find("SitAvalTyp") if stab is not None else None
    stab_txt_el = stab.find("TEXTE") if stab is not None else None
    texte_stabilite = (stab_txt_el.text or "").strip() if stab_txt_el is not None else ""
    sat_1 = _to_int(sat_el.attrib.get("SAT1")) if sat_el is not None else None
    sat_2 = _to_int(sat_el.attrib.get("SAT2")) if sat_el is not None else None
    if sat_1 is None and texte_stabilite:
        sat_1, sat_2_inferred = infer_sat_from_text(texte_stabilite)
        if sat_2 is None:
            sat_2 = sat_2_inferred

    enn = root.find("ENNEIGEMENT")
    lim_n = _to_int(enn.attrib.get("LimiteNord")) if enn is not None else None
    lim_s = _to_int(enn.attrib.get("LimiteSud")) if enn is not None else None

    return BeraRecord(
        massif_id=massif_id,
        massif_name=massif_name,
        date_bulletin=date_bulletin,
        date_validite=date_validite,
        risque_maxi=risque_maxi,
        risque_1=risque_1,
        risque_2=risque_2,
        altitude_limit=altitude_limit,
        loc_1=loc_1,
        loc_2=loc_2,
        risque_j2=risque_j2,
        sat_1=sat_1,
        sat_2=sat_2,
        aspects=aspects,
        limite_neige_nord=lim_n,
        limite_neige_sud=lim_s,
        texte_accidentel=(acc_el.text or "").strip() if acc_el is not None else "",
        texte_naturel=(nat_el.text or "").strip() if nat_el is not None else "",
        texte_stabilite=texte_stabilite,
        evol_1=evol_1,
        evol_2=evol_2,
    )


def records_to_dataframe(records: Iterable[BeraRecord]) -> pd.DataFrame:
    df = pd.DataFrame([r.to_dict() for r in records])
    if not df.empty:
        df["date_bulletin"] = pd.to_datetime(df["date_bulletin"], errors="coerce")
        df["date_validite"] = pd.to_datetime(df["date_validite"], errors="coerce")
    return df


def _make_retry_session(retries: int = 4, backoff_factor: float = 0.5) -> requests.Session:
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


def list_archive_entries(
    url: str,
    timeout: float = 30.0,
    session: Optional[requests.Session] = None,
) -> List[str]:
    """List directory entries from the Météo-France open BRA archive index."""
    sess = session or requests
    resp = sess.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    if resp.status_code == 404:
        return []
    resp.raise_for_status()
    return [m for m in re.findall(r'href="([^"]+)"', resp.text) if m not in ("../", "./")]


def iter_winter_dates(
    seasons: Sequence[Tuple[str, str, str]] = WINTER_SEASONS,
    include_prev_day: bool = True,
) -> List[date]:
    """Return sorted unique calendar dates covering the requested winter seasons.

    When ``include_prev_day=True``, also includes the day before each season start
    (e.g., Nov 30) because BERA bulletins issued on Nov 30 at 16:00 are valid for Dec 1.
    """
    seen: set[date] = set()
    dates: List[date] = []
    for _, start_s, end_s in seasons:
        d0 = date.fromisoformat(start_s) - timedelta(days=1 if include_prev_day else 0)
        d1 = date.fromisoformat(end_s)
        cur = d0
        while cur <= d1:
            if cur not in seen:
                seen.add(cur)
                dates.append(cur)
            cur += timedelta(days=1)
    dates.sort()
    return dates


def _to_canonical_key(name_or_token: str) -> str:
    tok = _normalize_massif_token(name_or_token)
    cfg = _MASSIF_NORM_TO_CFG.get(tok)
    return cfg.key if cfg is not None else tok


def fetch_bera_day(
    day: date,
    massif_names: Sequence[str],
    cache_dir: Path,
    timeout: float = 25.0,
    session: Optional[requests.Session] = None,
) -> List[Path]:
    """Download (with local caching) the latest BERA XML per massif for a single archive day."""
    sess = session or _make_retry_session()
    day_dir = cache_dir / f"{day.year:04d}" / f"{day.month:02d}" / f"{day.day:02d}"
    target_keys = {_to_canonical_key(name) for name in massif_names}

    # Check if the remote day is known to be completely empty (0 XMLs on server)
    sentinel = day_dir / ".empty_day"
    if sentinel.exists():
        try:
            if sentinel.read_text(encoding="utf-8").strip() == "server_empty":
                return []
        except Exception:
            pass

    if day_dir.exists():
        existing_by_key: Dict[str, Path] = {}
        for p in sorted(day_dir.glob("*.xml")):
            if p.stat().st_size <= 0:
                continue
            key = _to_canonical_key(_extract_xml_massif_token(p.name))
            if key in target_keys:
                prev = existing_by_key.get(key)
                if prev is None or p.name > prev.name:
                    existing_by_key[key] = p
        if len(existing_by_key) == len(target_keys):
            return sorted(existing_by_key.values())

    url = f"{BRA_ARCHIVE_BASE}/{day.year:04d}/{day.month:02d}/{day.day:02d}/xml/"
    entries = list_archive_entries(url, timeout=timeout, session=sess)
    if not entries:
        day_dir.mkdir(parents=True, exist_ok=True)
        sentinel.write_text("server_empty\n", encoding="utf-8")
        return []

    if sentinel.exists():
        try:
            sentinel.unlink()
        except OSError:
            pass

    # Pick the latest timestamped XML for each requested massif (normalized across aliases)
    latest_by_key: Dict[str, Tuple[str, str]] = {}
    for href in entries:
        fname = unquote(href.rstrip("/").split("/")[-1])
        if not fname.lower().endswith(".xml"):
            continue
        key = _to_canonical_key(_extract_xml_massif_token(fname))
        if key in target_keys:
            prev = latest_by_key.get(key)
            if prev is None or fname > prev[0]:
                full_url = (
                    href
                    if href.startswith("http")
                    else f"https://files.data.gouv.fr{href}"
                    if href.startswith("/")
                    else f"{url}{href}"
                )
                latest_by_key[key] = (fname, full_url)

    if not latest_by_key:
        return []

    day_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    for fname, full_url in latest_by_key.values():
        dest = day_dir / fname
        if dest.exists() and dest.stat().st_size > 0:
            saved.append(dest)
            continue
        resp = sess.get(full_url, timeout=timeout)
        resp.raise_for_status()
        dest.write_bytes(resp.content)
        saved.append(dest)
    return sorted(saved)


def fetch_bera_archive(
    dates: Sequence[date],
    cache_dir: Path,
    massif_names: Sequence[str] = ("Aravis", "Belledonne", "Mont-Blanc"),
    max_workers: int = 8,
    timeout: float = 25.0,
) -> pd.DataFrame:
    """Concurrently fetch, cache, and parse daily BERA XMLs for the requested dates and massifs."""
    day_to_massifs = {d: list(massif_names) for d in dates}
    return fetch_bera_targeted(day_to_massifs, cache_dir=cache_dir, max_workers=max_workers, timeout=timeout)


def fetch_bera_targeted(
    day_to_massifs: Dict[date, Sequence[str]],
    cache_dir: Path,
    max_workers: int = 6,
    timeout: float = 25.0,
) -> pd.DataFrame:
    """Concurrently fetch, cache, and parse BERA XMLs only for requested (day, massif) pairs."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    thread_local = threading.local()

    def _get_session() -> requests.Session:
        sess = getattr(thread_local, "session", None)
        if sess is None:
            sess = _make_retry_session()
            thread_local.session = sess
        return sess

    def _worker(item: Tuple[date, Sequence[str]]) -> Tuple[date, List[Path], Optional[str]]:
        day, mnames = item
        for attempt in range(3):
            try:
                paths = fetch_bera_day(day, massif_names=mnames, cache_dir=cache_dir, timeout=timeout, session=_get_session())
                return day, paths, None
            except Exception as exc:
                if attempt == 2:
                    return day, [], str(exc)
                time.sleep(0.5 * (attempt + 1))
        return day, [], "unreachable"

    items = sorted(day_to_massifs.items())
    xml_paths: List[Path] = []
    errors: List[Tuple[date, str]] = []
    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(_worker, it) for it in items]
        for fut in as_completed(futures):
            d, paths, err = fut.result()
            done += 1
            if done % 200 == 0 or done == len(items):
                print(f"  [BERA] {done}/{len(items)} days processed (xmls={len(xml_paths)}, errs={len(errors)})", flush=True)
            if err:
                errors.append((d, err))
            xml_paths.extend(paths)

    records: List[BeraRecord] = []
    for p in sorted(set(xml_paths)):
        try:
            records.append(parse_bera_xml(p.read_bytes()))
        except Exception:
            continue

    df = records_to_dataframe(records)
    if not df.empty:
        # Keep the latest issued bulletin per (massif, valid_date)
        df = df.sort_values(["massif", "valid_date", "date_bulletin"]).drop_duplicates(
            subset=["massif", "valid_date"], keep="last"
        )
        df = df.reset_index(drop=True)
    df.attrs["fetch_errors"] = len(errors)
    return df


def danger_at_from_row(
    row: pd.Series,
    elevation_m: Optional[float],
    aspect: Optional[str] = None,
) -> Tuple[Optional[int], bool]:
    """Compute (site_danger, in_critical_aspect) from a BERA DataFrame row."""
    alt_lim = row.get("altitude_limit")
    r1 = row.get("risque_1")
    r2 = row.get("risque_2")
    rmax = row.get("risque_maxi")
    l1 = str(row.get("loc_1") or "").lower()
    l2 = str(row.get("loc_2") or "").lower()

    def _valid_lvl(v: object) -> Optional[int]:
        if v is None or pd.isna(v):
            return None
        iv = int(v)
        return iv if 1 <= iv <= 5 else None

    r1_v, r2_v, rmax_v = _valid_lvl(r1), _valid_lvl(r2), _valid_lvl(rmax)
    danger: Optional[int] = None
    if (
        elevation_m is not None
        and not pd.isna(elevation_m)
        and pd.notna(alt_lim)
        and r1_v is not None
        and r2_v is not None
    ):
        z = float(elevation_m)
        lim = float(alt_lim)
        l1_below = ("<" in l1) or ("dessous" in l1)
        l2_above = (">" in l2) or ("dessus" in l2)
        l1_above = (">" in l1) or ("dessus" in l1)
        l2_below = ("<" in l2) or ("dessous" in l2)
        if l1_above and l2_below:
            danger = r1_v if z >= lim else r2_v
        elif (l1_below and l2_above) or (not l1 and not l2):
            danger = r1_v if z < lim else r2_v
        else:
            danger = rmax_v if rmax_v is not None else max(r1_v, r2_v)
    elif rmax_v is not None:
        danger = rmax_v
    elif r1_v is not None:
        danger = r1_v
    elif r2_v is not None:
        danger = r2_v

    crit = False
    if aspect and isinstance(aspect, str):
        col = f"aspect_{aspect.strip().upper()}"
        if col in row.index and pd.notna(row[col]):
            crit = bool(row[col])
    return danger, crit


def parse_bera_directory(directory: Path) -> pd.DataFrame:
    """Parse all *.xml BERA files inside a local directory tree."""
    records: List[BeraRecord] = []
    for xml_path in sorted(directory.rglob("*.xml")):
        try:
            records.append(parse_bera_xml(xml_path.read_bytes()))
        except Exception:
            continue
    return records_to_dataframe(records)

