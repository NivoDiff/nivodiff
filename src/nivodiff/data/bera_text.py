"""Structured French BERA (BRA) full-text & multi-day trend feature extractor.

Extracts domain-invariant, interpretable avalanche-problem and forecaster-alert features from
Météo-France BERA XML bulletins (`texte_accidentel`, `texte_naturel`, `texte_stabilite`,
`sat_1`, `sat_2`, critical aspect rose, and causal multi-day danger history) identically for:
  1. Historical 9-winter training/evaluation (`bera_france_2016_2025_full.parquet`), and
  2. Live daily Météo-France XML (`BRA<id>.xml`) in production grid building.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import unicodedata

import numpy as np
import pandas as pd

from nivodiff.data.massifs import ASPECTS_8

# --- Feature column groups (exact order) ---
BERA_TEXT_SCALAR_COLS: Tuple[str, ...] = (
    "bera_sat_pwl",
    "bera_sat_wind_slab",
    "bera_sat_new_snow",
    "bera_sat_wet",
    "bera_trigger_easy",
    "bera_trigger_hard",
    "bera_trigger_net",
    "bera_size_large",
    "bera_natural_active",
    "bera_crit_frac",
    "bera_elev_above_text_alt",
    "bera_pwl_x_north",
    "bera_easy_x_crit",
)

BERA_TREND_COLS: Tuple[str, ...] = (
    "bera_trend_1d",
    "bera_trend_3d",
    "bera_max_3d",
    "bera_days_ge3_7d",
)


def _norm(text: Any) -> str:
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return ""
    s = str(text).strip()
    if not s or s.lower() == "none":
        return ""
    nfkd = unicodedata.normalize("NFKD", s)
    clean = "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower()
    return re.sub(r"\s+", " ", clean)


def _split_stabilite_sections(stab_norm: str) -> Tuple[str, str]:
    """Split BERA STABILITE into (provoked/accidental section, spontaneous/natural section)."""
    if not stab_norm:
        return "", ""
    m_acc = re.search(r"declenchements?\s+provoques?|departs?\s+provoques?", stab_norm)
    m_nat = re.search(r"departs?\s+spontanes?|declenchements?\s+spontanes?", stab_norm)
    if m_acc and m_nat:
        if m_acc.start() < m_nat.start():
            acc_sec = stab_norm[m_acc.start() : m_nat.start()]
            nat_sec = stab_norm[m_nat.start() :]
        else:
            nat_sec = stab_norm[m_nat.start() : m_acc.start()]
            acc_sec = stab_norm[m_acc.start() :]
        # Keep headline before the first section in acc_sec (it summarizes the main risk)
        head = stab_norm[: min(m_acc.start(), m_nat.start())]
        return (head + " " + acc_sec).strip(), nat_sec.strip()
    if m_acc:
        return stab_norm, ""
    if m_nat:
        return stab_norm[: m_nat.start()].strip(), stab_norm[m_nat.start() :].strip()
    return stab_norm, ""


# Compiled French BERA regex lexicons (accent-stripped lowercase)
_RE_PWL = re.compile(
    r"sous[-\s]*couches?\s+fragiles?|couches?\s+fragiles?\s+persistantes?|"
    r"grains?\s+anguleux|faces?\s+planes?|gobelets?|givre\s+(?:de\s+surface\s+)?enfoui|"
    r"instabilites?\s+enfouies?|fragilites?\s+enfouies?|ancienne\s+couche\s+fragile|"
    r"couche\s+fragile\s+enfouie|structure\s+fragile\s+enfouie"
)
_RE_WIND = re.compile(
    r"plaques?\s+a\s+vent|neige\s+ventee|accumulations?\s+(?:de\s+neige|ventee|recente)?|"
    r"transport\s+de\s+neige|plaques?\s+(?:friables?|dures?|recentes?|en\s+formation|nouvelles?)"
)
_RE_NEW = re.compile(
    r"neige\s+fraiche|neige\s+recente|chutes?\s+de\s+neige|cumuls?\s+de\s+neige|"
    r"nouvelle\s+couche|couche\s+de\s+neige\s+fraiche"
)
_RE_WET = re.compile(
    r"neige\s+humide|neige\s+lourde|humidification|avalanches?\s+de\s+fond|"
    r"glissement|reptation|neige\s+mouillee|pluie\s+en\s+altitude"
)

_RE_EASY_PATS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\bun\s+seul\s+skieur\b|\bun\s+skieur\s+seul\b|\bseul\s+skieur\b|\bfaible\s+surcharge\b"),
    re.compile(r"\bfacilement\s+declenchable|\bdeclenchements?\s+(?:tres\s+)?faciles?|\bfacile\s+a\s+declencher|\bassez\s+facile"),
    re.compile(r"\btres\s+sensibles?|\bplaques?\s+(?:tres\s+)?(?:sensibles?|reactives?|instables?|fragiles?)"),
    re.compile(r"\ba\s+distance\b|\bw+h?oumf|\bau\s+moindre\s+passage|\bnombreuses?\s+plaques?|\bgeneralise"),
    re.compile(r"\bdeclenchement\s+ais[ee]|\bsollicitation\s+faible|\bpeu\s+stabilise"),
)

_RE_HARD_PATS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\bforte\s+surcharge\b|\bplusieurs\s+skieurs\b"),
    re.compile(r"\bdifficile(?:s|ment)?\s+a\s+declencher|\bdeclenchements?\s+difficiles?"),
    re.compile(r"\brares?\s+plaques?|\btres\s+rares?\b|\bquelques\s+rares?\b|\bpeu\s+probable"),
    re.compile(r"\bpeu\s+de\s+risque|\brisque\s+(?:faible|limite)|\btres\s+localise|\btres\s+localement"),
    re.compile(r"\bmanteau\s+(?:neigeux\s+)?(?:bien\s+)?stable|\bbien\s+(?:stabilise|consolide)|\bse\s+stabilise"),
)

_RE_LARGE_PATS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\btaille\s*[345]\b|\btaille\s+2\s*a\s*3\b|\btaille\s+3\s*a\s*4\b"),
    re.compile(r"\b(?:tres\s+)?grandes?\s+avalanches?|\bgrande\s+ampleur|\bvolume\s+important|\bgros\s+volume"),
    re.compile(r"\bcassures?\s+(?:epaisse|consequente|importante|large)|\bforte\s+epaisseur|\bgrosses?\s+accumulations?"),
)

_RE_NAT_POS = re.compile(
    r"\bnombreux\s+departs?|\bnombreuses?\s+(?:avalanches?|coulees?)|"
    r"\bdeparts?\s+spontanes?\s+(?:possibles?|probables?|frequents?|attendus?)|"
    r"\bactivite\s+naturelle\s+(?:marquee|importante|soutenue)|"
    r"\bavalanches?\s+(?:spontanees?|naturelles?)\s+(?:moyennes?|grandes?|possibles?|probables?)"
)
_RE_NAT_NEG = re.compile(
    r"\bpeu\s+d[' ]activite|\bpeu\s+probable|\bpas\s+de\s+depart|\brares?\s+(?:coulees?|avalanches?|departs?)|"
    r"\btres\s+rare|\brisque\s+naturel\s+faible|\bactivite\s+(?:faible|reduite|nulle)"
)

# Altitude threshold mentioned in text: e.g. "au-dessus de 2000/2300m", "au-dela de 2200 m", "des 2200 m", "vers 1800 m"
_RE_TEXT_ALT = re.compile(
    r"(?:au[-\s]*dessus\s+de|au[-\s]*dela\s+de|a\s+partir\s+de|des|plus\s+haut\s+que|vers|en\s+altitude\s*\(?\s*>?)\s*"
    r"(?:environ\s+)?(\d{4})\s*(?:[/aà\-]\s*(\d{4}))?\s*m\b"
)

# Pruned high-signal 6-feature subset requiring ONLY today's single BERA XML
BERA_TOP6_TEXT_COLS: Tuple[str, ...] = (
    "bera_trigger_net",
    "bera_sat_new_snow",
    "bera_sat_wet",
    "bera_natural_active",
    "bera_crit_frac",
    "bera_elev_above_text_alt",
)

# Strict domain-confounder stop words stripped before TF-IDF so the linear text scorer
# learns ONLY snowpack/stability/avalanche-problem phrasing (never weekdays, months, years,
# massif/mountain names, or Météo-France template boilerplate).
_BASE_STOP_WORDS: Tuple[str, ...] = (
    # Weekdays & calendar/time-of-day confounders
    "lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche",
    "week", "end", "weekend", "hier", "demain", "aujourd", "hui", "veille", "lendemain",
    "matin", "matinee", "midi", "apres", "soir", "soiree", "journee", "jour", "jours",
    "janvier", "fevrier", "mars", "avril", "mai", "juin", "juillet", "aout",
    "septembre", "octobre", "novembre", "decembre",
    # Boilerplate & geographic/region tokens
    "situation", "typique", "avalancheuse", "massif", "massifs",
    "alpes", "pyrenees", "corse", "isere", "savoie", "haute", "hautes",
    "frontiere", "italienne", "italie", "espagnole", "espagne", "suisse", "andorre",
    # French function words
    "les", "des", "une", "pour", "par", "sur", "dans", "avec", "sans", "qui", "que",
    "son", "ses", "ces", "cette", "est", "sont", "etre", "ont", "mais", "plus",
    "aussi", "comme", "tout", "tous", "toute", "toutes", "encore", "bien", "tres",
    "peu", "assez", "plutot", "environ", "aux", "pas", "non", "oui", "donc", "car",
)


def get_bera_stop_words() -> Tuple[str, ...]:
    """Return sorted confounder-free stop words including all 36 French massif name tokens."""
    from nivodiff.data.massifs import ALL_FRANCE_MASSIFS

    stop = set(_BASE_STOP_WORDS)
    for k, m in ALL_FRANCE_MASSIFS.items():
        for tok in re.findall(r"[a-z]+", _norm(m.name) + " " + k.replace("_", " ")):
            if len(tok) >= 3:
                stop.add(tok)
    return tuple(sorted(stop))


_TFIDF_TOKEN_RE = re.compile(r"[a-z]{3,}")


def build_bera_text_doc(texte_accidentel: Any = "", texte_stabilite: Any = "") -> str:
    """Canonical normalized BERA text document emphasizing the accidental headline (2x) + stability prose."""
    acc = _norm(texte_accidentel)
    stb = _norm(texte_stabilite)
    if not acc and not stb:
        return ""
    return f"{acc} {acc} {stb}".strip()


class BeraTfidfScorer:
    """Compact, pure-NumPy L2-regularized TF-IDF (1,2)-gram linear text risk scorer.

    Matches `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words=..., token_pattern=r'(?u)\\b[a-z]{3,}\\b')`
    + `LogisticRegression` to `< 1e-6`, with zero sklearn pickle coupling and ~18 KB serialized footprint.
    """

    def __init__(
        self,
        vocab: Dict[str, int],
        idf: np.ndarray,
        coef: np.ndarray,
        intercept: float,
        stop_words: Iterable[str],
    ) -> None:
        self.vocab: Dict[str, int] = dict(vocab)
        self.idf = np.asarray(idf, dtype=np.float64)
        self.coef = np.asarray(coef, dtype=np.float64)
        self.intercept = float(intercept)
        self.stop_words = frozenset(stop_words)

    @classmethod
    def from_sklearn(cls, vectorizer: Any, logreg: Any, stop_words: Iterable[str]) -> "BeraTfidfScorer":
        vocab = {str(k): int(v) for k, v in vectorizer.vocabulary_.items()}
        idf = np.asarray(vectorizer.idf_, dtype=np.float64)
        coef = np.asarray(logreg.coef_, dtype=np.float64).reshape(-1)
        intercept = float(np.asarray(logreg.intercept_, dtype=np.float64).reshape(-1)[0])
        return cls(vocab=vocab, idf=idf, coef=coef, intercept=intercept, stop_words=stop_words)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "vocab": self.vocab,
            "idf": [round(float(x), 6) for x in self.idf],
            "coef": [round(float(x), 6) for x in self.coef],
            "intercept": round(float(self.intercept), 6),
            "stop_words": sorted(self.stop_words),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "BeraTfidfScorer":
        return cls(
            vocab={str(k): int(v) for k, v in d["vocab"].items()},
            idf=np.asarray(d["idf"], dtype=np.float64),
            coef=np.asarray(d["coef"], dtype=np.float64),
            intercept=float(d["intercept"]),
            stop_words=d.get("stop_words") or get_bera_stop_words(),
        )

    def score_doc(self, doc_norm: str) -> float:
        """Return linear log-odds text risk score for a single normalized BERA document."""
        if not doc_norm:
            return 0.0
        toks = [t for t in _TFIDF_TOKEN_RE.findall(doc_norm) if t not in self.stop_words]
        if not toks:
            return 0.0
        counts: Dict[int, int] = {}
        vocab = self.vocab
        n_toks = len(toks)
        for i in range(n_toks):
            ti = toks[i]
            idx = vocab.get(ti)
            if idx is not None:
                counts[idx] = counts.get(idx, 0) + 1
            if i + 1 < n_toks:
                idx2 = vocab.get(f"{ti} {toks[i + 1]}")
                if idx2 is not None:
                    counts[idx2] = counts.get(idx2, 0) + 1
        if not counts:
            return 0.0
        norm_sq = 0.0
        dot = 0.0
        idf = self.idf
        coef = self.coef
        for idx, cnt in counts.items():
            w = (1.0 + math.log(float(cnt))) * idf[idx]
            norm_sq += w * w
            dot += w * coef[idx]
        if norm_sq <= 0.0:
            return 0.0
        return float(dot / math.sqrt(norm_sq) + self.intercept)

    def score_bulletin(self, texte_accidentel: Any = "", texte_stabilite: Any = "") -> float:
        return self.score_doc(build_bera_text_doc(texte_accidentel, texte_stabilite))


# Final production 7-feature BERA full-text block (requires ONLY today's single BRA<id>.xml)
BERA_TEXT7_COLS: Tuple[str, ...] = (*BERA_TOP6_TEXT_COLS, "bera_tfidf_score")


def fit_bera_tfidf_scorer(
    docs_norm: Sequence[str],
    y: np.ndarray,
    *,
    c_reg: float = 0.10,
    min_df: int = 30,
    max_features: int = 800,
) -> Tuple[BeraTfidfScorer, Any, Any]:
    """Fit a confounder-free L2-regularized French BERA TF-IDF (1,2)-gram linear risk scorer."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    stop = list(get_bera_stop_words())
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=min_df,
        max_features=max_features,
        sublinear_tf=True,
        stop_words=stop,
        token_pattern=r"(?u)\b[a-z]{3,}\b",
    )
    M = vec.fit_transform(docs_norm)
    lr = LogisticRegression(C=c_reg, max_iter=200).fit(M, np.asarray(y, dtype=int))
    scorer = BeraTfidfScorer.from_sklearn(vec, lr, stop)
    return scorer, vec, lr


def build_live_bera_text7_for_pixels(
    signals: Dict[str, float],
    tfidf_score: float,
    site_elev_m: np.ndarray,
) -> np.ndarray:
    """Vectorized 7-feature BERA full-text block for live pixel grids (`shape = (N, 7)`).

    Exact column order matches `BERA_TEXT7_COLS`:
      [bera_trigger_net, bera_sat_new_snow, bera_sat_wet, bera_natural_active,
       bera_crit_frac, bera_elev_above_text_alt, bera_tfidf_score]
    """
    n = len(site_elev_m)
    out = np.empty((n, 7), dtype=np.float32)
    out[:, 0] = float(signals.get("bera_trigger_net", 0.0))
    out[:, 1] = float(signals.get("bera_sat_new_snow", 0.0))
    out[:, 2] = float(signals.get("bera_sat_wet", 0.0))
    out[:, 3] = float(signals.get("bera_natural_active", 0.0))
    out[:, 4] = float(signals.get("bera_crit_frac", 0.5))
    t_alt = float(signals.get("bera_text_alt_m", float("nan")))
    if math.isfinite(t_alt):
        elev = np.asarray(site_elev_m, dtype=np.float32)
        out[:, 5] = np.clip((elev - t_alt) / 500.0, -2.0, 2.0).astype(np.float32)
    else:
        out[:, 5] = 0.0
    out[:, 6] = float(tfidf_score) if math.isfinite(tfidf_score) else 0.0
    return out


def compute_bera_trend_from_history_map(
    hist_map: Optional[Dict[str, Any]],
    current_valid_date: str,
    current_rmax: float,
) -> Tuple[float, float, float, float]:
    """Compute strictly causal `(bera_trend_1d, bera_trend_3d, bera_max_3d, bera_days_ge3_7d)`.

    Matches both `build_bera_enriched_table` (historical 9y) and `webapp/bra_updater.js`
    `computeBeraTrendForMassif` (Firestore rolling history) to exact parity.
    """
    from datetime import date as _date

    r_cur = float(current_rmax) if (current_rmax is not None and math.isfinite(float(current_rmax))) else 2.0
    if not current_valid_date or len(current_valid_date) < 10 or not hist_map:
        return (0.0, 0.0, r_cur, 1.0 if r_cur >= 3.0 else 0.0)
    try:
        d_cur = _date.fromisoformat(current_valid_date[:10])
    except ValueError:
        return (0.0, 0.0, r_cur, 1.0 if r_cur >= 3.0 else 0.0)

    prev_1: Optional[float] = None
    prev_3: List[float] = []
    win_3: List[float] = [r_cur]
    ge3_cnt = 1 if r_cur >= 3.0 else 0
    tot_7 = 1

    for d_str, raw_v in hist_map.items():
        if not d_str or len(str(d_str)) < 10:
            continue
        try:
            d_past = _date.fromisoformat(str(d_str)[:10])
            rv = float(raw_v)
        except (TypeError, ValueError):
            continue
        if not (1.0 <= rv <= 5.0):
            continue
        gap = (d_cur - d_past).days
        if gap <= 0 or gap > 6:
            continue
        if gap == 1:
            prev_1 = rv
        if gap <= 3:
            prev_3.append(rv)
            win_3.append(rv)
        tot_7 += 1
        if rv >= 3.0:
            ge3_cnt += 1

    t1 = float(r_cur - prev_1) if prev_1 is not None else 0.0
    t3 = float(r_cur - (sum(prev_3) / len(prev_3))) if prev_3 else 0.0
    m3 = float(max(win_3))
    g7 = float(ge3_cnt) / float(max(tot_7, 1))
    return (t1, t3, m3, g7)


def fetch_live_bera_history_from_api(
    url: str = "https://nivodiff.cloud.run/api/bra/history",
    timeout: float = 10.0,
) -> Dict[str, Dict[str, int]]:
    """Fetch rolling 14-day Firestore-backed BERA danger history from NivoDiff Cloud Run API."""
    import requests

    try:
        resp = requests.get(url, timeout=timeout, headers={"User-Agent": "nivodiff-grid-builder/1.0"})
        if resp.status_code != 200:
            return {}
        data = resp.json()
        hist = data.get("history") if isinstance(data, dict) else None
        if isinstance(hist, dict):
            return hist
    except Exception:
        pass
    return {}


def extract_text_altitude_m(text_norm: str) -> float:
    """Extract representative altitude threshold [m] mentioned in forecaster warning text, or NaN."""
    if not text_norm:
        return float("nan")
    vals: List[float] = []
    for m in _RE_TEXT_ALT.finditer(text_norm):
        a = float(m.group(1))
        if 1000.0 <= a <= 3800.0:
            if m.group(2):
                b = float(m.group(2))
                if 1000.0 <= b <= 3800.0:
                    vals.append(0.5 * (a + b))
                    continue
            vals.append(a)
    if not vals:
        return float("nan")
    # Earliest mentioned altitude in the accidental section is the primary slab threshold
    return float(vals[0])


def parse_bera_text_signals(
    texte_accidentel: Any = "",
    texte_naturel: Any = "",
    texte_stabilite: Any = "",
    sat_1: Any = None,
    sat_2: Any = None,
    crit_frac: float = 0.5,
) -> Dict[str, float]:
    """Extract deterministic bulletin-level BERA text & SAT signals (independent of site elevation/aspect)."""
    acc_raw = _norm(texte_accidentel)
    nat_raw = _norm(texte_naturel)
    stab_raw = _norm(texte_stabilite)
    stab_acc, stab_nat = _split_stabilite_sections(stab_raw)

    acc_all = f"{acc_raw} {stab_acc}".strip()
    nat_all = f"{nat_raw} {stab_nat}".strip()
    full_all = f"{acc_raw} {stab_raw}".strip()

    sats = set()
    for sv in (sat_1, sat_2):
        try:
            if sv is not None and not (isinstance(sv, float) and math.isnan(sv)):
                sats.add(int(float(sv)))
        except (TypeError, ValueError):
            pass

    sat_pwl = 1.0 if (3 in sats or bool(_RE_PWL.search(acc_all))) else 0.0
    sat_wind = 1.0 if (2 in sats or bool(_RE_WIND.search(acc_all))) else 0.0
    sat_new = 1.0 if (1 in sats or bool(_RE_NEW.search(acc_all))) else 0.0
    sat_wet = 1.0 if ((4 in sats or 5 in sats) or bool(_RE_WET.search(full_all))) else 0.0

    # Emphasize texte_accidentel headline (1.5x) + detailed provoked section (1.0x)
    easy_hits = 0.0
    for pat in _RE_EASY_PATS:
        if pat.search(acc_raw):
            easy_hits += 1.25
        elif pat.search(stab_acc):
            easy_hits += 0.85

    hard_hits = 0.0
    for pat in _RE_HARD_PATS:
        if pat.search(acc_raw):
            hard_hits += 1.25
        elif pat.search(stab_acc):
            hard_hits += 0.85

    large_hits = 0.0
    for pat in _RE_LARGE_PATS:
        if pat.search(acc_all):
            large_hits += 1.0

    nat_pos = len(_RE_NAT_POS.findall(nat_all))
    nat_neg = len(_RE_NAT_NEG.findall(nat_all))
    nat_active = float(max(-1.0, min(2.0, nat_pos - 0.6 * nat_neg)))

    text_alt = extract_text_altitude_m(acc_all)

    return {
        "bera_sat_pwl": sat_pwl,
        "bera_sat_wind_slab": sat_wind,
        "bera_sat_new_snow": sat_new,
        "bera_sat_wet": sat_wet,
        "bera_trigger_easy": min(easy_hits, 5.0),
        "bera_trigger_hard": min(hard_hits, 5.0),
        "bera_trigger_net": max(-5.0, min(5.0, easy_hits - hard_hits)),
        "bera_size_large": min(large_hits, 3.0),
        "bera_natural_active": nat_active,
        "bera_crit_frac": float(np.clip(crit_frac, 0.0, 1.0)),
        "bera_text_alt_m": text_alt,
    }


def build_bera_enriched_table(bera_df: pd.DataFrame) -> pd.DataFrame:
    """Enrich historical 9-winter BERA table with text signals + strictly causal multi-day trends."""
    df = bera_df.copy()
    df["date_iso"] = df["valid_date"].astype(str).str[:10]
    df = df.drop_duplicates(subset=["massif", "date_iso"], keep="last").copy()
    df["_dt"] = pd.to_datetime(df["date_iso"], errors="coerce")
    df = df.sort_values(["massif", "_dt"]).reset_index(drop=True)

    # Critical aspect rose fraction (0..1)
    asp_cols = [f"aspect_{a}" for a in ASPECTS_8 if f"aspect_{a}" in df.columns]
    if asp_cols:
        crit_fracs = df[asp_cols].fillna(False).astype(float).sum(axis=1).to_numpy() / 8.0
    else:
        crit_fracs = np.full(len(df), 0.5, dtype=np.float64)

    # Bulletin-level text signals (safe when optional columns are omitted)
    def _col_iter(name: str, default: Any):
        return df[name] if name in df.columns else [default] * len(df)

    records = [
        parse_bera_text_signals(
            texte_accidentel=acc,
            texte_naturel=nat,
            texte_stabilite=stab,
            sat_1=s1,
            sat_2=s2,
            crit_frac=cf,
        )
        for acc, nat, stab, s1, s2, cf in zip(
            _col_iter("texte_accidentel", ""),
            _col_iter("texte_naturel", ""),
            _col_iter("texte_stabilite", ""),
            _col_iter("sat_1", np.nan),
            _col_iter("sat_2", np.nan),
            crit_fracs,
        )
    ]
    sig_df = pd.DataFrame(records, index=df.index)
    for c in sig_df.columns:
        df[c] = sig_df[c].astype(np.float32)

    # Strictly causal multi-day BERA danger trend per massif (using actual calendar dates, gap-safe!)
    r_fb = (
        df[["risque_1", "risque_2"]].max(axis=1)
        if ("risque_1" in df.columns and "risque_2" in df.columns)
        else pd.Series(2.0, index=df.index)
    )
    r_eff = (
        (df["risque_maxi"] if "risque_maxi" in df.columns else pd.Series(np.nan, index=df.index))
        .fillna(r_fb)
        .fillna(2.0)
        .astype(np.float32)
        .to_numpy()
    )
    trend_1d = np.zeros(len(df), dtype=np.float32)
    trend_3d = np.zeros(len(df), dtype=np.float32)
    max_3d = r_eff.copy()
    days_ge3_7d = np.zeros(len(df), dtype=np.float32)

    dt_days = (df["_dt"] - pd.Timestamp("1970-01-01")).dt.days.fillna(-999999).astype(np.int64).to_numpy()
    massifs = df["massif"].astype(str).to_numpy()

    # Single linear pass per massif group (df is already sorted by massif, _dt)
    n = len(df)
    i0 = 0
    while i0 < n:
        mk = massifs[i0]
        i1 = i0 + 1
        while i1 < n and massifs[i1] == mk:
            i1 += 1
        for i in range(i0, i1):
            d_cur = dt_days[i]
            r_cur = r_eff[i]
            # Look back at most 7 rows (since dates are strictly increasing per massif)
            prev_1 = None
            prev_3: List[float] = []
            win_3_incl: List[float] = [float(r_cur)]
            ge3_cnt = 1 if r_cur >= 3.0 else 0
            tot_7 = 1
            for j in range(i - 1, max(i0 - 1, i - 8), -1):
                gap = int(d_cur - dt_days[j])
                if gap <= 0 or gap > 6:
                    if gap > 6:
                        break
                    continue
                rj = float(r_eff[j])
                if gap == 1 and prev_1 is None:
                    prev_1 = rj
                if gap <= 3:
                    prev_3.append(rj)
                    win_3_incl.append(rj)
                tot_7 += 1
                if rj >= 3.0:
                    ge3_cnt += 1
            trend_1d[i] = float(r_cur - prev_1) if prev_1 is not None else 0.0
            trend_3d[i] = float(r_cur - (sum(prev_3) / len(prev_3))) if prev_3 else 0.0
            max_3d[i] = float(max(win_3_incl))
            days_ge3_7d[i] = float(ge3_cnt) / float(max(tot_7, 1))
        i0 = i1

    df["bera_trend_1d"] = trend_1d
    df["bera_trend_3d"] = trend_3d
    df["bera_max_3d"] = max_3d
    df["bera_days_ge3_7d"] = days_ge3_7d
    return df


def extract_bera_text_features_for_df(
    outings_df: pd.DataFrame,
    bera_enriched: pd.DataFrame,
    in_crit: np.ndarray,
    aspect_deg: np.ndarray,
    site_elev_m: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Align outing rows to enriched BERA table and return `(X_text_13, X_trend_4)` float32 matrices."""
    date_col = "date_start" if "date_start" in outings_df.columns else "date"
    keys = pd.DataFrame(
        {
            "massif": outings_df["massif"].astype(str).to_numpy(),
            "date_iso": pd.to_datetime(outings_df[date_col]).dt.strftime("%Y-%m-%d").to_numpy(),
        }
    )
    keep_cols = [
        "massif",
        "date_iso",
        "bera_sat_pwl",
        "bera_sat_wind_slab",
        "bera_sat_new_snow",
        "bera_sat_wet",
        "bera_trigger_easy",
        "bera_trigger_hard",
        "bera_trigger_net",
        "bera_size_large",
        "bera_natural_active",
        "bera_crit_frac",
        "bera_text_alt_m",
        "bera_trend_1d",
        "bera_trend_3d",
        "bera_max_3d",
        "bera_days_ge3_7d",
    ]
    joined = keys.merge(bera_enriched[keep_cols], on=["massif", "date_iso"], how="left")

    pwl = joined["bera_sat_pwl"].fillna(0.0).to_numpy(dtype=np.float32)
    wind = joined["bera_sat_wind_slab"].fillna(0.0).to_numpy(dtype=np.float32)
    new_sn = joined["bera_sat_new_snow"].fillna(0.0).to_numpy(dtype=np.float32)
    wet = joined["bera_sat_wet"].fillna(0.0).to_numpy(dtype=np.float32)
    easy = joined["bera_trigger_easy"].fillna(0.0).to_numpy(dtype=np.float32)
    hard = joined["bera_trigger_hard"].fillna(0.0).to_numpy(dtype=np.float32)
    net = joined["bera_trigger_net"].fillna(0.0).to_numpy(dtype=np.float32)
    large = joined["bera_size_large"].fillna(0.0).to_numpy(dtype=np.float32)
    nat = joined["bera_natural_active"].fillna(0.0).to_numpy(dtype=np.float32)
    cfrac = joined["bera_crit_frac"].fillna(0.5).to_numpy(dtype=np.float32)
    t_alt = joined["bera_text_alt_m"].to_numpy(dtype=np.float32)

    elev = np.asarray(site_elev_m, dtype=np.float32)
    elev_above = np.where(np.isfinite(t_alt), np.clip((elev - t_alt) / 500.0, -2.0, 2.0), 0.0).astype(np.float32)

    cos_n = np.cos(np.deg2rad(np.asarray(aspect_deg, dtype=np.float32))).astype(np.float32)
    ic = np.asarray(in_crit, dtype=np.float32)
    pwl_x_north = (pwl * cos_n).astype(np.float32)
    easy_x_crit = (easy * ic).astype(np.float32)

    X_text = np.column_stack(
        [pwl, wind, new_sn, wet, easy, hard, net, large, nat, cfrac, elev_above, pwl_x_north, easy_x_crit]
    ).astype(np.float32)

    X_trend = np.column_stack(
        [
            joined["bera_trend_1d"].fillna(0.0).to_numpy(dtype=np.float32),
            joined["bera_trend_3d"].fillna(0.0).to_numpy(dtype=np.float32),
            joined["bera_max_3d"].fillna(2.0).to_numpy(dtype=np.float32),
            joined["bera_days_ge3_7d"].fillna(0.0).to_numpy(dtype=np.float32),
        ]
    ).astype(np.float32)

    return X_text, X_trend


def build_live_bera_text_features_for_pixels(
    signals: Dict[str, float],
    in_crit: np.ndarray,
    aspect_deg: np.ndarray,
    site_elev_m: np.ndarray,
) -> np.ndarray:
    """Vectorized 13-feature BERA text block for live pixel grids (`shape = (N, 13)`)."""
    n = len(site_elev_m)
    pwl = np.full(n, float(signals.get("bera_sat_pwl", 0.0)), dtype=np.float32)
    wind = np.full(n, float(signals.get("bera_sat_wind_slab", 0.0)), dtype=np.float32)
    new_sn = np.full(n, float(signals.get("bera_sat_new_snow", 0.0)), dtype=np.float32)
    wet = np.full(n, float(signals.get("bera_sat_wet", 0.0)), dtype=np.float32)
    easy = np.full(n, float(signals.get("bera_trigger_easy", 0.0)), dtype=np.float32)
    hard = np.full(n, float(signals.get("bera_trigger_hard", 0.0)), dtype=np.float32)
    net = np.full(n, float(signals.get("bera_trigger_net", 0.0)), dtype=np.float32)
    large = np.full(n, float(signals.get("bera_size_large", 0.0)), dtype=np.float32)
    nat = np.full(n, float(signals.get("bera_natural_active", 0.0)), dtype=np.float32)
    cfrac = np.full(n, float(signals.get("bera_crit_frac", 0.5)), dtype=np.float32)

    t_alt = float(signals.get("bera_text_alt_m", float("nan")))
    elev = np.asarray(site_elev_m, dtype=np.float32)
    if math.isfinite(t_alt):
        elev_above = np.clip((elev - t_alt) / 500.0, -2.0, 2.0).astype(np.float32)
    else:
        elev_above = np.zeros(n, dtype=np.float32)

    cos_n = np.cos(np.deg2rad(np.asarray(aspect_deg, dtype=np.float32))).astype(np.float32)
    ic = np.asarray(in_crit, dtype=np.float32)
    return np.column_stack(
        [pwl, wind, new_sn, wet, easy, hard, net, large, nat, cfrac, elev_above, pwl * cos_n, easy * ic]
    ).astype(np.float32)
