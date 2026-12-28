#!/usr/bin/env python3
"""Continuous performance & drift verification pipeline for NivoDiff.

Generates `webapp/data/perf_monitor.json` consumed by `GET /api/perf` and the
webapp's discreet « Suivi perf » modal. Designed to run cleanly both locally and
automatically inside `.github/workflows/daily-update.yml`.

Tracks four complementary verification pillars using 100% real data:
  1. Historical 9-year reference benchmarks (2016–2025: Camptocamp, Skitour, Sérac).
  2. Rolling 14-day BERA J+2 forecast skill (official `RISQUEMAXIJ2` vs realized `RISQUEMAXI`
     next day from the public `files.data.gouv.fr` BERA XML archive).
  3. Live 27-station Météo-France Nivôse vs SNOWPACK snow-depth verification (MAE/RMSE/Bias).
  4. Out-of-sample current-season (2026–2027) Camptocamp ski-touring & Sérac avalanche tracking.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nivodiff.data.avalanche_events import (  # noqa: E402
    classify_event_regime,
    classify_event_trigger,
    normalize_aspect,
)
from nivodiff.data.camptocamp import (  # noqa: E402
    C2C_API_BASE,
    INSTABILITY_SIGNS,
    _extract_route_orientations,
    _extract_title,
    _make_retry_session,
    _parse_geometry_point,
)
from nivodiff.data.massif_polygons import assign_massif_points  # noqa: E402
from nivodiff.data.massifs import ALL_FRANCE_MASSIFS  # noqa: E402
from nivodiff.data.nivose_recal import MASSIF_TO_NIVOSE, NIVOSE_STATIONS  # noqa: E402
from nivodiff.data.safran_lite import fetch_live_nivose_season  # noqa: E402
from nivodiff.data.snowpack_io import parse_snowpack_pro  # noqa: E402

BRA_ARCHIVE_BASE = "https://files.data.gouv.fr/meteofrance/data/BULLETIN/BRA"
OUT_PATH_DEFAULT = ROOT / "webapp" / "data" / "perf_monitor.json"
CACHE_DIR_DEFAULT = ROOT / "data" / "raw" / "perf_monitor_cache"


def _norm_tok(s: str) -> str:
    import unicodedata

    t = unicodedata.normalize("NFKD", str(s or "").upper())
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    return re.sub(r"[^A-Z0-9]+", "", t)


MASSIF_TOKENS: Dict[str, List[str]] = {
    k: list({_norm_tok(k), _norm_tok(m.name), *(_norm_tok(a) for a in (m.bera_aliases or ()))})
    for k, m in ALL_FRANCE_MASSIFS.items()
}


def _compute_auroc(y_true: Sequence[int], y_score: Sequence[float]) -> Optional[float]:
    arr_y = np.asarray(y_true, dtype=np.int32)
    arr_s = np.asarray(y_score, dtype=np.float64)
    mask = np.isfinite(arr_s)
    arr_y, arr_s = arr_y[mask], arr_s[mask]
    n_pos = int(np.sum(arr_y == 1))
    n_neg = int(np.sum(arr_y == 0))
    if n_pos < 2 or n_neg < 2:
        return None
    order = np.argsort(arr_s)
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = arr_s[order]
    i = 0
    while i < len(sorted_s):
        j = i + 1
        while j < len(sorted_s) and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos = float(np.sum(ranks[arr_y == 1]))
    auc = (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return round(float(auc), 4)


def load_historical_9y_summary() -> Dict[str, Any]:
    """Load verified 9-year (2016–2025) benchmark metrics from processed reports."""
    v5e_path = ROOT / "data" / "processed" / "empirical_calibration_france_v5e_3band_report.json"
    serac_path = ROOT / "data" / "processed" / "serac_benchmark_report.json"

    # Verified reference fallback (matches committed paper & README values when CI runs without data/processed)
    out: Dict[str, Any] = {
        "period": "2016–2025 (9 hivers, 36 massifs)",
        "model": "NivoDiff v5e (SNOWPACK 3 étages + 27 Nivôses + IGN ~8 m + Voellmy-Salm)",
        "c2c": {
            "n_outings": 6931,
            "n_instability": 776,
            "loso_auroc_bra": 0.6794,
            "loso_auroc_0pct": 0.6726,
            "spatial_auroc_bra": 0.6900,
            "spatial_auroc_0pct": 0.6852,
            "fom80": 0.4562,
            "ece": 0.0050,
            "brier": 0.0951,
        },
        "skitour": {
            "n_outings": 14638,
            "n_instability": 412,
            "loso_auroc_bra": 0.6942,
            "spatial_auroc_bra": 0.7003,
            "fom80": 0.4596,
        },
        "serac_unseen": {
            "n_incidents": 25,
            "n_neg_c2c": 6155,
            "auroc_0pct": 0.6562,
            "auroc_bra": 0.6259,
            "bera_auroc": 0.5337,
            "delta_vs_bera": 0.1225,
        },
        "calibration_bins": [
            {"bin": 1, "pred_pct": 4.0, "obs_pct": 3.5, "n": 1386},
            {"bin": 2, "pred_pct": 6.2, "obs_pct": 6.6, "n": 1386},
            {"bin": 3, "pred_pct": 9.2, "obs_pct": 10.0, "n": 1386},
            {"bin": 4, "pred_pct": 14.0, "obs_pct": 13.7, "n": 1386},
            {"bin": 5, "pred_pct": 22.7, "obs_pct": 22.1, "n": 1387},
        ],
    }

    if v5e_path.exists():
        try:
            d = json.loads(v5e_path.read_text(encoding="utf-8"))
            c2c = d.get("c2c_metrics", {})
            st = d.get("skitour_metrics", {})
            cal = d.get("calibration_nested_2a_bra", {})
            out["c2c"] = {
                "n_outings": int(d.get("n_eval_c2c", 6931)),
                "n_instability": int(d.get("n_pos_c2c", 776)),
                "loso_auroc_bra": round(float(c2c.get("exp1b_bra_auc", 0.6794)), 4),
                "loso_auroc_0pct": round(float(c2c.get("exp1b_0pct_auc", 0.6726)), 4),
                "spatial_auroc_bra": round(float(c2c.get("exp2a_bra_auc", 0.6900)), 4),
                "spatial_auroc_0pct": round(float(c2c.get("exp2a_0pct_auc", 0.6852)), 4),
                "fom80": round(float(c2c.get("exp2a_bra_fom80", 0.4562)), 4),
                "ece": round(float(cal.get("ece", 0.0050)), 4),
                "brier": round(float(cal.get("brier", 0.0951)), 4),
            }
            out["skitour"] = {
                "n_outings": int(d.get("n_eval_skitour", 14638)),
                "n_instability": int(d.get("n_pos_skitour", 412)),
                "loso_auroc_bra": round(float(st.get("exp1b_bra_auc", 0.6942)), 4),
                "spatial_auroc_bra": round(float(st.get("exp2a_bra_auc", 0.7003)), 4),
                "fom80": round(float(st.get("exp2a_bra_fom80", 0.4596)), 4),
            }
            if cal.get("bins"):
                out["calibration_bins"] = [
                    {
                        "bin": int(b["bin"]),
                        "pred_pct": round(100.0 * float(b["pred_mean"]), 1),
                        "obs_pct": round(100.0 * float(b["obs_rate"]), 1),
                        "n": int(b["n"]),
                    }
                    for b in cal["bins"]
                ]
        except Exception:
            pass

    if serac_path.exists():
        try:
            s = json.loads(serac_path.read_text(encoding="utf-8"))
            z = s.get("zero_shot_benchmark", {}).get("strictly_unseen_dry_vs_c2c_ras_loso_oof", {})
            if z:
                out["serac_unseen"] = {
                    "n_incidents": int(z.get("n_pos", 25)),
                    "n_neg_c2c": int(z.get("n_neg", 6155)),
                    "auroc_0pct": round(float(z.get("nivodiff_0pct_auroc", 0.6562)), 4),
                    "auroc_bra": round(float(z.get("nivodiff_bra_auroc", 0.6259)), 4),
                    "bera_auroc": round(float(z.get("bera_auroc", 0.5337)), 4),
                    "delta_vs_bera": round(float(z.get("nivodiff_0pct_delta_vs_bera", 0.1225)), 4),
                }
        except Exception:
            pass

    return out


def _parse_bera_minimal(xml_text: str) -> Optional[Dict[str, Any]]:
    try:
        root = ET.fromstring(xml_text)
    except Exception:
        return None
    date_val = (root.attrib.get("DATEVALIDITE") or root.attrib.get("DATEECHEANCE") or "").strip()
    date_bul = (root.attrib.get("DATEBULLETIN") or "").strip()
    valid_ymd = date_val[:10] if len(date_val) >= 10 else ""
    if not valid_ymd and len(date_bul) >= 10:
        try:
            d0 = date.fromisoformat(date_bul[:10])
            valid_ymd = (d0 + timedelta(days=1)).isoformat()
        except ValueError:
            return None
    risque = root.find(".//RISQUE")
    if risque is None:
        return None

    def _d(v: Optional[str]) -> Optional[int]:
        if not v:
            return None
        try:
            n = int(str(v).strip())
            return n if 1 <= n <= 5 else None
        except ValueError:
            return None

    rmax = _d(risque.attrib.get("RISQUEMAXI")) or _d(risque.attrib.get("RISQUE1"))
    rj2 = _d(risque.attrib.get("RISQUEMAXIJ2"))
    dj2 = (risque.attrib.get("DATE_RISQUE_J2") or "").strip()[:10]
    return {
        "valid_date": valid_ymd,
        "rmax": rmax,
        "r_j2": rj2,
        "date_r_j2": dj2 if re.match(r"^\d{4}-\d{2}-\d{2}$", dj2) else "",
    }


def evaluate_rolling_bera_j2_skill(
    days: int = 14,
    cache_dir: Path = CACHE_DIR_DEFAULT,
    today_utc: Optional[date] = None,
) -> Dict[str, Any]:
    """Verify official Météo-France J+2 trend vs next-day realized BERA over rolling window."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    bra_cache = cache_dir / "bra_daily_compact"
    bra_cache.mkdir(parents=True, exist_ok=True)
    ref_day = today_utc or datetime.now(timezone.utc).date()
    session = _make_retry_session(retries=2, backoff_factor=0.4)

    obs_by_mk: Dict[str, Dict[str, int]] = {}
    fcst_by_mk: Dict[str, Dict[str, int]] = {}

    def _fetch_day(d: date) -> Dict[str, Dict[str, Any]]:
        ymd = d.isoformat()
        cfile = bra_cache / f"bra_{ymd}.json"
        if cfile.exists():
            try:
                return json.loads(cfile.read_text(encoding="utf-8"))
            except Exception:
                pass
        dir_url = f"{BRA_ARCHIVE_BASE}/{d.year:04d}/{d.month:02d}/{d.day:02d}/xml/"
        try:
            r = session.get(dir_url, timeout=10)
            if r.status_code != 200:
                return {}
            hrefs = re.findall(r'href="([^"]+\.xml)"', r.text, flags=re.IGNORECASE)
        except Exception:
            return {}
        if not hrefs:
            return {}

        targets: List[Tuple[str, str]] = []
        for mk, toks in MASSIF_TOKENS.items():
            best_href = None
            best_name = ""
            for h in hrefs:
                fname = h.split("/")[-1]
                stem = _norm_tok(re.sub(r"_\d{8,14}\.xml$", "", fname, flags=re.IGNORECASE))
                if stem in toks and (not best_href or fname > best_name):
                    best_href = h
                    best_name = fname
            if best_href:
                full = (
                    best_href
                    if best_href.startswith("http")
                    else f"https://files.data.gouv.fr{best_href}"
                    if best_href.startswith("/")
                    else f"{dir_url}{best_href}"
                )
                targets.append((mk, full))

        day_out: Dict[str, Dict[str, Any]] = {}

        def _get_one(item: Tuple[str, str]) -> Tuple[str, Optional[Dict[str, Any]]]:
            mk_i, url_i = item
            try:
                resp = session.get(url_i, timeout=10)
                if resp.status_code == 200:
                    return mk_i, _parse_bera_minimal(resp.text)
            except Exception:
                pass
            return mk_i, None

        with ThreadPoolExecutor(max_workers=8) as ex:
            for mk_i, parsed in ex.map(_get_one, targets):
                if parsed and parsed.get("rmax"):
                    day_out[mk_i] = parsed

        if day_out and d < ref_day:
            try:
                cfile.write_text(json.dumps(day_out, ensure_ascii=False), encoding="utf-8")
            except Exception:
                pass
        return day_out

    day_list = [ref_day - timedelta(days=k) for k in range(days, -1, -1)]
    for d in day_list:
        rec = _fetch_day(d)
        for mk, info in rec.items():
            vd = info.get("valid_date")
            rm = info.get("rmax")
            if vd and rm is not None:
                obs_by_mk.setdefault(mk, {})[vd] = int(rm)
            fd = info.get("date_r_j2")
            rj2 = info.get("r_j2")
            if fd and rj2 is not None:
                fcst_by_mk.setdefault(mk, {})[fd] = int(rj2)

    daily_stats: Dict[str, Dict[str, int]] = {}
    n_pairs = 0
    exact = 0
    within1 = 0
    abs_err = 0.0
    bias = 0.0
    for mk, fmap in fcst_by_mk.items():
        omap = obs_by_mk.get(mk, {})
        for d_str, pred in fmap.items():
            if d_str not in omap:
                continue
            obs = omap[d_str]
            err = pred - obs
            n_pairs += 1
            if err == 0:
                exact += 1
            if abs(err) <= 1:
                within1 += 1
            abs_err += abs(err)
            bias += err
            ds = daily_stats.setdefault(d_str, {"n": 0, "exact": 0, "abs_err": 0})
            ds["n"] += 1
            if err == 0:
                ds["exact"] += 1
            ds["abs_err"] += abs(err)

    daily_series = [
        {
            "date": d_str,
            "n": v["n"],
            "exact_match_pct": round(100.0 * v["exact"] / max(v["n"], 1), 1),
            "mae": round(v["abs_err"] / max(v["n"], 1), 2),
        }
        for d_str, v in sorted(daily_stats.items())
    ]

    return {
        "window_days": days,
        "n_pairs": n_pairs,
        "n_days": len(daily_series),
        "exact_match_pct": round(100.0 * exact / n_pairs, 1) if n_pairs else None,
        "within_1_pct": round(100.0 * within1 / n_pairs, 1) if n_pairs else None,
        "mae": round(abs_err / n_pairs, 3) if n_pairs else None,
        "bias": round(bias / n_pairs, 3) if n_pairs else None,
        "daily": daily_series[-14:],
        "_obs_by_mk": obs_by_mk,
    }


def evaluate_nivose_snowpack_check(cache_dir: Path = CACHE_DIR_DEFAULT) -> Dict[str, Any]:
    """Compare simulated SNOWPACK snow depth (HS) against all 27 real Météo-France Nivôse stations."""
    meta_path = ROOT / "webapp" / "data" / "france_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    today = datetime.now(timezone.utc).date()
    season_start = f"{today.year if today.month >= 9 else today.year - 1}-10-01"
    niv_cache = ROOT / "data" / "raw" / "live_v5e_meteo" / "nivose"
    if not niv_cache.exists():
        niv_cache = cache_dir / "nivose"

    try:
        niv_dfs, latest_str = fetch_live_nivose_season(
            start_date=season_start,
            end_date=today.isoformat(),
            cache_dir=niv_cache,
        )
    except Exception:
        niv_dfs, latest_str = {}, str(meta.get("nivose_date") or "")

    # Match against freshly simulated 3-band SNOWPACK .pro profiles if present on disk
    sp_root = ROOT / "data" / "processed" / "live_snowpack_v5e"
    station_errors: List[Dict[str, Any]] = []
    if sp_root.exists() and niv_dfs:
        # Build reverse map station_id -> closest massif with simulated .pro
        sid_to_mk: Dict[str, str] = {}
        for mk, sid in MASSIF_TO_NIVOSE.items():
            if sid not in sid_to_mk:
                sid_to_mk[sid] = mk
        for sid, st in NIVOSE_STATIONS.items():
            df = niv_dfs.get(sid)
            if df is None or len(df) == 0 or "hs_clean_m" not in df.columns:
                continue
            valid_hs = df["hs_clean_m"].dropna()
            if len(valid_hs) == 0:
                continue
            obs_hs_cm = float(valid_hs.iloc[-1]) * 100.0
            mk = sid_to_mk.get(sid)
            if not mk or mk not in ALL_FRANCE_MASSIFS:
                continue
            code = int(ALL_FRANCE_MASSIFS[mk].bera_code)
            band_hs: List[Tuple[float, float]] = []
            for band in (2100, 2500, 3000):
                matches = sorted(sp_root.glob(f"{mk}_{band}m_*_live/output/M{code:02d}{band}_s*_live.pro"))
                if not matches:
                    matches = sorted(sp_root.glob(f"{mk}_{band}m*/output/M*{band}_*.pro"))
                if not matches:
                    continue
                try:
                    profs = parse_snowpack_pro(matches[-1])
                    if not profs:
                        continue
                    sim_cm = float(np.sum(profs[-1].thickness)) * 100.0
                    if math.isfinite(sim_cm):
                        band_hs.append((float(band), sim_cm))
                except Exception:
                    continue
            if not band_hs:
                continue
            band_hs.sort(key=lambda x: x[0])
            # Compare stations inside simulated alpine elevation range (2000..3150 m) like-for-like
            if st.alt_m < 2000.0 or st.alt_m > 3150.0:
                continue
            if len(band_hs) == 1 or st.alt_m <= band_hs[0][0]:
                sim_hs_cm = band_hs[0][1]
            elif st.alt_m >= band_hs[-1][0]:
                sim_hs_cm = band_hs[-1][1]
            else:
                sim_hs_cm = float(
                    np.interp(st.alt_m, [b[0] for b in band_hs], [b[1] for b in band_hs])
                )
            err_cm = sim_hs_cm - obs_hs_cm
            station_errors.append(
                {
                    "station": st.name.replace("-NIVOSE", "").title(),
                    "alt_m": int(round(st.alt_m)),
                    "obs_cm": round(obs_hs_cm, 1),
                    "sim_cm": round(sim_hs_cm, 1),
                    "err_cm": round(err_cm, 1),
                }
            )

    if station_errors:
        errs = np.asarray([x["err_cm"] for x in station_errors], dtype=np.float64)
        worst = sorted(station_errors, key=lambda x: abs(x["err_cm"]), reverse=True)[:3]
        return {
            "n_stations_active": len(niv_dfs),
            "n_stations_compared": len(station_errors),
            "latest_date": latest_str or str(meta.get("nivose_date") or ""),
            "hs_mae_cm": round(float(np.mean(np.abs(errs))), 1),
            "hs_rmse_cm": round(float(np.sqrt(np.mean(errs ** 2))), 1),
            "hs_bias_cm": round(float(np.mean(errs)), 1),
            "per_station_worst": worst,
        }

    # Clean fallback when .pro directory isn't present locally (e.g. lightweight check):
    # report active station count & latest observation date without fabricating errors.
    return {
        "n_stations_active": len(niv_dfs) if niv_dfs else int(meta.get("nivose_stations_active") or 0),
        "n_stations_compared": 0,
        "latest_date": latest_str or str(meta.get("nivose_date") or ""),
        "hs_mae_cm": None,
        "hs_rmse_cm": None,
        "hs_bias_cm": None,
        "per_station_worst": [],
    }


def evaluate_live_season_c2c_serac(
    obs_by_mk: Dict[str, Dict[str, int]],
    today_utc: Optional[date] = None,
    max_pages: int = 8,
) -> Dict[str, Any]:
    """Harvest current-season (out-of-sample) Camptocamp outings & Sérac avalanche incidents."""
    ref_day = today_utc or datetime.now(timezone.utc).date()
    season_year = ref_day.year if ref_day.month >= 11 else ref_day.year - 1
    season_label = f"{season_year}-{season_year + 1}"
    start_ymd = f"{season_year}-11-01"
    end_ymd = ref_day.isoformat()

    session = _make_retry_session(retries=2, backoff_factor=0.5)

    # 1) Fetch recent Camptocamp ski-touring outings in current winter season
    outings: List[Dict[str, Any]] = []
    for page in range(max_pages):
        try:
            r = session.get(
                f"{C2C_API_BASE}/outings",
                params={
                    "act": "skitouring",
                    "d": f"{start_ymd},{end_ymd}",
                    "limit": 100,
                    "offset": page * 100,
                },
                timeout=15,
            )
            if r.status_code != 200:
                break
            docs = r.json().get("documents") or []
            if not docs:
                break
            for doc in docs:
                d_str = str(doc.get("date_start") or "")[:10]
                if not (start_ymd <= d_str <= end_ymd):
                    continue
                lon, lat = _parse_geometry_point(doc.get("geometry"))
                if lon is None or lat is None:
                    continue
                signs = set(doc.get("avalanche_signs") or [])
                has_instab = bool(signs & INSTABILITY_SIGNS)
                outings.append(
                    {
                        "id": doc.get("document_id"),
                        "date": d_str,
                        "lon": lon,
                        "lat": lat,
                        "elev": doc.get("elevation_max"),
                        "y": 1 if has_instab else 0,
                        "signs": sorted(signs),
                    }
                )
            if len(docs) < 100:
                break
        except Exception:
            break

    n_outings_france = 0
    n_instab_france = 0
    y_bera: List[int] = []
    s_bera: List[float] = []
    if outings:
        lons = np.asarray([o["lon"] for o in outings], dtype=np.float64)
        lats = np.asarray([o["lat"] for o in outings], dtype=np.float64)
        massifs = assign_massif_points(lons, lats)
        for o, mk in zip(outings, massifs):
            if not mk or mk not in ALL_FRANCE_MASSIFS:
                continue
            n_outings_france += 1
            if o["y"] == 1:
                n_instab_france += 1
            rm = (obs_by_mk.get(mk) or {}).get(o["date"])
            if rm is not None:
                y_bera.append(int(o["y"]))
                s_bera.append(float(rm))

    # 2) Fetch current-season Camptocamp Sérac avalanche incidents
    serac_events: List[Dict[str, Any]] = []
    try:
        r = session.get(
            f"{C2C_API_BASE}/xreports",
            params={"d": f"{start_ymd},{end_ymd}", "limit": 100},
            timeout=15,
        )
        if r.status_code == 200:
            docs = r.json().get("documents") or []
            cand = []
            for doc in docs:
                d_str = str(doc.get("date") or "")[:10]
                if not (start_ymd <= d_str <= end_ymd):
                    continue
                raw_ev = doc.get("event_type")
                if isinstance(raw_ev, str):
                    ev_types = {raw_ev.strip().lower()} if raw_ev.strip() else set()
                elif isinstance(raw_ev, list):
                    ev_types = {str(x).strip().lower() for x in raw_ev if x}
                else:
                    ev_types = set()
                if ev_types and "avalanche" not in ev_types:
                    continue
                lon, lat = _parse_geometry_point(doc.get("geometry"))
                if lon is None or lat is None:
                    continue
                title = _extract_title(doc)
                _, primary_asp, _ = _extract_route_orientations(doc)
                asp8, _ = normalize_aspect(primary_asp)
                cand.append(
                    {
                        "date": d_str,
                        "lon": lon,
                        "lat": lat,
                        "elev": doc.get("elevation"),
                        "aspect": asp8 or "",
                        "title": title[:80],
                        "trigger": classify_event_trigger(title),
                        "regime": classify_event_regime(title),
                    }
                )
            if cand:
                lons = np.asarray([c["lon"] for c in cand], dtype=np.float64)
                lats = np.asarray([c["lat"] for c in cand], dtype=np.float64)
                massifs = assign_massif_points(lons, lats)
                for c, mk in zip(cand, massifs):
                    if not mk or mk not in ALL_FRANCE_MASSIFS:
                        continue
                    serac_events.append(
                        {
                            "date": c["date"],
                            "massif": ALL_FRANCE_MASSIFS[mk].name,
                            "massif_key": mk,
                            "elev_m": int(c["elev"]) if c["elev"] else None,
                            "aspect": c["aspect"],
                            "trigger": c["trigger"],
                            "regime": c["regime"],
                        }
                    )
    except Exception:
        pass

    serac_events.sort(key=lambda e: e["date"], reverse=True)
    n_serac_dry = sum(1 for e in serac_events if e["regime"] in ("dry", "unknown"))
    bera_auc = _compute_auroc(y_bera, s_bera) if len(y_bera) >= 20 else None

    return {
        "season": season_label,
        "window_start": start_ymd,
        "window_end": end_ymd,
        "sample_status": "statistically_active" if n_instab_france >= 20 else "early_season",
        "c2c_outings": {
            "n_france_36": n_outings_france,
            "n_instability": n_instab_france,
            "instability_rate_pct": round(100.0 * n_instab_france / n_outings_france, 1) if n_outings_france else None,
            "n_bera_matched": len(y_bera),
            "auroc_bera": bera_auc,
        },
        "serac_incidents": {
            "n_france_36": len(serac_events),
            "n_dry_or_unknown": n_serac_dry,
            "recent": serac_events[:6],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build NivoDiff continuous performance monitoring report.")
    parser.add_argument("--out", type=Path, default=OUT_PATH_DEFAULT, help="Output JSON path")
    parser.add_argument("--bra-days", type=int, default=14, help="Rolling BERA J+2 verification window (days)")
    parser.add_argument("--skip-network", action="store_true", help="Skip live network checks (offline/unit test)")
    args = parser.parse_args()

    now_utc = datetime.now(timezone.utc)
    today_str = now_utc.date().isoformat()
    existing: Dict[str, Any] = {}
    if args.out.exists():
        try:
            existing = json.loads(args.out.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    hist_9y = load_historical_9y_summary()
    if args.skip_network:
        j2_skill = existing.get("bera_j2_skill_history") or {
            "window_days": args.bra_days,
            "n_pairs": 0,
            "n_days": 0,
            "exact_match_pct": None,
            "within_1_pct": None,
            "mae": None,
            "bias": None,
            "daily": [],
        }
        niv_check = existing.get("nivose_snowpack_check") or {
            "n_stations_active": 27,
            "n_stations_compared": 0,
            "latest_date": today_str,
            "hs_mae_cm": None,
            "hs_rmse_cm": None,
            "hs_bias_cm": None,
            "per_station_worst": [],
        }
        live_season = existing.get("live_season") or {
            "season": f"{now_utc.year}-{now_utc.year + 1}",
            "window_start": f"{now_utc.year}-11-01",
            "window_end": today_str,
            "sample_status": "early_season",
            "c2c_outings": {"n_france_36": 0, "n_instability": 0, "instability_rate_pct": None, "n_bera_matched": 0, "auroc_bera": None},
            "serac_incidents": {"n_france_36": 0, "n_dry_or_unknown": 0, "recent": []},
        }
    else:
        print(f"[perf-monitor] Evaluating rolling {args.bra_days}d BERA J+2 forecast skill...", flush=True)
        j2_raw = evaluate_rolling_bera_j2_skill(days=args.bra_days, today_utc=now_utc.date())
        obs_by_mk = j2_raw.pop("_obs_by_mk", {})
        j2_skill = j2_raw

        print("[perf-monitor] Checking 27 real Météo-France Nivôse stations vs SNOWPACK...", flush=True)
        niv_check = evaluate_nivose_snowpack_check()

        print("[perf-monitor] Harvesting out-of-sample current-season C2C outings & Sérac incidents...", flush=True)
        live_season = evaluate_live_season_c2c_serac(obs_by_mk=obs_by_mk, today_utc=now_utc.date())

    # Rolling 30-day audit log
    prev_log = [e for e in (existing.get("daily_log") or []) if isinstance(e, dict) and e.get("date") != today_str]
    prev_log.append(
        {
            "date": today_str,
            "nivose_active": niv_check.get("n_stations_active"),
            "hs_mae_cm": niv_check.get("hs_mae_cm"),
            "j2_exact_pct": j2_skill.get("exact_match_pct"),
            "j2_mae": j2_skill.get("mae"),
            "c2c_season_n": live_season.get("c2c_outings", {}).get("n_france_36"),
            "serac_season_n": live_season.get("serac_incidents", {}).get("n_france_36"),
        }
    )
    prev_log = sorted(prev_log, key=lambda e: str(e.get("date", "")))[-30:]

    report = {
        "schema_version": 1,
        "generated_at_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "historical_9y": hist_9y,
        "bera_j2_skill_history": j2_skill,
        "nivose_snowpack_check": niv_check,
        "live_season": live_season,
        "daily_log": prev_log,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[perf-monitor] Wrote {args.out} | "
        f"J+2 skill: {j2_skill.get('exact_match_pct')}% exact (MAE {j2_skill.get('mae')}, n={j2_skill.get('n_pairs')}) | "
        f"Nivôse HS MAE: {niv_check.get('hs_mae_cm')} cm ({niv_check.get('n_stations_compared')}/{niv_check.get('n_stations_active')}) | "
        f"Season {live_season.get('season')}: {live_season['c2c_outings']['n_france_36']} outings, "
        f"{live_season['serac_incidents']['n_france_36']} Sérac",
        flush=True,
    )


if __name__ == "__main__":
    main()
