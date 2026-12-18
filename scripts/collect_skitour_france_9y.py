"""Collect and enrich 9 winters (2016-2025) of Skitour.fr French mountain outings.

Strictly respects Skitour API rate limits (60 req/min, 1,000 req/24h):
  - Sequential requests spaced by >= 1.6 s (~37 req/min max)
  - Hard run cap (--max-requests, default 450) and daily UTC cap (800)
  - Per-(massif, season, page) JSON cache under ``data/raw/skitour/pages/``

All raw and processed files live under ``data/`` (excluded from Git via ``.gitignore``).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import time
from typing import Dict, List

import numpy as np
import pandas as pd

from nivodiff.data.bera import STUDY_WINTER_SEASONS, fetch_bera_targeted
from nivodiff.data.camptocamp import save_parquet
from nivodiff.data.massif_polygons import assign_massif_points
from nivodiff.data.massifs import ALL_FRANCE_MASSIFS
from nivodiff.data.skitour import (
    SKITOUR_FRANCE_MASSIF_IDS,
    SKITOUR_STUDY_SEASONS,
    SkitourClient,
    SkitourQuotaError,
    skitour_outings_to_dataframe,
)
from scripts.collect_france_dataset_9y import (
    PROCESSED_DIR,
    RAW_DIR,
    enrich_terrain_and_horizons_local,
)
from scripts.collect_study_dataset_9y import attach_bera_features

SKITOUR_RAW_DIR = RAW_DIR / "skitour"
C2C_PATH = PROCESSED_DIR / "c2c_outings_france_2016_2025.parquet"
BERA_PATH = PROCESSED_DIR / "bera_france_2016_2025.parquet"
BERA_FULL_PATH = PROCESSED_DIR / "bera_france_2016_2025_full.parquet"
OUT_PATH = PROCESSED_DIR / "skitour_outings_france_2016_2025.parquet"


def _seed_today_usage(cache_dir: Path, min_count: int = 10) -> None:
    """Ensure today's persistent counter includes prior exploratory probe calls."""
    usage_path = cache_dir / "api_usage.json"
    data: Dict[str, int] = {}
    if usage_path.exists():
        try:
            data = json.loads(usage_path.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if int(data.get(today, 0)) < min_count:
        data[today] = min_count
        usage_path.parent.mkdir(parents=True, exist_ok=True)
        usage_path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def _flag_c2c_crossposts(df_st: pd.DataFrame, df_c2c: pd.DataFrame) -> pd.DataFrame:
    """Flag Skitour outings that match a Camptocamp outing on the same day and nearby peak.

    Flags two granularities:
      - ``is_c2c_same_day_site``: same date & <= 1.5 km (strict exclusion for independent zero-shot eval)
      - ``is_c2c_likely_dup``: same date & <= 1.0 km & |d_elev| <= 120 m & same orientation (or title word overlap)
    """
    c2c_by_day: Dict[str, List[tuple]] = {}
    for row in df_c2c[["date_start", "lon", "lat", "elevation_max", "primary_orientation", "title"]].itertuples(index=False):
        if pd.isna(row.date_start) or not np.isfinite(row.lon) or not np.isfinite(row.lat):
            continue
        dk = pd.Timestamp(row.date_start).strftime("%Y-%m-%d")
        words = {w for w in str(row.title or "").lower().split() if len(w) >= 4}
        c2c_by_day.setdefault(dk, []).append(
            (float(row.lon), float(row.lat), float(row.elevation_max) if np.isfinite(row.elevation_max) else np.nan, row.primary_orientation, words)
        )

    same_site = np.zeros(len(df_st), dtype=bool)
    likely_dup = np.zeros(len(df_st), dtype=bool)
    for i, row in enumerate(df_st[["date_start", "lon", "lat", "elevation_max", "primary_orientation", "title"]].itertuples(index=False)):
        dk = pd.Timestamp(row.date_start).strftime("%Y-%m-%d")
        cands = c2c_by_day.get(dk)
        if not cands or not np.isfinite(row.lon) or not np.isfinite(row.lat):
            continue
        cos_lat = np.cos(np.radians(row.lat))
        st_words = {w for w in str(row.title or "").lower().split() if len(w) >= 4}
        for clon, clat, celev, casp, cwords in cands:
            d_km = 111.32 * np.hypot((row.lat - clat), (row.lon - clon) * cos_lat)
            if d_km <= 1.5:
                same_site[i] = True
            if d_km <= 1.0:
                elev_ok = (not np.isfinite(row.elevation_max)) or (not np.isfinite(celev)) or abs(row.elevation_max - celev) <= 120.0
                asp_ok = (row.primary_orientation is not None) and (casp is not None) and (str(row.primary_orientation).upper() == str(casp).upper())
                jacc = (len(st_words & cwords) / max(len(st_words | cwords), 1)) if (st_words and cwords) else 0.0
                if elev_ok and (asp_ok or jacc >= 0.4):
                    likely_dup[i] = True
                    break

    df_st = df_st.copy()
    df_st["is_c2c_same_day_site"] = same_site
    df_st["is_c2c_likely_dup"] = likely_dup
    return df_st


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-interval", type=float, default=1.6, help="Seconds between HTTP calls (default 1.6s ~37 req/min).")
    parser.add_argument("--max-requests", type=int, default=450, help="Hard HTTP request cap for this run.")
    parser.add_argument("--max-daily", type=int, default=800, help="Hard UTC daily HTTP request cap (<1000).")
    parser.add_argument("--from-cache", action="store_true", help="Skip HTTP and only parse cached JSON pages.")
    parser.add_argument("--fetch-missing-bera", action="store_true", help="Fetch missing Météo-France BERA XMLs for labeled Skitour outings (0 Skitour API calls).")
    parser.add_argument("--bera-workers", type=int, default=8, help="Worker threads for Météo-France BERA XML fetch.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    SKITOUR_RAW_DIR.mkdir(parents=True, exist_ok=True)
    _seed_today_usage(SKITOUR_RAW_DIR, min_count=10)

    if not args.from_cache:
        client = SkitourClient(
            cache_dir=SKITOUR_RAW_DIR,
            min_interval_s=args.min_interval,
            max_daily_requests=args.max_daily,
            max_run_requests=args.max_requests,
        )
        print(
            f"=== [1/4] Collecting Skitour.fr ({len(SKITOUR_FRANCE_MASSIF_IDS)} massifs x "
            f"{len(SKITOUR_STUDY_SEASONS)} seasons, min_interval={client.min_interval_s:.2f}s, "
            f"daily_used={client.get_daily_usage()}/{client.max_daily_requests}) ===",
            flush=True,
        )
        total_pairs = len(SKITOUR_FRANCE_MASSIF_IDS) * len(SKITOUR_STUDY_SEASONS)
        done = 0
        total_raw = 0
        stopped_early = False
        for mid in SKITOUR_FRANCE_MASSIF_IDS:
            m_count = 0
            for yr in SKITOUR_STUDY_SEASONS:
                try:
                    batch = client.fetch_massif_season(mid, yr, limit=1000, max_pages=5)
                except SkitourQuotaError as exc:
                    print(f"  QUOTA GUARD: {exc}", flush=True)
                    stopped_early = True
                    break
                except Exception as exc:
                    print(f"  WARNING m={mid} a={yr}: {exc}", flush=True)
                    batch = []
                m_count += len(batch)
                total_raw += len(batch)
                done += 1
            print(
                f"  massif {mid:>2} | {m_count:5d} raw outings | progress {done:3d}/{total_pairs} | "
                f"http={client.run_requests} (daily={client.get_daily_usage()}/{client.max_daily_requests}, "
                f"cache={client.cache_hits}) | elapsed={time.perf_counter()-t0:.0f}s",
                flush=True,
            )
            if stopped_early:
                break
        print(
            f"  Fetch phase complete: {total_raw} raw rows, {client.run_requests} HTTP calls, "
            f"{client.cache_hits} cache hits in {time.perf_counter()-t0:.1f}s (stopped_early={stopped_early})",
            flush=True,
        )

    print("\n=== [2/4] Parsing cached Skitour JSON pages ===", flush=True)
    pages = sorted((SKITOUR_RAW_DIR / "pages").glob("*.json"))
    all_docs: List[dict] = []
    for p in pages:
        try:
            all_docs.extend(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    df = skitour_outings_to_dataframe(all_docs)
    n_parsed = len(df)
    df = df.drop_duplicates(subset=["skitour_id"], keep="first").reset_index(drop=True)
    print(f"  Parsed {n_parsed} rows across {len(pages)} cached pages -> {len(df)} unique outings", flush=True)

    # Filter strictly to the 9 study winter windows (Dec 1 – Apr 30)
    date_str = df["date_start"].dt.strftime("%Y-%m-%d")
    win_mask = pd.Series(False, index=df.index)
    for _, d0, d1 in STUDY_WINTER_SEASONS:
        win_mask |= (date_str >= d0) & (date_str <= d1)
    df = df[win_mask].copy().reset_index(drop=True)
    print(f"  Filtered to Dec 1 – Apr 30 (9 winters): {len(df)} outings", flush=True)

    print("\n=== [3/4] Assigning exact 36-massif EAWS polygons & flagging C2C overlaps ===", flush=True)
    assigned = assign_massif_points(
        df["lon"].to_numpy(dtype=np.float64),
        df["lat"].to_numpy(dtype=np.float64),
        era="historical",
        max_fallback_km=15.0,
    )
    df["massif"] = assigned
    n_before = len(df)
    df = df[df["massif"].notna()].copy().reset_index(drop=True)
    df["mountain"] = df["massif"].map(lambda k: ALL_FRANCE_MASSIFS[k].mountain)
    print(f"  Assigned {len(df)}/{n_before} outings across {df['massif'].nunique()}/36 official BRA massifs", flush=True)

    if C2C_PATH.exists():
        df_c2c = pd.read_parquet(C2C_PATH)
        df = _flag_c2c_crossposts(df, df_c2c)
        print(
            f"  C2C overlap flags: same_day_site(<=1.5km)={int(df['is_c2c_same_day_site'].sum())}, "
            f"likely_dup(<=1km)={int(df['is_c2c_likely_dup'].sum())}",
            flush=True,
        )

    print("\n=== [4/4] Enriching with 30m Copernicus DEM & BERA ===", flush=True)
    df = enrich_terrain_and_horizons_local(df)
    base_bera_path = BERA_FULL_PATH if BERA_FULL_PATH.exists() else BERA_PATH
    df_bera = pd.read_parquet(base_bera_path)
    if args.fetch_missing_bera:
        existing_pairs = set(
            zip(df_bera["massif"].astype(str), pd.to_datetime(df_bera["valid_date"]).dt.strftime("%Y-%m-%d"))
        )
        rep = df[df["avalanche_signs_reported"]]
        day_to_massifs: Dict[date, set[str]] = defaultdict(set)
        missing_targets = 0
        for m_key, dt in zip(rep["massif"], rep["date_start"]):
            if pd.isna(dt) or not m_key:
                continue
            ds = pd.Timestamp(dt).strftime("%Y-%m-%d")
            if (str(m_key), ds) in existing_pairs:
                continue
            existing_pairs.add((str(m_key), ds))
            missing_targets += 1
            d = pd.Timestamp(dt).date()
            day_to_massifs[d - timedelta(days=1)].add(str(m_key))
            day_to_massifs[d].add(str(m_key))
        day_map = {d: sorted(ms) for d, ms in day_to_massifs.items()}
        print(
            f"  Backfilling {missing_targets} missing labeled (massif, date) pairs "
            f"({len(day_map)} publish days, {sum(len(v) for v in day_map.values())} fetches, workers={args.bera_workers})...",
            flush=True,
        )
        if day_map:
            tb = time.perf_counter()
            df_new = fetch_bera_targeted(
                day_to_massifs=day_map,
                cache_dir=RAW_DIR / "bera",
                max_workers=args.bera_workers,
                timeout=25.0,
            )
            if len(df_new) > 0:
                valid_masks = pd.Series(False, index=df_new.index)
                for _, d0, d1 in STUDY_WINTER_SEASONS:
                    valid_masks |= (df_new["valid_date"] >= d0) & (df_new["valid_date"] <= d1)
                df_new = df_new[valid_masks]
                df_bera = pd.concat([df_bera, df_new], ignore_index=True)
                df_bera = (
                    df_bera.drop_duplicates(subset=["massif", "valid_date", "date_bulletin"], keep="last")
                    .sort_values(["massif", "valid_date"])
                    .reset_index(drop=True)
                )
                save_parquet(df_bera, BERA_FULL_PATH)
                print(
                    f"  Merged BERA saved to {BERA_FULL_PATH.name}: {len(df_bera)} records (+{len(df_new)} fetched) "
                    f"in {time.perf_counter()-tb:.1f}s (errors={df_new.attrs.get('fetch_errors', 0)})",
                    flush=True,
                )
    df = attach_bera_features(df, df_bera, date_col="date_start", elev_col="elevation_max")

    save_parquet(df, OUT_PATH)

    n_tot = len(df)
    n_rep = int(df["avalanche_signs_reported"].sum())
    n_no = int(df["has_no_avalanche_sign"].sum())
    n_acc = int(df["has_accidental_avalanche"].sum())
    n_dang = int(df["has_danger_sign"].sum())
    n_inst = int(df["has_instability_sign"].sum())
    n_bera = int(df["bera_matched"].sum())
    print("\n" + "=" * 80, flush=True)
    print(f"SKITOUR 9-WINTER FRANCE DATASET COMPLETE in {time.perf_counter()-t0:.1f}s", flush=True)
    print(f"  Total outings   : {n_tot} across {df['massif'].nunique()}/36 massifs", flush=True)
    print(f"  BERA matched    : {n_bera}/{n_tot} ({100*n_bera/max(n_tot,1):.1f}%)", flush=True)
    print(f"  Reported labels : {n_rep}/{n_tot} ({100*n_rep/max(n_tot,1):.1f}%)", flush=True)
    print(f"    explicit no   : {n_no}", flush=True)
    print(f"    any instab    : {n_inst} (accidental={n_acc}, danger_sign={n_dang})", flush=True)
    print(f"  With GPX track  : {int(df['has_geom_detail'].sum())} ({100*df['has_geom_detail'].mean():.1f}%)", flush=True)
    print(f"  Saved to        : {OUT_PATH}", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
