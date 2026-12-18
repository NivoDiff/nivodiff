"""Collect and align the national 9-winter x 36-massif All-France avalanche dataset.

Covers 9 winters (2016-2017 through 2024-2025, Dec 1 – Apr 30) across ALL 36 official
Météo-France BRA massifs (23 Alps + 11 Pyrenees/Andorra + 2 Corsica):
  1. Collects Camptocamp ski-touring outings across all 27 French C2C mountain ranges
     (reusing all existing cached outing JSONs at zero HTTP cost).
  2. Assigns each outing to its exact official Météo-France BRA massif polygon using
     ``FR_micro-regions.geojson`` + ``AD_micro-regions.geojson`` (border fallback <= 15 km).
  3. Performs targeted BERA XML download (reusing all cached XMLs) for the exact
     (date, massif) pairs observed in the outing dataset.
  4. Enriches every outing locally from 30m Copernicus GLO-30 GeoTIFFs (exact 5-point
     30m terrain stencil + 8-direction horizon rings / TPI / TRI for Winstral Sx) in <5s.

Outputs:
  - ``data/processed/bera_france_2016_2025.parquet``
  - ``data/processed/c2c_outings_france_2016_2025.parquet``
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date, timedelta
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import tifffile

from nivodiff.data.bera import (
    STUDY_WINTER_SEASONS,
    fetch_bera_targeted,
)
from nivodiff.data.camptocamp import (
    CamptocampClient,
    outings_to_dataframe,
    save_parquet,
)
from nivodiff.data.massif_polygons import assign_massif_points
from nivodiff.data.massifs import (
    ALL_FRANCE_MASSIFS,
    ASPECTS_8,
    C2C_FRANCE_RANGE_IDS,
)
from nivodiff.data.terrain import (
    HORIZON_RADII_M,
    compute_horizon_ring_features,
    compute_stencil_terrain,
    horizon_ring_coordinates,
    stencil_coordinates,
)
from scripts.collect_study_dataset_9y import (
    attach_bera_features,
    stratified_select_outing_ids,
)
from scripts.download_france_terrain import tile_filename

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
COP30_DIR = RAW_DIR / "terrain" / "cop30"


class LocalCop30Sampler:
    """Fast bilinear elevation sampler over local 1-degree Copernicus GLO-30 GeoTIFF tiles."""

    def __init__(self, cop30_dir: Path = COP30_DIR) -> None:
        self.cop30_dir = cop30_dir
        self._tiles: Dict[Tuple[int, int], Optional[np.ndarray]] = {}

    def _get_tile(self, lat_f: int, lon_f: int) -> Optional[np.ndarray]:
        key = (lat_f, lon_f)
        if key not in self._tiles:
            p = self.cop30_dir / tile_filename(lat_f, lon_f)
            if p.exists() and p.stat().st_size > 100_000:
                self._tiles[key] = np.asarray(tifffile.imread(p), dtype=np.float32)
            else:
                self._tiles[key] = None
        return self._tiles[key]

    def sample(self, lon: float, lat: float) -> Optional[float]:
        lat_f = int(math.floor(lat))
        lon_f = int(math.floor(lon))
        arr = self._get_tile(lat_f, lon_f)
        if arr is None:
            return None
        h, w = arr.shape
        # Copernicus GLO-30: row 0 = lat_f + 1.0 (North), col 0 = lon_f (West)
        r = (lat_f + 1.0 - lat) * (h - 1)
        c = (lon - lon_f) * (w - 1)
        r0 = max(0, min(h - 1, int(math.floor(r))))
        c0 = max(0, min(w - 1, int(math.floor(c))))
        r1 = min(h - 1, r0 + 1)
        c1 = min(w - 1, c0 + 1)
        fr = max(0.0, min(1.0, r - r0))
        fc = max(0.0, min(1.0, c - c0))
        val = (
            float(arr[r0, c0]) * (1.0 - fr) * (1.0 - fc)
            + float(arr[r1, c0]) * fr * (1.0 - fc)
            + float(arr[r0, c1]) * (1.0 - fr) * fc
            + float(arr[r1, c1]) * fr * fc
        )
        return val if math.isfinite(val) and -500.0 <= val <= 6000.0 else None


def enrich_terrain_and_horizons_local(df: pd.DataFrame) -> pd.DataFrame:
    """Compute exact 30m DEM stencil derivatives + 8-dir horizon rings locally from Copernicus GLO-30."""
    t0 = time.perf_counter()
    sampler = LocalCop30Sampler(COP30_DIR)
    out = df.copy()

    terrain_cols = [
        "dem_elevation_m", "dem_slope_deg", "dem_aspect_deg", "dem_aspect_8",
        "dem_curvature", "dem_profile_curvature", "dem_plan_curvature", "dem_source",
    ]
    horizon_cols = [f"horizon_{a}" for a in ASPECTS_8] + ["dem_tpi_m", "dem_tri_m", "horizon_source"]

    # Cache per unique (lon, lat) rounded to 5 decimals
    unique_pts = {}
    for lon, lat in zip(out["lon"], out["lat"]):
        if pd.notna(lon) and pd.notna(lat):
            k = (round(float(lon), 5), round(float(lat), 5))
            if k not in unique_pts:
                unique_pts[k] = None

    for k in unique_pts:
        lon, lat = k
        # 5-point 30m stencil
        st_pts = stencil_coordinates(lon, lat, step_m=30.0)
        zs = [sampler.sample(x, y) for x, y in st_pts]
        if all(v is not None for v in zs):
            tf = compute_stencil_terrain(zs[0], zs[1], zs[2], zs[3], zs[4], step_m=30.0, source="cop30_local").to_dict()
        else:
            tf = {c: None for c in terrain_cols}

        # 8-direction horizon ring
        hr_pts = horizon_ring_coordinates(lon, lat, radii_m=HORIZON_RADII_M)
        z_ring = [sampler.sample(x, y) for x, y in hr_pts]
        if all(v is not None for v in z_ring):
            hf = compute_horizon_ring_features(z_ring, radii_m=HORIZON_RADII_M, source="cop30_local")
        else:
            hf = {c: None for c in horizon_cols}

        unique_pts[k] = {**tf, **hf}

    empty_all = {c: None for c in terrain_cols + horizon_cols}
    rows = []
    for lon, lat in zip(out["lon"], out["lat"]):
        if pd.notna(lon) and pd.notna(lat):
            rows.append(unique_pts.get((round(float(lon), 5), round(float(lat), 5)), empty_all))
        else:
            rows.append(empty_all)

    enr = pd.DataFrame(rows, index=out.index)
    for c in terrain_cols + horizon_cols:
        out[c] = enr[c]

    n_ok = int(out["dem_slope_deg"].notna().sum())
    n_hok = int(out["horizon_N"].notna().sum())
    print(
        f"  Local 30m Copernicus DEM + horizons enriched {len(unique_pts)} unique sites "
        f"({n_ok}/{len(out)} terrain, {n_hok}/{len(out)} horizons) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return out


def collect_france_outings(
    client: CamptocampClient,
    max_per_range_season: int = 120,
    max_workers: int = 10,
) -> pd.DataFrame:
    t0 = time.perf_counter()
    outings_cache = RAW_DIR / "camptocamp" / "outings"
    outings_cache.mkdir(parents=True, exist_ok=True)
    print(
        f"=== [1/4] Collecting Camptocamp ski-touring outings across {len(C2C_FRANCE_RANGE_IDS)} French ranges "
        f"(9 winters, cap={max_per_range_season}/range-season, workers={max_workers}) ===",
        flush=True,
    )

    dfs: List[pd.DataFrame] = []
    seen_ids: set[int] = set()

    for area_id, range_name in C2C_FRANCE_RANGE_IDS:
        range_ids: List[int] = []
        n_cached_tot = 0
        n_avail_tot = 0
        for _, d0, d1 in STUDY_WINTER_SEASONS:
            try:
                summaries = client.fetch_outings(
                    area_id=area_id,
                    date_min=d0,
                    date_max=d1,
                    activity="skitouring",
                    max_docs=1800,
                    page_size=100,
                )
            except Exception as exc:
                print(f"    WARNING C2C fetch failed for {range_name} ({d0}..{d1}): {exc}", flush=True)
                continue
            sel_ids, total_avail, n_cached = stratified_select_outing_ids(
                summaries=summaries,
                cache_dir=outings_cache,
                max_per_season=max_per_range_season,
                seen_ids=seen_ids,
            )
            range_ids.extend(sel_ids)
            n_cached_tot += n_cached
            n_avail_tot += total_avail

        n_new = sum(
            1
            for did in range_ids
            if not ((outings_cache / f"{did}.json").exists() and (outings_cache / f"{did}.json").stat().st_size > 2)
        )
        print(
            f"  [{area_id:6d}] {range_name:<34}: {len(range_ids):4d}/{n_avail_tot:5d} "
            f"(cached={n_cached_tot:4d}, new_http={n_new:4d})",
            flush=True,
        )
        if not range_ids:
            continue
        detailed, failed = client.fetch_details_concurrent(
            endpoint="outings",
            document_ids=range_ids,
            cache_dir=outings_cache,
            max_workers=max_workers,
        )
        df_r = outings_to_dataframe(detailed, massif_key="unassigned")
        dfs.append(df_r)
        if failed:
            print(f"    ({len(failed)} failed details)", flush=True)

    df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    if df.empty:
        return df

    # Deduplicate by document_id and filter strictly to the 9 target winter windows
    df = df.drop_duplicates(subset=["document_id"], keep="first")
    date_str = df["date_start"].dt.strftime("%Y-%m-%d")
    win_mask = pd.Series(False, index=df.index)
    for _, d0, d1 in STUDY_WINTER_SEASONS:
        win_mask |= (date_str >= d0) & (date_str <= d1)
    df = df[win_mask].reset_index(drop=True)

    # Exact polygon assignment to one of the 36 official Météo-France BRA massifs
    print(f"\n=== [2/4] Assigning {len(df)} outings to exact official 36-massif EAWS polygons ===", flush=True)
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
    print(
        f"  Assigned {len(df)}/{n_before} outings across {df['massif'].nunique()}/36 official French BRA massifs "
        f"in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    print(df.groupby(["mountain", "massif"]).size().to_string(), flush=True)
    return df


def collect_targeted_bera(df_outings: pd.DataFrame, max_workers: int = 6) -> pd.DataFrame:
    t0 = time.perf_counter()
    # For every (massif, event_date), fetch BERA bulletins published on event_date - 1 (valid for event_date)
    # and event_date itself (morning updates/same-day validity).
    day_to_massifs: Dict[date, set[str]] = defaultdict(set)
    for m_key, dt in zip(df_outings["massif"], df_outings["date_start"]):
        if pd.isna(dt) or not m_key:
            continue
        d = dt.date()
        day_to_massifs[d - timedelta(days=1)].add(str(m_key))
        day_to_massifs[d].add(str(m_key))

    day_map = {d: sorted(ms) for d, ms in day_to_massifs.items()}
    total_pairs = sum(len(v) for v in day_map.values())
    print(
        f"\n=== [3/4] Targeted Météo-France BERA XML collection "
        f"({len(day_map)} days, {total_pairs} massif-day pairs, workers={max_workers}) ===",
        flush=True,
    )
    df_bera = fetch_bera_targeted(
        day_to_massifs=day_map,
        cache_dir=RAW_DIR / "bera",
        max_workers=max_workers,
        timeout=25.0,
    )
    valid_masks = pd.Series(False, index=df_bera.index)
    for _, d0, d1 in STUDY_WINTER_SEASONS:
        valid_masks |= (df_bera["valid_date"] >= d0) & (df_bera["valid_date"] <= d1)
    df_bera = df_bera[valid_masks].sort_values(["massif", "valid_date"]).reset_index(drop=True)
    out_path = PROCESSED_DIR / "bera_france_2016_2025.parquet"
    save_parquet(df_bera, out_path)
    print(
        f"  Saved {len(df_bera)} BERA records across {df_bera['massif'].nunique()} massifs "
        f"to {out_path} in {time.perf_counter()-t0:.1f}s (errors={df_bera.attrs.get('fetch_errors', 0)})",
        flush=True,
    )
    return df_bera


def load_cached_france_outings() -> pd.DataFrame:
    """Fast local load of all cached Camptocamp outing JSONs + exact 36-massif polygon assignment."""
    t0 = time.perf_counter()
    assigned_cache = PROCESSED_DIR / "c2c_outings_france_assigned.parquet"
    if assigned_cache.exists():
        df = pd.read_parquet(assigned_cache)
        print(f"Loaded pre-assigned {len(df)} outings across {df['massif'].nunique()} massifs from {assigned_cache.name} in {time.perf_counter()-t0:.2f}s", flush=True)
        return df

    outings_dir = RAW_DIR / "camptocamp" / "outings"
    files = sorted(outings_dir.glob("*.json"))
    print(f"=== [1/4] Parsing {len(files)} locally cached Camptocamp outing JSONs ===", flush=True)
    docs = []
    for p in files:
        try:
            if p.stat().st_size > 2:
                docs.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    df = outings_to_dataframe(docs, massif_key="unassigned")
    df = df.drop_duplicates(subset=["document_id"], keep="first")
    date_str = df["date_start"].dt.strftime("%Y-%m-%d")
    win_mask = pd.Series(False, index=df.index)
    for _, d0, d1 in STUDY_WINTER_SEASONS:
        win_mask |= (date_str >= d0) & (date_str <= d1)
    df = df[win_mask].reset_index(drop=True)

    print(f"=== [2/4] Assigning {len(df)} outings to exact official 36-massif EAWS polygons ===", flush=True)
    assigned = assign_massif_points(
        df["lon"].to_numpy(dtype=np.float64),
        df["lat"].to_numpy(dtype=np.float64),
        era="historical",
        max_fallback_km=15.0,
    )
    df["massif"] = assigned
    df = df[df["massif"].notna()].copy().reset_index(drop=True)
    df["mountain"] = df["massif"].map(lambda k: ALL_FRANCE_MASSIFS[k].mountain)
    save_parquet(df, assigned_cache)
    print(f"  Assigned & cached {len(df)} outings across {df['massif'].nunique()}/36 massifs in {time.perf_counter()-t0:.1f}s", flush=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-per-range-season", type=int, default=120)
    parser.add_argument("--c2c-workers", type=int, default=10)
    parser.add_argument("--bera-workers", type=int, default=6)
    parser.add_argument("--from-cache", action="store_true", help="Parse locally cached C2C JSONs directly (skips C2C HTTP).")
    args = parser.parse_args()

    t_all = time.perf_counter()
    if args.from_cache:
        df_outings = load_cached_france_outings()
    else:
        client = CamptocampClient(sleep_s=0.05)
        df_outings = collect_france_outings(
            client,
            max_per_range_season=args.max_per_range_season,
            max_workers=args.c2c_workers,
        )
    df_bera = collect_targeted_bera(df_outings, max_workers=args.bera_workers)

    print("\n=== [4/4] Enriching outings with 30m Copernicus DEM, horizons & BERA ===", flush=True)
    df_outings = enrich_terrain_and_horizons_local(df_outings)
    df_outings = attach_bera_features(df_outings, df_bera, date_col="date_start", elev_col="elevation_max")

    out_path = PROCESSED_DIR / "c2c_outings_france_2016_2025.parquet"
    save_parquet(df_outings, out_path)

    n_tot = len(df_outings)
    n_bera = int(df_outings["bera_matched"].sum())
    n_signs = int(df_outings["avalanche_signs"].notna().sum())
    n_strict = int(df_outings["avalanche_signs"].str.contains("accidental_avalanche|danger_sign", na=False).sum())
    n_no = int(df_outings["has_no_avalanche_sign"].fillna(False).sum())
    print("\n" + "=" * 80, flush=True)
    print(f"NATIONAL 9-WINTER x ALL-FRANCE DATASET COMPLETE in {time.perf_counter()-t_all:.1f}s", flush=True)
    print(f"  Outings total   : {n_tot} across {df_outings['massif'].nunique()} massifs ({df_outings['mountain'].nunique()} ranges)", flush=True)
    print(f"  BERA matched    : {n_bera}/{n_tot} ({100*n_bera/max(n_tot,1):.1f}%)", flush=True)
    print(f"  With aval_signs : {n_signs} (strict_pos={n_strict}, explicit_no={n_no})", flush=True)
    print(f"  Saved to        : {out_path}", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
