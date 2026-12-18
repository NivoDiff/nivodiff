"""Collect and align the 4-winter French avalanche & ski-touring pilot dataset.

Covers winters 2021-2022, 2022-2023, 2023-2024, and 2024-2025 (Dec 1 – Apr 30)
for the 3 pilot massifs: Belledonne, Aravis, and Mont-Blanc.

Outputs under ``data/processed/``:
  - ``bera_pilot_2021_2025.parquet``: Daily Météo-France BERA bulletins.
  - ``c2c_outings_detailed_2021_2025.parquet``: Full-detail Camptocamp ski-touring
    outings enriched with IGN RGE ALTI DEM terrain derivatives and aligned BERA features.
  - ``c2c_serac_pilot.parquet``: Full-detail Camptocamp SERAC incident reports
    enriched with IGN RGE ALTI DEM terrain derivatives and aligned BERA features.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

from nivodiff.data.bera import (
    WINTER_SEASONS,
    danger_at_from_row,
    fetch_bera_archive,
    iter_winter_dates,
)
from nivodiff.data.camptocamp import (
    CamptocampClient,
    outings_to_dataframe,
    save_parquet,
    xreports_to_dataframe,
)
from nivodiff.data.massifs import PILOT_MASSIFS
from nivodiff.data.terrain import enrich_dataframe_with_terrain

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"


def attach_bera_features(
    df_events: pd.DataFrame,
    df_bera: pd.DataFrame,
    date_col: str,
    elev_col: str,
) -> pd.DataFrame:
    """Join daily BERA bulletins on (massif, event_date == valid_date) and compute site danger."""
    out = df_events.copy()
    if out.empty or df_bera.empty:
        for col in (
            "bera_matched",
            "bera_risque_maxi",
            "bera_danger_at_site",
            "bera_in_critical_aspect",
            "bera_sat_1",
            "bera_sat_2",
            "bera_sat_1_label",
        ):
            out[col] = None
        return out

    # Build fast (massif, valid_date) -> Series lookup
    bera_lookup: Dict[Tuple[str, str], pd.Series] = {}
    for _, brow in df_bera.iterrows():
        key = (str(brow["massif"]), str(brow["valid_date"]))
        bera_lookup[key] = brow

    matched_list: List[bool] = []
    rmax_list: List[Optional[int]] = []
    dsite_list: List[Optional[int]] = []
    crit_list: List[Optional[bool]] = []
    sat1_list: List[Optional[int]] = []
    sat2_list: List[Optional[int]] = []
    sat1_lbl_list: List[Optional[str]] = []

    for _, row in out.iterrows():
        dt = row.get(date_col)
        date_str = dt.strftime("%Y-%m-%d") if pd.notna(dt) else None
        brow = bera_lookup.get((str(row["massif"]), date_str)) if date_str else None
        if brow is None:
            matched_list.append(False)
            rmax_list.append(None)
            dsite_list.append(None)
            crit_list.append(None)
            sat1_list.append(None)
            sat2_list.append(None)
            sat1_lbl_list.append(None)
            continue

        elev = row.get(elev_col)
        if pd.isna(elev):
            elev = row.get("dem_elevation_m")
        aspect = row.get("primary_orientation")
        if not aspect or pd.isna(aspect):
            aspect = row.get("dem_aspect_8")

        danger_site, in_crit = danger_at_from_row(brow, elevation_m=elev, aspect=aspect)
        matched_list.append(True)
        rmax_list.append(int(brow["risque_maxi"]) if pd.notna(brow["risque_maxi"]) else None)
        dsite_list.append(danger_site)
        crit_list.append(in_crit)
        sat1_list.append(int(brow["sat_1"]) if pd.notna(brow["sat_1"]) else None)
        sat2_list.append(int(brow["sat_2"]) if pd.notna(brow["sat_2"]) else None)
        sat1_lbl_list.append(brow["sat_1_label"] if pd.notna(brow["sat_1_label"]) else None)

    out["bera_matched"] = matched_list
    out["bera_risque_maxi"] = pd.Series(rmax_list, index=out.index, dtype="Int64")
    out["bera_danger_at_site"] = pd.Series(dsite_list, index=out.index, dtype="Int64")
    out["bera_in_critical_aspect"] = crit_list
    out["bera_sat_1"] = pd.Series(sat1_list, index=out.index, dtype="Int64")
    out["bera_sat_2"] = pd.Series(sat2_list, index=out.index, dtype="Int64")
    out["bera_sat_1_label"] = sat1_lbl_list
    return out


def collect_bera(max_workers: int = 8) -> pd.DataFrame:
    t0 = time.time()
    dates = iter_winter_dates(WINTER_SEASONS, include_prev_day=True)
    massif_names = [m.name for m in PILOT_MASSIFS.values()]
    print(f"=== [A] Collecting Météo-France BERA XML archive ({len(dates)} days x {len(massif_names)} massifs) ===", flush=True)
    df_bera = fetch_bera_archive(
        dates=dates,
        cache_dir=RAW_DIR / "bera",
        massif_names=massif_names,
        max_workers=max_workers,
    )
    # Keep bulletins whose valid_date falls within the 4 target winter windows
    valid_masks = pd.Series(False, index=df_bera.index)
    for _, d0, d1 in WINTER_SEASONS:
        valid_masks |= (df_bera["valid_date"] >= d0) & (df_bera["valid_date"] <= d1)
    df_bera = df_bera[valid_masks].sort_values(["massif", "valid_date"]).reset_index(drop=True)

    out_path = PROCESSED_DIR / "bera_pilot_2021_2025.parquet"
    save_parquet(df_bera, out_path)
    print(
        f"  Saved {len(df_bera)} daily BERA records to {out_path} in {time.time() - t0:.1f}s "
        f"(fetch_errors={df_bera.attrs.get('fetch_errors', 0)})",
        flush=True,
    )
    return df_bera


def collect_serac(client: CamptocampClient, max_workers: int = 6) -> pd.DataFrame:
    t0 = time.time()
    print("\n=== [B1] Collecting ALL Camptocamp SERAC xreports (act=skitouring) ===", flush=True)
    dfs: List[pd.DataFrame] = []
    seen_ids: set[int] = set()
    for key, m in PILOT_MASSIFS.items():
        summaries = client.fetch_xreports(area_id=m.c2c_area_id, activity="skitouring", max_docs=500)
        ids = [int(d["document_id"]) for d in summaries if int(d["document_id"]) not in seen_ids]
        seen_ids.update(ids)
        detailed, failed = client.fetch_details_concurrent(
            endpoint="xreports",
            document_ids=ids,
            cache_dir=RAW_DIR / "camptocamp" / "xreports",
            max_workers=max_workers,
        )
        df_m = xreports_to_dataframe(detailed, massif_key=key)
        dfs.append(df_m)
        print(
            f"  {m.name:<12}: {len(summaries):3d} summaries -> {len(df_m):3d} detailed "
            f"(failed={len(failed)}, avalanches={int(df_m['is_avalanche'].sum()) if not df_m.empty else 0})",
            flush=True,
        )
    df_serac = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    print(f"  Total unique SERAC xreports: {len(df_serac)} in {time.time() - t0:.1f}s", flush=True)
    return df_serac


def collect_outings(
    client: CamptocampClient,
    max_workers: int = 6,
    max_per_massif_season: Optional[int] = None,
) -> pd.DataFrame:
    t0 = time.time()
    print("\n=== [B2] Collecting Camptocamp ski-touring outings (4 winters, full details) ===", flush=True)
    dfs: List[pd.DataFrame] = []
    seen_ids: set[int] = set()

    for key, m in PILOT_MASSIFS.items():
        massif_ids: List[int] = []
        season_counts: Dict[str, int] = {}
        for season_lbl, d0, d1 in WINTER_SEASONS:
            cap = max_per_massif_season if max_per_massif_season is not None else 2000
            summaries = client.fetch_outings(
                area_id=m.c2c_area_id,
                date_min=d0,
                date_max=d1,
                activity="skitouring",
                max_docs=cap,
                page_size=100,
            )
            new_ids = []
            for d in summaries:
                did = int(d["document_id"])
                if did not in seen_ids:
                    seen_ids.add(did)
                    new_ids.append(did)
            massif_ids.extend(new_ids)
            season_counts[season_lbl] = len(new_ids)

        print(
            f"  {m.name:<12}: fetching {len(massif_ids)} outing details {season_counts} ...",
            flush=True,
        )
        detailed, failed = client.fetch_details_concurrent(
            endpoint="outings",
            document_ids=massif_ids,
            cache_dir=RAW_DIR / "camptocamp" / "outings",
            max_workers=max_workers,
        )
        df_m = outings_to_dataframe(detailed, massif_key=key)
        dfs.append(df_m)
        print(
            f"  {m.name:<12}: {len(df_m)} detailed outings parsed (failed={len(failed)})",
            flush=True,
        )

    df_outings = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    if not df_outings.empty:
        # Ensure strict season filter (Dec 1 – Apr 30 across 4 winters)
        date_str = df_outings["date_start"].dt.strftime("%Y-%m-%d")
        mask = pd.Series(False, index=df_outings.index)
        for _, d0, d1 in WINTER_SEASONS:
            mask |= (date_str >= d0) & (date_str <= d1)
        df_outings = df_outings[mask].sort_values(["massif", "date_start", "document_id"]).reset_index(drop=True)
    print(f"  Total unique detailed outings: {len(df_outings)} in {time.time() - t0:.1f}s", flush=True)
    return df_outings


def print_verification_report(
    df_bera: pd.DataFrame,
    df_outings: pd.DataFrame,
    df_serac: pd.DataFrame,
) -> None:
    print("\n" + "=" * 78)
    print("DATASET VERIFICATION & QUALITY SUMMARY")
    print("=" * 78)

    print("\n1. BERA Bulletins (bera_pilot_2021_2025.parquet)")
    print(f"   Total rows: {len(df_bera)}")
    print(pd.crosstab(df_bera["season"], df_bera["massif"], margins=True))
    print(f"   Non-null risque_maxi: {df_bera['risque_maxi'].notna().sum()}/{len(df_bera)} ({100*df_bera['risque_maxi'].notna().mean():.1f}%)")
    print(f"   Non-null sat_1      : {df_bera['sat_1'].notna().sum()}/{len(df_bera)} ({100*df_bera['sat_1'].notna().mean():.1f}%)")

    print("\n2. Camptocamp Detailed Outings (c2c_outings_detailed_2021_2025.parquet)")
    print(f"   Total rows: {len(df_outings)}")
    print(pd.crosstab(df_outings["season"], df_outings["massif"], margins=True))

    sign_counter: Counter[str] = Counter()
    for val in df_outings["avalanche_signs"].dropna():
        for tok in str(val).split(","):
            if tok:
                sign_counter[tok] += 1

    n_total = len(df_outings)
    n_reported = int(df_outings["avalanche_signs_reported"].sum())
    n_acc = int(df_outings["has_accidental_avalanche"].sum())
    n_instab = int(df_outings["has_instability_sign"].sum())
    n_no = int(df_outings["has_no_avalanche_sign"].sum())
    n_unrep = n_total - n_reported
    print("\n   Outing Avalanche Sign Labels:")
    print(f"     has_accidental_avalanche : {n_acc:4d} ({100*n_acc/max(n_total,1):.2f}%)")
    print(f"     has_instability_sign     : {n_instab:4d} ({100*n_instab/max(n_total,1):.2f}%)")
    print(f"     has_no_avalanche_sign    : {n_no:4d} ({100*n_no/max(n_total,1):.2f}%)")
    print(f"     unreported (null signs)  : {n_unrep:4d} ({100*n_unrep/max(n_total,1):.2f}%)")
    print(f"     individual sign counts   : {dict(sign_counter.most_common())}")
    print(f"     route orientations avail : {df_outings['orientations'].notna().sum()}/{n_total} ({100*df_outings['orientations'].notna().mean():.1f}%)")

    bera_cov = int(df_outings["bera_matched"].sum())
    dem_cov = int(df_outings["dem_elevation_m"].notna().sum())
    ign_cov = int((df_outings["dem_source"] == "ign_rge_alti").sum())
    om_cov = int((df_outings["dem_source"] == "open_meteo").sum())
    print("\n   Outing Enrichment Coverage:")
    print(f"     BERA valid_date match    : {bera_cov}/{n_total} ({100*bera_cov/max(n_total,1):.1f}%)")
    print(f"     DEM total coverage       : {dem_cov}/{n_total} ({100*dem_cov/max(n_total,1):.1f}%) [IGN={ign_cov}, Open-Meteo={om_cov}]")
    print(
        f"     DEM slope median/IQR     : {df_outings['dem_slope_deg'].median():.1f}° "
        f"({df_outings['dem_slope_deg'].quantile(0.25):.1f}°–{df_outings['dem_slope_deg'].quantile(0.75):.1f}°)"
    )

    print("\n3. Camptocamp SERAC Reports (c2c_serac_pilot.parquet)")
    print(f"   Total rows: {len(df_serac)} | is_avalanche={int(df_serac['is_avalanche'].sum())} | non-avalanche={int((~df_serac['is_avalanche']).sum())}")
    print(pd.crosstab(df_serac["massif"], df_serac["is_avalanche"], margins=True))
    in_4w = df_serac["season"].isin([s[0] for s in WINTER_SEASONS])
    print(f"   SERAC in 2021-2025 4 winters: {int(in_4w.sum())} (avalanches={int((in_4w & df_serac['is_avalanche']).sum())})")
    print(f"   SERAC BERA match (all years): {int(df_serac['bera_matched'].sum())}/{len(df_serac)}")
    print(f"   SERAC BERA match (2021-2025): {int((in_4w & df_serac['bera_matched']).sum())}/{int(in_4w.sum())}")
    s_dem = int(df_serac["dem_elevation_m"].notna().sum())
    s_ign = int((df_serac["dem_source"] == "ign_rge_alti").sum())
    s_om = int((df_serac["dem_source"] == "open_meteo").sum())
    print(f"   SERAC DEM coverage          : {s_dem}/{len(df_serac)} ({100*s_dem/max(len(df_serac),1):.1f}%) [IGN={s_ign}, Open-Meteo={s_om}]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect 4-winter French avalanche pilot dataset.")
    parser.add_argument("--bera-workers", type=int, default=8)
    parser.add_argument("--c2c-workers", type=int, default=6)
    parser.add_argument("--c2c-sleep", type=float, default=0.05)
    parser.add_argument("--max-outings-per-massif-season", type=int, default=None)
    args = parser.parse_args()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    dem_cache = RAW_DIR / "terrain" / "ign_dem_cache.json"

    # A. BERA XML archive
    df_bera = collect_bera(max_workers=args.bera_workers)

    # B. Camptocamp SERAC + Outings (full details)
    client = CamptocampClient(timeout=25.0, sleep_s=args.c2c_sleep)
    df_serac = collect_serac(client, max_workers=args.c2c_workers)
    df_outings = collect_outings(
        client,
        max_workers=args.c2c_workers,
        max_per_massif_season=args.max_outings_per_massif_season,
    )

    # C. IGN RGE ALTI DEM Terrain Enrichment
    t0 = time.time()
    print("\n=== [C] Enriching outings & SERAC with IGN RGE ALTI 5-point stencil DEM features ===", flush=True)
    df_outings = enrich_dataframe_with_terrain(
        df_outings,
        lon_col="lon",
        lat_col="lat",
        step_m=30.0,
        cache_path=dem_cache,
        ign_batch_points=20,
        sleep_s=0.05,
    )
    df_serac = enrich_dataframe_with_terrain(
        df_serac,
        lon_col="lon",
        lat_col="lat",
        step_m=30.0,
        cache_path=dem_cache,
        ign_batch_points=20,
        sleep_s=0.05,
    )
    print(f"  DEM enrichment finished in {time.time() - t0:.1f}s", flush=True)

    # D. Align daily BERA to outings and SERAC events
    df_outings = attach_bera_features(df_outings, df_bera, date_col="date_start", elev_col="elevation_max")
    df_serac = attach_bera_features(df_serac, df_bera, date_col="date", elev_col="elevation")

    outings_path = PROCESSED_DIR / "c2c_outings_detailed_2021_2025.parquet"
    serac_path = PROCESSED_DIR / "c2c_serac_pilot.parquet"
    save_parquet(df_outings, outings_path)
    save_parquet(df_serac, serac_path)
    print(f"\nSaved {outings_path} ({len(df_outings)} rows)")
    print(f"Saved {serac_path} ({len(df_serac)} rows)")

    print_verification_report(df_bera, df_outings, df_serac)


if __name__ == "__main__":
    main()
