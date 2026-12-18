#!/usr/bin/env python3
"""Run multi-winter SLF SNOWPACK 3.7.0 simulations for the 3 Alpine pilot massifs.

Simulates Belledonne, Aravis, and Mont-Blanc at 2100 m and 2500 m across 4 Alpine
winters (2021-10-01 to 2025-05-31) with 5 virtual slopes per station (FLAT, N, E, S, W),
and packs all daily 06:00 UTC profiles into `data/processed/snowpack/index.parquet` and
`data/processed/snowpack/profiles_2021_2025.npz`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple

from nivodiff.data.massifs import PILOT_MASSIFS
from nivodiff.data.snowpack_runner import (
    DEFAULT_ELEVATIONS_M,
    DEFAULT_REPO_ROOT,
    DEFAULT_WINTERS,
    SimulationResult,
    SnowpackArchive,
    build_snowpack_archive,
    fetch_open_meteo_hourly,
    open_meteo_to_dataframe,
    run_snowpack_season,
    summarize_archive,
)

# Fetch starting 1 day before 2021-10-01 so winter 2021-2022 also has a 24h pre-start buffer
FETCH_START_DATE = "2021-09-30"
FETCH_END_DATE = "2025-05-31"


def _worker_run_season(
    args: Tuple[str, int, str, str, str, str, str, str],
) -> SimulationResult:
    """ProcessPool worker executing one (massif, elevation, season) SNOWPACK run."""
    (
        massif_key,
        elevation_m,
        season_label,
        start_date,
        end_date,
        meteo_cache_dir,
        work_root,
        stability,
    ) = args
    payload = fetch_open_meteo_hourly(
        massif=massif_key,
        elevation_m=elevation_m,
        start_date=FETCH_START_DATE,
        end_date=FETCH_END_DATE,
        cache_dir=Path(meteo_cache_dir),
        force_refresh=False,
    )
    meteo_df = open_meteo_to_dataframe(payload)
    return run_snowpack_season(
        massif_key=massif_key,
        elevation_m=elevation_m,
        season_label=season_label,
        start_date=start_date,
        end_date=end_date,
        meteo_df=meteo_df,
        work_root=Path(work_root),
        atmospheric_stability=stability,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--massifs",
        nargs="+",
        default=sorted(PILOT_MASSIFS.keys()),
        help="Pilot massif keys to simulate (default: aravis belledonne mont_blanc).",
    )
    parser.add_argument(
        "--elevations",
        nargs="+",
        type=int,
        default=list(DEFAULT_ELEVATIONS_M),
        help="Target elevation bands in meters (default: 2100 2500).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="Number of parallel SNOWPACK worker processes.",
    )
    parser.add_argument(
        "--stability",
        type=str,
        default="MO_MICHLMAYR",
        help="SNOWPACK ATMOSPHERIC_STABILITY scheme (default: MO_MICHLMAYR).",
    )
    parser.add_argument(
        "--meteo-cache-dir",
        type=Path,
        default=DEFAULT_REPO_ROOT / "data" / "raw" / "meteo",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_REPO_ROOT / "data" / "processed" / "snowpack",
    )
    parser.add_argument(
        "--force-refresh-meteo",
        action="store_true",
        help="Re-download Open-Meteo JSON files even if cached.",
    )
    args = parser.parse_args()

    t_global = time.perf_counter()
    print(
        f"[1/3] Fetching/caching Open-Meteo hourly forcing ({FETCH_START_DATE}..{FETCH_END_DATE}) "
        f"for {len(args.massifs)} massifs x {len(args.elevations)} elevations..."
    )
    for m_key in args.massifs:
        for elev in args.elevations:
            t0 = time.perf_counter()
            payload = fetch_open_meteo_hourly(
                massif=m_key,
                elevation_m=elev,
                start_date=FETCH_START_DATE,
                end_date=FETCH_END_DATE,
                cache_dir=args.meteo_cache_dir,
                force_refresh=args.force_refresh_meteo,
            )
            n_hrs = len(payload["hourly"]["time"])
            print(
                f"  - {m_key:11s} {elev}m: {n_hrs} hourly steps "
                f"(elev_used={payload.get('elevation')}m) [{time.perf_counter() - t0:.2f}s]"
            )
            # Polite small delay when hitting remote API uncached
            if time.perf_counter() - t0 > 0.5:
                time.sleep(0.3)

    work_root = args.out_dir / "runs"
    jobs: List[Tuple[str, int, str, str, str, str, str, str]] = []
    for m_key in args.massifs:
        for elev in args.elevations:
            for season_label, s_start, s_end in DEFAULT_WINTERS:
                jobs.append(
                    (
                        m_key,
                        int(elev),
                        season_label,
                        s_start,
                        s_end,
                        str(args.meteo_cache_dir),
                        str(work_root),
                        args.stability,
                    )
                )

    print(
        f"\n[2/3] Launching {len(jobs)} SLF SNOWPACK 3.7.0 simulations "
        f"(5 slopes each = {len(args.massifs) * len(args.elevations) * 5} station-slopes) "
        f"with {args.workers} parallel workers..."
    )
    results: List[SimulationResult] = []
    warnings_count = 0

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        future_to_job = {pool.submit(_worker_run_season, job): job for job in jobs}
        for idx, fut in enumerate(as_completed(future_to_job), start=1):
            job = future_to_job[fut]
            res = fut.result()
            results.append(res)
            if res.stderr.strip():
                warnings_count += 1
            print(
                f"  [{idx:2d}/{len(jobs)}] {res.massif:11s} {res.elevation_m}m "
                f"{res.season} done in {res.duration_s:5.1f}s "
                f"(slopes={len(res.pro_files)}, stderr_bytes={len(res.stderr)})"
            )

    # Sort deterministically before archiving
    results.sort(key=lambda r: (r.massif, r.elevation_m, r.season))

    print("\n[3/3] Packing .pro files into CSR .npz + index.parquet...")
    t_pack = time.perf_counter()
    index_df, index_path, npz_path = build_snowpack_archive(results, out_dir=args.out_dir)
    print(
        f"  Saved {len(index_df)} daily profiles to:\n"
        f"    - {index_path} ({index_path.stat().st_size / 1e6:.2f} MB)\n"
        f"    - {npz_path} ({npz_path.stat().st_size / 1e6:.2f} MB)\n"
        f"  Packing completed in {time.perf_counter() - t_pack:.2f}s"
    )

    # Verify fast random-access loader & compute summary stats
    t_load = time.perf_counter()
    archive = SnowpackArchive(archive_dir=args.out_dir)
    load_ms = (time.perf_counter() - t_load) * 1e3

    sample_row = archive.index.iloc[len(archive.index) // 2]
    t_q = time.perf_counter()
    sample_prof = archive.get_profile(
        sample_row["massif"],
        int(sample_row["elevation_m"]),
        sample_row["aspect"],
        sample_row["date"],
    )
    query_us = (time.perf_counter() - t_q) * 1e6
    assert sample_prof is not None and sample_prof.num_layers == int(sample_row["num_layers"])

    stats = summarize_archive(archive)
    stats["warnings_count"] = warnings_count
    stats["total_wall_time_s"] = round(time.perf_counter() - t_global, 2)
    stats["archive_load_ms"] = round(load_ms, 2)
    stats["single_profile_lookup_us"] = round(query_us, 2)

    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print("\n=== SNOWPACK 2021-2025 Archive Sanity Summary ===")
    print(f"Station-slopes simulated : {stats['num_station_slopes']}")
    print(f"Daily snow profiles      : {stats['num_profiles']} (total layers: {stats['total_layers']})")
    print(f"Mean layers / profile    : {stats['mean_layers_per_profile']:.1f}")
    print(f"Snow depth (median/max)  : {stats['median_snow_depth_m']:.2f} m / {stats['max_snow_depth_m']:.2f} m")
    p05, p50, p95 = stats["density_p05_p50_p95"]
    print(f"Density (p05/p50/p95)    : {p05:.0f} / {p50:.0f} / {p95:.0f} kg/m^3")
    print(
        f"Profiles with PWL        : {stats['pct_profiles_with_pwl']:.1f}% "
        f"(FC={stats['pct_profiles_with_fc']:.1f}%, "
        f"DH={stats['pct_profiles_with_dh']:.1f}%, "
        f"SH={stats['pct_profiles_with_sh']:.1f}%)"
    )
    print(f"Grain thickness share %  : {stats['grain_thickness_share_pct']}")
    print(f"Archive load / lookup    : {load_ms:.1f} ms / {query_us:.1f} us")
    print(f"Total wall time          : {stats['total_wall_time_s']:.1f} s")
    print(f"Summary JSON saved to    : {summary_path}")


if __name__ == "__main__":
    main()
