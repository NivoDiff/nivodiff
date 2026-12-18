#!/usr/bin/env python3
"""Run 9-winter SLF SNOWPACK 3.7.0 simulations across all 6 French study massifs.

Simulates Aravis, Belledonne, Haute-Bigorre (Pyrénées), Mont-Blanc, Oisans, and Vanoise
at 2100 m and 2500 m across 9 full winters (2016-2017 through 2024-2025, Oct 1 – May 31)
with 5 virtual slopes per station (FLAT, N, E, S, W at 38°), reusing already-completed
2021-2025 pilot runs when available, and packs all daily 06:00 UTC profiles into
`data/processed/snowpack_9y/index.parquet` and `data/processed/snowpack_9y/profiles_2016_2025.npz`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple

from nivodiff.data.massifs import STUDY_MASSIFS
from nivodiff.data.snowpack_runner import (
    DEFAULT_ELEVATIONS_M,
    DEFAULT_REPO_ROOT,
    OPEN_METEO_HOURLY_VARS,
    STUDY_WINTERS_9Y,
    SimulationResult,
    SnowpackArchive,
    build_snowpack_archive,
    fetch_open_meteo_hourly,
    load_existing_snowpack_run,
    open_meteo_to_dataframe,
    run_snowpack_season,
    summarize_archive,
)

# Fetch starting 1 day before 2016-10-01 so winter 2016-2017 also has a 24h pre-start buffer
FETCH_START_DATE = "2016-09-30"
FETCH_END_DATE = "2025-05-31"
ARCHIVE_NPZ_NAME = "profiles_2016_2025.npz"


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
        timeout=120,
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


def _verify_archive_coverage(
    archive: SnowpackArchive,
    massifs: List[str],
    seasons: List[str],
) -> None:
    """Verify archive loads cleanly and returns profiles across all massifs and winters."""
    idx = archive.index
    found_massifs = sorted(idx["massif"].unique().tolist())
    found_seasons = sorted(idx["season"].unique().tolist())
    missing_massifs = sorted(set(massifs) - set(found_massifs))
    missing_seasons = sorted(set(seasons) - set(found_seasons))
    if missing_massifs or missing_seasons:
        raise AssertionError(
            f"Archive coverage incomplete: missing_massifs={missing_massifs}, "
            f"missing_seasons={missing_seasons}"
        )

    # Probe mid-winter profiles across Alps and Pyrenees for every season
    for m_key in massifs:
        m_df = idx[idx["massif"] == m_key]
        m_seasons = sorted(m_df["season"].unique().tolist())
        if len(m_seasons) != len(seasons):
            raise AssertionError(
                f"Massif '{m_key}' only has {len(m_seasons)}/{len(seasons)} seasons: {m_seasons}"
            )
        # Fetch one sample profile per season for this massif
        for season in seasons:
            s_df = m_df[m_df["season"] == season]
            row = s_df.iloc[len(s_df) // 2]
            prof = archive.get_profile(
                row["massif"],
                int(row["elevation_m"]),
                row["aspect"],
                row["date"],
            )
            if prof is None or prof.num_layers != int(row["num_layers"]):
                raise AssertionError(
                    f"Failed profile lookup for ({row['massif']}, {row['elevation_m']}, "
                    f"{row['aspect']}, {row['date']})"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--massifs",
        nargs="+",
        default=sorted(STUDY_MASSIFS.keys()),
        help="Study massif keys to simulate (default: all 6 STUDY_MASSIFS).",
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
        default=os.cpu_count() or 4,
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
        default=DEFAULT_REPO_ROOT / "data" / "raw" / "meteo_9y",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_REPO_ROOT / "data" / "processed" / "snowpack_9y",
    )
    parser.add_argument(
        "--reuse-runs-dir",
        type=Path,
        default=DEFAULT_REPO_ROOT / "data" / "processed" / "snowpack" / "runs",
        help="Existing 4-winter runs directory to reuse completed .pro outputs from.",
    )
    parser.add_argument(
        "--no-reuse",
        action="store_true",
        help="Force fresh SNOWPACK execution even if existing .pro outputs are found.",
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
        f"for {len(args.massifs)} massifs x {len(args.elevations)} elevations -> {args.meteo_cache_dir}",
        flush=True,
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
                timeout=120,
            )
            hourly = payload["hourly"]
            missing_vars = [v for v in OPEN_METEO_HOURLY_VARS if v not in hourly]
            if missing_vars:
                raise RuntimeError(
                    f"Missing required Open-Meteo hourly variables for {m_key} {elev}m: {missing_vars}"
                )
            n_hrs = len(hourly["time"])
            dt = time.perf_counter() - t0
            print(
                f"  - {m_key:14s} {elev}m: {n_hrs} hourly steps, "
                f"vars={len(OPEN_METEO_HOURLY_VARS)}/8 "
                f"(elev_used={payload.get('elevation')}m) [{dt:.2f}s]",
                flush=True,
            )
            # Polite delay when hitting remote API uncached to avoid rate limits
            if dt > 0.5:
                time.sleep(1.0)

    work_root = args.out_dir / "runs"
    search_roots: List[Path] = [work_root]
    if args.reuse_runs_dir and args.reuse_runs_dir.is_dir():
        search_roots.append(args.reuse_runs_dir)

    reused_results: List[SimulationResult] = []
    jobs: List[Tuple[str, int, str, str, str, str, str, str]] = []
    for m_key in args.massifs:
        for elev in args.elevations:
            for season_label, s_start, s_end in STUDY_WINTERS_9Y:
                existing = (
                    None
                    if args.no_reuse
                    else load_existing_snowpack_run(
                        massif_key=m_key,
                        elevation_m=int(elev),
                        season_label=season_label,
                        search_roots=search_roots,
                    )
                )
                if existing is not None:
                    reused_results.append(existing)
                else:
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

    total_runs = len(reused_results) + len(jobs)
    print(
        f"\n[2/3] Station-winters total: {total_runs} "
        f"(reused={len(reused_results)}, new={len(jobs)}) | "
        f"Launching {len(jobs)} SLF SNOWPACK 3.7.0 simulations with {args.workers} parallel workers...",
        flush=True,
    )

    new_results: List[SimulationResult] = []
    warnings_count = 0
    t_sim = time.perf_counter()

    if jobs:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            future_to_job = {pool.submit(_worker_run_season, job): job for job in jobs}
            for idx, fut in enumerate(as_completed(future_to_job), start=1):
                res = fut.result()
                new_results.append(res)
                if res.stderr.strip():
                    warnings_count += 1
                elapsed = time.perf_counter() - t_sim
                print(
                    f"  [{idx:3d}/{len(jobs)}] {res.massif:14s} {res.elevation_m}m "
                    f"{res.season} done in {res.duration_s:5.1f}s "
                    f"(slopes={len(res.pro_files)}, stderr_bytes={len(res.stderr)}, "
                    f"elapsed={elapsed:6.1f}s)",
                    flush=True,
                )

    sim_wall_time_s = time.perf_counter() - t_sim
    results = reused_results + new_results
    results.sort(key=lambda r: (r.massif, r.elevation_m, r.season))

    print(
        f"\n[3/3] Packing {len(results)} station-winters ({len(results) * 5} .pro files) "
        f"into {args.out_dir} ({ARCHIVE_NPZ_NAME} + index.parquet)...",
        flush=True,
    )
    t_pack = time.perf_counter()
    index_df, index_path, npz_path = build_snowpack_archive(
        results,
        out_dir=args.out_dir,
        npz_name=ARCHIVE_NPZ_NAME,
    )
    pack_time_s = time.perf_counter() - t_pack
    print(
        f"  Saved {len(index_df)} daily profiles to:\n"
        f"    - {index_path} ({index_path.stat().st_size / 1e6:.2f} MB)\n"
        f"    - {npz_path} ({npz_path.stat().st_size / 1e6:.2f} MB)\n"
        f"  Packing completed in {pack_time_s:.2f}s",
        flush=True,
    )

    # Verify SnowpackArchive(Path('data/processed/snowpack_9y')) loads cleanly without npz_name
    t_load = time.perf_counter()
    archive = SnowpackArchive(args.out_dir)
    load_ms = (time.perf_counter() - t_load) * 1e3

    season_labels = [s[0] for s in STUDY_WINTERS_9Y]
    _verify_archive_coverage(archive, list(args.massifs), season_labels)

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
    stats["archive_npz"] = npz_path.name
    stats["num_runs_total"] = total_runs
    stats["num_runs_reused"] = len(reused_results)
    stats["num_runs_new"] = len(new_results)
    stats["sim_wall_time_s"] = round(sim_wall_time_s, 2)
    stats["pack_time_s"] = round(pack_time_s, 2)
    stats["warnings_count"] = warnings_count
    stats["total_wall_time_s"] = round(time.perf_counter() - t_global, 2)
    stats["archive_load_ms"] = round(load_ms, 2)
    stats["single_profile_lookup_us"] = round(query_us, 2)

    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print("\n=== SNOWPACK 2016-2025 (9-Winter x 6-Massif) Archive Sanity Summary ===")
    print(f"Runs (reused / new / tot): {len(reused_results)} / {len(new_results)} / {total_runs}")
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
    print("\nPer-massif physical sanity stats:")
    for m_key, m_stats in stats["by_massif"].items():
        print(
            f"  - {m_key:14s}: profiles={m_stats['num_profiles']:5d}, "
            f"seasons={m_stats['num_seasons']}, "
            f"depth_med={m_stats['median_snow_depth_m']:.2f}m, "
            f"depth_max={m_stats['max_snow_depth_m']:.2f}m, "
            f"PWL={m_stats['pct_profiles_with_pwl']:.1f}% "
            f"(FC={m_stats['pct_profiles_with_fc']:.1f}%, DH={m_stats['pct_profiles_with_dh']:.1f}%)"
        )
    print(f"\nArchive load / lookup    : {load_ms:.1f} ms / {query_us:.1f} us")
    print(f"Total wall time          : {stats['total_wall_time_s']:.1f} s")
    print(f"Summary JSON saved to    : {summary_path}")


if __name__ == "__main__":
    main()
