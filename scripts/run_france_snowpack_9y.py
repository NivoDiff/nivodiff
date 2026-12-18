#!/usr/bin/env python3
"""Fetch uniform 9-winter hourly NASA POWER (MERRA-2 + CERES) meteorological forcing
and run SLF SNOWPACK 3.7.0 across ALL 36 official French BRA massifs (2016-2025).

Design for scientific rigor & reproducibility:
  - Uses a single uniform, open-access hourly reanalysis (NASA POWER MERRA-2 + CERES)
    for all 36 French massifs (23 Alps, 11 Pyrenees/Andorra, 2 Corsica) across all
    9 winters (2016-2017 through 2024-2025, Oct 1 – May 15).
  - Applies physically standard elevation downscaling from the MERRA-2 model surface
    elevation z_src to target elevations (2100 m and 2500 m):
      * Temperature: -6.0 °C/km moist-adiabatic lapse rate
      * Surface pressure: barometric scaling P * exp(-dz / 8000)
      * Precipitation: alpine orographic lift factor 1 + 0.35 * max(0, dz / 1000)
      * Wind speed: slight summit exposure boost 1 + 0.15 * max(0, dz / 1000)
  - Stores downscaled hourly JSON in Open-Meteo compatible format under
    ``data/raw/meteo_france_9y/`` so downstream daily feature extractors work identically.
  - Runs SLF SNOWPACK 3.7.0 (5 virtual slopes: FLAT, N, E, S, W at 38°) in parallel
    and packs daily 06:00 UTC profiles into ``data/processed/snowpack_france_9y/``.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import time
from typing import Dict, List, Tuple

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from nivodiff.data.massifs import ALL_FRANCE_MASSIFS
from nivodiff.data.snowpack_runner import (
    DEFAULT_ELEVATIONS_M,
    DEFAULT_REPO_ROOT,
    STUDY_WINTERS_9Y,
    SimulationResult,
    SnowpackArchive,
    build_snowpack_archive,
    load_existing_snowpack_run,
    open_meteo_to_dataframe,
    run_snowpack_season,
    summarize_archive,
)

NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/hourly/point"
NASA_PARAMS = "T2M,RH2M,PRECTOTCORR,WS10M,WD10M,ALLSKY_SFC_SW_DWN,CLOUD_AMT,PS"
METEO_FRANCE_DIR = DEFAULT_REPO_ROOT / "data" / "raw" / "meteo_france_9y"
RAW_NASA_DIR = DEFAULT_REPO_ROOT / "data" / "raw" / "nasa_power_9y"
OUT_SP_DIR = DEFAULT_REPO_ROOT / "data" / "processed" / "snowpack_france_9y"
ARCHIVE_NPZ_NAME = "profiles_2016_2025.npz"

# Winter simulation windows: Oct 1 -> May 15 (covers full Dec 1 – Apr 30 study + spinup)
WINTER_WINDOWS: List[Tuple[str, str, str]] = [
    (lbl, s0, f"{s1[:4]}-05-15") for lbl, s0, s1 in STUDY_WINTERS_9Y
]


def _make_session() -> requests.Session:
    sess = requests.Session()
    sess.headers.update({"User-Agent": "nivodiff-open-research/0.2"})
    retry = Retry(
        total=5,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    sess.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=12))
    return sess


def fetch_nasa_power_winter(
    sess: requests.Session,
    massif_key: str,
    season_label: str,
    start_date: str,
    end_date: str,
) -> Path:
    """Download & cache one massif x one winter (Oct 1 – May 15) from NASA POWER Hourly API."""
    RAW_NASA_DIR.mkdir(parents=True, exist_ok=True)
    dest = RAW_NASA_DIR / f"{massif_key}_{season_label}.json"
    if dest.exists() and dest.stat().st_size > 10_000:
        return dest

    cfg = ALL_FRANCE_MASSIFS[massif_key]
    # Fetch starting 1 day early (Sep 30) for clean 24h spinup
    y0 = int(start_date[:4])
    d_start = f"{y0}0930"
    d_end = end_date.replace("-", "")

    resp = sess.get(
        NASA_POWER_URL,
        params={
            "parameters": NASA_PARAMS,
            "community": "RE",
            "longitude": round(cfg.lon_center, 5),
            "latitude": round(cfg.lat_center, 5),
            "start": d_start,
            "end": d_end,
            "format": "JSON",
            "time-standard": "UTC",
        },
        timeout=60,
    )
    resp.raise_for_status()
    js = resp.json()
    if "properties" not in js or "parameter" not in js["properties"]:
        raise RuntimeError(f"Unexpected NASA POWER payload for {massif_key} {season_label}")
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(js), encoding="utf-8")
    tmp.replace(dest)
    return dest


def build_downscaled_meteo_json(
    massif_key: str,
    elevations: List[int],
) -> None:
    """Combine 9 winter NASA POWER caches into elevation-downscaled Open-Meteo compatible JSONs."""
    METEO_FRANCE_DIR.mkdir(parents=True, exist_ok=True)

    # Check if already built
    targets = {
        e: METEO_FRANCE_DIR / f"{massif_key}_{e}m_2016-09-30_2025-05-15.json"
        for e in elevations
    }
    if all(p.exists() and p.stat().st_size > 100_000 for p in targets.values()):
        return

    times: List[str] = []
    t2m: List[float] = []
    rh2m: List[float] = []
    precip: List[float] = []
    ws10: List[float] = []
    wd10: List[float] = []
    sw: List[float] = []
    cloud: List[float] = []
    ps_kpa: List[float] = []
    z_src = 1200.0
    seen_ts: set[str] = set()

    for season_label, _, _ in WINTER_WINDOWS:
        p = RAW_NASA_DIR / f"{massif_key}_{season_label}.json"
        js = json.loads(p.read_text(encoding="utf-8"))
        z_src = float(js["geometry"]["coordinates"][2])
        par = js["properties"]["parameter"]
        keys = sorted(par["T2M"].keys())
        for k in keys:
            # Format YYYYMMDDHH -> YYYY-MM-DDTHH:00
            iso = f"{k[0:4]}-{k[4:6]}-{k[6:8]}T{k[8:10]}:00"
            if iso in seen_ts:
                continue
            seen_ts.add(iso)

            def _clean(name: str, default: float) -> float:
                v = float(par[name].get(k, -999.0))
                return default if (not math.isfinite(v) or v <= -900.0) else v

            times.append(iso)
            t2m.append(_clean("T2M", 0.0))
            rh2m.append(max(5.0, min(100.0, _clean("RH2M", 70.0))))
            precip.append(max(0.0, _clean("PRECTOTCORR", 0.0)))
            ws10.append(max(0.1, _clean("WS10M", 2.0)))
            wd10.append(_clean("WD10M", 270.0) % 360.0)
            sw.append(max(0.0, _clean("ALLSKY_SFC_SW_DWN", 0.0)))
            cloud.append(max(0.0, min(100.0, _clean("CLOUD_AMT", 50.0))))
            ps_kpa.append(max(50.0, _clean("PS", 85.0)))

    t2m_a = np.asarray(t2m, dtype=np.float64)
    pr_a = np.asarray(precip, dtype=np.float64)
    ws_a = np.asarray(ws10, dtype=np.float64)
    ps_a = np.asarray(ps_kpa, dtype=np.float64)

    cfg = ALL_FRANCE_MASSIFS[massif_key]
    for elev in elevations:
        dz = float(elev) - z_src
        t_el = np.round(t2m_a - 0.0060 * dz, 2)
        pr_fac = 1.0 + 0.35 * max(0.0, dz / 1000.0)
        pr_el = np.round(pr_a * pr_fac, 3)
        ws_fac = 1.0 + 0.15 * max(0.0, dz / 1000.0)
        ws_el = np.round(ws_a * ws_fac, 2)
        ps_hpa_el = np.round(ps_a * 10.0 * math.exp(-dz / 8000.0), 1)

        payload = {
            "latitude": cfg.lat_center,
            "longitude": cfg.lon_center,
            "elevation": float(elev),
            "source": "nasa_power_merra2_ceres",
            "source_elevation_m": round(z_src, 1),
            "hourly": {
                "time": times,
                "temperature_2m": t_el.tolist(),
                "relative_humidity_2m": [round(v, 1) for v in rh2m],
                "precipitation": pr_el.tolist(),
                "wind_speed_10m": ws_el.tolist(),
                "wind_direction_10m": [round(v, 1) for v in wd10],
                "shortwave_radiation": [round(v, 1) for v in sw],
                "cloud_cover": [round(v, 1) for v in cloud],
                "surface_pressure": ps_hpa_el.tolist(),
            },
        }
        tmp = targets[elev].with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(targets[elev])


def _worker_run_season(args: Tuple[str, int, str, str, str, str, str, str]) -> SimulationResult:
    massif_key, elevation_m, season_label, s_start, s_end, meteo_dir, work_root, stability = args
    p = Path(meteo_dir) / f"{massif_key}_{elevation_m}m_2016-09-30_2025-05-15.json"
    payload = json.loads(p.read_text(encoding="utf-8"))
    meteo_df = open_meteo_to_dataframe(payload)
    return run_snowpack_season(
        massif_key=massif_key,
        elevation_m=elevation_m,
        season_label=season_label,
        start_date=s_start,
        end_date=s_end,
        meteo_df=meteo_df,
        work_root=Path(work_root),
        atmospheric_stability=stability,
        calculation_step_length=30.0,
        height_new_elem=0.03,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--massifs", nargs="+", default=sorted(ALL_FRANCE_MASSIFS.keys()))
    parser.add_argument("--elevations", nargs="+", type=int, default=list(DEFAULT_ELEVATIONS_M))
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    parser.add_argument("--http-workers", type=int, default=6)
    parser.add_argument("--stability", type=str, default="MO_MICHLMAYR")
    parser.add_argument("--out-dir", type=Path, default=OUT_SP_DIR)
    parser.add_argument("--skip-pack", action="store_true", help="Run simulations without final archive packing.")
    args = parser.parse_args()

    t_all = time.perf_counter()
    print(
        f"[1/3] Fetching uniform NASA POWER hourly forcing for {len(args.massifs)} French massifs "
        f"x {len(WINTER_WINDOWS)} winters ({len(args.massifs)*len(WINTER_WINDOWS)} calls, workers={args.http_workers})...",
        flush=True,
    )
    tasks_http = [
        (mk, lbl, s0, s1)
        for mk in args.massifs
        for lbl, s0, s1 in WINTER_WINDOWS
    ]
    sess = _make_session()
    done_http = 0
    with ThreadPoolExecutor(max_workers=args.http_workers) as ex:
        futs = {ex.submit(fetch_nasa_power_winter, sess, mk, lbl, s0, s1): (mk, lbl) for mk, lbl, s0, s1 in tasks_http}
        for fut in as_completed(futs):
            fut.result()
            done_http += 1
            if done_http % 50 == 0 or done_http == len(tasks_http):
                print(f"  [NASA POWER] {done_http}/{len(tasks_http)} massif-winters cached ({time.perf_counter()-t_all:.1f}s)", flush=True)

    for mk in args.massifs:
        build_downscaled_meteo_json(mk, args.elevations)
    print(f"  Downscaled hourly JSONs ready for {len(args.massifs)} massifs x {len(args.elevations)} elevations in {time.perf_counter()-t_all:.1f}s", flush=True)

    work_root = args.out_dir / "runs"
    reused: List[SimulationResult] = []
    jobs: List[Tuple[str, int, str, str, str, str, str, str]] = []
    for mk in args.massifs:
        for elev in args.elevations:
            for lbl, s0, s1 in WINTER_WINDOWS:
                existing = load_existing_snowpack_run(
                    massif_key=mk,
                    elevation_m=int(elev),
                    season_label=lbl,
                    search_roots=[work_root],
                )
                if existing is not None:
                    reused.append(existing)
                else:
                    jobs.append((mk, int(elev), lbl, s0, s1, str(METEO_FRANCE_DIR), str(work_root), args.stability))

    print(
        f"\n[2/3] Launching {len(jobs)} SLF SNOWPACK 3.7.0 runs (reused={len(reused)}, total={len(reused)+len(jobs)}) "
        f"with {args.workers} parallel workers...",
        flush=True,
    )
    t_sim = time.perf_counter()
    new_res: List[SimulationResult] = []
    if jobs:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_worker_run_season, j) for j in jobs]
            for idx, fut in enumerate(as_completed(futs), start=1):
                res = fut.result()
                new_res.append(res)
                if idx % 20 == 0 or idx == len(jobs):
                    el = time.perf_counter() - t_sim
                    rate = idx / max(el, 0.1)
                    eta = (len(jobs) - idx) / max(rate, 1e-4)
                    print(
                        f"  [SNOWPACK] {idx:3d}/{len(jobs)} ({res.massif} {res.elevation_m}m {res.season}) | "
                        f"elapsed={el:.0f}s | ETA={eta:.0f}s",
                        flush=True,
                    )

    if args.skip_pack:
        print(f"Batch complete ({len(new_res)} new, {len(reused)} reused) in {time.perf_counter()-t_all:.1f}s (skip-pack).", flush=True)
        return

    results = sorted(reused + new_res, key=lambda r: (r.massif, r.elevation_m, r.season))
    print(f"\n[3/3] Packing {len(results)} station-winters ({len(results)*5} .pro files) into {args.out_dir}...", flush=True)
    t_pack = time.perf_counter()
    index_df, index_path, npz_path = build_snowpack_archive(results, out_dir=args.out_dir, npz_name=ARCHIVE_NPZ_NAME)
    archive = SnowpackArchive(args.out_dir)
    stats = summarize_archive(archive)
    stats["num_runs_total"] = len(results)
    stats["sim_wall_time_s"] = round(time.perf_counter() - t_sim, 2)
    stats["pack_time_s"] = round(time.perf_counter() - t_pack, 2)
    stats["total_wall_time_s"] = round(time.perf_counter() - t_all, 2)
    (args.out_dir / "summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(
        f"DONE! Packed {len(index_df)} daily profiles ({npz_path.stat().st_size/1e6:.1f} MB) across "
        f"{archive.index['massif'].nunique()} French massifs in {stats['total_wall_time_s']:.1f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
