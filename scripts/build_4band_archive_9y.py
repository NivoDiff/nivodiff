#!/usr/bin/env python3
"""Build the 9-winter 4-band SAFRAN-lite SNOWPACK archive (1700 / 2100 / 2500 / 3000 m).

Reuses all 648 existing 2100 m & 2500 m runs directly from
``data/processed/snowpack_safran_lite_v5c_era5_oi_v2_9y/runs/`` (zero recomputation) and
executes only the 558 new runs:
  - 1700 m across all 36 French BRA massifs (324 runs)
  - 3000 m adaptively across the 26 massifs with ele_max >= 2850 m (234 runs)

Outputs to ``data/processed/snowpack_safran_lite_4bands_9y/``:
  - ``era5_nivose_daily_meteo_9y.parquet`` (134 massif x band daily series)
  - ``index.parquet`` & ``profiles_2016_2025.npz`` (all 1,206 runs packed)
  - ``summary.json``
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
import sys
import time
from typing import List, Tuple
import warnings

import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from nivodiff.data.massifs import ALL_FRANCE_MASSIFS
from nivodiff.data.safran_lite import SafranLiteOI
from nivodiff.data.snowpack_runner import (
    SimulationResult,
    SnowpackArchive,
    build_snowpack_archive,
    load_existing_snowpack_run,
    massif_elevations_m,
    summarize_archive,
)
from scripts.run_v5c_safran_lite import (
    ARCHIVE_NPZ_NAME,
    WINTER_WINDOWS,
    _compute_daily_meteo,
    _snowpack_season_worker,
)

PROC_DIR = ROOT / "data" / "processed"
V5C_DIR = PROC_DIR / "snowpack_safran_lite_v5c_era5_oi_v2_9y"
OUT_DIR = PROC_DIR / "snowpack_safran_lite_4bands_9y"


def _parse_one_run_for_csr(res: SimulationResult):
    import numpy as np
    from nivodiff.data.snowpack_io import parse_snowpack_pro
    from nivodiff.data.snowpack_runner import _parse_pro_timestamp_to_iso_date

    recs = []
    h_l, r_l, t_l, gs_l, gt_l, lwc_l = [], [], [], [], [], []
    seen = set()
    for aspect, pro_path in res.pro_files.items():
        for prof in parse_snowpack_pro(pro_path):
            date_str = _parse_pro_timestamp_to_iso_date(prof.timestamp)
            k = (aspect, date_str)
            if k in seen:
                continue
            seen.add(k)
            h = prof.thickness.astype(np.float32, copy=False)
            rho = prof.density.astype(np.float32, copy=False)
            temp = prof.temperature.astype(np.float32, copy=False)
            gs = prof.grain_size.astype(np.float32, copy=False)
            gt = prof.grain_type.astype(np.int8, copy=False)
            lwc = prof.lwc.astype(np.float32, copy=False)
            depth_m = float(np.sum(h))
            swe = float(np.sum(h * rho))
            pwl_mask = (gt == 3) | (gt == 4) | (gt == 5)
            recs.append(
                {
                    "massif": res.massif,
                    "elevation_m": int(res.elevation_m),
                    "aspect": aspect,
                    "date": date_str,
                    "timestamp": prof.timestamp or "",
                    "season": res.season,
                    "station_id": res.station_id,
                    "num_layers": int(prof.num_layers),
                    "snow_depth_m": depth_m,
                    "swe_kg_m2": swe,
                    "mean_density": swe / max(depth_m, 1e-6),
                    "max_density": float(np.max(rho)),
                    "min_temp_k": float(np.min(temp)),
                    "surface_temp_k": float(temp[0]),
                    "mean_lwc": float(np.sum(h * lwc) / max(depth_m, 1e-6)),
                    "has_pwl": bool(np.any(pwl_mask)),
                    "has_fc": bool(np.any(gt == 3)),
                    "has_dh": bool(np.any(gt == 4)),
                    "has_sh": bool(np.any(gt == 5)),
                    "has_mf": bool(np.any(gt == 6)),
                    "pwl_thickness_m": float(np.sum(h[pwl_mask])) if np.any(pwl_mask) else 0.0,
                    "pro_path": str(pro_path.resolve()),
                }
            )
            h_l.append(h)
            r_l.append(rho)
            t_l.append(temp)
            gs_l.append(gs)
            gt_l.append(gt)
            lwc_l.append(lwc)
    return recs, h_l, r_l, t_l, gs_l, gt_l, lwc_l


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-jobs", type=int, default=0, help="Stop after N new jobs (0 = all)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    f_dir = OUT_DIR / "forcings_hourly"
    runs_dir = OUT_DIR / "runs"
    f_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    v5c_f_dir = V5C_DIR / "forcings_hourly"
    v5c_runs_dir = V5C_DIR / "runs"
    meteo_pq = OUT_DIR / "era5_nivose_daily_meteo_9y.parquet"

    massifs = sorted(ALL_FRANCE_MASSIFS.keys())
    all_pairs = [(mk, el) for mk in massifs for el in massif_elevations_m(mk, include_low_band=True)]
    new_pairs = [
        (mk, el)
        for mk, el in all_pairs
        if not (f_dir / f"{mk}_{el}m.parquet").exists() and not (v5c_f_dir / f"{mk}_{el}m.parquet").exists()
    ]

    if new_pairs or not meteo_pq.exists():
        print(
            f"[4-band] Building {len(new_pairs)} new OI hourly forcings (total {len(all_pairs)} massif-bands)...",
            flush=True,
        )
        eng = SafranLiteOI.from_historical_cache() if new_pairs else None
        daily_parts: List[pd.DataFrame] = []
        # Reuse existing 2100/2500 daily meteo directly when available
        existing_daily_pq = V5C_DIR / "era5_nivose_daily_meteo_9y.parquet"
        existing_daily = pd.read_parquet(existing_daily_pq) if existing_daily_pq.exists() else None
        existing_keys = (
            set(zip(existing_daily["massif"].astype(str), existing_daily["sim_elev"].astype(int)))
            if existing_daily is not None
            else set()
        )
        if existing_daily is not None:
            daily_parts.append(existing_daily)

        for mk, el in all_pairs:
            src_fpq = v5c_f_dir / f"{mk}_{el}m.parquet"
            dst_fpq = f_dir / f"{mk}_{el}m.parquet"
            if dst_fpq.exists():
                if (mk, el) not in existing_keys:
                    daily_parts.append(_compute_daily_meteo(mk, el, pd.read_parquet(dst_fpq)))
            elif src_fpq.exists():
                if (mk, el) not in existing_keys:
                    daily_parts.append(_compute_daily_meteo(mk, el, pd.read_parquet(src_fpq)))
            else:
                assert eng is not None
                df_h = eng.build_massif_hourly(mk, int(el))
                df_h.to_parquet(dst_fpq, index=False)
                daily_parts.append(_compute_daily_meteo(mk, el, df_h))

        pd.concat(daily_parts, ignore_index=True).to_parquet(meteo_pq, index=False)
        print(f"[4-band] Forcings & daily meteo ready in {time.perf_counter()-t0:.1f}s.", flush=True)

    reused: List[SimulationResult] = []
    jobs: List[Tuple[str, int, str, str, str, str, str]] = []
    for mk, el in all_pairs:
        fpq = f_dir / f"{mk}_{el}m.parquet"
        if not fpq.exists():
            fpq = v5c_f_dir / f"{mk}_{el}m.parquet"
        fpq_str = str(fpq)
        for lbl, s0, s1 in WINTER_WINDOWS:
            ex = load_existing_snowpack_run(mk, int(el), lbl, search_roots=[runs_dir, v5c_runs_dir])
            if ex is not None:
                reused.append(ex)
            else:
                jobs.append((mk, int(el), lbl, s0, s1, fpq_str, str(runs_dir)))

    total_rem = len(jobs)
    partial = False
    if args.max_jobs > 0 and len(jobs) > args.max_jobs:
        jobs = jobs[: args.max_jobs]
        partial = True

    print(
        f"[4-band] Running {len(jobs)}/{total_rem} new SNOWPACK seasons "
        f"(reused={len(reused)}, target_total={len(reused)+total_rem}) on {args.workers} workers...",
        flush=True,
    )
    t_sim = time.perf_counter()
    new_res: List[SimulationResult] = []
    if jobs:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_snowpack_season_worker, j) for j in jobs]
            for idx, fut in enumerate(as_completed(futs), start=1):
                res = fut.result()
                new_res.append(res)
                if idx % 25 == 0 or idx == len(jobs):
                    el_s = time.perf_counter() - t_sim
                    rate = idx / max(el_s, 0.1)
                    eta = (len(jobs) - idx) / max(rate, 1e-4)
                    print(
                        f"  [SNOWPACK 4-band] {idx:3d}/{len(jobs)} ({res.massif} {res.elevation_m}m {res.season}) | "
                        f"elapsed={el_s:.0f}s | ETA={eta:.0f}s",
                        flush=True,
                    )

    if partial:
        print(f"[4-band] Partial batch finished ({len(jobs)} done, {total_rem - len(jobs)} left).", flush=True)
        return

    all_res = sorted(reused + new_res, key=lambda r: (r.massif, r.elevation_m, r.season))
    old_idx_pq = V5C_DIR / "index.parquet"
    old_npz_path = V5C_DIR / ARCHIVE_NPZ_NAME
    if old_idx_pq.exists() and old_npz_path.exists():
        import numpy as np
        from nivodiff.data.snowpack_io import parse_snowpack_pro
        from nivodiff.data.snowpack_runner import _parse_pro_timestamp_to_iso_date

        print(f"[4-band] Fast incremental CSR pack: reusing {old_npz_path.name} + parallel-parsing new 1700/3000m runs...", flush=True)
        t_pack = time.perf_counter()
        old_idx = pd.read_parquet(old_idx_pq)
        old_keys = set(zip(old_idx["massif"].astype(str), old_idx["elevation_m"].astype(int), old_idx["season"].astype(str)))
        to_parse = [r for r in all_res if (r.massif, int(r.elevation_m), r.season) not in old_keys]
        print(f"  Parsing {len(to_parse)} new runs on {args.workers} workers (reusing {len(old_idx):,} existing profiles)...", flush=True)

        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            parsed_parts = list(pool.map(_parse_one_run_for_csr, to_parse, chunksize=8))

        old_npz = np.load(old_npz_path)
        old_offsets = old_npz["offsets"].astype(np.int64)
        base_pid = int(old_offsets.shape[0] - 1)
        cursor = int(old_offsets[-1])

        new_recs = []
        new_offsets = []
        h_all = [old_npz["thickness"]]
        r_all = [old_npz["density"]]
        t_all = [old_npz["temperature"]]
        gs_all = [old_npz["grain_size"]]
        gt_all = [old_npz["grain_type"]]
        lwc_all = [old_npz["lwc"]]
        pid = base_pid
        for recs, h_l, r_l, t_l, gs_l, gt_l, lwc_l in parsed_parts:
            for rec, h, r, t, gs, gt, lwc in zip(recs, h_l, r_l, t_l, gs_l, gt_l, lwc_l):
                rec["profile_idx"] = pid
                pid += 1
                cursor += len(h)
                new_offsets.append(cursor)
                new_recs.append(rec)
            if h_l:
                h_all.extend(h_l)
                r_all.extend(r_l)
                t_all.extend(t_l)
                gs_all.extend(gs_l)
                gt_all.extend(gt_l)
                lwc_all.extend(lwc_l)

        npz_path = OUT_DIR / ARCHIVE_NPZ_NAME
        index_path = OUT_DIR / "index.parquet"
        all_offsets = np.concatenate([old_offsets, np.asarray(new_offsets, dtype=np.int64)])
        np.savez(
            npz_path,
            offsets=all_offsets,
            thickness=np.concatenate(h_all),
            density=np.concatenate(r_all),
            temperature=np.concatenate(t_all),
            grain_size=np.concatenate(gs_all),
            grain_type=np.concatenate(gt_all),
            lwc=np.concatenate(lwc_all),
        )
        new_idx_df = pd.DataFrame(new_recs)[old_idx.columns] if new_recs else old_idx.iloc[0:0]
        index_df = (
            pd.concat([old_idx, new_idx_df], ignore_index=True)
            .drop_duplicates(subset=["massif", "elevation_m", "aspect", "date"], keep="first")
            .sort_values(["massif", "elevation_m", "aspect", "date"], kind="mergesort")
            .reset_index(drop=True)
        )
        index_df.to_parquet(index_path, index=False)
        print(f"  Incremental CSR pack finished in {time.perf_counter()-t_pack:.1f}s!", flush=True)
    else:
        print(f"[4-band] Packing {len(all_res)} SNOWPACK runs into {out_dir}...", flush=True)
        index_df, _, npz_path = build_snowpack_archive(all_res, out_dir=OUT_DIR, npz_name=ARCHIVE_NPZ_NAME)

    arch = SnowpackArchive(OUT_DIR, npz_name=ARCHIVE_NPZ_NAME)
    stats = summarize_archive(arch)
    stats["elevations_by_massif"] = {mk: list(massif_elevations_m(mk, include_low_band=True)) for mk in massifs}
    stats["num_runs_total"] = len(all_res)
    (OUT_DIR / "summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(
        f"[4-band] DONE! Packed {len(index_df):,} daily profiles ({npz_path.stat().st_size/1e6:.1f} MB) "
        f"across {arch.index['massif'].nunique()} massifs in {time.perf_counter()-t0:.1f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
