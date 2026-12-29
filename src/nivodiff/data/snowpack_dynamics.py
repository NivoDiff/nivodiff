"""Strictly causal 24h-7d temporal snowpack dynamics extracted directly from SLF SNOWPACK `.pro` files.

Uses a single shared parser for both:
  1. Historical 9-winter training/CV (`snowpack_safran_lite_4bands_9y/runs/.../*.pro`), and
  2. Live daily production (`data/processed/live_snowpack_v5e/.../*.pro`).

This guarantees zero train/serve skew and captures physical slab-formation & stabilization
trajectories that static single-morning profiles miss:
  - Stability trajectory (`d_sk38_1d`, `d_sk38_3d`, `d_sn38_3d`, `d_rc_3d`, `sk38_max_3d`),
  - Slab loading, settlement, and sintering (`d_hs_1d`, `d_hs_3d`, `d_swe_3d`, `d_rho_top30_3d`, `days_since_load`),
  - Constructive metamorphism & wet transition (`tg_mean_7d`, `d_pwl_thick_7d`, `d_lwc_3d`).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

SNOWPACK_DYNAMICS_ALL_COLS: Tuple[str, ...] = (
    "sp_d_sk38_1d",
    "sp_d_sk38_3d",
    "sp_d_sn38_3d",
    "sp_d_rc_3d",
    "sp_sk38_max_3d",
    "sp_d_hs_1d",
    "sp_d_hs_3d",
    "sp_d_swe_3d",
    "sp_d_rho_top30_3d",
    "sp_days_since_load",
    "sp_tg_mean_7d",
    "sp_d_pwl_thick_7d",
    "sp_d_lwc_3d",
)

# High-signal 6-feature physical subset (loading age, 72h SWE/HS/Sn38/sintering, 7d temp gradient)
SNOWPACK_DYNAMICS_TOP6_COLS: Tuple[str, ...] = (
    "sp_days_since_load",
    "sp_d_swe_3d",
    "sp_d_hs_3d",
    "sp_d_sn38_3d",
    "sp_d_rho_top30_3d",
    "sp_tg_mean_7d",
)

# Pruned, strictly dimensionless/range-invariant 72h fracture-mechanics stability derivatives:
#   - sp_d_sn38_3d: 72h shift in -log(Sn38) (initiation destabilization / stabilization)
#   - sp_d_rc_3d:   72h shift in -log(rc_min) (critical crack propagation trajectory)
# Selected via 9-winter LOSO + 7-Region Spatial + Cross-Range ablation (maximizes unseen-winter
# and unseen-range transfer without regional snowpack depth leakage).
SNOWPACK_DYNAMICS_PROD_COLS: Tuple[str, ...] = (
    "sp_d_sn38_3d",
    "sp_d_rc_3d",
)

_ALL_COL_IDX: Dict[str, int] = {c: i for i, c in enumerate(SNOWPACK_DYNAMICS_ALL_COLS)}


def select_dynamics_cols(mat_13: np.ndarray, cols: Sequence[str]) -> np.ndarray:
    """Slice a `(..., 13)` dynamics array down to the exact requested column subset."""
    idxs = [_ALL_COL_IDX[c] for c in cols]
    return np.asarray(mat_13, dtype=np.float32)[..., idxs]

# Daily summary tuple indices:
#   0: sk38_risk (-log(Sk38)), 1: sn38_risk (-log(Sn38)), 2: rc_risk (-log(rc_min)),
#   3: hs_m, 4: swe_kgm2, 5: rho_top30, 6: tg_kpm, 7: pwl_thick_m, 8: mean_lwc
_DailySummary = Tuple[float, float, float, float, float, float, float, float, float]


def _neg_log(val: float) -> float:
    if not math.isfinite(val):
        return float("nan")
    return float(-math.log(max(1e-3, min(100.0, val))))


def _summarize_pro_block(
    h_raw: Optional[List[float]],
    rho_raw: Optional[List[float]],
    temp_raw: Optional[List[float]],
    lwc_raw: Optional[List[float]],
    gt_raw: Optional[List[float]],
    sn38: float,
    sk38: float,
    rc_min: float,
) -> _DailySummary:
    sk_r = _neg_log(sk38)
    sn_r = _neg_log(sn38)
    rc_r = _neg_log(rc_min)

    if not h_raw or not rho_raw:
        return (sk_r, sn_r, rc_r, 0.0, 0.0, float("nan"), 0.0, 0.0, 0.0)

    rho_arr = np.asarray(rho_raw, dtype=np.float64)
    n_elem = len(rho_arr)
    if n_elem == 0:
        return (sk_r, sn_r, rc_r, 0.0, 0.0, float("nan"), 0.0, 0.0, 0.0)

    h_arr = np.asarray(h_raw, dtype=np.float64)
    if len(h_arr) == n_elem + 1:
        h_cm = np.diff(h_arr)
    elif len(h_arr) >= n_elem:
        h_cm = np.diff(np.concatenate([[0.0], h_arr[:n_elem]]))
    else:
        return (sk_r, sn_r, rc_r, 0.0, 0.0, float("nan"), 0.0, 0.0, 0.0)

    valid = (h_cm > 0.0) & (rho_arr > 0.0)
    if not np.any(valid):
        return (sk_r, sn_r, rc_r, 0.0, 0.0, float("nan"), 0.0, 0.0, 0.0)

    # Reverse bottom-to-top -> top-to-bottom
    h_m = (h_cm[valid] * 1e-2)[::-1]
    rho = np.clip(rho_arr[valid][::-1], 30.0, 917.0)
    hs_m = float(np.sum(h_m))
    swe = float(np.sum(h_m * rho))

    # Top 30 cm weighted density (slab stiffness / sintering proxy)
    z_bot = np.cumsum(h_m)
    z_top = z_bot - h_m
    w30 = np.clip(np.minimum(z_bot, 0.30) - np.minimum(z_top, 0.30), 0.0, 0.30)
    w30_sum = float(np.sum(w30))
    rho_top30 = float(np.sum(w30 * rho) / w30_sum) if w30_sum > 1e-3 else float(rho[0])

    # Vertical bulk temperature gradient |T_bot - T_surf| / max(HS, 0.15) [K/m]
    tg_kpm = 0.0
    if temp_raw and len(temp_raw) >= n_elem:
        t_arr = np.asarray(temp_raw[:n_elem], dtype=np.float64)[valid]
        t_ok = t_arr[t_arr > -150.0]
        if len(t_ok) >= 2 and hs_m >= 0.05:
            tg_kpm = float(min(80.0, abs(float(t_ok[0]) - float(t_ok[-1])) / max(hs_m, 0.15)))

    # PWL thickness (Swiss primary digits 4=FC, 5=DH, 6=SH, 9=FCxr)
    pwl_thick = 0.0
    if gt_raw and len(gt_raw) >= n_elem:
        gt_arr = np.asarray(gt_raw[:n_elem], dtype=np.float64)[valid][::-1]
        prim = (np.abs(gt_arr).astype(np.int64) // 100)
        is_pwl = (prim == 4) | (prim == 5) | (prim == 6) | (prim == 9)
        pwl_thick = float(np.sum(h_m[is_pwl]))

    # Mean liquid water content (fraction 0..1)
    mean_lwc = 0.0
    if lwc_raw and len(lwc_raw) >= n_elem and hs_m > 1e-3:
        l_arr = np.clip(np.asarray(lwc_raw[:n_elem], dtype=np.float64)[valid][::-1], 0.0, 100.0) * 1e-2
        mean_lwc = float(np.sum(h_m * l_arr) / hs_m)

    return (sk_r, sn_r, rc_r, hs_m, swe, rho_top30, tg_kpm, pwl_thick, mean_lwc)


def parse_pro_daily_summaries(
    pro_path: Path | str,
    keep_dates: Optional[set[str]] = None,
) -> Dict[str, _DailySummary]:
    """Parse daily (preferring 06:00 UTC) summary tuples from a single SNOWPACK `.pro` file."""
    out: Dict[str, _DailySummary] = {}
    in_data = False
    cur_date: Optional[str] = None
    cur_is_06 = False
    has_block = False
    h_raw: Optional[List[float]] = None
    rho_raw: Optional[List[float]] = None
    temp_raw: Optional[List[float]] = None
    lwc_raw: Optional[List[float]] = None
    gt_raw: Optional[List[float]] = None
    sn38 = sk38 = rc_min = float("nan")

    def flush() -> None:
        if has_block and cur_date is not None:
            if cur_is_06 or cur_date not in out:
                out[cur_date] = _summarize_pro_block(h_raw, rho_raw, temp_raw, lwc_raw, gt_raw, sn38, sk38, rc_min)

    with open(pro_path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not in_data:
                if line.startswith("[DATA]"):
                    in_data = True
                continue
            if line.startswith("0500,"):
                flush()
                has_block = False
                h_raw = rho_raw = temp_raw = lwc_raw = gt_raw = None
                sn38 = sk38 = rc_min = float("nan")
                ts = line.split(",", 1)[1].strip()
                if len(ts) >= 16 and ts[2] == "." and ts[5] == ".":
                    ds = f"{ts[6:10]}-{ts[3:5]}-{ts[0:2]}"
                    if keep_dates is not None and ds not in keep_dates:
                        cur_date = None
                        continue
                    hh = ts[11:13]
                    cur_is_06 = (hh == "06")
                    if cur_is_06 or ds not in out:
                        cur_date = ds
                        has_block = True
                    else:
                        cur_date = None
                else:
                    cur_date = None
            elif has_block:
                code = line[:4]
                if code == "0501":
                    parts = line.strip().split(",")
                    if len(parts) >= 3:
                        try:
                            h_raw = [float(x) for x in parts[2:]]
                        except ValueError:
                            pass
                elif code == "0502":
                    parts = line.strip().split(",")
                    if len(parts) >= 3:
                        try:
                            rho_raw = [float(x) for x in parts[2:]]
                        except ValueError:
                            pass
                elif code == "0503":
                    parts = line.strip().split(",")
                    if len(parts) >= 3:
                        try:
                            temp_raw = [float(x) for x in parts[2:]]
                        except ValueError:
                            pass
                elif code == "0506":
                    parts = line.strip().split(",")
                    if len(parts) >= 3:
                        try:
                            lwc_raw = [float(x) for x in parts[2:]]
                        except ValueError:
                            pass
                elif code == "0513":
                    parts = line.strip().split(",")
                    if len(parts) >= 3:
                        try:
                            gt_raw = [float(x) for x in parts[2:]]
                        except ValueError:
                            pass
                elif code == "0530":
                    parts = line.strip().split(",")
                    if len(parts) >= 10:
                        try:
                            sn_v = float(parts[7])
                            sk_v = float(parts[9])
                            sn38 = sn_v if 0.0 < sn_v < 90.0 else float("nan")
                            sk38 = sk_v if 0.0 < sk_v < 90.0 else float("nan")
                        except ValueError:
                            pass
                elif code == "0606":
                    parts = line.strip().split(",")
                    if len(parts) > 3:
                        vals = []
                        for tok in parts[2:-1]:
                            if tok and not tok.startswith("-999"):
                                try:
                                    v = float(tok)
                                    if 0.01 < v < 10.0:
                                        vals.append(v)
                                except ValueError:
                                    pass
                        if vals:
                            rc_min = min(vals)
    flush()
    return out


def _safe_diff(cur: float, prev: float, clip_abs: Optional[float] = None) -> float:
    if not (math.isfinite(cur) and math.isfinite(prev)):
        return 0.0
    d = cur - prev
    if clip_abs is not None:
        d = max(-clip_abs, min(clip_abs, d))
    return float(d)


def compute_dynamics_for_date(daily: Dict[str, _DailySummary], target_date_iso: str) -> np.ndarray:
    """Compute strictly causal 13-feature temporal snowpack dynamics at `target_date_iso`."""
    if not daily or not target_date_iso or len(target_date_iso) < 10:
        return np.zeros(len(SNOWPACK_DYNAMICS_ALL_COLS), dtype=np.float32)

    try:
        d0 = date.fromisoformat(target_date_iso[:10])
    except ValueError:
        return np.zeros(len(SNOWPACK_DYNAMICS_ALL_COLS), dtype=np.float32)

    def _get(delta_days: int) -> Optional[_DailySummary]:
        ds = (d0 - timedelta(days=delta_days)).isoformat()
        if ds in daily:
            return daily[ds]
        # Tolerate 1-day missing gap in lookback (never look into future!)
        if delta_days > 0:
            ds_alt = (d0 - timedelta(days=delta_days + 1)).isoformat()
            if ds_alt in daily:
                return daily[ds_alt]
        return None

    s0 = daily.get(d0.isoformat())
    if s0 is None:
        # Fallback to latest date <= d0 within 2 days
        for lag in (1, 2):
            cand = daily.get((d0 - timedelta(days=lag)).isoformat())
            if cand is not None:
                s0 = cand
                d0 = d0 - timedelta(days=lag)
                break
    if s0 is None:
        return np.zeros(len(SNOWPACK_DYNAMICS_ALL_COLS), dtype=np.float32)

    s1 = _get(1)
    s3 = _get(3)
    s7 = _get(7)

    d_sk38_1d = _safe_diff(s0[0], s1[0], 4.0) if s1 else 0.0
    d_sk38_3d = _safe_diff(s0[0], s3[0], 4.0) if s3 else 0.0
    d_sn38_3d = _safe_diff(s0[1], s3[1], 4.0) if s3 else 0.0
    d_rc_3d = _safe_diff(s0[2], s3[2], 4.0) if s3 else 0.0

    sk_vals = [
        daily[(d0 - timedelta(days=k)).isoformat()][0]
        for k in range(4)
        if (d0 - timedelta(days=k)).isoformat() in daily
        and math.isfinite(daily[(d0 - timedelta(days=k)).isoformat()][0])
    ]
    sk38_max_3d = float(max(sk_vals)) if sk_vals else (float(s0[0]) if math.isfinite(s0[0]) else 0.0)

    d_hs_1d = _safe_diff(s0[3], s1[3], 1.5) if s1 else 0.0
    d_hs_3d = _safe_diff(s0[3], s3[3], 2.5) if s3 else 0.0
    if s3 is not None:
        d_swe_3d = float(max(-1.0, min(3.0, (s0[4] - s3[4]) / max(s3[4], 50.0))))
    else:
        d_swe_3d = 0.0
    d_rho_top30_3d = _safe_diff(s0[5], s3[5], 250.0) if s3 else 0.0

    # Days since last significant snowfall/loading event (24h dSWE >= 10 kg/m^2, capped at 15 days)
    days_since_load = 15.0
    for k in range(15):
        da = (d0 - timedelta(days=k)).isoformat()
        db = (d0 - timedelta(days=k + 1)).isoformat()
        if da in daily and db in daily:
            if (daily[da][4] - daily[db][4]) >= 10.0:
                days_since_load = float(k)
                break

    tg_vals = [
        daily[(d0 - timedelta(days=k)).isoformat()][6]
        for k in range(7)
        if (d0 - timedelta(days=k)).isoformat() in daily
    ]
    tg_mean_7d = float(sum(tg_vals) / len(tg_vals)) if tg_vals else float(s0[6])
    d_pwl_thick_7d = _safe_diff(s0[7], s7[7], 1.0) if s7 else 0.0
    d_lwc_3d = _safe_diff(s0[8], s3[8], 0.15) if s3 else 0.0

    return np.array(
        [
            d_sk38_1d,
            d_sk38_3d,
            d_sn38_3d,
            d_rc_3d,
            sk38_max_3d,
            d_hs_1d,
            d_hs_3d,
            d_swe_3d,
            d_rho_top30_3d,
            days_since_load,
            tg_mean_7d,
            d_pwl_thick_7d,
            d_lwc_3d,
        ],
        dtype=np.float32,
    )


def _worker_parse_for_dates(task: Tuple[str, set[str]]) -> Dict[Tuple[str, str], np.ndarray]:
    pro_path, target_dates = task
    keep: set[str] = set()
    for ds in target_dates:
        try:
            d0 = date.fromisoformat(ds[:10])
        except ValueError:
            continue
        for k in range(18):
            keep.add((d0 - timedelta(days=k)).isoformat())
    daily = parse_pro_daily_summaries(pro_path, keep_dates=keep)
    return {(pro_path, ds): compute_dynamics_for_date(daily, ds) for ds in target_dates}


def extract_snowpack_dynamics_matrix(
    row_paths: Iterable[Optional[str]],
    dates_iso: Iterable[str],
    max_workers: int = 4,
) -> np.ndarray:
    """Return `(N, 13)` float32 strictly causal temporal snowpack dynamics matrix."""
    from concurrent.futures import ProcessPoolExecutor

    paths_list = list(row_paths)
    dates_list = [str(d)[:10] for d in dates_iso]
    by_file: Dict[str, set[str]] = {}
    for pp, ds in zip(paths_list, dates_list):
        if pp:
            by_file.setdefault(pp, set()).add(ds)

    merged: Dict[Tuple[str, str], np.ndarray] = {}
    if by_file:
        items = list(by_file.items())
        if len(items) >= 16 and max_workers > 1:
            with ProcessPoolExecutor(max_workers=max_workers) as ex:
                for res in ex.map(_worker_parse_for_dates, items, chunksize=16):
                    merged.update(res)
        else:
            for item in items:
                merged.update(_worker_parse_for_dates(item))

    mat = np.zeros((len(paths_list), len(SNOWPACK_DYNAMICS_ALL_COLS)), dtype=np.float32)
    for i, (pp, ds) in enumerate(zip(paths_list, dates_list)):
        if pp and (pp, ds) in merged:
            mat[i] = merged[(pp, ds)]
    return mat


def load_latest_live_dynamics(
    live_snowpack_dir: Path,
    massif_key: str,
    elevations: Tuple[int, ...] = (2100, 2500, 3000),
    max_date: Optional[str] = None,
) -> Dict[Tuple[int, str], np.ndarray]:
    """Load latest 13-feature causal temporal dynamics (optionally capped at ``max_date``)."""
    out: Dict[Tuple[int, str], np.ndarray] = {}
    for elev in elevations:
        matches = sorted(live_snowpack_dir.glob(f"{massif_key}_{elev}m_*_live"))
        if not matches:
            continue
        out_dir = matches[-1] / "output"
        for idx_s, asp4 in ((1, "N"), (2, "E"), (3, "S"), (4, "W")):
            pro_files: List[Path] = sorted(out_dir.glob(f"*{elev}{idx_s}_*.pro"))
            if not pro_files:
                pro_files = sorted(out_dir.glob(f"*_{idx_s}.pro"))
            if not pro_files:
                continue
            daily = parse_pro_daily_summaries(pro_files[0])
            if not daily:
                continue
            if max_date is not None:
                cands = [k for k in daily.keys() if k <= max_date]
                if not cands:
                    continue
                target_ds = max(cands)
            else:
                target_ds = max(daily.keys())
            out[(elev, asp4)] = compute_dynamics_for_date(daily, target_ds)
    return out
