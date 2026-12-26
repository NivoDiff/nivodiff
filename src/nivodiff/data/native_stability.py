"""Leak-free extraction of native SLF SNOWPACK stability indices from `.pro` files.

Extracts 5 physics-based stability metrics from each SNOWPACK profile block:
  - ``Sn38``: natural stability index (section ``0530``, col 7)
  - ``Sk38``: skier stability index (section ``0530``, col 9)
  - ``Sdef``: deformation stability index (section ``0530``, col 5)
  - ``SSI_min``: minimum structural stability index across layers (section ``0604``)
  - ``rc_min``: minimum critical cut length [m] across layers (section ``0606``)

Values are returned as ``-log(clip(val, 1e-3, 100.0))`` (higher = more unstable)
in fixed column order ``[Sn38, Sk38, Sdef, SSI_min, rc_min]`` as ``float32``.
Missing or out-of-range entries are kept as ``NaN`` (never globally imputed) so
tree models such as ``HistGradientBoostingClassifier`` handle them natively
without train/test leakage.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

NATIVE_STABILITY_COLS: Tuple[str, ...] = (
    "SNOWPACK_Sn38",
    "SNOWPACK_Sk38",
    "SNOWPACK_Sdef",
    "SNOWPACK_SSI_min",
    "SNOWPACK_rc_min",
)


def _to_neg_log(val: float) -> float:
    if not np.isfinite(val):
        return float("nan")
    return float(-np.log(max(1e-3, min(100.0, val))))


def _parse_block_line(
    line: str,
    sdef: float,
    sn38: float,
    sk38: float,
    ssi_min: float,
    rc_min: float,
) -> Tuple[float, float, float, float, float]:
    if line.startswith("0530,"):
        parts = line.strip().split(",")
        if len(parts) >= 10:
            try:
                sdef_v = float(parts[5])
                sn_v = float(parts[7])
                sk_v = float(parts[9])
                sdef = sdef_v if 0.0 < sdef_v < 90.0 else float("nan")
                sn38 = sn_v if 0.0 < sn_v < 90.0 else float("nan")
                sk38 = sk_v if 0.0 < sk_v < 90.0 else float("nan")
            except ValueError:
                pass
    elif line.startswith("0604,"):
        parts = line.strip().split(",")
        if len(parts) > 3:
            vals = []
            for tok in parts[2:-1]:
                if tok and not tok.startswith("-999"):
                    try:
                        v = float(tok)
                        if 0.0 < v < 90.0:
                            vals.append(v)
                    except ValueError:
                        pass
            if vals:
                ssi_min = min(vals)
    elif line.startswith("0606,"):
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
    return sdef, sn38, sk38, ssi_min, rc_min


def _pack_risk(sn38: float, sk38: float, sdef: float, ssi_min: float, rc_min: float) -> Tuple[float, ...]:
    return (
        _to_neg_log(sn38),
        _to_neg_log(sk38),
        _to_neg_log(sdef),
        _to_neg_log(ssi_min),
        _to_neg_log(rc_min),
    )


def _parse_pro_dates_worker(task: Tuple[str, set[str]]) -> Dict[Tuple[str, str], Tuple[float, ...]]:
    pro_path, target_dates = task
    out: Dict[Tuple[str, str], Tuple[float, ...]] = {}
    in_data = False
    cur_date: Optional[str] = None
    keep = False
    sdef = sn38 = sk38 = ssi_min = rc_min = float("nan")

    def flush() -> None:
        if keep and cur_date is not None:
            out[(pro_path, cur_date)] = _pack_risk(sn38, sk38, sdef, ssi_min, rc_min)

    with open(pro_path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not in_data:
                if line.startswith("[DATA]"):
                    in_data = True
                continue
            if line.startswith("0500,"):
                flush()
                sdef = sn38 = sk38 = ssi_min = rc_min = float("nan")
                ts = line.split(",", 1)[1].strip()
                # Format: DD.MM.YYYY HH:MM:SS
                if len(ts) >= 16 and ts[2] == "." and ts[5] == ".":
                    ds = f"{ts[6:10]}-{ts[3:5]}-{ts[0:2]}"
                    hh = ts[11:13]
                    if ds in target_dates and (hh == "06" or (pro_path, ds) not in out):
                        cur_date = ds
                        keep = True
                    else:
                        keep = False
                else:
                    keep = False
            elif keep:
                sdef, sn38, sk38, ssi_min, rc_min = _parse_block_line(line, sdef, sn38, sk38, ssi_min, rc_min)
    flush()
    return out


def extract_native_stability_matrix(
    row_paths: Iterable[Optional[str]],
    dates_iso: Iterable[str],
    max_workers: int = 8,
) -> np.ndarray:
    """Return ``(N, 5)`` float32 risk matrix with NaN for missing entries."""
    paths_list = list(row_paths)
    dates_list = list(dates_iso)
    by_file: Dict[str, set[str]] = {}
    for pp, ds in zip(paths_list, dates_list):
        if pp:
            by_file.setdefault(pp, set()).add(ds)

    merged: Dict[Tuple[str, str], Tuple[float, ...]] = {}
    if by_file:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            for res in ex.map(_parse_pro_dates_worker, list(by_file.items())):
                merged.update(res)

    mat = np.full((len(paths_list), 5), np.nan, dtype=np.float32)
    for i, (pp, ds) in enumerate(zip(paths_list, dates_list)):
        if pp and (pp, ds) in merged:
            mat[i] = merged[(pp, ds)]
    return mat


def _pro_0500_ymd(line: str) -> str:
    ts = line.split(",", 1)[1].strip()
    if len(ts) >= 10 and ts[2] == "." and ts[5] == ".":
        return f"{ts[6:10]}-{ts[3:5]}-{ts[0:2]}"
    return ts[:10]


def parse_latest_pro_stability(pro_path: Path, max_date: Optional[str] = None) -> np.ndarray:
    """Return the latest block's ``(5,)`` float32 native stability risk vector (optionally ``<= max_date``)."""
    in_data = False
    has_block = False
    sdef = sn38 = sk38 = ssi_min = rc_min = float("nan")
    with open(pro_path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not in_data:
                if line.startswith("[DATA]"):
                    in_data = True
                continue
            if line.startswith("0500,"):
                if max_date is not None and _pro_0500_ymd(line) > max_date:
                    break
                has_block = True
                sdef = sn38 = sk38 = ssi_min = rc_min = float("nan")
            elif has_block:
                sdef, sn38, sk38, ssi_min, rc_min = _parse_block_line(line, sdef, sn38, sk38, ssi_min, rc_min)
    if not has_block:
        return np.full(5, np.nan, dtype=np.float32)
    return np.asarray(_pack_risk(sn38, sk38, sdef, ssi_min, rc_min), dtype=np.float32)


def load_latest_live_stability(
    live_snowpack_dir: Path,
    massif_key: str,
    elevations: Tuple[int, ...] = (2100, 2500, 3000),
    max_date: Optional[str] = None,
) -> Dict[Tuple[int, str], np.ndarray]:
    """Load latest native stability vectors matching ``_load_latest_live_profiles`` keys."""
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
            out[(elev, asp4)] = parse_latest_pro_stability(pro_files[0], max_date=max_date)
    return out


SURFACE_KINEMATICS_COLS: Tuple[str, ...] = (
    "SNOWPACK_visc_top40",
    "SNOWPACK_Pk_m",
)


def compute_ski_penetration_from_profile(prof) -> float:
    """Compute Schweizer et al. (2006) ski penetration depth P_k = 34.6 / rho_30 [m] from a SnowProfile."""
    if prof is None or len(prof.thickness) == 0:
        return float("nan")
    h = np.maximum(np.asarray(prof.thickness, dtype=np.float64), 1e-3)
    rho = np.asarray(prof.density, dtype=np.float64)
    z_bot = np.cumsum(h)
    z_top = z_bot - h
    w30 = np.clip(np.minimum(z_bot, 0.30) - np.minimum(z_top, 0.30), 0.0, 0.30)
    w_sum = float(np.sum(w30))
    rho_30 = float(np.sum(w30 * rho) / w_sum) if w_sum > 1e-3 else float(rho[0])
    if not np.isfinite(rho_30) or rho_30 <= 0.0:
        return float("nan")
    return float(np.clip(34.6 / max(rho_30, 50.0), 0.02, 0.50))


def _compute_kinematics_from_arrays(
    h_raw: Optional[np.ndarray],
    rho_raw: Optional[np.ndarray],
    visc_raw: Optional[np.ndarray],
) -> Tuple[float, float]:
    """Return ``(log1p(max |eps_v| in top 40 cm), Pk [m])`` from bottom-to-top SNOWPACK .pro arrays."""
    if h_raw is None or rho_raw is None or len(rho_raw) == 0:
        return (float("nan"), float("nan"))
    n_elem = len(rho_raw)
    if len(h_raw) == n_elem + 1:
        valid = h_raw[1:] > 0.0
        if not np.any(valid):
            return (float("nan"), float("nan"))
        h_m = np.diff(h_raw)[valid] * 1e-2
    elif len(h_raw) >= n_elem:
        eh = h_raw[:n_elem]
        valid = eh > 0.0
        if not np.any(valid):
            return (float("nan"), float("nan"))
        h_m = np.diff(np.concatenate([[0.0], eh[valid]])) * 1e-2
    else:
        return (float("nan"), float("nan"))

    h_tb = np.maximum(h_m[::-1], 1e-3)
    rho_tb = rho_raw[:n_elem][valid][::-1]
    rho_tb = np.where((rho_tb > 0.0) & np.isfinite(rho_tb), rho_tb, 200.0)
    z_bot = np.cumsum(h_tb)
    z_top = z_bot - h_tb

    w30 = np.clip(np.minimum(z_bot, 0.30) - np.minimum(z_top, 0.30), 0.0, 0.30)
    w_sum = float(np.sum(w30))
    rho_30 = float(np.sum(w30 * rho_tb) / w_sum) if w_sum > 1e-3 else float(rho_tb[0])
    pk = float(np.clip(34.6 / max(rho_30, 50.0), 0.02, 0.50))

    visc_val = float("nan")
    if visc_raw is not None and len(visc_raw) >= n_elem:
        v_tb = visc_raw[:n_elem][valid][::-1]
        v_tb = np.where(v_tb <= -900.0, np.nan, np.abs(v_tb))
        ok = (z_top <= 0.40) & np.isfinite(v_tb)
        if np.any(ok):
            visc_val = float(np.log1p(np.max(v_tb[ok])))
    return (visc_val, pk)


def _parse_csv_floats(line: str) -> Optional[np.ndarray]:
    parts = line.strip().split(",")
    if len(parts) <= 2:
        return None
    try:
        return np.fromiter((float(x) for x in parts[2:]), dtype=np.float32)
    except ValueError:
        return None


def _parse_pro_kinematics_worker(task: Tuple[str, set[str]]) -> Dict[Tuple[str, str], Tuple[float, float]]:
    pro_path, target_dates = task
    out: Dict[Tuple[str, str], Tuple[float, float]] = {}
    in_data = False
    cur_date: Optional[str] = None
    keep = False
    h_raw = rho_raw = visc_raw = None

    def flush() -> None:
        if keep and cur_date is not None:
            out[(pro_path, cur_date)] = _compute_kinematics_from_arrays(h_raw, rho_raw, visc_raw)

    with open(pro_path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not in_data:
                if line.startswith("[DATA]"):
                    in_data = True
                continue
            if line.startswith("0500,"):
                flush()
                h_raw = rho_raw = visc_raw = None
                ts = line.split(",", 1)[1].strip()
                if len(ts) >= 16 and ts[2] == "." and ts[5] == ".":
                    ds = f"{ts[6:10]}-{ts[3:5]}-{ts[0:2]}"
                    hh = ts[11:13]
                    if ds in target_dates and (hh == "06" or (pro_path, ds) not in out):
                        cur_date = ds
                        keep = True
                    else:
                        keep = False
                else:
                    keep = False
            elif keep:
                if line.startswith("0501,"):
                    h_raw = _parse_csv_floats(line)
                elif line.startswith("0502,"):
                    rho_raw = _parse_csv_floats(line)
                elif line.startswith("0523,"):
                    visc_raw = _parse_csv_floats(line)
    flush()
    return out


def extract_surface_kinematics_matrix(
    row_paths: Iterable[Optional[str]],
    dates_iso: Iterable[str],
    max_workers: int = 8,
) -> np.ndarray:
    """Return ``(N, 2)`` float32 matrix ``[visc_top40, Pk]`` with NaN for missing entries."""
    paths_list = list(row_paths)
    dates_list = list(dates_iso)
    by_file: Dict[str, set[str]] = {}
    for pp, ds in zip(paths_list, dates_list):
        if pp:
            by_file.setdefault(pp, set()).add(ds)

    merged: Dict[Tuple[str, str], Tuple[float, float]] = {}
    if by_file:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            for res in ex.map(_parse_pro_kinematics_worker, list(by_file.items())):
                merged.update(res)

    mat = np.full((len(paths_list), 2), np.nan, dtype=np.float32)
    for i, (pp, ds) in enumerate(zip(paths_list, dates_list)):
        if pp and (pp, ds) in merged:
            mat[i] = merged[(pp, ds)]
    return mat


def parse_latest_pro_kinematics(pro_path: Path, max_date: Optional[str] = None) -> np.ndarray:
    """Return ``(2,)`` float32 ``[visc_top40, Pk]`` from the final timestamp block (optionally ``<= max_date``)."""
    in_data = False
    has_block = False
    h_raw = rho_raw = visc_raw = None
    with open(pro_path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not in_data:
                if line.startswith("[DATA]"):
                    in_data = True
                continue
            if line.startswith("0500,"):
                if max_date is not None and _pro_0500_ymd(line) > max_date:
                    break
                has_block = True
                h_raw = rho_raw = visc_raw = None
            elif has_block:
                if line.startswith("0501,"):
                    h_raw = _parse_csv_floats(line)
                elif line.startswith("0502,"):
                    rho_raw = _parse_csv_floats(line)
                elif line.startswith("0523,"):
                    visc_raw = _parse_csv_floats(line)
    if not has_block:
        return np.full(2, np.nan, dtype=np.float32)
    return np.asarray(_compute_kinematics_from_arrays(h_raw, rho_raw, visc_raw), dtype=np.float32)


def load_latest_live_kinematics(
    live_snowpack_dir: Path,
    massif_key: str,
    elevations: Tuple[int, ...] = (2100, 2500, 3000),
    max_date: Optional[str] = None,
) -> Dict[Tuple[int, str], np.ndarray]:
    """Load latest ``[visc_top40, Pk]`` vectors matching ``load_latest_live_stability`` keys."""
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
            out[(elev, asp4)] = parse_latest_pro_kinematics(pro_files[0], max_date=max_date)
    return out
