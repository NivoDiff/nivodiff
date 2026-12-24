#!/usr/bin/env python3
"""NivoDiff v5c (« SAFRAN-lite »): 36-Massif Synoptic + 27-Station Nivôse Optimal Interpolation SNOWPACK Pipeline.

Fixes all 4 root causes identified in the post-mortem of v5a/v5b vs SAFRAN (S2M) and NASA POWER (v4):
  1. Hourly regional vertical lapse rate Gamma_m(t) + multi-station Optimal Interpolation (OI) of coupled
     Nivôse (T, RH) across all 27 Météo-France Nivôse stations (1325 m – 3093 m), eliminating ERA5-Land's
     -3.2 to -4.7 °C valley cold-pool bias while preserving coherent Konzelmann ILWR energy balance.
  2. True 36-massif geographic resolution (648 distinct SNOWPACK runs — zero station cloning across massifs),
     preserving each massif's own synoptic precipitation, radiation, and wind direction (Winstral Sx / lee).
  3. Smooth hybrid wind OI (causally debiased massif synoptic wind blended with 6h-smoothed anti-rimed
     Nivôse wind, capped at 14 m/s to prevent unreal ridge-gust SNOWPACK erosion).
  4. Uncorrupted storm snowfall (no col-scour / low-elevation-melt k_p=0.35 pegging) + optional direct
     strictly-causal 06:00 UTC Nivôse observables (dHS_24h, dHS_72h, settlement_24h, warming_24h, drift_72h).

Modes:
  --mode pilot7 : Fast 7-cluster validation (7 massifs x 2 elevs x 9 winters = 126 runs, ~3.5 min) + instant
                  apples-to-apples Spatial & LOSO AUROC comparison vs v4 (NASA POWER).
  --mode full36 : Complete 36-massif x 2-elev x 9-winter archive (648 runs, reusing pilot7 runs) + packing.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from nivodiff.data.massifs import ALL_FRANCE_MASSIFS
from nivodiff.data.nivose_recal import (
    DEFAULT_ERA5_CACHE_DIR,
    DEFAULT_NIVOSE_CACHE_DIR,
    NIVOSE_STATIONS,
    fetch_open_meteo_forcing,
)
from nivodiff.data.s2m import safran_hourly_to_daily_features
from nivodiff.data.snowpack_runner import (
    DEFAULT_ELEVATIONS_M,
    STUDY_WINTERS_9Y,
    SimulationResult,
    SnowpackArchive,
    build_snowpack_archive,
    compute_ilwr_konzelmann,
    load_existing_snowpack_run,
    open_meteo_to_dataframe,
    run_snowpack_season,
    summarize_archive,
)

FULL_START = "2016-09-29"
FULL_END = "2025-05-15"
WINTER_WINDOWS: List[Tuple[str, str, str]] = [
    (lbl, s0, f"{s1[:4]}-05-15") for lbl, s0, s1 in STUDY_WINTERS_9Y
]
PILOT7_MASSIFS: Tuple[str, ...] = (
    "mont_blanc",        # Cluster 1: Savoie/Haute-Savoie North
    "belledonne",        # Cluster 2: Prealps & Belledonne
    "vanoise",           # Cluster 3: Vanoise/Maurienne (had -0.067 drop in v5a!)
    "oisans",            # Cluster 4: Dauphine/Ecrins
    "queyras",           # Cluster 5: Southern Alps
    "haute_bigorre",     # Cluster 6: Pyrenees W/C
    "capcir_puymorens",  # Cluster 7: Pyrenees E / Andorra / Corsica
)
ARCHIVE_NPZ_NAME = "profiles_2016_2025.npz"


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


def _causal_antirime_wind(ff: np.ndarray, rime_hours: int = 12) -> np.ndarray:
    """Reject NaNs, out-of-range values, and >= rime_hours consecutive 0.0 m/s (frozen anemometer) causally."""
    out = np.where(np.isfinite(ff) & (ff >= 0.0) & (ff <= 40.0), ff, np.nan)
    run_z = 0
    for i in range(len(out)):
        if np.isfinite(out[i]) and out[i] == 0.0:
            run_z += 1
            if run_z >= rime_hours:
                out[i] = np.nan
        else:
            run_z = 0
    return out


def _causal_wind_powerlaw(vw_era: np.ndarray, vw_obs: np.ndarray, day_keys: np.ndarray) -> np.ndarray:
    """Strictly causal (days <= d-1) log-moment matching power-law calibration of ERA5 wind speed."""
    vw_safe = np.clip(np.where(np.isfinite(vw_era), vw_era, 1.5), 0.05, 30.0)
    ok = np.isfinite(vw_obs) & (vw_obs > 0.25) & (vw_safe > 0.25)
    le = np.where(ok, np.log(vw_safe), 0.0)
    ln = np.where(ok, np.log(np.maximum(vw_obs, 0.05)), 0.0)
    daily = (
        pd.DataFrame(
            {
                "day": day_keys,
                "n": ok.astype(np.float64),
                "se": le,
                "se2": np.where(ok, le * le, 0.0),
                "sn": ln,
                "sn2": np.where(ok, ln * ln, 0.0),
            }
        )
        .groupby("day", sort=True)
        .sum()
    )
    cum = daily.cumsum().shift(1).fillna(0.0)
    nc = cum["n"].to_numpy(dtype=np.float64)
    w = nc / (nc + 240.0)
    me = np.divide(cum["se"].to_numpy(), np.maximum(nc, 1.0))
    mn = np.divide(cum["sn"].to_numpy(), np.maximum(nc, 1.0))
    ve = np.maximum(np.divide(cum["se2"].to_numpy(), np.maximum(nc, 1.0)) - me * me, 1e-4)
    vn = np.maximum(np.divide(cum["sn2"].to_numpy(), np.maximum(nc, 1.0)) - mn * mn, 1e-4)
    b_emp = np.clip(np.sqrt(vn / ve), 0.70, 1.65)
    b_d = w * b_emp + (1.0 - w) * 1.12
    a_emp = np.clip(np.exp(mn - b_emp * me), 0.70, 4.00)
    a_d = w * a_emp + (1.0 - w) * 1.95
    d2a = dict(zip(cum.index, a_d))
    d2b = dict(zip(cum.index, b_d))
    ah = np.array([d2a.get(d, 1.95) for d in day_keys], dtype=np.float64)
    bh = np.array([d2b.get(d, 1.12) for d in day_keys], dtype=np.float64)
    return np.clip(ah * np.power(vw_safe, bh), 0.1, 16.0)


class SafranLiteEngine:
    """Vectorized 9-year 27-station Nivôse Optimal Interpolation engine (100% offline & strictly causal)."""

    def __init__(self) -> None:
        self.grid_ts = pd.date_range("2016-09-30T00:00:00Z", f"{FULL_END}T23:00:00Z", freq="h", tz="UTC")
        self.day_keys = self.grid_ts.strftime("%Y-%m-%d").to_numpy()
        n_t = len(self.grid_ts)

        # Load ALL 27 Nivôse stations from local parquet cache (1325 m Col de Porte -> 3093 m La Meije!)
        sids: List[str] = []
        for sid in sorted(NIVOSE_STATIONS.keys()):
            pq = DEFAULT_NIVOSE_CACHE_DIR / f"station_{sid}_{FULL_START}_{FULL_END}.parquet"
            if pq.exists():
                sids.append(sid)
        self.sids = sids
        n_s = len(sids)
        self.st_lats = np.array([NIVOSE_STATIONS[s].lat for s in sids], dtype=np.float64)
        self.st_lons = np.array([NIVOSE_STATIONS[s].lon for s in sids], dtype=np.float64)
        self.st_z_km = np.array([NIVOSE_STATIONS[s].alt_m / 1000.0 for s in sids], dtype=np.float64)

        self.T_niv = np.full((n_t, n_s), np.nan, dtype=np.float64)
        self.RH_niv = np.full((n_t, n_s), np.nan, dtype=np.float64)
        self.VW_niv6 = np.full((n_t, n_s), np.nan, dtype=np.float64)
        self.VW_niv_raw = np.full((n_t, n_s), np.nan, dtype=np.float64)
        self.HS_niv = np.full((n_t, n_s), np.nan, dtype=np.float64)
        self.T_era_st = np.full((n_t, n_s), np.nan, dtype=np.float64)
        self.RH_era_st = np.full((n_t, n_s), np.nan, dtype=np.float64)
        self.has_era_st = np.zeros(n_s, dtype=bool)
        self.era_st_dfs: Dict[int, pd.DataFrame] = {}

        base_idx = pd.Index(self.grid_ts)
        for j, sid in enumerate(sids):
            st = NIVOSE_STATIONS[sid]
            ndf = pd.read_parquet(DEFAULT_NIVOSE_CACHE_DIR / f"station_{sid}_{FULL_START}_{FULL_END}.parquet")
            if len(ndf) == 0:
                continue
            ndf = ndf.drop_duplicates("timestamp").set_index("timestamp").reindex(base_idx)
            # Strictly causal forward fill (<= 3 hours) for brief telemetry gaps
            t_s = pd.to_numeric(ndf["t_c"], errors="coerce").where(lambda x: (x >= -42.0) & (x <= 35.0)).ffill(limit=3)
            rh_s = pd.to_numeric(ndf["rh_pct"], errors="coerce").where(lambda x: (x >= 3.0) & (x <= 100.0)).ffill(limit=3)
            ff_clean = _causal_antirime_wind(pd.to_numeric(ndf["ff_ms"], errors="coerce").to_numpy(dtype=np.float64))
            ff_6h = pd.Series(ff_clean, index=base_idx).rolling(6, min_periods=1, center=False).mean().ffill(limit=3)
            hs_s = pd.to_numeric(ndf["hs_clean_m"], errors="coerce").ffill(limit=12)

            self.T_niv[:, j] = t_s.to_numpy(dtype=np.float64)
            self.RH_niv[:, j] = rh_s.to_numpy(dtype=np.float64)
            self.VW_niv_raw[:, j] = ff_clean
            self.VW_niv6[:, j] = ff_6h.to_numpy(dtype=np.float64)
            self.HS_niv[:, j] = hs_s.to_numpy(dtype=np.float64)

            ej = DEFAULT_ERA5_CACHE_DIR / f"era5_seamless_niv_{sid}_{int(round(st.alt_m))}m_2016-09-30_{FULL_END}.json"
            if ej.exists() and ej.stat().st_size > 5000:
                edf = open_meteo_to_dataframe(json.loads(ej.read_text(encoding="utf-8")))
                edf = edf.drop_duplicates("timestamp").set_index("timestamp").reindex(base_idx).ffill().bfill()
                self.T_era_st[:, j] = edf["temperature_c"].to_numpy(dtype=np.float64)
                self.RH_era_st[:, j] = edf["rh_pct"].to_numpy(dtype=np.float64)
                self.has_era_st[j] = True
                self.era_st_dfs[j] = edf

    def _load_offline_era5_massif_2100(self, massif_key: str, dists: np.ndarray) -> pd.DataFrame:
        """Load cached massif-center ERA5 2100m JSON if available, else spatial OI from cached ERA5 station JSONs."""
        base_idx = pd.Index(self.grid_ts)
        mj = DEFAULT_ERA5_CACHE_DIR / f"era5_seamless_massif_{massif_key}_2100m_2016-09-30_{FULL_END}.json"
        if mj.exists() and mj.stat().st_size > 5000:
            edf = open_meteo_to_dataframe(json.loads(mj.read_text(encoding="utf-8")))
            return edf.drop_duplicates("timestamp").set_index("timestamp").reindex(base_idx).ffill().bfill()

        # Spatial inverse-distance interpolation across cached ERA5 station JSONs transferred to 2100m
        avail = [j for j in range(len(self.sids)) if self.has_era_st[j] and dists[j] <= 180.0]
        weights = np.array([math.exp(-dists[j] / 28.0) for j in avail], dtype=np.float64)
        weights /= weights.sum()

        n_t = len(self.grid_ts)
        t_acc = np.zeros(n_t, dtype=np.float64)
        rh_acc = np.zeros(n_t, dtype=np.float64)
        pr_acc = np.zeros(n_t, dtype=np.float64)
        vw_acc = np.zeros(n_t, dtype=np.float64)
        ux_acc = np.zeros(n_t, dtype=np.float64)
        uy_acc = np.zeros(n_t, dtype=np.float64)
        sw_acc = np.zeros(n_t, dtype=np.float64)
        cl_acc = np.zeros(n_t, dtype=np.float64)
        ps_acc = np.zeros(n_t, dtype=np.float64)

        for w, j in zip(weights, avail):
            edf = self.era_st_dfs[j]
            dz = 2.100 - self.st_z_km[j]
            t_acc += w * (edf["temperature_c"].to_numpy(dtype=np.float64) - 6.0 * dz)
            rh_acc += w * edf["rh_pct"].to_numpy(dtype=np.float64)
            pr_acc += w * edf["precip_mm"].to_numpy(dtype=np.float64) * float(np.clip(1.0 + 0.15 * dz, 0.70, 1.40))
            vw = edf["VW"].to_numpy(dtype=np.float64)
            dw_rad = np.deg2rad(edf["DW"].to_numpy(dtype=np.float64))
            vw_acc += w * vw
            ux_acc += w * np.sin(dw_rad)
            uy_acc += w * np.cos(dw_rad)
            sw_acc += w * edf["iswr_wm2"].to_numpy(dtype=np.float64)
            cl_acc += w * edf["cloud_pct"].to_numpy(dtype=np.float64)
            ps_acc += w * edf["pressure_hpa"].to_numpy(dtype=np.float64) * math.exp(-dz / 8.0)

        dw_deg = np.mod(np.rad2deg(np.arctan2(ux_acc, uy_acc)), 360.0)
        return pd.DataFrame(
            {
                "temperature_c": t_acc,
                "rh_pct": rh_acc,
                "precip_mm": pr_acc,
                "VW": vw_acc,
                "DW": dw_deg,
                "iswr_wm2": sw_acc,
                "cloud_pct": cl_acc,
                "pressure_hpa": ps_acc,
            },
            index=base_idx,
        )

    def build_massif_hourly(self, massif_key: str, elev_m: int, variant: str = "era5_oi") -> pd.DataFrame:
        """Construct strictly causal 9-year hourly SMET-ready forcing for (massif_key, elev_m)."""
        cfg = ALL_FRANCE_MASSIFS[massif_key]
        z_km = float(elev_m) / 1000.0
        base_idx = pd.Index(self.grid_ts)

        dists = np.array(
            [haversine_km(cfg.lat_center, cfg.lon_center, la, lo) for la, lo in zip(self.st_lats, self.st_lons)],
            dtype=np.float64,
        )
        era_m = self._load_offline_era5_massif_2100(massif_key, dists)

        # Prevent cross-sea leakage between Corsica and mainland Alps/Pyrenees
        same_domain = dists <= 180.0
        g_reg = np.where(same_domain, np.exp(-dists / 80.0), 0.0)
        g_reg_era = np.where(same_domain & self.has_era_st, np.exp(-dists / 80.0), 0.0)
        k_loc = np.where(same_domain, np.exp(-dists / 32.0) * np.exp(-np.abs(z_km - self.st_z_km) / 0.90), 0.0)
        k_wind = np.where(same_domain, np.exp(-dists / 28.0) * np.exp(-np.abs(z_km - self.st_z_km) / 0.80), 0.0)

        # 1) Local hourly free-air vertical lapse rate Gamma_m(t) across all 27 stations + ERA5 cold-pool debiasing
        #    Apply Huwald et al. (2009, WRR) radiative overheating correction to naturally ventilated Nivôse shields
        #    under high solar insolation and low wind over high-albedo snow (prevents spurious midday MF crusts).
        iswr_m_raw = np.clip(era_m["iswr_wm2"].to_numpy(dtype=np.float64), 0.0, 1400.0)
        vw_niv_safe = np.where(np.isfinite(self.VW_niv6), self.VW_niv6, 2.5)
        huwald_dt = (
            1.65
            * np.clip((iswr_m_raw[:, None] - 100.0) / 600.0, 0.0, 1.3)
            * np.exp(-vw_niv_safe / 2.8)
        )
        T_niv_corr = self.T_niv - np.where(np.isfinite(self.T_niv), huwald_dt, 0.0)

        valid_T = np.isfinite(T_niv_corr).astype(np.float64)
        T_zero = np.where(valid_T > 0.5, T_niv_corr, 0.0)
        W_reg = valid_T * g_reg[None, :]
        W_sum = W_reg.sum(axis=1)
        z_bar = (W_reg @ self.st_z_km) / np.maximum(W_sum, 1e-6)
        T_bar = (W_reg * T_zero).sum(axis=1) / np.maximum(W_sum, 1e-6)
        dz_mat = self.st_z_km[None, :] - z_bar[:, None]
        S_zz = (W_reg * dz_mat * dz_mat).sum(axis=1)
        S_zT = (W_reg * dz_mat * (T_zero - T_bar[:, None])).sum(axis=1)
        gamma_t = np.clip((S_zT + 0.30 * (-5.6)) / (S_zz + 0.30), -8.5, 2.5)

        valid_Te = (np.isfinite(T_niv_corr) & np.isfinite(self.T_era_st)).astype(np.float64)
        W_rege = valid_Te * g_reg_era[None, :]
        W_sume = W_rege.sum(axis=1)
        err_T_zero = np.where(valid_Te > 0.5, T_niv_corr - self.T_era_st, 0.0)
        bias_T_t = np.where(W_sume > 1e-4, (W_rege * err_T_zero).sum(axis=1) / np.maximum(W_sume, 1e-6), 0.0)
        # Remove nocturnal cold-pool bias (> 0) without over-warming daytime synoptic air
        T_bg = era_m["temperature_c"].to_numpy(dtype=np.float64) + np.clip(bias_T_t, -2.0, 4.5) + gamma_t * (z_km - 2.100)

        K_T = valid_T * k_loc[None, :]
        T_proj = T_zero + gamma_t[:, None] * (z_km - self.st_z_km[None, :])
        w_bg_T = 0.50 if variant.endswith("_v2") else 0.20
        T_oi = ((K_T * T_proj).sum(axis=1) + w_bg_T * T_bg) / (K_T.sum(axis=1) + w_bg_T)

        # 2) Coupled Relative Humidity OI (eliminates valley-fog saturation bias!)
        valid_RH = np.isfinite(self.RH_niv).astype(np.float64)
        RH_zero = np.where(valid_RH > 0.5, self.RH_niv, 0.0)
        valid_RHe = (np.isfinite(self.RH_niv) & np.isfinite(self.RH_era_st)).astype(np.float64)
        W_rh = valid_RHe * g_reg_era[None, :]
        W_rh_sum = W_rh.sum(axis=1)
        err_RH_zero = np.where(valid_RHe > 0.5, self.RH_niv - self.RH_era_st, 0.0)
        bias_RH_t = np.where(W_rh_sum > 1e-4, (W_rh * err_RH_zero).sum(axis=1) / np.maximum(W_rh_sum, 1e-6), 0.0)
        RH_bg = np.clip(era_m["rh_pct"].to_numpy(dtype=np.float64) + np.clip(bias_RH_t, -30.0, 25.0), 5.0, 100.0)
        K_RH = valid_RH * k_loc[None, :]
        RH_oi = np.clip(((K_RH * RH_zero).sum(axis=1) + 0.35 * RH_bg) / (K_RH.sum(axis=1) + 0.35), 5.0, 100.0)

        # 3) Smooth Massif-Specific Wind OI (causally debiased synoptic storm curve + 6h-smoothed Nivôse)
        valid_W = np.isfinite(self.VW_niv6).astype(np.float64)
        W_zero = np.where(valid_W > 0.5, self.VW_niv6, 0.0)
        KW = valid_W * k_wind[None, :]
        KW_sum = KW.sum(axis=1)
        vw_obs_target = np.where(KW_sum > 0.05, (KW * W_zero).sum(axis=1) / np.maximum(KW_sum, 1e-6), np.nan)
        vw_era_m = era_m["VW"].to_numpy(dtype=np.float64) * (1.0 + 0.12 * (z_km - 2.100))
        vw_syn_cal = _causal_wind_powerlaw(vw_era_m, vw_obs_target, self.day_keys)
        VW_oi = np.clip(((KW * W_zero).sum(axis=1) + 0.85 * vw_syn_cal) / (KW_sum + 0.85), 0.15, 14.0)

        # 4) Precipitation, Shortwave Radiation & Pressure
        #    Open-Meteo era5_seamless does NOT scale 9 km valley-averaged grid precipitation up to 2100m/2500m;
        #    restore standard Alpine orographic uplift (+20% at 2100m, +31% at 2500m -> matches SAFRAN snow24!).
        if variant.endswith("_v2"):
            p_scale = float(np.clip(1.20 + 0.28 * (z_km - 2.100), 0.85, 1.60))
        else:
            p_scale = float(np.clip(1.0 + 0.20 * (z_km - 2.100), 0.70, 1.45))
        psum = np.clip(era_m["precip_mm"].to_numpy(dtype=np.float64) * p_scale, 0.0, 200.0)
        # Correct ERA5-Seamless +14% high-altitude winter clear-sky ISWR overestimation vs SAFRAN/CERES
        iswr = np.clip(iswr_m_raw * 0.88, 0.0, 1400.0)
        cloud_pct = np.clip(era_m["cloud_pct"].to_numpy(dtype=np.float64), 0.0, 100.0)
        dw = np.mod(era_m["DW"].to_numpy(dtype=np.float64), 360.0)

        if variant.startswith("synblend_oi"):
            nasa_p = ROOT / "data" / "raw" / "meteo_france_9y" / f"{massif_key}_{int(elev_m)}m_2016-09-30_2025-05-15.json"
            if nasa_p.exists():
                ndf = open_meteo_to_dataframe(json.loads(nasa_p.read_text(encoding="utf-8")))
                ndf = ndf.drop_duplicates("timestamp").set_index("timestamp").reindex(base_idx).ffill().bfill()
                psum = 0.55 * psum + 0.45 * np.clip(ndf["precip_mm"].to_numpy(dtype=np.float64), 0.0, 200.0)
                iswr = 0.45 * iswr + 0.55 * np.clip(ndf["iswr_wm2"].to_numpy(dtype=np.float64), 0.0, 1400.0)
                VW_oi = 0.55 * VW_oi + 0.45 * np.clip(ndf["VW"].to_numpy(dtype=np.float64), 0.15, 14.0)
                T_oi = 0.70 * T_oi + 0.30 * ndf["temperature_c"].to_numpy(dtype=np.float64)

        pres_hpa = era_m["pressure_hpa"].to_numpy(dtype=np.float64) * math.exp(-(z_km - 2.100) / 8.0)
        ta_k = T_oi + 273.15
        rh_frac = np.clip(RH_oi / 100.0, 0.05, 1.0)
        ilwr = compute_ilwr_konzelmann(ta_k, rh_frac, cloud_pct / 100.0)

        return pd.DataFrame(
            {
                "timestamp": self.grid_ts,
                "temperature_c": T_oi,
                "rh_pct": RH_oi,
                "precip_mm": psum,
                "wind_ms": VW_oi,
                "wind_dir_deg": dw,
                "iswr_wm2": iswr,
                "cloud_pct": cloud_pct,
                "pressure_hpa": pres_hpa,
                "TA": ta_k,
                "RH": rh_frac,
                "VW": VW_oi,
                "DW": dw,
                "ISWR": iswr,
                "ILWR": ilwr,
                "PSUM": psum,
                "P": np.clip(pres_hpa * 100.0, 50000.0, 108000.0),
                "TSG": np.full(len(self.grid_ts), 273.15, dtype=np.float64),
            }
        )

    def build_direct_nivose_daily_features(self, massifs: Sequence[str]) -> pd.DataFrame:
        """Build 6 strictly causal 06:00 UTC morning in-situ Nivôse features per (massif, date)."""
        h6_mask = self.grid_ts.hour == 6
        dates_6 = pd.to_datetime(self.grid_ts[h6_mask].strftime("%Y-%m-%d")).astype("datetime64[ns]")
        hs6 = self.HS_niv[h6_mask]  # (N_days, N_stations)
        t6 = self.T_niv[h6_mask]

        # Daily 06->06 rolling stats per station (strictly causal up to 06:00 UTC of date d!)
        dhs24 = np.vstack([np.full((1, hs6.shape[1]), np.nan), hs6[1:] - hs6[:-1]])
        dhs72 = np.vstack([np.full((3, hs6.shape[1]), np.nan), hs6[3:] - hs6[:-3]])
        dt24 = np.vstack([np.full((1, t6.shape[1]), np.nan), t6[1:] - t6[:-1]])

        # 72h thresholded wind-drift saltation index ending at 06:00 UTC: mean(max(0, VW_raw - 3.5)^3)
        salt_hr = np.power(np.clip(np.where(np.isfinite(self.VW_niv_raw), self.VW_niv_raw - 3.5, 0.0), 0.0, 20.0), 3.0)
        salt_72 = pd.DataFrame(salt_hr).rolling(72, min_periods=12, center=False).mean().to_numpy()[h6_mask]

        parts = []
        for mk in massifs:
            cfg = ALL_FRANCE_MASSIFS[mk]
            dists = np.array(
                [haversine_km(cfg.lat_center, cfg.lon_center, la, lo) for la, lo in zip(self.st_lats, self.st_lons)],
                dtype=np.float64,
            )
            w_s = np.where(dists <= 160.0, np.exp(-dists / 35.0), 0.0)

            def _oi_mat(mat: np.ndarray, default: float = 0.0) -> np.ndarray:
                ok = np.isfinite(mat).astype(np.float64)
                W = ok * w_s[None, :]
                ws = W.sum(axis=1)
                num = (W * np.where(ok > 0.5, mat, 0.0)).sum(axis=1)
                return np.where(ws > 1e-3, num / np.maximum(ws, 1e-6), default).astype(np.float32)

            d24_m = _oi_mat(dhs24, 0.0)
            parts.append(
                pd.DataFrame(
                    {
                        "massif": mk,
                        "date": dates_6,
                        "niv_hs_m": np.clip(_oi_mat(hs6, 0.8), 0.0, 6.0),
                        "niv_dhs24_pos_m": np.clip(d24_m, 0.0, 2.0),
                        "niv_settle24_m": np.clip(-d24_m, 0.0, 1.0),
                        "niv_dhs72_m": np.clip(_oi_mat(dhs72, 0.0), -1.5, 3.0),
                        "niv_dt24_c": np.clip(_oi_mat(dt24, 0.0), -20.0, 20.0),
                        "niv_salt72": np.log1p(np.clip(_oi_mat(salt_72, 0.0), 0.0, 5000.0)),
                    }
                )
            )
        return pd.concat(parts, ignore_index=True)


def _compute_daily_meteo(mk: str, elev_m: int, df_hr: pd.DataFrame) -> pd.DataFrame:
    sub = df_hr.copy()
    t_c = sub["temperature_c"].to_numpy(dtype=np.float64)
    p_mm = sub["precip_mm"].to_numpy(dtype=np.float64)
    sub["snow_mm"] = np.where(t_c <= 1.2, p_mm, 0.0).astype(np.float32)
    sub["rain_mm"] = np.where(t_c > 1.2, p_mm, 0.0).astype(np.float32)
    sub["iso_zero_m"] = (float(elev_m) + (t_c / 5.5) * 1000.0).astype(np.float32)
    sub["rain_snow_limit_m"] = (float(elev_m) + ((t_c - 1.2) / 5.5) * 1000.0).astype(np.float32)
    return safran_hourly_to_daily_features(sub, massif_key=mk, sim_elev=int(elev_m), actual_zs_m=float(elev_m))


def _snowpack_season_worker(args: Tuple[str, int, str, str, str, str, str]) -> SimulationResult:
    mk, elev_m, season_lbl, s0, s1, forcing_pq_str, runs_dir_str = args
    runs_dir = Path(runs_dir_str)
    existing = load_existing_snowpack_run(mk, elev_m, season_lbl, search_roots=[runs_dir])
    if existing is not None:
        return existing
    df_all = pd.read_parquet(forcing_pq_str)
    t0_buf = pd.Timestamp(f"{s0}T00:00:00Z") - pd.Timedelta(days=1)
    t1 = pd.Timestamp(f"{s1}T23:00:00Z")
    sub = df_all[(df_all["timestamp"] >= t0_buf) & (df_all["timestamp"] <= t1)].reset_index(drop=True)

    last_exc: Exception | None = None
    for step_min, stab in ((30.0, "MO_MICHLMAYR"), (15.0, "MO_MICHLMAYR"), (15.0, "NEUTRAL")):
        try:
            return run_snowpack_season(
                massif_key=mk,
                elevation_m=elev_m,
                season_label=season_lbl,
                start_date=s0,
                end_date=s1,
                meteo_df=sub,
                work_root=runs_dir,
                atmospheric_stability=stab,
                calculation_step_length=step_min,
                height_new_elem=0.03,
            )
        except RuntimeError as exc:
            last_exc = exc
            rdir = runs_dir / f"{mk}_{int(elev_m)}m_{season_lbl.replace('-', '_')}"
            if rdir.exists():
                shutil.rmtree(rdir, ignore_errors=True)
    raise last_exc  # type: ignore[misc]


def build_and_run_archive(
    out_dir: Path,
    massifs: Sequence[str],
    variant: str,
    workers: int = 4,
    max_jobs: int = 0,
) -> bool:
    """Prepare OI forcings, run SNOWPACK seasons (resumable), and pack archive when 0 jobs remain.

    Returns True when all requested runs are complete and packed, False if stopped early via max_jobs.
    """
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    f_dir = out_dir / "forcings_hourly"
    runs_dir = out_dir / "runs"
    f_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    meteo_pq = out_dir / "era5_nivose_daily_meteo_9y.parquet"
    niv_daily_pq = out_dir / "nivose_oi_daily_9y.parquet"

    need_forcings = [
        (mk, el)
        for mk in massifs
        for el in DEFAULT_ELEVATIONS_M
        if not (f_dir / f"{mk}_{el}m.parquet").exists()
    ]
    if need_forcings or not meteo_pq.exists() or not niv_daily_pq.exists():
        print(f"[v5c:{variant}] Initializing 27-station Nivôse OI engine for {len(massifs)} massifs...", flush=True)
        eng = SafranLiteEngine()
        daily_parts = []
        for mk in massifs:
            for el in DEFAULT_ELEVATIONS_M:
                fpq = f_dir / f"{mk}_{el}m.parquet"
                if fpq.exists():
                    df_h = pd.read_parquet(fpq)
                else:
                    df_h = eng.build_massif_hourly(mk, int(el), variant=variant)
                    df_h.to_parquet(fpq, index=False)
                daily_parts.append(_compute_daily_meteo(mk, int(el), df_h))
        pd.concat(daily_parts, ignore_index=True).to_parquet(meteo_pq, index=False)
        eng.build_direct_nivose_daily_features(massifs).to_parquet(niv_daily_pq, index=False)
        print(f"[v5c:{variant}] Built OI hourly & daily forcings in {time.perf_counter()-t0:.1f}s.", flush=True)

    reused: List[SimulationResult] = []
    jobs: List[Tuple[str, int, str, str, str, str, str]] = []
    for mk in massifs:
        for el in DEFAULT_ELEVATIONS_M:
            fpq_str = str(f_dir / f"{mk}_{el}m.parquet")
            for lbl, s0, s1 in WINTER_WINDOWS:
                ex = load_existing_snowpack_run(mk, int(el), lbl, search_roots=[runs_dir])
                if ex is not None:
                    reused.append(ex)
                else:
                    jobs.append((mk, int(el), lbl, s0, s1, fpq_str, str(runs_dir)))

    total_rem = len(jobs)
    partial = False
    if max_jobs > 0 and len(jobs) > max_jobs:
        jobs = jobs[:max_jobs]
        partial = True

    print(
        f"[v5c:{variant}] Running {len(jobs)}/{total_rem} remaining SNOWPACK runs "
        f"(reused={len(reused)}, target_total={len(reused)+total_rem}) on {workers} workers...",
        flush=True,
    )
    t_sim = time.perf_counter()
    new_res: List[SimulationResult] = []
    if jobs:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_snowpack_season_worker, j) for j in jobs]
            for idx, fut in enumerate(as_completed(futs), start=1):
                res = fut.result()
                new_res.append(res)
                if idx % 20 == 0 or idx == len(jobs):
                    el = time.perf_counter() - t_sim
                    rate = idx / max(el, 0.1)
                    eta = (len(jobs) - idx) / max(rate, 1e-4)
                    print(
                        f"  [SNOWPACK v5c] {idx:3d}/{len(jobs)} ({res.massif} {res.elevation_m}m {res.season}) | "
                        f"elapsed={el:.0f}s | ETA={eta:.0f}s",
                        flush=True,
                    )

    if partial:
        print(f"[v5c:{variant}] Batch complete ({len(jobs)} done, {total_rem - len(jobs)} remaining).", flush=True)
        return False

    all_res = sorted(reused + new_res, key=lambda r: (r.massif, r.elevation_m, r.season))
    print(f"[v5c:{variant}] Packing {len(all_res)} SNOWPACK runs into {out_dir}...", flush=True)
    index_df, _, npz_path = build_snowpack_archive(all_res, out_dir=out_dir, npz_name=ARCHIVE_NPZ_NAME)
    arch = SnowpackArchive(out_dir, npz_name=ARCHIVE_NPZ_NAME)
    stats = summarize_archive(arch)
    stats["variant"] = variant
    stats["num_runs_total"] = len(all_res)
    (out_dir / "summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(
        f"[v5c:{variant}] Packed {len(index_df):,} daily profiles ({npz_path.stat().st_size/1e6:.1f} MB) "
        f"across {arch.index['massif'].nunique()} massifs in {time.perf_counter()-t0:.1f}s!",
        flush=True,
    )
    return True


def evaluate_pilot_or_full(out_dir: Path, massifs: Sequence[str], tag: str) -> Dict[str, Any]:
    """Run apples-to-apples CV comparing v4 (NASA) vs v5c (56 cols) vs v5d (56 cols + 6 Nivôse obs)."""
    from nivodiff.eval.pareto import leave_one_season_out
    from scripts.eval_c2c_skitour_v4 import load_c2c_v3_features, load_or_build_skitour_v3_features
    from scripts.eval_v5_era5_nivose import (
        SNOWPACK_FR_DIR,
        _align_df_to_v5_archive,
        _build_56_features,
        _build_sp_lookup,
        _run_two_head_cv,
    )
    from scripts.run_france_benchmark_9y import make_geographic_cluster_splits
    from scripts.train_v3_france import _make_v3_gbdt_0pct, _make_v3_gbdt_bra, _slope_exposure_weights

    sp_v4 = _build_sp_lookup(SNOWPACK_FR_DIR)
    df_c4, Xc0_4, Xcb_4, slc4, yc4 = load_c2c_v3_features(sp_v4)
    df_s4, Xs0_4, Xsb_4, sls4 = load_or_build_skitour_v3_features(sp_v4)
    sk_pos = df_s4["has_accidental_avalanche"].fillna(False) | df_s4["has_danger_sign"].fillna(False)
    sk_neg = df_s4["has_no_avalanche_sign"].fillna(False)
    sk_nd = ~(df_s4["is_c2c_same_day_site"].fillna(False) | df_s4["is_c2c_likely_dup"].fillna(False))
    keep = ((sk_pos | sk_neg) & sk_nd).to_numpy()
    df_s4, Xs0_4, Xsb_4, sls4, ys4 = (
        df_s4.loc[keep].reset_index(drop=True),
        Xs0_4[keep],
        Xsb_4[keep],
        sls4[keep],
        sk_pos.loc[keep].astype(int).to_numpy(),
    )

    mset = set(massifs)
    mc_sub = df_c4["massif"].isin(mset).to_numpy()
    ms_sub = df_s4["massif"].isin(mset).to_numpy()
    df_c4, Xc0_4, Xcb_4, slc4, yc4 = df_c4.loc[mc_sub].reset_index(drop=True), Xc0_4[mc_sub], Xcb_4[mc_sub], slc4[mc_sub], yc4[mc_sub]
    df_s4, Xs0_4, Xsb_4, sls4, ys4 = df_s4.loc[ms_sub].reset_index(drop=True), Xs0_4[ms_sub], Xsb_4[ms_sub], sls4[ms_sub], ys4[ms_sub]

    meteo_v5 = pd.read_parquet(out_dir / "era5_nivose_daily_meteo_9y.parquet")
    niv_daily = pd.read_parquet(out_dir / "nivose_oi_daily_9y.parquet")
    niv_daily["date"] = pd.to_datetime(niv_daily["date"]).dt.normalize().astype("datetime64[ns]")
    arch_v5 = SnowpackArchive(out_dir, npz_name=ARCHIVE_NPZ_NAME)
    sp_v5 = _build_sp_lookup(out_dir)

    df_c5, pc5, Xsn_c5, mc = _align_df_to_v5_archive(df_c4, meteo_v5, arch_v5)
    df_s5, ps5, Xsn_s5, ms = _align_df_to_v5_archive(df_s4, meteo_v5, arch_v5)

    Xc0_5, Xcb_5, _ = _build_56_features(df_c5, pc5, Xsn_c5, sp_v5)
    Xs0_5, Xsb_5, _ = _build_56_features(df_s5, ps5, Xsn_s5, sp_v5)

    niv_cols = ["niv_hs_m", "niv_dhs24_pos_m", "niv_settle24_m", "niv_dhs72_m", "niv_dt24_c", "niv_salt72"]
    nc_df = df_c5[["massif", "event_date"]].merge(niv_daily, left_on=["massif", "event_date"], right_on=["massif", "date"], how="left")
    ns_df = df_s5[["massif", "event_date"]].merge(niv_daily, left_on=["massif", "event_date"], right_on=["massif", "date"], how="left")
    Xn_c = nc_df[niv_cols].fillna(0.0).to_numpy(dtype=np.float32)
    Xn_s = ns_df[niv_cols].fillna(0.0).to_numpy(dtype=np.float32)

    Xc0_5d, Xcb_5d = np.hstack([Xc0_5, Xn_c]), np.hstack([Xcb_5, Xn_c])
    Xs0_5d, Xsb_5d = np.hstack([Xs0_5, Xn_s]), np.hstack([Xsb_5, Xn_s])

    df_c, yc, Xc0_4, Xcb_4, slc = df_c4.loc[mc].reset_index(drop=True), yc4[mc], Xc0_4[mc], Xcb_4[mc], slc4[mc]
    df_s, ys, Xs0_4, Xsb_4, sls = df_s4.loc[ms].reset_index(drop=True), ys4[ms], Xs0_4[ms], Xsb_4[ms], sls4[ms]
    swc, sws = _slope_exposure_weights(yc, slc), _slope_exposure_weights(ys, sls)

    splits_map = {
        "loso_9y": lambda d: list(leave_one_season_out(d["season"].astype(str).to_numpy())),
        "spatial_7reg": lambda d: list(make_geographic_cluster_splits(d)),
    }
    print(f"\n================ [{tag}] APPLES-TO-APPLES AUROC (C2C n={len(yc)}, ST n={len(ys)}) ================")
    out_res: Dict[str, Any] = {}
    for sp_name, sp_fn in splits_map.items():
        c4_0, s4_0 = _run_two_head_cv(df_c, Xc0_4, yc, swc, df_s, Xs0_4, ys, sws, sp_fn, _make_v3_gbdt_0pct)
        c5_0, s5_0 = _run_two_head_cv(df_c, Xc0_5, yc, swc, df_s, Xs0_5, ys, sws, sp_fn, _make_v3_gbdt_0pct)
        c5d_0, s5d_0 = _run_two_head_cv(df_c, Xc0_5d, yc, swc, df_s, Xs0_5d, ys, sws, sp_fn, _make_v3_gbdt_0pct)

        c4_b, s4_b = _run_two_head_cv(df_c, Xcb_4, yc, swc, df_s, Xsb_4, ys, sws, sp_fn, _make_v3_gbdt_bra)
        c5_b, s5_b = _run_two_head_cv(df_c, Xcb_5, yc, swc, df_s, Xsb_5, ys, sws, sp_fn, _make_v3_gbdt_bra)
        c5d_b, s5d_b = _run_two_head_cv(df_c, Xcb_5d, yc, swc, df_s, Xsb_5d, ys, sws, sp_fn, _make_v3_gbdt_bra)

        def _a(y_arr, p_arr):
            ok = np.isfinite(p_arr)
            return round(float(roc_auc_score(y_arr[ok], p_arr[ok])), 4)

        row = {
            "c2c_0pct": {"v4": _a(yc, c4_0), "v5c": _a(yc, c5_0), "v5d": _a(yc, c5d_0), "ens_v4_v5d": _a(yc, 0.5 * c4_0 + 0.5 * c5d_0)},
            "c2c_bra": {"v4": _a(yc, c4_b), "v5c": _a(yc, c5_b), "v5d": _a(yc, c5d_b), "ens_v4_v5d": _a(yc, 0.5 * c4_b + 0.5 * c5d_b)},
            "st_0pct": {"v4": _a(ys, s4_0), "v5c": _a(ys, s5_0), "v5d": _a(ys, s5d_0), "ens_v4_v5d": _a(ys, 0.5 * s4_0 + 0.5 * s5d_0)},
            "st_bra": {"v4": _a(ys, s4_b), "v5c": _a(ys, s5_b), "v5d": _a(ys, s5d_b), "ens_v4_v5d": _a(ys, 0.5 * s4_b + 0.5 * s5d_b)},
        }
        out_res[sp_name] = row
        print(f"  [{sp_name}]")
        for k, v in row.items():
            print(
                f"    {k:10s}: v4={v['v4']:.4f} | v5c(56col)={v['v5c']:.4f} ({v['v5c']-v['v4']:+.4f}) | "
                f"v5d(+NivObs)={v['v5d']:.4f} ({v['v5d']-v['v4']:+.4f}) | 50/50_Ens={v['ens_v4_v5d']:.4f} ({v['ens_v4_v5d']-v['v4']:+.4f})"
            )
    return out_res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot7", "full36", "eval_only"], default="pilot7")
    ap.add_argument("--variant", choices=["era5_oi", "era5_oi_v2", "synblend_oi", "synblend_oi_v2"], default="era5_oi_v2")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-jobs", type=int, default=0)
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()

    massifs = list(PILOT7_MASSIFS) if args.mode == "pilot7" else sorted(ALL_FRANCE_MASSIFS.keys())
    out_dir = ROOT / "data" / "processed" / f"snowpack_safran_lite_v5c_{args.variant}_9y"

    if args.mode != "eval_only":
        done = build_and_run_archive(out_dir, massifs, variant=args.variant, workers=args.workers, max_jobs=args.max_jobs)
        if not done or args.skip_eval:
            return

    res = evaluate_pilot_or_full(out_dir, massifs, tag=f"{args.mode}:{args.variant}")
    (out_dir / f"eval_{args.mode}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
