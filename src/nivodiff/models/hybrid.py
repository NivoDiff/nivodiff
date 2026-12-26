"""Shared feature extractors and live B4 / B8 / B9 Physics-Informed Hybrid bundle."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from nivodiff.data.snowpack_io import SnowProfile, SnowProfileBatch, collate_profiles
from nivodiff.models.fracture_net import DiffFractureSlabModel, FracturePrediction


def extract_snowpack_summary_features(prof: SnowProfile) -> np.ndarray:
    """Extract 10 stratigraphic snowpack summary features from a 1D SNOWPACK profile."""
    h = prof.thickness
    rho = prof.density
    gt = prof.grain_type
    lwc = prof.lwc
    total_h = float(h.sum())
    mean_rho = float(np.sum(h * rho) / max(total_h, 1e-3))
    max_rho = float(np.max(rho))
    mean_lwc = float(np.sum(h * lwc) / max(total_h, 1e-3))
    max_lwc = float(np.max(lwc))

    cum_top = np.cumsum(h) - h
    pwl_mask = np.isin(gt, [3, 4, 5]) & (cum_top >= 0.10)
    has_buried_pwl = float(np.any(pwl_mask))
    pwl_depth = float(cum_top[pwl_mask][0]) if np.any(pwl_mask) else 2.5
    pwl_frac = float(h[np.isin(gt, [3, 4, 5])].sum() / max(total_h, 1e-3))
    new_snow_h = float(h[np.isin(gt, [0, 1])].sum())
    top_mask = cum_top < 0.50
    top50_rho = (
        float(np.sum(h[top_mask] * rho[top_mask]) / max(h[top_mask].sum(), 1e-3))
        if np.any(top_mask)
        else mean_rho
    )

    return np.array(
        [total_h, mean_rho, max_rho, top50_rho, mean_lwc, max_lwc, has_buried_pwl, pwl_depth, pwl_frac, new_snow_h],
        dtype=np.float32,
    )


def extract_fracture_diagnostics(pred: FracturePrediction, batch: SnowProfileBatch) -> np.ndarray:
    """Extract 16 interpretable slope-scale fracture-mechanics diagnostics from a NivoDiff pass."""
    trig = pred.trigger
    wind = pred.wind_slab
    bsz = trig.p_slab.shape[0]
    row_idx = torch.arange(bsz, device=trig.p_slab.device)
    dom = trig.dominant_layer_idx

    h_masked = batch.thickness * batch.mask.to(batch.thickness.dtype)
    z_top = torch.cumsum(h_masked, dim=-1) - h_masked
    wl_depth = z_top[row_idx, dom]

    p_init_thin_dom = trig.p_init_layer[row_idx, dom]
    p_init_amb_dom = trig.p_init_mean_depth[row_idx, dom]
    thin_spot_gap = p_init_thin_dom - p_init_amb_dom
    p_prop_dom = trig.p_prop_layer[row_idx, dom]
    log_ssk_dom = torch.log(torch.clamp(trig.skier_stability_mean[row_idx, dom], min=1.0e-3))
    log_ac_dom = torch.log(torch.clamp(trig.critical_crack_length[row_idx, dom], min=1.0e-3))

    valid = batch.mask.clone()
    if valid.shape[1] > 0:
        valid[:, 0] = False
    # Exclude layers outside the active candidate weak-layer window (zeroed in p_init_mean_depth)
    active_wl = valid & (trig.p_init_mean_depth > 0.0)
    use_mask = torch.where(active_wl.any(dim=-1, keepdim=True), active_wl, valid)
    ssk_inf = trig.skier_stability_mean.masked_fill(~use_mask, 1.0e3)
    ac_inf = trig.critical_crack_length.masked_fill(~use_mask, 1.0e2)
    log_ssk_min = torch.log(torch.clamp(ssk_inf.min(dim=-1).values, min=1.0e-3))
    log_ac_min = torch.log(torch.clamp(ac_inf.min(dim=-1).values, min=1.0e-3))
    max_p_prop = trig.p_prop_layer.max(dim=-1).values

    feats = torch.stack(
        [
            trig.p_slab,
            trig.p_skier_slab,
            trig.p_natural_slab,
            p_init_thin_dom,
            p_init_amb_dom,
            thin_spot_gap,
            p_prop_dom,
            max_p_prop,
            log_ssk_dom,
            log_ssk_min,
            log_ac_dom,
            log_ac_min,
            wl_depth,
            wind.lee_factor,
            wind.mean_surface_delta_rho,
            wind.surface_load_multiplier,
        ],
        dim=-1,
    )
    return feats.detach().cpu().numpy().astype(np.float32)


def compute_analytical_fracture_features(
    profiles: List[SnowProfile],
    slopes: np.ndarray,
    wind_drift_raw: np.ndarray,
    lee: np.ndarray,
    sx: np.ndarray,
    snow72_raw: np.ndarray,
    use_richter_fwl: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run zero-parameter analytical physics to extract strictly leak-free fracture features."""
    m_b3 = DiffFractureSlabModel(
        terrain_dim=0,
        n_quadrature=5,
        base_sigma=0.25,
        learnable_constitutive=False,
        use_wind_slab=True,
        use_overburden_sintering=True,
        use_richter_fwl=use_richter_fwl,
    )
    m_b3.eval()
    batch = collate_profiles(profiles)
    with torch.no_grad():
        pred_b3 = m_b3(
            batch,
            torch.tensor(slopes, dtype=torch.float32),
            wind_drift_raw=torch.tensor(wind_drift_raw, dtype=torch.float32),
            lee_alignment=torch.tensor(lee, dtype=torch.float32),
            winstral_sx_deg=torch.tensor(sx, dtype=torch.float32),
            snow72_raw=torch.tensor(snow72_raw, dtype=torch.float32),
        )
        p_b3 = pred_b3.prob.numpy().astype(np.float32)
        X_phys = extract_fracture_diagnostics(pred_b3, batch)
    return p_b3, X_phys


def _blend_centered_log_odds(
    p_primary: np.ndarray,
    p_secondary: np.ndarray,
    weight_secondary: float,
    prior_logit_primary: float,
    prior_logit_secondary: float,
) -> np.ndarray:
    """Combine two platform-specific probability heads via prior-centered log-odds (Bayes factors)."""
    w = float(np.clip(weight_secondary, 0.0, 1.0))
    if w <= 0.0:
        return np.asarray(p_primary, dtype=np.float64).copy()
    p1 = np.clip(np.asarray(p_primary, dtype=np.float64), 1e-5, 1.0 - 1.0e-5)
    p2 = np.clip(np.asarray(p_secondary, dtype=np.float64), 1e-5, 1.0 - 1.0e-5)
    l1 = np.log(p1 / (1.0 - p1)) - float(prior_logit_primary)
    l2 = np.log(p2 / (1.0 - p2)) - float(prior_logit_secondary)
    z = (1.0 - w) * l1 + w * l2 + float(prior_logit_primary)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))


@dataclass
class HybridLiveBundle:
    """Bundled live forecaster models (differentiable physics + hybrid GBDTs),
    plus strictly monotonic OOF Platt calibrators mapping scores to empirical probabilities.
    """

    b4_model: DiffFractureSlabModel
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    b8_gbdt: Optional[Any] = None
    b9_gbdt: Optional[Any] = None
    b8_gbdt_skitour: Optional[Any] = None
    b9_gbdt_skitour: Optional[Any] = None
    b8_weight_skitour: float = 0.0
    b9_weight_skitour: float = 0.0
    prior_logit_c2c: float = -2.0708
    prior_logit_skitour: float = -3.5418
    uses_native_stability: bool = False
    uses_surface_kinematics: bool = False
    uses_weac3: bool = False
    uses_nivose_ri: bool = False
    uses_richter_in_analytical: bool = False
    uses_snowpack_dynamics: bool = False
    snowpack_dynamics_cols: Tuple[str, ...] = ()
    uses_bera_text: bool = False
    uses_bera_trends: bool = False
    bera_text_cols: Tuple[str, ...] = ()
    bera_tfidf_scorer: Optional[Any] = None
    b1_scaler: Optional[Any] = None
    b1_logreg: Optional[Any] = None
    b8_calibrator: Optional[Any] = None
    b9_calibrator: Optional[Any] = None
    b8_weight_b4: float = 0.30
    b9_weight_bera: float = 0.50
    b9_weight_b4: float = 0.0

    def __post_init__(self) -> None:
        for name, m_c, m_s in (
            ("B8", self.b8_gbdt, self.b8_gbdt_skitour),
            ("B9", self.b9_gbdt, self.b9_gbdt_skitour),
        ):
            if m_c is not None and m_s is not None:
                nc = getattr(m_c, "n_features_in_", None)
                ns = getattr(m_s, "n_features_in_", None)
                if nc is not None and ns is not None and int(nc) != int(ns):
                    raise ValueError(f"{name} head feature mismatch: primary expects {nc}, skitour expects {ns}")

    def predict_b8_proba(self, X_hyb: np.ndarray) -> np.ndarray:
        """Evaluate B8 GBDT (+ optional Skitour Bayes-factor head) on a 0%-BERA feature matrix."""
        if self.b8_gbdt is None:
            raise RuntimeError("HybridLiveBundle.predict_b8_proba called without b8_gbdt")
        p_b8_g = self.b8_gbdt.predict_proba(X_hyb)[:, 1].astype(np.float64)
        if self.b8_gbdt_skitour is not None and self.b8_weight_skitour > 0.0:
            p_st8 = self.b8_gbdt_skitour.predict_proba(X_hyb)[:, 1].astype(np.float64)
            p_b8_g = _blend_centered_log_odds(
                p_b8_g, p_st8, self.b8_weight_skitour, self.prior_logit_c2c, self.prior_logit_skitour
            )
        return p_b8_g

    def predict_b9_proba(self, X_full: np.ndarray) -> np.ndarray:
        """Evaluate B9 GBDT (+ optional Skitour Bayes-factor head) on a pre-assembled full feature matrix."""
        if self.b9_gbdt is None:
            raise RuntimeError("HybridLiveBundle.predict_b9_proba called without b9_gbdt")
        p_b9_g = self.b9_gbdt.predict_proba(X_full)[:, 1].astype(np.float64)
        if self.b9_gbdt_skitour is not None and self.b9_weight_skitour > 0.0:
            p_st9 = self.b9_gbdt_skitour.predict_proba(X_full)[:, 1].astype(np.float64)
            p_b9_g = _blend_centered_log_odds(
                p_b9_g, p_st9, self.b9_weight_skitour, self.prior_logit_c2c, self.prior_logit_skitour
            )
        return p_b9_g

    def predict_grid(
        self,
        profiles: List[SnowProfile],
        slopes: np.ndarray,
        X_tw_raw: np.ndarray,
        wind_drift_raw: np.ndarray,
        lee: np.ndarray,
        sx: np.ndarray,
        snow72_raw: np.ndarray,
        X_bera_raw: Optional[np.ndarray] = None,
        X_native_raw: Optional[np.ndarray] = None,
        X_kin_raw: Optional[np.ndarray] = None,
        X_nivose_raw: Optional[np.ndarray] = None,
        X_bera_text_raw: Optional[np.ndarray] = None,
        X_sp_dynamics_raw: Optional[np.ndarray] = None,
        X_bera_trends_raw: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Run differentiable physics + hybrid models + empirical probabilities on a slope grid."""
        batch = collate_profiles(profiles)
        tw_scaled = (X_tw_raw.astype(np.float32) - self.scaler_mean) / np.maximum(self.scaler_scale, 1e-6)
        with torch.no_grad():
            pred_b4 = self.b4_model(
                batch,
                torch.tensor(slopes, dtype=torch.float32),
                terrain_features=torch.tensor(tw_scaled, dtype=torch.float32),
                wind_drift_raw=torch.tensor(wind_drift_raw, dtype=torch.float32),
                lee_alignment=torch.tensor(lee, dtype=torch.float32),
                winstral_sx_deg=torch.tensor(sx, dtype=torch.float32),
                snow72_raw=torch.tensor(snow72_raw, dtype=torch.float32),
            )
        p_b4 = pred_b4.trigger.p_slab.detach().cpu().numpy().astype(np.float64)

        X_hyb: Optional[np.ndarray] = None
        if self.b8_gbdt is not None or self.b9_gbdt is not None:
            X_snow = np.vstack([extract_snowpack_summary_features(p) for p in profiles])
            _, X_phys_b3 = compute_analytical_fracture_features(
                profiles=profiles,
                slopes=slopes,
                wind_drift_raw=wind_drift_raw,
                lee=lee,
                sx=sx,
                snow72_raw=snow72_raw,
                use_richter_fwl=self.uses_richter_in_analytical,
            )
            parts = [X_snow, X_tw_raw.astype(np.float32), X_phys_b3]
            if self.uses_native_stability:
                if X_native_raw is not None:
                    parts.append(X_native_raw.astype(np.float32))
                else:
                    parts.append(np.full((len(profiles), 5), np.nan, dtype=np.float32))
            if self.uses_surface_kinematics:
                if X_kin_raw is not None:
                    parts.append(X_kin_raw.astype(np.float32))
                else:
                    from nivodiff.data.native_stability import compute_ski_penetration_from_profile
                    kin_fb = np.full((len(profiles), 2), np.nan, dtype=np.float32)
                    kin_fb[:, 1] = [compute_ski_penetration_from_profile(p) for p in profiles]
                    parts.append(kin_fb)
            if self.uses_weac3:
                from nivodiff.physics.anticrack import compute_weac_mixed_mode_features
                parts.append(compute_weac_mixed_mode_features(profiles, slopes))
            if self.uses_nivose_ri:
                if X_nivose_raw is not None:
                    parts.append(np.asarray(X_nivose_raw, dtype=np.float32))
                else:
                    parts.append(np.zeros((len(profiles), 8), dtype=np.float32))
            if self.uses_snowpack_dynamics:
                n_dyn = len(self.snowpack_dynamics_cols) or 6
                if X_sp_dynamics_raw is not None:
                    parts.append(np.asarray(X_sp_dynamics_raw, dtype=np.float32)[:, :n_dyn])
                else:
                    parts.append(np.zeros((len(profiles), n_dyn), dtype=np.float32))
            X_hyb = np.hstack(parts).astype(np.float32)

        if self.b8_gbdt is not None and X_hyb is not None:
            p_phys_gbdt = self.predict_b8_proba(X_hyb)
            p_b8 = self.b8_weight_b4 * p_b4 + (1.0 - self.b8_weight_b4) * p_phys_gbdt
        else:
            p_phys_gbdt = p_b4.copy()
            p_b8 = p_b4.copy()

        if self.b1_scaler is not None and self.b1_logreg is not None and X_bera_raw is not None:
            n_b1 = int(getattr(self.b1_scaler, "n_features_in_", X_bera_raw.shape[1]))
            xb = X_bera_raw[:, :n_b1].astype(np.float32)
            p_b1 = self.b1_logreg.predict_proba(self.b1_scaler.transform(xb))[:, 1].astype(np.float64)
        else:
            p_b1 = None

        if self.b9_gbdt is not None and X_hyb is not None and X_bera_raw is not None:
            xb_all = X_bera_raw.astype(np.float32)
            n_need = int(getattr(self.b9_gbdt, "n_features_in_", X_hyb.shape[1] + xb_all.shape[1])) - X_hyb.shape[1]
            if self.uses_bera_text and X_bera_text_raw is not None:
                if xb_all.shape[1] < 5:
                    pad5 = np.column_stack([xb_all[:, 0], np.zeros(len(xb_all), dtype=np.float32)])
                    xb_all = np.hstack([xb_all, pad5[:, : 5 - xb_all.shape[1]]])
                xb_all = np.hstack([xb_all[:, :5], np.asarray(X_bera_text_raw, dtype=np.float32)])
            if self.uses_bera_trends and X_bera_trends_raw is not None:
                xb_all = np.hstack([xb_all, np.asarray(X_bera_trends_raw, dtype=np.float32)])
            if xb_all.shape[1] < n_need:
                # Backward-compatible pad for legacy callers
                if xb_all.shape[1] < 5:
                    pad5 = np.column_stack([xb_all[:, 0], np.zeros(len(xb_all), dtype=np.float32)])
                    xb_all = np.hstack([xb_all, pad5[:, : min(5, n_need) - xb_all.shape[1]]])
                if xb_all.shape[1] < n_need:
                    xb_all = np.hstack([xb_all, np.zeros((len(xb_all), n_need - xb_all.shape[1]), dtype=np.float32)])
            elif xb_all.shape[1] > n_need:
                xb_all = xb_all[:, :n_need]
            X_full = np.hstack([X_hyb, xb_all])
            p_b9_g = self.predict_b9_proba(X_full)
            p_b9 = self.b9_weight_b4 * p_b4 + (1.0 - self.b9_weight_b4) * p_b9_g
        elif p_b1 is not None:
            p_b9 = self.b9_weight_bera * p_b1 + (1.0 - self.b9_weight_bera) * p_b8
        else:
            p_b9 = p_b8.copy()

        p_b8_emp = self.b8_calibrator.predict(p_b8) if self.b8_calibrator is not None else p_b8.copy()
        p_b9_emp = self.b9_calibrator.predict(p_b9) if self.b9_calibrator is not None else p_b9.copy()

        return {
            "pred_b4": pred_b4,
            "p_b4": p_b4,
            "p_phys_gbdt": p_phys_gbdt,
            "p_b8": p_b8,
            "p_b8_emp": p_b8_emp,
            "p_b1": p_b1,
            "p_b9": p_b9,
            "p_b9_emp": p_b9_emp,
        }
