"""Unit tests for NivoDiff v4 prior-centered log-odds two-head (Camptocamp + Skitour) ensemble."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from nivodiff.data.snowpack_io import SnowProfile
from nivodiff.models.fracture_net import DiffFractureSlabModel
from nivodiff.models.hybrid import HybridLiveBundle, _blend_centered_log_odds


class _ConstClassifier:
    def __init__(self, p: float, n_features_in: int) -> None:
        self.p = float(p)
        self.n_features_in_ = int(n_features_in)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        n = len(X)
        out = np.empty((n, 2), dtype=np.float64)
        out[:, 1] = self.p
        out[:, 0] = 1.0 - self.p
        return out


def test_centered_log_odds_neutral_and_monotonic():
    b_c2c = float(np.log(0.112 / (1.0 - 0.112)))
    b_st = float(np.log(0.028 / (1.0 - 0.028)))

    # w=0 reproduces primary identically
    p1 = np.array([0.05, 0.112, 0.30, 0.70])
    p2 = np.array([0.01, 0.028, 0.10, 0.25])
    assert np.allclose(_blend_centered_log_odds(p1, p2, 0.0, b_c2c, b_st), p1)

    # Neutral inputs on both platforms (Bayes factor = 1) preserve C2C base rate for any w
    for w in (0.0, 0.3, 0.5, 1.0):
        res = _blend_centered_log_odds(np.array([0.112]), np.array([0.028]), w, b_c2c, b_st)
        assert res[0] == pytest.approx(0.112, abs=1e-6)

    # Strictly increasing in secondary head probability
    p_lo = _blend_centered_log_odds(np.array([0.15]), np.array([0.01]), 0.30, b_c2c, b_st)[0]
    p_hi = _blend_centered_log_odds(np.array([0.15]), np.array([0.12]), 0.30, b_c2c, b_st)[0]
    assert p_hi > p_lo


def test_hybrid_bundle_two_head_vs_single_head_compat():
    torch.manual_seed(0)
    prof = SnowProfile(
        thickness=np.array([0.25, 0.05, 0.60], dtype=np.float32),
        density=np.array([160.0, 110.0, 290.0], dtype=np.float32),
        temperature=np.array([268.0, 267.0, 270.0], dtype=np.float32),
        grain_size=np.array([0.5, 2.2, 0.8], dtype=np.float32),
        grain_type=np.array([1, 3, 2], dtype=np.int64),
        lwc=np.zeros(3, dtype=np.float32),
    )
    b4 = DiffFractureSlabModel(terrain_dim=15, n_quadrature=5, learn_terrain_variability=False)
    b4.eval()
    common = dict(
        b4_model=b4,
        scaler_mean=np.zeros(15, dtype=np.float32),
        scaler_scale=np.ones(15, dtype=np.float32),
        b8_gbdt=_ConstClassifier(0.20, 51),
        b9_gbdt=_ConstClassifier(0.20, 56),
        uses_native_stability=True,
        uses_surface_kinematics=True,
        uses_weac3=True,
        b8_weight_b4=0.0,
        b9_weight_b4=0.0,
    )
    kw = dict(
        profiles=[prof],
        slopes=np.array([38.0], dtype=np.float32),
        X_tw_raw=np.zeros((1, 15), dtype=np.float32),
        wind_drift_raw=np.array([5.0], dtype=np.float32),
        lee=np.array([0.5], dtype=np.float32),
        sx=np.array([4.0], dtype=np.float32),
        snow72_raw=np.array([20.0], dtype=np.float32),
        X_bera_raw=np.array([[3.0, 1.0, 3.0, 3.0, 0.0]], dtype=np.float32),
    )

    single = HybridLiveBundle(**common).predict_grid(**kw)
    assert single["p_b9"][0] == pytest.approx(0.20, abs=1e-6)

    bundle_two = HybridLiveBundle(
        **common,
        b8_gbdt_skitour=_ConstClassifier(0.15, 51),
        b9_gbdt_skitour=_ConstClassifier(0.15, 56),
        b8_weight_skitour=0.30,
        b9_weight_skitour=0.30,
        prior_logit_c2c=float(np.log(0.112 / 0.888)),
        prior_logit_skitour=float(np.log(0.028 / 0.972)),
    )
    two_head = bundle_two.predict_grid(**kw)
    assert two_head["p_b9"][0] > single["p_b9"][0]
    assert two_head["p_b8"][0] > single["p_b8"][0]
    assert 0.0 < two_head["p_b9"][0] < 1.0

    # Full-resolution grid builder uses predict_b9_proba / predict_b8_proba: verify exact parity with predict_grid
    p9_direct = bundle_two.predict_b9_proba(np.zeros((1, 56), dtype=np.float32))
    p8_direct = bundle_two.predict_b8_proba(np.zeros((1, 51), dtype=np.float32))
    assert p9_direct[0] == pytest.approx(two_head["p_b9"][0], abs=1e-7)
    assert p8_direct[0] == pytest.approx(two_head["p_phys_gbdt"][0], abs=1e-7)

    # Mismatched feature counts between primary and Skitour heads must fail fast at bundle construction
    with pytest.raises(ValueError, match="feature mismatch"):
        HybridLiveBundle(
            **common,
            b9_gbdt_skitour=_ConstClassifier(0.15, 55),
            b9_weight_skitour=0.30,
        )


def test_live_base_ref_elevation_stratification_and_split_band_isolation():
    """Verify server.js elevation-stratified live baseline removes ~2150m tree steps and never copies r1 into r2."""
    import os
    from pathlib import Path
    import subprocess

    webapp_dir = Path(__file__).resolve().parents[1] / "webapp"
    js = r"""
    const assert = require("assert");
    const srv = require("./server");
    const { computeLiveBaseRefTable, liveBaseRefProb } = srv;

    // Synthetic 20x20 grid (stride=12):
    // Massif 0 (r1=3, r2=3, alt=null): low elevations (1500m) have p=0.13 (byte=65), high elevations (2400m) have p=0.25 (byte=125)
    // Massif 1 (r1=1, r2=3, alt=2300): band 0 (1500m) has 100 pixels with p=0.05 (byte=25), band 1 (>=2300m) has 0 pixels
    const ny = 20, nx = 20, stride = 12;
    const buf = Buffer.alloc(ny * nx * stride, 0);
    for (let i = 0; i < ny * nx; i++) {
      const o = i * stride;
      if (i < 300) {
        const z = i < 150 ? 1500 : 2400;
        buf[o] = z & 0xff;
        buf[o + 1] = (z >> 8) & 0xff;
        buf[o + 5] = 0;
        buf[o + 6] = i < 150 ? 65 : 125;
      } else {
        const z = 1500;
        buf[o] = z & 0xff;
        buf[o + 1] = (z >> 8) & 0xff;
        buf[o + 5] = 1;
        buf[o + 6] = 25;
      }
    }
    const baseMassifs = [
      { key: "m0", r1: 3, r2: 3, alt: null, lat: 42.8, lon: 0.6 },
      { key: "m1", r1: 1, r2: 3, alt: 2300, lat: 45.3, lon: 5.8 },
    ];
    const tbl = computeLiveBaseRefTable(buf, ny, nx, stride, baseMassifs, 46.0, 0.0, 100.0, 100.0, 0, 0);
    const reg = { pLiveRefTable: tbl };

    // 1) Massif 0: 1500m must anchor near 0.13, 2500m (center of 2400+ bin) near 0.25, and 2000m smoothly in between
    const refLo = liveBaseRefProb(reg, 0, baseMassifs[0], 1500, 42.8, 0.6);
    const refMid = liveBaseRefProb(reg, 0, baseMassifs[0], 2000, 42.8, 0.6);
    const refHi = liveBaseRefProb(reg, 0, baseMassifs[0], 2500, 42.8, 0.6);
    assert.ok(Math.abs(refLo - 0.13) < 0.005, `Expected ~0.13 at 1500m, got ${refLo}`);
    assert.ok(refMid > 0.17 && refMid < 0.21, `Expected smooth interior interpolation at 2000m, got ${refMid}`);
    assert.ok(Math.abs(refHi - 0.25) < 0.005, `Expected ~0.25 at 2500m, got ${refHi}`);

    // 2) Massif 1 (r1=1 < 2300m, r2=3 >= 2300m): empty band 1 must NOT copy band 0's 0.05; must fall back to BERA_REF_PROB[3]=0.155
    const refM1Lo = liveBaseRefProb(reg, 1, baseMassifs[1], 1500, 45.3, 5.8);
    const refM1Hi = liveBaseRefProb(reg, 1, baseMassifs[1], 2350, 45.3, 5.8);
    assert.ok(Math.abs(refM1Lo - 0.05) < 0.005, `Expected ~0.05 in band 0, got ${refM1Lo}`);
    assert.ok(Math.abs(refM1Hi - 0.155) < 0.005, `Expected BERA_REF_PROB[3]=0.155 fallback in empty r2 band, got ${refM1Hi}`);
    console.log("LIVE_REF_UNIT_OK");
    """
    proc = subprocess.run(
        ["node", "-e", js],
        cwd=str(webapp_dir),
        env={**os.environ, "NIVODIFF_SKIP_GRIDS": "1"},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "LIVE_REF_UNIT_OK" in proc.stdout

