"""36-massif statistical & structural invariant tests for rebuilt regional binary grids.

Designed to catch unit bugs (e.g. 10x snowfall), calibration drift, border bleed from
outside-France pixels (midx == 255), NaN/Infinity propagation, and collapsed D3 massifs
before any Cloud Run deployment.

Automatically skips binary-grid checks on clean CI checkouts where gitignored ``*.bin``
files are absent, while always validating ``webapp/data/france_meta.json``.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
WEBAPP_DIR = REPO_ROOT / "webapp"
DATA_DIR = WEBAPP_DIR / "data"
META_PATH = DATA_DIR / "france_meta.json"
REQUIRED_BINS = ("alpes_grid.bin", "pyrenees_grid.bin", "corse_grid.bin")


def test_france_meta_json_structural_and_physical_invariants() -> None:
    """Validate all 36 massifs in france_meta.json (runs both locally and on GitHub CI)."""
    assert META_PATH.exists(), f"Missing {META_PATH}"
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))

    massifs = meta.get("massifs", [])
    assert len(massifs) == 36, f"Expected 36 official BRA massifs, got {len(massifs)}"

    keys = [m["key"] for m in massifs]
    assert len(set(keys)) == 36, "Duplicate massif keys in france_meta.json"

    for m in massifs:
        key = m["key"]
        for fld in ("r1", "r2", "rmax"):
            val = m.get(fld)
            assert isinstance(val, int) and 1 <= val <= 5, f"{key}.{fld} out of 1..5: {val}"

        # alt must be None (no elevation split) or a realistic mountain altitude (500..4000 m)
        alt = m.get("alt")
        assert alt is None or (isinstance(alt, (int, float)) and 500 <= alt <= 4000), f"{key}.alt invalid: {alt}"

        # Catch Open-Meteo unit regressions (e.g. 10x cm->mm bug producing 300+ mm in 72h routinely)
        sn72 = float(m.get("snow72", 0.0))
        assert 0.0 <= sn72 <= 250.0, f"{key}.snow72 out of physical bounds [0, 250] mm SWE: {sn72}"

        vw = float(m.get("vw", 0.0))
        assert 0.0 <= vw <= 65.0, f"{key}.vw out of physical bounds [0, 65] m/s: {vw}"

        wdir = float(m.get("wind_dir", 0.0))
        assert 0.0 <= wdir <= 360.0, f"{key}.wind_dir out of [0, 360]: {wdir}"

        aspects = m.get("aspects", [])
        assert isinstance(aspects, list) and len(aspects) >= 1, f"{key}.aspects empty"


def test_all36_massifs_binary_grid_statistical_invariants() -> None:
    """Verify centering, non-degeneracy, finiteness, and border safety across all 36 massifs."""
    missing = [b for b in REQUIRED_BINS if not (DATA_DIR / b).exists()]
    if missing:
        pytest.skip(f"Binary grids not present on clean checkout ({missing}); run build_webapp_france_grids.py first.")

    js_audit = r"""
    const assert = require("assert");
    const srv = require("./server");
    const { REGIONS, bra } = srv;
    const massifs = bra.state.liveMassifs;
    assert.strictEqual(massifs.length, 36, `Expected 36 massifs, got ${massifs.length}`);

    const stats = Array.from({ length: massifs.length }, () => ({
      allLive: [],
      snowLive: [],
      allD3: [],
      snowD3: [],
      nans: 0,
      oobErrors: 0,
    }));

    let borderChecked = 0;
    let borderBleeds = 0;

    for (const reg of REGIONS) {
      const { buf, ny, nx, stride, latMax, lonMin, rScale, cScale, rOff, cOff } = reg;
      const stepR = Math.max(1, Math.floor(ny / 140));
      const stepC = Math.max(1, Math.floor(nx / 140));

      for (let r = 0; r < ny; r += stepR) {
        const lat = latMax - (r + rOff) / rScale;
        const rowOff = r * nx;
        for (let c = 0; c < nx; c += stepC) {
          const o = (rowOff + c) * stride;
          const midx = buf[o + 5];
          if (midx >= massifs.length) continue;
          const z = buf[o] | (buf[o + 1] << 8);
          const lon = lonMin + (c + cOff) / cScale;

          const pL = srv.samplePoint(lat, lon, "live", "large_spaced", false);
          const pD = srv.samplePoint(lat, lon, "d3", "large_spaced", false);
          if (!pL || !pD) {
            stats[midx].oobErrors++;
            continue;
          }
          const finite =
            Number.isFinite(pL.dLocal) && Number.isFinite(pL.dLocalRaw) && Number.isFinite(pL.rrNivo) &&
            Number.isFinite(pD.dLocal) && Number.isFinite(pD.dLocalRaw) && Number.isFinite(pD.rrNivo) &&
            Number.isFinite(pL.slope) && Number.isFinite(pL.aspect) && Number.isFinite(pL.sx);
          if (!finite) {
            stats[midx].nans++;
            continue;
          }

          if (z >= 1200) {
            stats[midx].allLive.push(pL.dLocalRaw - pL.danger);
            stats[midx].allD3.push(pD.dLocalRaw - pD.danger);
          }
          if (!pL.isSnowFree) {
            stats[midx].snowLive.push(pL.dLocalRaw - pL.danger);
          }
          if (!pD.isSnowFree) {
            stats[midx].snowD3.push(pD.dLocalRaw - pD.danger);
          }

          // Border-bleed invariant: pixel inside massif directly adjacent to outside-France (midx === 255)
          const isBorder =
            (r > 0 && buf[((r - 1) * nx + c) * stride + 5] === 255) ||
            (r + 1 < ny && buf[((r + 1) * nx + c) * stride + 5] === 255) ||
            (c > 0 && buf[(rowOff + c - 1) * stride + 5] === 255) ||
            (c + 1 < nx && buf[(rowOff + c + 1) * stride + 5] === 255);
          if (isBorder && z >= 1400) {
            borderChecked++;
            // Sample slightly shifted toward the fractional cell boundary where bilinear weights mix neighbors
            const pEdge = srv.samplePoint(lat - 0.00025, lon + 0.00025, "d3", "large_spaced", false);
            if (pEdge && !pEdge.outOfBounds) {
              if (!Number.isFinite(pEdge.mLocal) || pEdge.mLocal < 0.45 - 1e-6 || pEdge.dLocal < 1.0) {
                borderBleeds++;
              }
            }
          }
        }
      }
    }

    const quantile = (arr, q) => {
      const s = arr.slice().sort((a, b) => a - b);
      return s[Math.min(s.length - 1, Math.floor(s.length * q))];
    };

    const failures = [];
    for (let i = 0; i < massifs.length; i++) {
      const mk = massifs[i].key;
      const st = stats[i];
      if (st.nans > 0) failures.push(`${mk}: ${st.nans} NaN/Inf samples`);
      if (st.oobErrors > 0) failures.push(`${mk}: ${st.oobErrors} unexpected null samplePoint inside polygon`);

      // 1) All-terrain (>= 1200 m) centering: catches unit bugs & global reference drift tightly
      if (st.allLive.length >= 25) {
        const medAllL = quantile(st.allLive, 0.5);
        if (Math.abs(medAllL) > 0.30) {
          failures.push(`${mk}: all-terrain live median bias ${medAllL.toFixed(3)} exceeds +/-0.30`);
        }
      }
      if (st.allD3.length >= 25) {
        const medAllD = quantile(st.allD3, 0.5);
        if (Math.abs(medAllD) > 0.30) {
          failures.push(`${mk}: all-terrain D3 median bias ${medAllD.toFixed(3)} exceeds +/-0.30`);
        }
        // Spatial contrast must not collapse to a constant
        const spreadD = quantile(st.allD3, 0.95) - quantile(st.allD3, 0.05);
        if (spreadD < 0.15) {
          failures.push(`${mk}: D3 spatial spread (p95-p05=${spreadD.toFixed(3)}) collapsed < 0.15`);
        }
      }

      // 2) Snow-covered slopes: allows legitimate high-snowline / topographic asymmetry up to +/-0.60
      if (st.snowLive.length >= 20) {
        const medSnowL = quantile(st.snowLive, 0.5);
        if (Math.abs(medSnowL) > 0.60) {
          failures.push(`${mk}: snow-covered live median bias ${medSnowL.toFixed(3)} exceeds +/-0.60`);
        }
      }
      if (st.snowD3.length >= 20) {
        const medSnowD = quantile(st.snowD3, 0.5);
        if (Math.abs(medSnowD) > 0.45) {
          failures.push(`${mk}: snow-covered D3 median bias ${medSnowD.toFixed(3)} exceeds +/-0.45`);
        }
      }
    }

    assert.ok(borderChecked >= 50, `Expected >= 50 border pixels checked, got ${borderChecked}`);
    assert.strictEqual(borderBleeds, 0, `Detected ${borderBleeds} border bilinear bleeds`);
    assert.strictEqual(failures.length, 0, `36-massif invariant violations:\n  - ${failures.join("\n  - ")}`);
    console.log(`ALL_36_MASSIF_INVARIANTS_OK (borderChecked=${borderChecked})`);
    """

    proc = subprocess.run(
        ["node", "-e", js_audit],
        cwd=str(WEBAPP_DIR),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"36-massif grid invariants failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ALL_36_MASSIF_INVARIANTS_OK" in proc.stdout
