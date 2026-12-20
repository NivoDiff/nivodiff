"""Regression tests for native 30 m sparse NDHR grids, clamped Catmull-Rom bicubic
interpolation, zero massif-border bleed, and IGN Geoplateforme WMTS basemap/slopes wiring.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[1]
WEBAPP_DIR = REPO_ROOT / "webapp"


def test_sparse_ndhr_and_clamped_bicubic_no_overshoot_or_bleed() -> None:
    """Verify sparse NDHR decoding, clamped bicubic monotonicity, and same-massif border isolation."""
    js = r"""
    const assert = require("assert");
    const srv = require("./server");
    const { parseHrGrid, sampleHrSlope, sampleHrAspect, sampleModelBicubicU8 } = srv;

    // 1) Build a synthetic sparse NDHR 32x32 grid with blockSize=16:
    //    Block (0,0) active (slot 0) with a sharp cliff step: cols 0..7 = 5 deg, cols 8..15 = 55 deg
    //    Block (0,1), (1,0), (1,1) inactive (-1)
    const ny = 32, nx = 32, bs = 16;
    const header = Buffer.alloc(24);
    header.write("NDHR", 0, "ascii");
    header.writeUInt32LE(ny, 4);
    header.writeUInt32LE(nx, 8);
    header.writeUInt32LE(bs, 12);
    header.writeUInt32LE(1, 16);
    header.writeUInt32LE(0, 20);
    const mapBuf = Buffer.alloc(4 * 4);
    mapBuf.writeInt32LE(0, 0);
    mapBuf.writeInt32LE(-1, 4);
    mapBuf.writeInt32LE(-1, 8);
    mapBuf.writeInt32LE(-1, 12);
    const payload = Buffer.alloc(bs * bs * 2);
    for (let r = 0; r < bs; r++) {
      for (let c = 0; c < bs; c++) {
        const off = (r * bs + c) * 2;
        payload[off] = c < 8 ? 5 : 55;
        payload[off + 1] = c < 8 ? 0 : 90; // 0 deg (N) vs 180 deg (S)
      }
    }
    const hr = parseHrGrid(Buffer.concat([header, mapBuf, payload]), ny, nx);
    assert.strictEqual(hr.sparse, true);

    // Exact node lookup inside active block
    assert.strictEqual(sampleHrSlope(hr, 4, 3), 5);
    assert.strictEqual(sampleHrSlope(hr, 4, 12), 55);
    assert.strictEqual(sampleHrAspect(hr, 4, 3), 0);

    // Clamped Catmull-Rom across a 5 -> 55 cliff must stay strictly within [5, 55] (zero phantom overshoot)
    for (let t = 0.05; t < 1.0; t += 0.1) {
      const sEdge = sampleHrSlope(hr, 4.3, 6 + t); // 5 -> 5 cell adjacent to 55 cliff: must remain exact 5!
      assert.strictEqual(sEdge, 5, `Overshoot leaked onto flat 5 deg cell: ${sEdge}`);
      const sStep = sampleHrSlope(hr, 4.3, 7 + t); // transition 5 -> 55 cell
      assert.ok(sStep >= 5 && sStep <= 55, `Clamped bicubic out of [5, 55]: ${sStep}`);
    }

    // Inactive block must return -1 so caller falls back cleanly to main grid
    assert.strictEqual(sampleHrSlope(hr, 20.5, 20.5), -1);
    assert.strictEqual(sampleHrAspect(hr, 20.5, 20.5), -1);

    // 2) Legacy dense HR buffer still supported seamlessly
    const dense = Buffer.alloc(4 * 4 * 2, 0);
    for (let i = 0; i < 16; i++) { dense[i * 2] = 35; dense[i * 2 + 1] = 45; }
    const hrDense = parseHrGrid(dense, 4, 4);
    assert.strictEqual(hrDense.sparse, false);
    assert.strictEqual(sampleHrSlope(hrDense, 1.5, 1.5), 35);
    assert.ok(Math.abs(sampleHrAspect(hrDense, 1.5, 1.5) - 90) < 1e-6);

    // 3) sampleModelBicubicU8 must NEVER bleed across massif boundary (midx=255 -> value 0)
    const gNy = 6, gNx = 6, stride = 12;
    const gBuf = Buffer.alloc(gNy * gNx * stride, 0);
    for (let r = 0; r < gNy; r++) {
      for (let c = 0; c < gNx; c++) {
        const o = (r * gNx + c) * stride;
        if (c <= 3) {
          gBuf[o + 5] = 2;    // massif 2
          gBuf[o + 6] = 100;  // p = 0.20
        } else {
          gBuf[o + 5] = 255;  // outside France
          gBuf[o + 6] = 0;
        }
      }
    }
    const r0 = 2, c0 = 2, fr = 0.5, fc = 0.5;
    const o00 = (r0 * gNx + c0) * stride;
    const o10 = ((r0 + 1) * gNx + c0) * stride;
    const o01 = (r0 * gNx + c0 + 1) * stride;
    const o11 = ((r0 + 1) * gNx + c0 + 1) * stride;
    const pBorder = sampleModelBicubicU8(gBuf, gNy, gNx, stride, r0, c0, fr, fc, 2, 6, 0.25, 0.25, 0.25, 0.25, o00, o10, o01, o11, o00);
    assert.strictEqual(pBorder, 100, `Border bleed detected in bicubic model sampler: ${pBorder}`);
    console.log("HR_BICUBIC_UNIT_OK");
    """
    proc = subprocess.run(
        ["node", "-e", js],
        cwd=str(WEBAPP_DIR),
        env={**os.environ, "NIVODIFF_SKIP_GRIDS": "1"},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "HR_BICUBIC_UNIT_OK" in proc.stdout


def test_ign_wmts_basemaps_and_slopes_present_in_frontend() -> None:
    """Verify frontend exposes IGN Plan IGN v2, IGN Ortho, mutually exclusive Risk vs IGN 5 m slopes toggle, and z=16 native risk tiles."""
    html = (WEBAPP_DIR / "public" / "index.html").read_text(encoding="utf-8")
    assert "GEOGRAPHICALGRIDSYSTEMS.PLANIGNV2" in html
    assert "ORTHOIMAGERY.ORTHOPHOTOS" in html
    assert "GEOGRAPHICALGRIDSYSTEMS.SLOPES.MOUNTAIN" in html
    assert 'id="overlay-risk"' in html
    assert 'id="overlay-slopes"' in html
    assert 'id="chk-ign-slopes"' not in html
    assert "maxNativeZoom: 16" in html
