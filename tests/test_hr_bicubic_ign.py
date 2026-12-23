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


def test_ign_8m_horn_continuity_worker_sab_lru_and_fallback() -> None:
    """Verify IGN native EPSG:4326 Horn 3x3 dx/dy scaling, C0 cross-border continuity, SharedArrayBuffer worker roundtrip, fast tile sampler, nodata fallback, LRU cap, and in-flight dedup."""
    js = r"""
    const assert = require("assert");
    const ign = require("./ign_dem");

    const {
      META_SIZE,
      RAW_PAD,
      SPAN_DEG,
      EARTH_M_PER_DEG,
      latLonToMetaKey,
      metaTileBboxDeg,
      computeHornSlopeAspectFromBil,
      sampleMetaTileAtPixel,
      sampleMetaTileForTile,
      serializePatchForWorker,
      hydrateWorkerPatch,
      createIgnDemCache,
    } = ign;

    const size = 32;
    const rawW = size + 2 * RAW_PAD;
    const stepDeg = SPAN_DEG / size;
    const { mx: mx0, my: my0 } = latLonToMetaKey(45.15, 5.95); // Belledonne

    function makePlaneBil(mx, my, gx, gy, fnExtra = null) {
      const { latMax, lonMin } = metaTileBboxDeg(mx, my);
      const { latMax: latRef, lonMin: lonRef } = metaTileBboxDeg(mx0, my0);
      const f32 = new Float32Array(rawW * rawW);
      for (let rr = 0; rr < rawW; rr++) {
        const innerR = rr - RAW_PAD;
        const lat = latMax - (innerR + 0.5) * stepDeg;
        const cosLat = Math.cos((lat * Math.PI) / 180.0);
        for (let cc = 0; cc < rawW; cc++) {
          const innerC = cc - RAW_PAD;
          const lon = lonMin + (innerC + 0.5) * stepDeg;
          let z = 2000 + gx * (lon - lonRef) * EARTH_M_PER_DEG * cosLat + gy * (lat - latRef) * EARTH_M_PER_DEG;
          if (fnExtra) z = fnExtra(lat, lon, z, rr, cc);
          f32[rr * rawW + cc] = z;
        }
      }
      return Buffer.from(f32.buffer);
    }

    // 1) Exact 35 deg slope facing each cardinal direction (N=0, E=90, S=180, W=270) + SharedArrayBuffer backing
    const t35 = Math.tan((35.0 * Math.PI) / 180.0);
    const cases = [
      { name: "North", gx: 0, gy: -t35, expAsp: 0 },
      { name: "East",  gx: -t35, gy: 0, expAsp: 90 },
      { name: "South", gx: 0, gy: t35, expAsp: 180 },
      { name: "West",  gx: t35, gy: 0, expAsp: 270 },
    ];
    const outPair = new Float64Array(2);
    for (const tc of cases) {
      const bil = makePlaneBil(mx0, my0, tc.gx, tc.gy);
      const tile = computeHornSlopeAspectFromBil(bil, mx0, my0, size);
      assert.ok(tile.sab instanceof SharedArrayBuffer, "Tile must be backed by SharedArrayBuffer");
      const s = sampleMetaTileAtPixel(tile, 15.5, 15.5);
      assert.ok(s !== null, `${tc.name}: expected valid sample`);
      assert.ok(Math.abs(s.slope - 35.0) <= 0.6, `${tc.name}: expected slope ~35 deg, got ${s.slope}`);
      const dAsp = Math.min(Math.abs(s.aspect - tc.expAsp), 360 - Math.abs(s.aspect - tc.expAsp));
      assert.ok(dAsp <= 2.1, `${tc.name}: expected aspect ~${tc.expAsp}, got ${s.aspect}`);

      // Verify zero-copy worker roundtrip + fast tile sampler parity
      const hydrated = hydrateWorkerPatch(serializePatchForWorker({ mx0, my0, nX: 1, nY: 1, tiles: [tile] }));
      assert.strictEqual(hydrated.tiles[0].buf.buffer, tile.sab, "Worker patch must reuse same SharedArrayBuffer");
      assert.strictEqual(sampleMetaTileForTile(hydrated.tiles[0], 15.5, 15.5, false, outPair), true);
      assert.ok(Math.abs(outPair[0] - s.slope) < 1e-9);
      assert.ok(Math.abs(outPair[1] - s.aspect) < 1e-9);
    }

    // 1b) Fast tile sampler flat-slope skip (< 30 deg without runout -> outPair[1] === -2)
    const flatTile = computeHornSlopeAspectFromBil(makePlaneBil(mx0, my0, 0, -Math.tan((15.0 * Math.PI) / 180.0)), mx0, my0, size);
    assert.strictEqual(sampleMetaTileForTile(flatTile, 15.5, 15.5, false, outPair), true);
    assert.strictEqual(outPair[1], -2, "Expected -2 fast skip sentinel on flat slope without runout");
    assert.strictEqual(sampleMetaTileForTile(flatTile, 15.5, 15.5, true, outPair), true);
    assert.ok(outPair[1] >= 0, "Runout-needed flat pixel must still compute aspect");

    // 2) C0/C1 continuity across adjacent EPSG:4326 meta-tiles (mx0, my0) and (mx0+1, my0) on a curved ridge
    const ridgeFn = (lat, lon, z) => z + 80 * Math.sin(lon * 80) * Math.cos(lat * 80);
    const tileL = computeHornSlopeAspectFromBil(makePlaneBil(mx0, my0, 0.4, -0.3, ridgeFn), mx0, my0, size);
    const tileR = computeHornSlopeAspectFromBil(makePlaneBil(mx0 + 1, my0, 0.4, -0.3, ridgeFn), mx0 + 1, my0, size);
    for (let mr = 2.25; mr < size - 2; mr += 3.5) {
      const sL = sampleMetaTileAtPixel(tileL, mr, size - 0.5);
      const sR = sampleMetaTileAtPixel(tileR, mr, -0.5);
      assert.ok(sL && sR, "Border samples must be valid");
      assert.ok(Math.abs(sL.slope - sR.slope) < 1e-6, `Slope seam across meta-tile border: ${sL.slope} vs ${sR.slope}`);
      const dAsp = Math.min(Math.abs(sL.aspect - sR.aspect), 360 - Math.abs(sL.aspect - sR.aspect));
      assert.ok(dAsp < 1e-4, `Aspect seam across meta-tile border: ${sL.aspect} vs ${sR.aspect}`);
    }

    // 2b) Clamped Catmull-Rom zero-overshoot check on sharp 10 deg -> 50 deg cliff step inside meta-tile
    const stepTile = computeHornSlopeAspectFromBil(makePlaneBil(mx0, my0, 0, 0), mx0, my0, size);
    for (let or = 0; or < stepTile.outSize; or++) {
      for (let oc = 0; oc < stepTile.outSize; oc++) {
        const o = (or * stepTile.outSize + oc) * 2;
        stepTile.buf[o] = oc < 16 ? 20 : 100; // 10 deg vs 50 deg (0.5 deg units)
        stepTile.buf[o + 1] = 0;
      }
    }
    for (let t = 0.05; t < 1.0; t += 0.15) {
      const sFlatAdj = sampleMetaTileAtPixel(stepTile, 10.3, 14 - stepTile.outPad + t);
      assert.strictEqual(sFlatAdj.slope, 10.0, `Bicubic overshoot leaked onto flat cell: ${sFlatAdj.slope}`);
      const sTrans = sampleMetaTileAtPixel(stepTile, 10.3, 15 - stepTile.outPad + t);
      assert.ok(sTrans.slope >= 10.0 && sTrans.slope <= 50.0, `Bicubic out of [10, 50]: ${sTrans.slope}`);
    }

    // 3) Nodata (-99999) returns null/false cleanly so server falls back to 30 m grid
    const bilNodata = makePlaneBil(mx0, my0, 0.5, 0, (_lat, _lon, z, rr, cc) => (rr === 10 && cc === 10 ? -99999 : z));
    const tileND = computeHornSlopeAspectFromBil(bilNodata, mx0, my0, size);
    assert.strictEqual(sampleMetaTileAtPixel(tileND, 10 - RAW_PAD, 10 - RAW_PAD), null);
    assert.strictEqual(sampleMetaTileForTile(tileND, 10 - RAW_PAD, 10 - RAW_PAD, false, outPair), false);

    // 4) Async LRU cache cap + in-flight deduplication + error cooldown fallback
    (async () => {
      const fullRawW = META_SIZE + 2 * RAW_PAD;
      const validBuf = Buffer.alloc(fullRawW * fullRawW * 4);
      const f32 = new Float32Array(validBuf.buffer);
      f32.fill(1800.0);

      let calls = 0;
      const cache = createIgnDemCache({
        enabled: true,
        maxTiles: 2,
        failCooldownMs: 60000,
        fetcher: async () => {
          calls++;
          await new Promise((r) => setTimeout(r, 15));
          return validBuf;
        },
      });

      const [a, b, c, d] = await Promise.all([
        cache.getMetaTile(mx0, my0),
        cache.getMetaTile(mx0, my0),
        cache.getMetaTile(mx0, my0),
        cache.getMetaTile(mx0, my0),
      ]);
      assert.ok(a && a === b && b === c && c === d, "Concurrent callers must share single in-flight tile");
      assert.strictEqual(calls, 1, `Expected 1 deduplicated fetch, got ${calls}`);

      await cache.getMetaTile(mx0 + 1, my0);
      await cache.getMetaTile(mx0 + 2, my0);
      const st = cache.stats();
      assert.strictEqual(st.cachedTiles, 2, `LRU must cap at 2 tiles, got ${st.cachedTiles}`);
      assert.strictEqual(st.evictions, 1, `Expected 1 eviction, got ${st.evictions}`);

      const failCache = createIgnDemCache({
        enabled: true,
        fetcher: async () => { throw new Error("timeout"); },
      });
      const resFail = await failCache.getMetaTile(mx0, my0);
      assert.strictEqual(resFail, null);
      assert.strictEqual(failCache.stats().errors, 1);

      console.log("IGN_8M_UNIT_OK");
    })().catch((err) => {
      console.error(err);
      process.exit(1);
    });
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
    assert "IGN_8M_UNIT_OK" in proc.stdout

