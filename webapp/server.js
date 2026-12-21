"use strict";

const express = require("express");
const fs = require("fs");
const path = require("path");
const zlib = require("zlib");
const { PNG } = require("pngjs");
const { createBraManager, dangerForElevation, snowlineForAspect } = require("./bra_updater");
const { createStatsTracker } = require("./stats");

const app = express();
app.use(express.json({ limit: "256kb" }));
const stats = createStatsTracker();

const DATA_DIR = path.join(__dirname, "data");
const FRANCE_META_PATH = path.join(DATA_DIR, "france_meta.json");
const LEGACY_META_PATH = path.join(DATA_DIR, "alpes_nord_meta.json");

const META = JSON.parse(
  fs.readFileSync(fs.existsSync(FRANCE_META_PATH) ? FRANCE_META_PATH : LEGACY_META_PATH, "utf8")
);

const COP30_PPD = 3600.0;
const D3_Z_MIN = 1400;
const D3_Z_STEP = 200;
const D3_Z_BINS = 6; // [1400-1600, 1600-1800, 1800-2000, 2000-2200, 2200-2400, 2400+]

function computeD3RefCurve(buf, ny, nx, stride) {
  const hists = Array.from({ length: D3_Z_BINS }, () => new Uint32Array(256));
  const counts = new Uint32Array(D3_Z_BINS);
  const total = ny * nx;
  for (let i = 0; i < total; i++) {
    const o = i * stride;
    if (buf[o + 5] === 255) continue;
    const z = buf[o] | (buf[o + 1] << 8);
    if (z < D3_Z_MIN) continue;
    let b = ((z - D3_Z_MIN) / D3_Z_STEP) | 0;
    if (b >= D3_Z_BINS) b = D3_Z_BINS - 1;
    hists[b][buf[o + 7]]++;
    counts[b]++;
  }
  const fallback = [0.188, 0.200, 0.230, 0.258, 0.274, 0.274];
  const curve = new Float64Array(D3_Z_BINS);
  for (let b = 0; b < D3_Z_BINS; b++) {
    const n = counts[b];
    if (n < 100) {
      curve[b] = b > 0 ? curve[b - 1] : fallback[b];
      continue;
    }
    const half = n >> 1;
    let acc = 0;
    const h = hists[b];
    for (let v = 0; v < 256; v++) {
      acc += h[v];
      if (acc >= half) {
        curve[b] = Math.max(0.05, Math.min(0.49, v / 500.0));
        break;
      }
    }
  }
  return curve;
}

function d3CurveAt(curve, zElev) {
  const f = (zElev - (D3_Z_MIN + D3_Z_STEP * 0.5)) / D3_Z_STEP;
  if (f <= 0) return curve[0];
  if (f >= D3_Z_BINS - 1) return curve[D3_Z_BINS - 1];
  const i0 = f | 0;
  const t = f - i0;
  return curve[i0] + (curve[i0 + 1] - curve[i0]) * t;
}

/**
 * Compute per-massif median D3 odds multiplier relative to the regional elevation curve so
 * Simu Risque 3 stays centered around BRA 3.0 on every massif (including shallow-pack massifs).
 */
function computeD3MassifOddsScale(buf, ny, nx, stride, curve, nMassifs) {
  const buckets = Array.from({ length: nMassifs }, () => []);
  const total = ny * nx;
  for (let i = 0; i < total; i += 4) {
    const o = i * stride;
    const mi = buf[o + 5];
    if (mi >= nMassifs) continue;
    const z = buf[o] | (buf[o + 1] << 8);
    if (z < D3_Z_MIN) continue;
    const p = Math.max(1e-3, Math.min(0.499, buf[o + 7] / 500.0));
    const pref = d3CurveAt(curve, z);
    buckets[mi].push((p / (1 - p)) / (pref / (1 - pref)));
  }
  const scale = new Float64Array(nMassifs);
  scale.fill(1.0);
  for (let mi = 0; mi < nMassifs; mi++) {
    const arr = buckets[mi];
    if (arr.length < 25) continue;
    arr.sort((a, b) => a - b);
    const med = arr[arr.length >> 1];
    if (Number.isFinite(med) && med > 0) {
      scale[mi] = Math.max(0.25, Math.min(2.5, med));
    }
  }
  return scale;
}

function d3RefProb(reg, zElev, mIdx = -1) {
  const baseP = d3CurveAt(reg.pD3Curve, zElev);
  if (mIdx < 0 || !reg.pD3MassifScale || mIdx >= reg.pD3MassifScale.length) return baseP;
  const s = reg.pD3MassifScale[mIdx];
  if (s === 1.0) return baseP;
  const odds = (baseP / (1 - baseP)) * s;
  return Math.max(0.02, Math.min(0.49, odds / (1 + odds)));
}

function massifSplitBand(m, zElev, lat, lon) {
  if (!m || m.r1 == null || m.r2 == null || m.r1 === m.r2) return 0;
  const alt = Number(m.alt || 0);
  if (alt > 0) return zElev >= alt ? 1 : 0;
  const u1 = String(m.loc1 || "").trim().toUpperCase();
  const u2 = String(m.loc2 || "").trim().toUpperCase();
  const latMid = m.lat_mid ?? m.lat;
  const lonMid = m.lon_mid ?? m.lon;
  if (lat != null && Number.isFinite(lat) && Number.isFinite(latMid)) {
    if ((u1 === "S" || u1 === "SUD") && (u2 === "N" || u2 === "NORD")) return lat > latMid ? 1 : 0;
    if ((u1 === "N" || u1 === "NORD") && (u2 === "S" || u2 === "SUD")) return lat < latMid ? 1 : 0;
  }
  if (lon != null && Number.isFinite(lon) && Number.isFinite(lonMid)) {
    if ((u1 === "E" || u1 === "EST") && (u2 === "W" || u2 === "OUEST")) return lon < lonMid ? 1 : 0;
    if ((u1 === "W" || u1 === "OUEST") && (u2 === "E" || u2 === "EST")) return lon > lonMid ? 1 : 0;
  }
  return 0;
}

const LIVE_Z_MIN = 1200;
const LIVE_Z_STEP = 200;
const LIVE_Z_BINS = 7; // [1200-1400, 1400-1600, 1600-1800, 1800-2000, 2000-2200, 2200-2400, 2400+]

/**
 * Compute pixel-mean geographic midpoints (lat_mid, lon_mid) and elevation-stratified
 * empirical median baseline pBase per (massifIndex, splitBand, zBin) at startup.
 * Stratifying by 200 m elevation bins removes the GBDT's tour-level elevation_max step
 * (~2150 m) so live local danger stays anchored to the official BRA altitude split without
 * bare-valley inflation (+0.7..+1.0 in Pyrenees) or mid-band deflation (-1.0 in Mont-Blanc).
 */
function computeLiveBaseRefTable(buf, ny, nx, stride, baseMassifs, latMax, lonMin, rScale, cScale, rOff, cOff) {
  const nMassifs = baseMassifs.length;
  const latSum = new Float64Array(nMassifs);
  const lonSum = new Float64Array(nMassifs);
  const mCounts = new Uint32Array(nMassifs);
  for (let r = 0; r < ny; r += 2) {
    const lat = latMax - (r + rOff) / rScale;
    const rowOff = r * nx;
    for (let c = 0; c < nx; c += 2) {
      const mi = buf[(rowOff + c) * stride + 5];
      if (mi >= nMassifs) continue;
      latSum[mi] += lat;
      lonSum[mi] += lonMin + (c + cOff) / cScale;
      mCounts[mi]++;
    }
  }
  for (let mi = 0; mi < nMassifs; mi++) {
    if (mCounts[mi] > 0 && baseMassifs[mi]) {
      baseMassifs[mi].lat_mid = Number((latSum[mi] / mCounts[mi]).toFixed(4));
      baseMassifs[mi].lon_mid = Number((lonSum[mi] / mCounts[mi]).toFixed(4));
    }
  }

  const nBands = nMassifs * 2;
  const nSlots = nBands * LIVE_Z_BINS;
  const binHists = new Array(nSlots);
  const binCounts = new Uint32Array(nSlots);
  const bandHists = new Array(nBands);
  const bandCounts = new Uint32Array(nBands);

  for (let r = 0; r < ny; r++) {
    const lat = latMax - (r + rOff) / rScale;
    const rowOff = r * nx;
    for (let c = 0; c < nx; c++) {
      const o = (rowOff + c) * stride;
      const mi = buf[o + 5];
      if (mi >= nMassifs) continue;
      const z = buf[o] | (buf[o + 1] << 8);
      if (z < LIVE_Z_MIN) continue;
      const lon = lonMin + (c + cOff) / cScale;
      const band = massifSplitBand(baseMassifs[mi], z, lat, lon);
      const bKey = mi * 2 + band;
      const v = buf[o + 6];

      let bh = bandHists[bKey];
      if (!bh) {
        bh = new Uint32Array(256);
        bandHists[bKey] = bh;
      }
      bh[v]++;
      bandCounts[bKey]++;

      let zb = ((z - LIVE_Z_MIN) / LIVE_Z_STEP) | 0;
      if (zb >= LIVE_Z_BINS) zb = LIVE_Z_BINS - 1;
      const sKey = bKey * LIVE_Z_BINS + zb;
      let sh = binHists[sKey];
      if (!sh) {
        sh = new Uint32Array(256);
        binHists[sKey] = sh;
      }
      sh[v]++;
      binCounts[sKey]++;
    }
  }

  const histMedian = (h, n) => {
    const half = n >> 1;
    let acc = 0;
    for (let v = 0; v < 256; v++) {
      acc += h[v];
      if (acc >= half) return Math.max(0.015, Math.min(0.49, v / 500.0));
    }
    return 0;
  };

  const table = new Float64Array(nSlots);
  for (let bKey = 0; bKey < nBands; bKey++) {
    const baseOff = bKey * LIVE_Z_BINS;
    let anyPopulated = false;
    for (let zb = 0; zb < LIVE_Z_BINS; zb++) {
      const sKey = baseOff + zb;
      if (binHists[sKey] && binCounts[sKey] >= 40) {
        table[sKey] = histMedian(binHists[sKey], binCounts[sKey]);
        anyPopulated = true;
      }
    }
    if (anyPopulated) {
      let first = -1, last = -1;
      for (let zb = 0; zb < LIVE_Z_BINS; zb++) {
        if (table[baseOff + zb] > 0) {
          if (first < 0) first = zb;
          last = zb;
        }
      }
      for (let zb = 0; zb < first; zb++) table[baseOff + zb] = table[baseOff + first];
      for (let zb = last + 1; zb < LIVE_Z_BINS; zb++) table[baseOff + zb] = table[baseOff + last];
      let prev = first;
      for (let zb = first + 1; zb <= last; zb++) {
        if (table[baseOff + zb] > 0) {
          for (let k = prev + 1; k < zb; k++) {
            const t = (k - prev) / (zb - prev);
            table[baseOff + k] = table[baseOff + prev] + (table[baseOff + zb] - table[baseOff + prev]) * t;
          }
          prev = zb;
        }
      }
    } else if (bandHists[bKey] && bandCounts[bKey] >= 5) {
      const med = histMedian(bandHists[bKey], bandCounts[bKey]);
      for (let zb = 0; zb < LIVE_Z_BINS; zb++) table[baseOff + zb] = med;
    }
  }

  // Only mirror across split bands when r1 === r2; when r1 !== r2, copying an r1 band's baseline
  // into an r2 band would mis-anchor summit pixels built under a different BRA level (instead let
  // liveBaseRefProb fall back cleanly to BERA_REF_PROB[dBase] if a split band had <5 pixels).
  for (let mi = 0; mi < nMassifs; mi++) {
    const bm = baseMassifs[mi];
    if (bm && bm.r1 != null && bm.r2 != null && bm.r1 !== bm.r2) continue;
    const o0 = (mi * 2) * LIVE_Z_BINS;
    const o1 = (mi * 2 + 1) * LIVE_Z_BINS;
    if (table[o0] === 0 && table[o1] > 0) {
      for (let zb = 0; zb < LIVE_Z_BINS; zb++) table[o0 + zb] = table[o1 + zb];
    }
    if (table[o1] === 0 && table[o0] > 0) {
      for (let zb = 0; zb < LIVE_Z_BINS; zb++) table[o1 + zb] = table[o0 + zb];
    }
  }
  return table;
}

function liveBaseRefProb(reg, mIdx, baseM, zElev, lat = null, lon = null) {
  const band = massifSplitBand(baseM, zElev, lat, lon);
  const tbl = reg.pLiveRefTable;
  if (tbl) {
    const baseOff = (mIdx * 2 + band) * LIVE_Z_BINS;
    if (tbl[baseOff] > 0) {
      const f = (zElev - (LIVE_Z_MIN + LIVE_Z_STEP * 0.5)) / LIVE_Z_STEP;
      if (f <= 0) return tbl[baseOff];
      if (f >= LIVE_Z_BINS - 1) return tbl[baseOff + LIVE_Z_BINS - 1];
      const i0 = f | 0;
      const t = f - i0;
      return tbl[baseOff + i0] + (tbl[baseOff + i0 + 1] - tbl[baseOff + i0]) * t;
    }
  }
  const dBase = dangerForElevation(baseM, zElev, lat, lon);
  return BERA_REF_PROB[Math.max(1, Math.min(5, Math.round(dBase)))] || 0.114;
}

function parseHrGrid(buf, fallbackNy, fallbackNx) {
  if (!buf || buf.length < 4) return null;
  if (buf.length >= 24 && buf.toString("ascii", 0, 4) === "NDHR") {
    const ny = buf.readUInt32LE(4);
    const nx = buf.readUInt32LE(8);
    const blockSize = buf.readUInt32LE(12);
    const nBy = Math.ceil(ny / blockSize);
    const nBx = Math.ceil(nx / blockSize);
    const mapCount = nBy * nBx;
    const mapBytes = mapCount * 4;
    const blockMap =
      ((buf.byteOffset + 24) & 3) === 0
        ? new Int32Array(buf.buffer, buf.byteOffset + 24, mapCount)
        : new Int32Array(Uint8Array.from(buf.subarray(24, 24 + mapBytes)).buffer);
    const blockShift = Math.round(Math.log2(blockSize));
    return {
      buf,
      ny,
      nx,
      sparse: true,
      blockShift,
      blockMask: blockSize - 1,
      slotShift: blockShift * 2,
      nBx,
      blockMap,
      dataOff: 24 + mapBytes,
    };
  }
  return { buf, ny: fallbackNy, nx: fallbackNx, sparse: false };
}

function hrOffset(hr, r, c) {
  const rc = r < 0 ? 0 : r >= hr.ny ? hr.ny - 1 : r;
  const cc = c < 0 ? 0 : c >= hr.nx ? hr.nx - 1 : c;
  if (!hr.sparse) return (rc * hr.nx + cc) << 1;
  const slot = hr.blockMap[(rc >> hr.blockShift) * hr.nBx + (cc >> hr.blockShift)];
  if (slot < 0) return -1;
  return hr.dataOff + (((slot << hr.slotShift) | ((rc & hr.blockMask) << hr.blockShift) | (cc & hr.blockMask)) << 1);
}

function hrByteOr(hr, rr, cc, fb) {
  const o = hrOffset(hr, rr, cc);
  return o >= 0 ? hr.buf[o] : fb;
}

function cubic1D(p0, p1, p2, p3, t) {
  return p1 + 0.5 * t * (p2 - p0 + t * (2 * p0 - 5 * p1 + 4 * p2 - p3 + t * (3 * (p1 - p2) + p3 - p0)));
}

function sampleHrSlope(hr, rCoord, cCoord) {
  const ny = hr.ny;
  const nx = hr.nx;
  const r = rCoord < 0 ? 0 : rCoord > ny - 1 ? ny - 1 : rCoord;
  const c = cCoord < 0 ? 0 : cCoord > nx - 1 ? nx - 1 : cCoord;
  const r0 = r | 0;
  const c0 = c | 0;
  const b = hr.buf;

  // Fast path (~85% of pixels): entire 4x4 Catmull-Rom stencil fits inside a single sparse block
  if (hr.sparse) {
    const mask = hr.blockMask;
    const bs = mask + 1;
    const lr = r0 & mask;
    const lc = c0 & mask;
    if (lr >= 1 && lr <= bs - 3 && lc >= 1 && lc <= bs - 3 && r0 + 2 < ny && c0 + 2 < nx) {
      const slot = hr.blockMap[(r0 >> hr.blockShift) * hr.nBx + (c0 >> hr.blockShift)];
      if (slot < 0) return -1;
      const rowStep = bs << 1;
      const o11 = hr.dataOff + (((slot << hr.slotShift) | (lr << hr.blockShift) | lc) << 1);
      const o21 = o11 + rowStep;
      const v11 = b[o11], v12 = b[o11 + 2], v21 = b[o21], v22 = b[o21 + 2];
      if (v11 === v12 && v11 === v21 && v11 === v22) return v11;
      let cMin = v11 < v12 ? v11 : v12;
      if (v21 < cMin) cMin = v21;
      if (v22 < cMin) cMin = v22;
      let cMax = v11 > v12 ? v11 : v12;
      if (v21 > cMax) cMax = v21;
      if (v22 > cMax) cMax = v22;
      const fr = r - r0;
      const fc = c - c0;
      const o01 = o11 - rowStep;
      const o31 = o21 + rowStep;
      const q0 = cubic1D(b[o01 - 2], b[o01], b[o01 + 2], b[o01 + 4], fc);
      const q1 = cubic1D(b[o11 - 2], v11, v12, b[o11 + 4], fc);
      const q2 = cubic1D(b[o21 - 2], v21, v22, b[o21 + 4], fc);
      const q3 = cubic1D(b[o31 - 2], b[o31], b[o31 + 2], b[o31 + 4], fc);
      const val = cubic1D(q0, q1, q2, q3, fr);
      return val < cMin ? cMin : val > cMax ? cMax : val;
    }
  }

  const r1 = r0 < ny - 1 ? r0 + 1 : r0;
  const c1 = c0 < nx - 1 ? c0 + 1 : c0;
  const o11 = hrOffset(hr, r0, c0);
  const o12 = hrOffset(hr, r0, c1);
  const o21 = hrOffset(hr, r1, c0);
  const o22 = hrOffset(hr, r1, c1);
  if (o11 < 0 || o12 < 0 || o21 < 0 || o22 < 0) return -1;
  const v11 = b[o11], v12 = b[o12], v21 = b[o21], v22 = b[o22];
  let cMin = v11 < v12 ? v11 : v12;
  if (v21 < cMin) cMin = v21;
  if (v22 < cMin) cMin = v22;
  let cMax = v11 > v12 ? v11 : v12;
  if (v21 > cMax) cMax = v21;
  if (v22 > cMax) cMax = v22;
  if (cMin === cMax) return cMin;

  const fr = r - r0;
  const fc = c - c0;
  const rm1 = r0 > 0 ? r0 - 1 : 0;
  const r2 = r1 < ny - 1 ? r1 + 1 : r1;
  const cm1 = c0 > 0 ? c0 - 1 : 0;
  const c2 = c1 < nx - 1 ? c1 + 1 : c1;
  const q0 = cubic1D(hrByteOr(hr, rm1, cm1, v11), hrByteOr(hr, rm1, c0, v11), hrByteOr(hr, rm1, c1, v12), hrByteOr(hr, rm1, c2, v12), fc);
  const q1 = cubic1D(hrByteOr(hr, r0, cm1, v11), v11, v12, hrByteOr(hr, r0, c2, v12), fc);
  const q2 = cubic1D(hrByteOr(hr, r1, cm1, v21), v21, v22, hrByteOr(hr, r1, c2, v22), fc);
  const q3 = cubic1D(hrByteOr(hr, r2, cm1, v21), hrByteOr(hr, r2, c0, v21), hrByteOr(hr, r2, c1, v22), hrByteOr(hr, r2, c2, v22), fc);
  const val = cubic1D(q0, q1, q2, q3, fr);
  return val < cMin ? cMin : val > cMax ? cMax : val;
}

function sampleHrAspect(hr, rCoord, cCoord) {
  const ny = hr.ny;
  const nx = hr.nx;
  const r = rCoord < 0 ? 0 : rCoord > ny - 1 ? ny - 1 : rCoord;
  const c = cCoord < 0 ? 0 : cCoord > nx - 1 ? nx - 1 : cCoord;
  const r0 = r | 0;
  const c0 = c | 0;
  const fr = r - r0;
  const fc = c - c0;

  if (hr.sparse) {
    const mask = hr.blockMask;
    const bs = mask + 1;
    const lr = r0 & mask;
    const lc = c0 & mask;
    if (lr <= bs - 2 && lc <= bs - 2 && r0 + 1 < ny && c0 + 1 < nx) {
      const slot = hr.blockMap[(r0 >> hr.blockShift) * hr.nBx + (c0 >> hr.blockShift)];
      if (slot < 0) return -1;
      const rowStep = bs << 1;
      const o00 = hr.dataOff + (((slot << hr.slotShift) | (lr << hr.blockShift) | lc) << 1);
      const o10 = o00 + rowStep;
      const o01 = o00 + 2;
      const o11 = o10 + 2;
      const oNear = o00 + (fr >= 0.5 ? rowStep : 0) + (fc >= 0.5 ? 2 : 0);
      return bilerpAspect(
        hr.buf, o00, o10, o01, o11, oNear,
        (1 - fr) * (1 - fc), fr * (1 - fc), (1 - fr) * fc, fr * fc, 1
      );
    }
  }

  const r1 = r0 < ny - 1 ? r0 + 1 : r0;
  const c1 = c0 < nx - 1 ? c0 + 1 : c0;
  const o00 = hrOffset(hr, r0, c0);
  const o10 = hrOffset(hr, r1, c0);
  const o01 = hrOffset(hr, r0, c1);
  const o11 = hrOffset(hr, r1, c1);
  if (o00 < 0 || o10 < 0 || o01 < 0 || o11 < 0) return -1;
  const oNear = hrOffset(hr, Math.round(r), Math.round(c));
  return bilerpAspect(
    hr.buf, o00, o10, o01, o11, oNear >= 0 ? oNear : o00,
    (1 - fr) * (1 - fc), fr * (1 - fc), (1 - fr) * fc, fr * fc, 1
  );
}

// Fast tile-only HR slope+aspect sampler:
// Uses the exact clamping invariant of Catmull-Rom ([cMin, cMax]):
//   - if cMax < 30, slope is guaranteed < 30 (skip 4x4 stencil; skip aspect if no runout)
//   - if cMin >= 40, slope is guaranteed >= 40 so frSlope === 1.0 (skip 4x4 stencil)
// Also shares the single sparse blockMap lookup between slope and aspect (~85-94% of pixels).
const HR_TILE_OUT = new Float64Array(2); // [slope, aspect]
function sampleHrForTile(hr, rCoord, cCoord, useBicubic, needRunout) {
  const ny = hr.ny;
  const nx = hr.nx;
  const r = rCoord < 0 ? 0 : rCoord > ny - 1 ? ny - 1 : rCoord;
  const c = cCoord < 0 ? 0 : cCoord > nx - 1 ? nx - 1 : cCoord;
  const r0 = r | 0;
  const c0 = c | 0;
  const b = hr.buf;
  const fr = r - r0;
  const fc = c - c0;

  if (hr.sparse) {
    const mask = hr.blockMask;
    const bs = mask + 1;
    const lr = r0 & mask;
    const lc = c0 & mask;
    if (lr <= bs - 2 && lc <= bs - 2 && r0 + 1 < ny && c0 + 1 < nx) {
      const slot = hr.blockMap[(r0 >> hr.blockShift) * hr.nBx + (c0 >> hr.blockShift)];
      if (slot < 0) return false;
      const rowStep = bs << 1;
      const o11 = hr.dataOff + (((slot << hr.slotShift) | (lr << hr.blockShift) | lc) << 1);
      const o21 = o11 + rowStep;
      const v11 = b[o11], v12 = b[o11 + 2], v21 = b[o21], v22 = b[o21 + 2];

      let cMin = v11 < v12 ? v11 : v12;
      if (v21 < cMin) cMin = v21;
      if (v22 < cMin) cMin = v22;
      let cMax = v11 > v12 ? v11 : v12;
      if (v21 > cMax) cMax = v21;
      if (v22 > cMax) cMax = v22;

      let sl;
      if (cMax < 30) {
        if (!needRunout) {
          HR_TILE_OUT[0] = cMax;
          HR_TILE_OUT[1] = -2; // sentinel: slope < 30 & no runout, skip pixel immediately
          return true;
        }
        sl = cMax;
      } else if (cMin >= 40 || cMin === cMax) {
        sl = cMin;
      } else if (!useBicubic) {
        sl = v11 * (1 - fr) * (1 - fc) + v21 * fr * (1 - fc) + v12 * (1 - fr) * fc + v22 * fr * fc;
      } else if (lr >= 1 && lr <= bs - 3 && lc >= 1 && lc <= bs - 3 && r0 + 2 < ny && c0 + 2 < nx) {
        const o01 = o11 - rowStep;
        const o31 = o21 + rowStep;
        const q0 = cubic1D(b[o01 - 2], b[o01], b[o01 + 2], b[o01 + 4], fc);
        const q1 = cubic1D(b[o11 - 2], v11, v12, b[o11 + 4], fc);
        const q2 = cubic1D(b[o21 - 2], v21, v22, b[o21 + 4], fc);
        const q3 = cubic1D(b[o31 - 2], b[o31], b[o31 + 2], b[o31 + 4], fc);
        const val = cubic1D(q0, q1, q2, q3, fr);
        sl = val < cMin ? cMin : val > cMax ? cMax : val;
      } else {
        const r1 = r0 + 1;
        const c1 = c0 + 1;
        const rm1 = r0 > 0 ? r0 - 1 : 0;
        const r2 = r1 < ny - 1 ? r1 + 1 : r1;
        const cm1 = c0 > 0 ? c0 - 1 : 0;
        const c2 = c1 < nx - 1 ? c1 + 1 : c1;
        const q0 = cubic1D(hrByteOr(hr, rm1, cm1, v11), hrByteOr(hr, rm1, c0, v11), hrByteOr(hr, rm1, c1, v12), hrByteOr(hr, rm1, c2, v12), fc);
        const q1 = cubic1D(hrByteOr(hr, r0, cm1, v11), v11, v12, hrByteOr(hr, r0, c2, v12), fc);
        const q2 = cubic1D(hrByteOr(hr, r1, cm1, v21), v21, v22, hrByteOr(hr, r1, c2, v22), fc);
        const q3 = cubic1D(hrByteOr(hr, r2, cm1, v21), hrByteOr(hr, r2, c0, v21), hrByteOr(hr, r2, c1, v22), hrByteOr(hr, r2, c2, v22), fc);
        const val = cubic1D(q0, q1, q2, q3, fr);
        sl = val < cMin ? cMin : val > cMax ? cMax : val;
      }

      if (sl < 30.0 && !needRunout) {
        HR_TILE_OUT[0] = sl;
        HR_TILE_OUT[1] = -2;
        return true;
      }
      const oNear = o11 + (fr >= 0.5 ? rowStep : 0) + (fc >= 0.5 ? 2 : 0);
      HR_TILE_OUT[0] = sl;
      HR_TILE_OUT[1] = bilerpAspect(
        b, o11, o21, o11 + 2, o21 + 2, oNear,
        (1 - fr) * (1 - fc), fr * (1 - fc), (1 - fr) * fc, fr * fc, 1
      );
      return true;
    }
  }

  // Fallback for block-edge / dense HR cells
  const r1 = r0 < ny - 1 ? r0 + 1 : r0;
  const c1 = c0 < nx - 1 ? c0 + 1 : c0;
  const o11 = hrOffset(hr, r0, c0);
  const o12 = hrOffset(hr, r0, c1);
  const o21 = hrOffset(hr, r1, c0);
  const o22 = hrOffset(hr, r1, c1);
  if (o11 < 0 || o12 < 0 || o21 < 0 || o22 < 0) return false;
  const v11 = b[o11], v12 = b[o12], v21 = b[o21], v22 = b[o22];
  let cMin = v11 < v12 ? v11 : v12;
  if (v21 < cMin) cMin = v21;
  if (v22 < cMin) cMin = v22;
  let cMax = v11 > v12 ? v11 : v12;
  if (v21 > cMax) cMax = v21;
  if (v22 > cMax) cMax = v22;

  let sl;
  if (cMax < 30) {
    if (!needRunout) {
      HR_TILE_OUT[0] = cMax;
      HR_TILE_OUT[1] = -2;
      return true;
    }
    sl = cMax;
  } else if (cMin >= 40 || cMin === cMax) {
    sl = cMin;
  } else if (!useBicubic) {
    sl = v11 * (1 - fr) * (1 - fc) + v21 * fr * (1 - fc) + v12 * (1 - fr) * fc + v22 * fr * fc;
  } else {
    const rm1 = r0 > 0 ? r0 - 1 : 0;
    const r2 = r1 < ny - 1 ? r1 + 1 : r1;
    const cm1 = c0 > 0 ? c0 - 1 : 0;
    const c2 = c1 < nx - 1 ? c1 + 1 : c1;
    const q0 = cubic1D(hrByteOr(hr, rm1, cm1, v11), hrByteOr(hr, rm1, c0, v11), hrByteOr(hr, rm1, c1, v12), hrByteOr(hr, rm1, c2, v12), fc);
    const q1 = cubic1D(hrByteOr(hr, r0, cm1, v11), v11, v12, hrByteOr(hr, r0, c2, v12), fc);
    const q2 = cubic1D(hrByteOr(hr, r1, cm1, v21), v21, v22, hrByteOr(hr, r1, c2, v22), fc);
    const q3 = cubic1D(hrByteOr(hr, r2, cm1, v21), hrByteOr(hr, r2, c0, v21), hrByteOr(hr, r2, c1, v22), hrByteOr(hr, r2, c2, v22), fc);
    const val = cubic1D(q0, q1, q2, q3, fr);
    sl = val < cMin ? cMin : val > cMax ? cMax : val;
  }

  if (sl < 30.0 && !needRunout) {
    HR_TILE_OUT[0] = sl;
    HR_TILE_OUT[1] = -2;
    return true;
  }
  const oNear = hrOffset(hr, Math.round(r), Math.round(c));
  HR_TILE_OUT[0] = sl;
  HR_TILE_OUT[1] = bilerpAspect(
    b, o11, o21, o12, o22, oNear >= 0 ? oNear : o11,
    (1 - fr) * (1 - fc), fr * (1 - fc), (1 - fr) * fc, fr * fc, 1
  );
  return true;
}

function sampleModelBicubicU8(buf, ny, nx, stride, r0, c0, fr, fc, mIdx, off, w00, w10, w01, w11, o00, o10, o01, o11, oNear) {
  if (r0 >= 1 && r0 + 2 < ny && c0 >= 1 && c0 + 2 < nx) {
    const rowM1 = (r0 - 1) * nx;
    const row0 = r0 * nx;
    const row1 = (r0 + 1) * nx;
    const row2 = (r0 + 2) * nx;
    const cm1 = c0 - 1, c1 = c0 + 1, c2 = c0 + 2;
    const a00 = (rowM1 + cm1) * stride, a01 = (rowM1 + c0) * stride, a02 = (rowM1 + c1) * stride, a03 = (rowM1 + c2) * stride;
    const a10 = (row0 + cm1) * stride,  a13 = (row0 + c2) * stride;
    const a20 = (row1 + cm1) * stride,  a23 = (row1 + c2) * stride;
    const a30 = (row2 + cm1) * stride,  a31 = (row2 + c0) * stride,  a32 = (row2 + c1) * stride,  a33 = (row2 + c2) * stride;
    if (
      buf[o00 + 5] === mIdx && buf[o01 + 5] === mIdx && buf[o10 + 5] === mIdx && buf[o11 + 5] === mIdx &&
      buf[a00 + 5] === mIdx && buf[a01 + 5] === mIdx && buf[a02 + 5] === mIdx && buf[a03 + 5] === mIdx &&
      buf[a10 + 5] === mIdx && buf[a13 + 5] === mIdx && buf[a20 + 5] === mIdx && buf[a23 + 5] === mIdx &&
      buf[a30 + 5] === mIdx && buf[a31 + 5] === mIdx && buf[a32 + 5] === mIdx && buf[a33 + 5] === mIdx
    ) {
      const v11 = buf[o00 + off], v12 = buf[o01 + off], v21 = buf[o10 + off], v22 = buf[o11 + off];
      let cMin = v11 < v12 ? v11 : v12;
      if (v21 < cMin) cMin = v21;
      if (v22 < cMin) cMin = v22;
      let cMax = v11 > v12 ? v11 : v12;
      if (v21 > cMax) cMax = v21;
      if (v22 > cMax) cMax = v22;
      if (cMin === cMax) return cMin;
      const q0 = cubic1D(buf[a00 + off], buf[a01 + off], buf[a02 + off], buf[a03 + off], fc);
      const q1 = cubic1D(buf[a10 + off], v11, v12, buf[a13 + off], fc);
      const q2 = cubic1D(buf[a20 + off], v21, v22, buf[a23 + off], fc);
      const q3 = cubic1D(buf[a30 + off], buf[a31 + off], buf[a32 + off], buf[a33 + off], fc);
      const val = cubic1D(q0, q1, q2, q3, fr);
      return val < cMin ? cMin : val > cMax ? cMax : val;
    }
  }
  const mw00 = buf[o00 + 5] === mIdx ? w00 : 0;
  const mw10 = buf[o10 + 5] === mIdx ? w10 : 0;
  const mw01 = buf[o01 + 5] === mIdx ? w01 : 0;
  const mw11 = buf[o11 + 5] === mIdx ? w11 : 0;
  const mwSum = mw00 + mw10 + mw01 + mw11;
  return mwSum > 1e-6
    ? (buf[o00 + off] * mw00 + buf[o10 + off] * mw10 + buf[o01 + off] * mw01 + buf[o11 + off] * mw11) / mwSum
    : buf[oNear + off];
}

// Load all regional binary terrain+NivoDiff grids (+ optional ~30 m sparse NDHR slope/aspect grids) into memory
const REGIONS = process.env.NIVODIFF_SKIP_GRIDS === "1"
  ? []
  : Array.isArray(META.regions)
  ? META.regions.map((r) => {
      const [latMin, latMax, lonMin, lonMax] = r.bounds;
      const stride = r.stride || META.stride || 12;
      const buf = fs.readFileSync(path.join(DATA_DIR, r.file));
      const hasPool = Number.isFinite(r.fy) && Number.isFinite(r.fx) && r.fy > 0 && r.fx > 0;
      const rScale = hasPool ? COP30_PPD / r.fy : (r.ny - 1) / (latMax - latMin);
      const cScale = hasPool ? COP30_PPD / r.fx : (r.nx - 1) / (lonMax - lonMin);
      const rOff = hasPool ? (r.fy - 1) / (2 * r.fy) : 0;
      const cOff = hasPool ? (r.fx - 1) / (2 * r.fx) : 0;

      let hr = null;
      let hrRScale = 0, hrCScale = 0, hrROff = 0, hrCOff = 0;
      if (r.hr_file && fs.existsSync(path.join(DATA_DIR, r.hr_file))) {
        hr = parseHrGrid(fs.readFileSync(path.join(DATA_DIR, r.hr_file)), r.hr_ny, r.hr_nx);
        hrRScale = COP30_PPD / r.hr_fy;
        hrCScale = COP30_PPD / r.hr_fx;
        hrROff = (r.hr_fy - 1) / (2 * r.hr_fy);
        hrCOff = (r.hr_fx - 1) / (2 * r.hr_fx);
      }

      const pD3Curve = computeD3RefCurve(buf, r.ny, r.nx, stride);
      return {
        key: r.key,
        ny: r.ny,
        nx: r.nx,
        stride,
        latMin,
        latMax,
        lonMin,
        lonMax,
        rScale,
        cScale,
        rOff,
        cOff,
        buf,
        pD3Curve,
        pD3MassifScale: computeD3MassifOddsScale(buf, r.ny, r.nx, stride, pD3Curve, (META.massifs || []).length),
        pLiveRefTable: computeLiveBaseRefTable(
          buf, r.ny, r.nx, stride, META.massifs || [], latMax, lonMin, rScale, cScale, rOff, cOff
        ),
        hr,
        hrRScale,
        hrCScale,
        hrROff,
        hrCOff,
      };
    })
  : [
      (() => {
        const stride = META.stride || 12;
        const buf = fs.readFileSync(path.join(DATA_DIR, "alpes_nord_grid.bin"));
        const rScale = (META.ny - 1) / (META.bounds[1] - META.bounds[0]);
        const cScale = (META.nx - 1) / (META.bounds[3] - META.bounds[2]);
        const pD3Curve = computeD3RefCurve(buf, META.ny, META.nx, stride);
        return {
          key: "alpes_nord",
          ny: META.ny,
          nx: META.nx,
          stride,
          latMin: META.bounds[0],
          latMax: META.bounds[1],
          lonMin: META.bounds[2],
          lonMax: META.bounds[3],
          rScale,
          cScale,
          rOff: 0,
          cOff: 0,
          buf,
          pD3Curve,
          pD3MassifScale: computeD3MassifOddsScale(buf, META.ny, META.nx, stride, pD3Curve, (META.massifs || []).length),
          pLiveRefTable: computeLiveBaseRefTable(
            buf, META.ny, META.nx, stride, META.massifs || [], META.bounds[1], META.bounds[2], rScale, cScale, 0, 0
          ),
          hr: null,
          hrRScale: 0,
          hrCScale: 0,
          hrROff: 0,
          hrCOff: 0,
        };
      })(),
    ];

const ASPECTS_8 = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
const D3_NORTH_SET = new Set(["N", "NE", "NW"]);
const MUNTER_PD = { 1: 2, 2: 4, 3: 8, 4: 16, 5: 32 };
const BERA_REF_PROB = { 1: 0.060, 2: 0.088, 3: 0.155, 4: 0.235, 5: 0.350 };

// Precomputed unit-circle LUT for aspect bytes (stored as deg / 2 in 0..180)
const SIN_A2 = new Float32Array(256);
const COS_A2 = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  const rad = ((i * 2) * Math.PI) / 180;
  SIN_A2[i] = Math.sin(rad);
  COS_A2[i] = Math.cos(rad);
}

// Automatic daily 16:00 Europe/Paris BRA + live AROME manager (zero external cron cost)
const bra = createBraManager(META);

// Precompute a 1x1 transparent PNG for out-of-bounds tiles
const EMPTY_TILE_PNG = (() => {
  const png = new PNG({ width: 1, height: 1 });
  png.data[0] = 0; png.data[1] = 0; png.data[2] = 0; png.data[3] = 0;
  return PNG.sync.write(png);
})();

function findRegion(lat, lon) {
  for (let i = 0; i < REGIONS.length; i++) {
    const reg = REGIONS[i];
    if (lat >= reg.latMin && lat <= reg.latMax && lon >= reg.lonMin && lon <= reg.lonMax) {
      return reg;
    }
  }
  return null;
}

function bilerpAspect(buf, o00, o10, o01, o11, oNear, w00, w10, w01, w11, aspOff = 3) {
  const a00 = buf[o00 + aspOff], a10 = buf[o10 + aspOff], a01 = buf[o01 + aspOff], a11 = buf[o11 + aspOff];
  if (a00 === a10 && a00 === a01 && a00 === a11) return (a00 * 2) % 360;
  const sx = SIN_A2[a00] * w00 + SIN_A2[a10] * w10 + SIN_A2[a01] * w01 + SIN_A2[a11] * w11;
  const cx = COS_A2[a00] * w00 + COS_A2[a10] * w10 + COS_A2[a01] * w01 + COS_A2[a11] * w11;
  if (sx * sx + cx * cx < 1e-4) return (buf[oNear + aspOff] * 2) % 360;
  const deg = (Math.atan2(sx, cx) * 180) / Math.PI;
  return deg < 0 ? deg + 360 : deg;
}

function azToAsp8(deg) {
  return ASPECTS_8[Math.floor((((deg % 360) + 360) % 360 + 22.5) / 45) % 8];
}

function critSetToMask(critSet) {
  let mask = 0;
  if (!critSet) return mask;
  for (let i = 0; i < 8; i++) {
    if (critSet.has(ASPECTS_8[i])) mask |= 1 << i;
  }
  return mask;
}

const D3_NORTH_MASK = critSetToMask(D3_NORTH_SET);

// Smooth [0, 1] membership in the 8-sector BRA rose (1.0 at critical sector centers,
// 0.0 at non-critical sector centers, linearly blended across the 45 deg transition).
function aspectCritWeightMask(deg, mask) {
  let d = deg % 360;
  if (d < 0) d += 360;
  const f = d * (1 / 45);
  const i0 = f | 0;
  const v0 = (mask >> (i0 & 7)) & 1;
  const v1 = (mask >> ((i0 + 1) & 7)) & 1;
  return v0 === v1 ? v0 : v0 + (v1 - v0) * (f - i0);
}

function aspectCritWeight(deg, critSet) {
  const f = ((((deg % 360) + 360) % 360) / 45.0);
  const i0 = f | 0;
  const i1 = (i0 + 1) & 7;
  const t = f - i0;
  const v0 = critSet.has(ASPECTS_8[i0 & 7]) ? 1 : 0;
  const v1 = critSet.has(ASPECTS_8[i1]) ? 1 : 0;
  return v0 + (v1 - v0) * t;
}

// Continuous log-linear Munter aspect reduction factor (1.0 inside rose, 2.0 outside)
function continuousAspectFR(critW) {
  return Math.pow(2, 1.0 - critW);
}

// Continuous log-linear Werner Munter slope reduction factor:
// passes exactly through Munter anchors (25° -> 8, 30° -> 4, 35° -> 2, >=40° -> 1)
function runoutThresholdForDanger(danger) {
  if (danger >= 4) return 24.0;
  if (danger >= 3) return 26.0;
  return 28.0;
}

function continuousSlopeFR(sl) {
  if (sl >= 40.0) return 1.0;
  if (sl <= 25.0) return 8.0;
  return Math.pow(2, (40.0 - sl) / 5.0);
}

// Forest canopy anchoring reduction factor (Bebi et al., 2009 / WSL guidelines):
// 1.0 on open slopes (<= 20% tree cover), smoothly rising to 2.0 in dense forest (>= 65%).
function forestReductionFR(forestPct) {
  if (forestPct <= 20.0) return 1.0;
  if (forestPct >= 65.0) return 2.0;
  return 1.0 + (forestPct - 20.0) / 45.0;
}

const VALID_GROUPS = new Set(["small_spaced", "small_unspaced", "large_spaced", "large_unspaced"]);

function normalizeGroup(raw) {
  if (raw === "unspaced") return "large_unspaced";
  return VALID_GROUPS.has(raw) ? raw : "large_unspaced";
}

// Official Werner Munter (MRP) 3rd-class group reduction factors:
// small (2-4) spaced -> 3, small unspaced -> 2, large (>=5) spaced -> 2, large unspaced / none -> 1 (neutral default)
function groupReductionFR(group) {
  const g = normalizeGroup(group);
  if (g === "small_spaced") return 3;
  if (g === "small_unspaced" || g === "large_spaced") return 2;
  return 1;
}

function tile2lon(x, z) {
  return (x / Math.pow(2, z)) * 360 - 180;
}

function tile2lat(y, z) {
  const n = Math.PI - (2 * Math.PI * y) / Math.pow(2, z);
  return (180 / Math.PI) * Math.atan(0.5 * (Math.exp(n) - Math.exp(-n)));
}

function priorShiftProb(pSource) {
  const p = Math.max(1e-4, Math.min(1 - 1e-4, pSource));
  const oddsS = p / (1 - p);
  const ratio = (0.0185 / (1 - 0.0185)) / (0.114 / (1 - 0.114));
  const oddsT = oddsS * ratio;
  return oddsT / (1 + oddsT);
}

function computePixelLiveRisk(pBase, pRefBaseIn, critWBase, dLive, critWLive, asp, sx, baseM, liveM) {
  const lvlLive = Math.max(1, Math.min(5, Math.round(dLive)));
  const pRefBase = Math.max(0.015, Math.min(0.49, pRefBaseIn || 0.114));
  const pRefLive = BERA_REF_PROB[lvlLive] || 0.114;
  const pc = pBase < 1e-4 ? 1e-4 : pBase > 0.999 ? 0.999 : pBase;

  const mPhys = (pc / (1 - pc)) / (pRefBase / (1 - pRefBase));

  // Center the rose-change adjustment so changing the number of critical aspects shifts relative contrast
  // across orientations without pushing the massif-wide mean above or below the official BRA level.
  const baseCritFrac = Array.isArray(baseM.aspects) && baseM.aspects.length ? baseM.aspects.length / 8 : 1;
  const liveCritFrac = Array.isArray(liveM.aspects) && liveM.aspects.length ? liveM.aspects.length / 8 : 1;
  const dCritCentered = (critWLive - critWBase) - (liveCritFrac - baseCritFrac);
  const mAspect = Math.abs(dCritCentered) < 1e-6 ? 1.0 : Math.pow(1.18, dCritCentered);

  // Zero-mean live wind-drift redistribution: scours windward/exposed slopes (<1) and loads leeward/sheltered slopes (>1)
  // without double-counting the massif-wide snowfall already embedded in Météo-France's BRA level.
  let mMeteo = 1.0;
  const vwLive = Number(liveM.vw || 0);
  const snowLive = Number(liveM.snow72 || 0);
  if (vwLive > 4.0 && snowLive > 1.0) {
    const lee = -Math.cos(((asp - (liveM.wind_dir ?? baseM.wind_dir ?? 270)) * Math.PI) / 180); // [-1, +1]
    const sxNorm = Math.max(-1, Math.min(1, sx / 25.0)); // [-1, +1]
    const windFactor = Math.max(0, Math.min(1, (vwLive - 4.0) / 10.0));
    const snowFactor = Math.max(0, Math.min(1, snowLive / 30.0));
    const deltaLog = Math.max(-0.25, Math.min(0.25, 0.22 * windFactor * snowFactor * (0.65 * lee + 0.35 * sxNorm)));
    mMeteo = Math.exp(deltaLog);
  }

  let mLocal = mPhys * mAspect * mMeteo;
  if (mLocal < 0.45) mLocal = 0.45;
  else if (mLocal > 2.5) mLocal = 2.5;

  const dLocalRaw = lvlLive + Math.log2(mLocal);
  const dLocal = dLocalRaw < 1.0 ? 1.0 : dLocalRaw > 5.0 ? 5.0 : dLocalRaw;

  const oddsLive = (pRefLive / (1 - pRefLive)) * mLocal;
  const pLive = oddsLive / (1 + oddsLive);
  return { dLocal, dLocalRaw, mLocal, pLive };
}

function formatSubLevel(dLocalRaw) {
  const baseInt = Math.max(1, Math.min(5, Math.round(dLocalRaw)));
  const diff = dLocalRaw - baseInt;
  return `${baseInt}${diff > 0.18 ? "+" : diff < -0.18 ? "-" : "="}`;
}

function localDangerRGB(dLocal) {
  const t = Math.max(0, Math.min(1, (dLocal - 1.4) / 2.1));
  let r, g, b;
  if (t < 0.36) {
    const u = t / 0.36;
    r = 34 + u * 200; g = 197 - u * 18; b = 94 - u * 86;
  } else if (t < 0.72) {
    const u = (t - 0.36) / 0.36;
    r = 234 + u * 15; g = 179 - u * 64; b = 8 + u * 14;
  } else {
    const u = (t - 0.72) / 0.28;
    r = 249 - u * 29; g = 115 - u * 77; b = 22 + u * 16;
  }
  return [r | 0, g | 0, b | 0];
}

function samplePoint(lat, lon, scen, group, tracked) {
  const reg = findRegion(lat, lon);
  if (!reg) return null;

  const { ny, nx, stride, buf } = reg;
  const rRaw = (reg.latMax - lat) * reg.rScale - reg.rOff;
  const cRaw = (lon - reg.lonMin) * reg.cScale - reg.cOff;
  const r = Math.max(0, Math.min(ny - 1, rRaw));
  const c = Math.max(0, Math.min(nx - 1, cRaw));
  const r0 = Math.floor(r), c0 = Math.floor(c);
  const r1 = Math.min(ny - 1, r0 + 1), c1 = Math.min(nx - 1, c0 + 1);
  const fr = r - r0, fc = c - c0;

  const oNear = (Math.round(r) * nx + Math.round(c)) * stride;
  const rawMIdx = buf[oNear + 5];
  if (rawMIdx === 255 || rawMIdx >= bra.state.liveMassifs.length) {
    return null;
  }

  const o00 = (r0 * nx + c0) * stride;
  const o10 = (r1 * nx + c0) * stride;
  const o01 = (r0 * nx + c1) * stride;
  const o11 = (r1 * nx + c1) * stride;

  const w00 = (1 - fr) * (1 - fc);
  const w10 = fr * (1 - fc);
  const w01 = (1 - fr) * fc;
  const w11 = fr * fc;

  const bilerpU8 = (off) =>
    buf[o00 + off] * w00 +
    buf[o10 + off] * w10 +
    buf[o01 + off] * w01 +
    buf[o11 + off] * w11;

  // Same-massif bilinear weights for massif-conditioned model outputs (p9, ssk, ac)
  // so out-of-bounds (255 -> 0) and neighboring massifs never bleed across borders.
  const mw00 = buf[o00 + 5] === rawMIdx ? w00 : 0;
  const mw10 = buf[o10 + 5] === rawMIdx ? w10 : 0;
  const mw01 = buf[o01 + 5] === rawMIdx ? w01 : 0;
  const mw11 = buf[o11 + 5] === rawMIdx ? w11 : 0;
  const mwSum = mw00 + mw10 + mw01 + mw11;
  const bilerpModelU8 = (off) =>
    mwSum > 1e-6
      ? (buf[o00 + off] * mw00 + buf[o10 + off] * mw10 + buf[o01 + off] * mw01 + buf[o11 + off] * mw11) / mwSum
      : buf[oNear + off];

  const z00 = buf[o00] | (buf[o00 + 1] << 8);
  const z10 = buf[o10] | (buf[o10 + 1] << 8);
  const z01 = buf[o01] | (buf[o01 + 1] << 8);
  const z11 = buf[o11] | (buf[o11 + 1] << 8);
  const z = z00 * w00 + z10 * w10 + z01 * w01 + z11 * w11;

  let sl = -1, asp = -1;
  if (reg.hr) {
    const hrCoord = (reg.latMax - lat) * reg.hrRScale - reg.hrROff;
    const hcCoord = (lon - reg.lonMin) * reg.hrCScale - reg.hrCOff;
    sl = sampleHrSlope(reg.hr, hrCoord, hcCoord);
    asp = sl >= 0 ? sampleHrAspect(reg.hr, hrCoord, hcCoord) : -1;
  }
  if (sl < 0 || asp < 0) {
    sl = bilerpU8(2);
    asp = bilerpAspect(buf, o00, o10, o01, o11, oNear, w00, w10, w01, w11, 3);
  }
  const asp8 = azToAsp8(asp);
  const sx = bilerpU8(4) - 40;
  const baseM = bra.state.baseMassifs[rawMIdx];
  const liveM = bra.state.liveMassifs[rawMIdx];

  const isD3 = scen === "d3";
  const p9 = sampleModelBicubicU8(buf, ny, nx, stride, r0, c0, fr, fc, rawMIdx, isD3 ? 7 : 6, w00, w10, w01, w11, o00, o10, o01, o11, oNear) / 500.0;
  const ssk = bilerpModelU8(8) / 50.0;
  const ac = bilerpModelU8(9) / 100.0;
  const forestPct = stride >= 12 ? bilerpU8(10) : 0;
  const runoutAlpha = stride >= 12 ? bilerpU8(11) : 0;

  let danger, critW, dLocal, dLocalRaw, mLocal, pLive;
  if (isD3) {
    danger = 3;
    const lee = -Math.cos(((asp - (liveM.wind_dir ?? baseM.wind_dir ?? 270)) * Math.PI) / 180);
    const leeW = Math.max(0, Math.min(1, (lee + 0.35) / 0.40));
    const northW = aspectCritWeight(asp, D3_NORTH_SET);
    critW = Math.max(leeW, northW);
    const pRef = d3RefProb(reg, z, rawMIdx);
    const pc = Math.max(1e-4, Math.min(1 - 1e-4, p9));
    mLocal = Math.max(0.45, Math.min(2.50, (pc / (1 - pc)) / (pRef / (1 - pRef))));
    dLocalRaw = danger + Math.log2(mLocal);
    dLocal = Math.max(1.0, Math.min(5.0, dLocalRaw));
    const pRefLive = BERA_REF_PROB[3];
    const oddsLive = (pRefLive / (1 - pRefLive)) * mLocal;
    pLive = oddsLive / (1 + oddsLive);
  } else {
    const pRefBase = liveBaseRefProb(reg, rawMIdx, baseM, z, lat, lon);
    const critWBase = aspectCritWeight(asp, bra.state.baseCritSets[rawMIdx]);
    danger = dangerForElevation(liveM, z, lat, lon);
    critW = aspectCritWeight(asp, bra.state.liveCritSets[rawMIdx]);
    const res = computePixelLiveRisk(p9, pRefBase, critWBase, danger, critW, asp, sx, baseM, liveM);
    dLocal = res.dLocal;
    dLocalRaw = res.dLocalRaw;
    mLocal = res.mLocal;
    pLive = res.pLive;
  }
  const inCrit = critW >= 0.5;

  const snowlineRaw = snowlineForAspect(liveM, asp);
  const snowlineEff = snowlineRaw > 0 ? (isD3 ? Math.max(900, snowlineRaw - 250) : snowlineRaw) : 0;
  const isSnowFree = snowlineEff > 0 && z < snowlineEff;
  const runoutThresh = runoutThresholdForDanger(danger);
  const isRunoutExposed = !isSnowFree && sl < 30 && runoutAlpha >= runoutThresh && danger >= 2;

  const subLevel = formatSubLevel(dLocalRaw);
  const pBayes = priorShiftProb(pLive);
  const pd = MUNTER_PD[danger] || 4;
  const frSlope = continuousSlopeFR(sl);
  const frAspect = continuousAspectFR(critW);
  const frGroup = groupReductionFR(group);
  const frTrack = tracked && (danger === 2 || danger === 3) ? 1.5 : 1;
  const frForest = forestReductionFR(forestPct);
  const frTotal = frSlope * frAspect * frGroup * frTrack * frForest;
  const rrMunter = pd / frTotal;
  const rrNivo = rrMunter * mLocal;

  return {
    lat: Number(lat.toFixed(5)),
    lon: Number(lon.toFixed(5)),
    region: reg.key,
    massif: liveM.name,
    massif_key: liveM.key,
    mountain: liveM.mountain || "",
    bera_date: liveM.date,
    bera_validite: liveM.date_validite || "",
    bera_valid_date: liveM.valid_date || (liveM.date_validite ? String(liveM.date_validite).slice(0, 10) : liveM.date),
    bra_expected_valid_date: bra.getSyncSummary().expectedValidDate || "",
    bera_accidentel: liveM.accidentel || "",
    bera_titre: liveM.titre || "",
    bera_comment: liveM.commentaire || "",
    bera_alt: isD3 ? null : liveM.alt,
    bera_loc1: isD3 ? "" : (liveM.loc1 || ""),
    bera_loc2: isD3 ? "" : (liveM.loc2 || ""),
    bera_r1: isD3 ? 3 : liveM.r1,
    bera_r2: isD3 ? 3 : liveM.r2,
    bera_r1_init: isD3 ? null : (liveM.r1_init ?? null),
    bera_evol1: isD3 ? null : (liveM.evol1 ?? null),
    bera_aspects: isD3 ? null : liveM.aspects,
    snowline_n: liveM.snowline_n || 0,
    snowline_s: liveM.snowline_s || 0,
    snowline_m: Math.round(snowlineEff),
    isSnowFree,
    forestPct: Math.round(forestPct),
    frForest: Number(frForest.toFixed(2)),
    runoutAlpha: Math.round(runoutAlpha),
    isRunoutExposed,
    bra_version: bra.state.version,
    z: Math.round(z),
    slope: Math.round(sl),
    aspect: Math.round(asp),
    aspect8: asp8,
    sx: Math.round(sx),
    danger,
    inCrit,
    critWeight: Number(critW.toFixed(2)),
    dLocal: Number(dLocal.toFixed(2)),
    dLocalRaw: Number(dLocalRaw.toFixed(2)),
    subLevel,
    mLocal: Number(mLocal.toFixed(2)),
    pBayes: Number(pBayes.toFixed(4)),
    ssk: Number(ssk.toFixed(2)),
    ac: Number(ac.toFixed(2)),
    pd,
    frSlope: Number(frSlope.toFixed(2)),
    frAspect: Number(frAspect.toFixed(2)),
    frGroup,
    frTrack,
    frTotal: Number(frTotal.toFixed(2)),
    rrMunter: Number(rrMunter.toFixed(2)),
    rrNivo: Number(rrNivo.toFixed(2)),
  };
}

app.get("/api/meta", async (req, res) => {
  stats.record("open", req);
  await bra.hydrateFromFirestore().catch(() => {});
  if (bra.state.lastSuccessMs === 0) {
    await Promise.race([
      bra.refreshNow({ force: false }).catch(() => {}),
      new Promise((resolve) => setTimeout(resolve, 4000)),
    ]);
  } else {
    bra.maybeTriggerBackgroundRefresh();
  }
  const braSync = bra.getSyncSummary();
  res.set("Cache-Control", "no-store");
  res.json({
    ...META,
    target_date: braSync.latestValidDate || braSync.latestBulletinDate || META.target_date,
    massifs: bra.state.liveMassifs,
    braSync,
  });
});

app.get("/api/bra/status", (_req, res) => {
  bra.maybeTriggerBackgroundRefresh();
  res.set("Cache-Control", "no-store");
  res.json({
    braSync: bra.getSyncSummary(),
    massifs: bra.state.liveMassifs.map((m) => ({
      key: m.key,
      name: m.name,
      mountain: m.mountain || "",
      date: m.date,
      valid_date: m.valid_date || "",
      validite: m.date_validite || "",
      r1: m.r1,
      r2: m.r2,
      rmax: m.rmax,
      r1_init: m.r1_init ?? null,
      evol1: m.evol1 ?? null,
      alt: m.alt,
      loc1: m.loc1 || "",
      loc2: m.loc2 || "",
      snowline_n: m.snowline_n || 0,
      snowline_s: m.snowline_s || 0,
      aspects: m.aspects,
      accidentel: m.accidentel || "",
      snow72: m.snow72,
      vw: m.vw,
      wind_dir: m.wind_dir,
    })),
  });
});

app.post("/api/bra/refresh", async (req, res) => {
  await bra.hydrateFromFirestore().catch(() => {});
  const waitArome = req.query.waitArome === "1" || req.query.waitArome === "true";
  const braSync = await bra.refreshNow({ force: true, waitArome });
  res.set("Cache-Control", "no-store");
  res.json({
    braSync,
    massifs: bra.state.liveMassifs,
  });
});

app.get("/api/inspect", (req, res) => {
  stats.record("inspect", req);
  bra.maybeTriggerBackgroundRefresh();
  const lat = parseFloat(req.query.lat);
  const lon = parseFloat(req.query.lon);
  if (!Number.isFinite(lat) || !Number.isFinite(lon)) {
    return res.status(400).json({ error: "lat and lon required" });
  }
  const scen = req.query.scen === "d3" ? "d3" : "live";
  const group = normalizeGroup(req.query.group);
  const tracked = req.query.tracked === "1" || req.query.tracked === "true";

  const info = samplePoint(lat, lon, scen, group, tracked);
  if (!info) {
    return res.json({ outOfBounds: true, bounds: META.bounds });
  }
  res.set("Cache-Control", "no-store");
  return res.json(info);
});

function haversineKm(lat1, lon1, lat2, lon2) {
  const R = 6371;
  const dLat = ((lat2 - lat1) * Math.PI) / 180;
  const dLon = ((lon2 - lon1) * Math.PI) / 180;
  const a =
    Math.sin(dLat / 2) * Math.sin(dLat / 2) +
    Math.cos((lat1 * Math.PI) / 180) * Math.cos((lat2 * Math.PI) / 180) * Math.sin(dLon / 2) * Math.sin(dLon / 2);
  return 2 * R * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
}

app.post("/api/route", (req, res) => {
  stats.record("route", req);
  bra.maybeTriggerBackgroundRefresh();
  const rawPts = Array.isArray(req.body?.points) ? req.body.points : [];
  if (rawPts.length < 2 || rawPts.length > 600) {
    return res.status(400).json({ error: "Provide between 2 and 600 waypoints" });
  }
  const pts = [];
  for (let i = 0; i < rawPts.length; i++) {
    const p = rawPts[i];
    if (!Array.isArray(p) || p.length < 2) {
      return res.status(400).json({ error: `Invalid waypoint at index ${i}` });
    }
    const la = Number(p[0]);
    const lo = Number(p[1]);
    if (!Number.isFinite(la) || !Number.isFinite(lo) || la < -90 || la > 90 || lo < -180 || lo > 180) {
      return res.status(400).json({ error: `Out-of-range coordinate at index ${i}` });
    }
    pts.push([la, lo]);
  }
  const scen = req.body.scen === "d3" ? "d3" : "live";
  const group = normalizeGroup(req.body.group);
  const tracked = Boolean(req.body.tracked);

  const classifyPoint = (info) => {
    if (info.isSnowFree) return { level: "snowfree", code: "N", rank: 0 };
    if (info.slope >= 30 && info.rrNivo > 2.5) return { level: "critical", code: "P", rank: 5 };
    if (info.slope >= 30 && info.rrNivo > 1.5) return { level: "danger", code: "R", rank: 4 };
    if (info.slope >= 30 && info.rrNivo > 1.0) return { level: "caution", code: "O", rank: 3 };
    if (info.isRunoutExposed) return { level: "runout", code: "B", rank: 2 };
    return { level: "safe", code: "G", rank: 1 };
  };

  let crux = null;
  let bestScore = -1;
  let fallbackCrux = null;
  let distKm = 0;
  let dplusM = 0;
  let maxSlope = 0;
  let prevElev = null;
  let runoutHits = 0;
  let maxRank = 0;
  let maxLevel = "safe";
  const expM = { critical: 0, danger: 0, caution: 0, runout: 0, safe: 0, snowfree: 0 };
  const samples = [];
  let approxTotalKm = 0;
  for (let i = 0; i < pts.length - 1; i++) {
    approxTotalKm += haversineKm(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]);
  }
  const targetStepM = Math.max(40, Math.min(200, (approxTotalKm * 1000) / 1200));
  const waypointElevs = new Array(pts.length).fill(null);

  for (let i = 0; i < pts.length - 1; i++) {
    const [latA, lonA] = pts[i];
    const [latB, lonB] = pts[i + 1];
    const segKm = haversineKm(latA, lonA, latB, lonB);
    const subSteps = Math.max(1, Math.min(400, Math.ceil((segKm * 1000) / targetStepM)));
    const stepKm = segKm / subSteps;
    const stepM = stepKm * 1000.0;
    for (let s = 0; s <= subSteps; s++) {
      if (i > 0 && s === 0) continue;
      const t = s / subSteps;
      const curKm = distKm + segKm * t;
      const info = samplePoint(latA + (latB - latA) * t, lonA + (lonB - lonA) * t, scen, group, tracked);
      if (!info) continue;
      if (s === 0) waypointElevs[i] = info.z;
      if (s === subSteps) waypointElevs[i + 1] = info.z;
      if (prevElev !== null && info.z > prevElev + 2) dplusM += info.z - prevElev;
      prevElev = info.z;
      if (!fallbackCrux) fallbackCrux = info;

      const cls = classifyPoint(info);
      const contribM = (i === 0 && s === 0) ? 0 : stepM;
      expM[cls.level] += contribM;
      if (cls.rank > maxRank) {
        maxRank = cls.rank;
        maxLevel = cls.level;
      }
      samples.push({ dKm: curKm, segM: contribM, info, ...cls });

      if (info.isSnowFree) continue;
      if (info.slope > maxSlope) maxSlope = info.slope;
      if (info.isRunoutExposed) runoutHits++;
      const gate = 1.0 / (1.0 + Math.exp(-(info.slope - 28.5) / 2.2));
      const runoutBonus = info.isRunoutExposed ? 0.35 : 0;
      const score = info.rrNivo * gate * (1 + Math.max(0, info.slope - 28) * 0.04) + runoutBonus;
      if (score > bestScore) {
        bestScore = score;
        crux = info;
      }
    }
    distKm += segKm;
  }
  const chosen = crux || fallbackCrux;
  if (!chosen) return res.json({ outOfBounds: true });

  // Group contiguous problematic passages (rank >= 2), bridging tiny safe gaps <= 80 m
  const rawPassages = [];
  let cur = null;
  let gapM = 0;
  for (const smp of samples) {
    const isExposed = smp.rank >= 2;
    if (isExposed) {
      const cat = smp.rank >= 3 ? "slope" : "runout";
      if (cur && cur.cat === cat && gapM <= 80) {
        cur.endKm = smp.dKm;
        cur.lengthM += smp.segM + gapM;
        gapM = 0;
        if (
          smp.rank > cur.peak.rank ||
          (smp.rank === cur.peak.rank && smp.info.rrNivo > cur.peak.info.rrNivo) ||
          (smp.rank === cur.peak.rank && smp.info.rrNivo === cur.peak.info.rrNivo && smp.info.slope > cur.peak.info.slope)
        ) {
          cur.peak = smp;
          cur.level = smp.level;
          cur.rank = smp.rank;
        }
      } else {
        if (cur) rawPassages.push(cur);
        cur = {
          cat,
          startKm: smp.dKm,
          endKm: smp.dKm,
          lengthM: Math.max(smp.segM, 0),
          level: smp.level,
          rank: smp.rank,
          peak: smp,
        };
        gapM = 0;
      }
    } else if (cur) {
      gapM += smp.segM;
      if (gapM > 80) {
        rawPassages.push(cur);
        cur = null;
        gapM = 0;
      }
    }
  }
  if (cur) rawPassages.push(cur);

  // Sort by severity, then rrNivo, then length; merge out-and-back overlapping peaks (<= 150 m)
  rawPassages.sort((a, b) =>
    (b.rank - a.rank) ||
    (b.peak.info.rrNivo - a.peak.info.rrNivo) ||
    (b.lengthM - a.lengthM)
  );
  const mergedPassages = [];
  for (const p of rawPassages) {
    const pk = p.peak;
    const pkKm = Number(pk.dKm.toFixed(1));
    let dup = null;
    for (const kept of mergedPassages) {
      if (
        kept.cat === p.cat &&
        Math.abs(pk.dKm - kept.peakKm) >= 0.25 &&
        haversineKm(pk.info.lat, pk.info.lon, kept.lat, kept.lon) <= 0.15
      ) {
        dup = kept;
        break;
      }
    }
    if (dup) {
      dup.roundTrip = true;
      if (!dup.kmList.includes(pkKm)) dup.kmList.push(pkKm);
      dup.kmList.sort((a, b) => a - b);
    } else {
      mergedPassages.push({
        cat: p.cat,
        level: p.level,
        rank: p.rank,
        startKm: Number(p.startKm.toFixed(1)),
        endKm: Number(p.endKm.toFixed(1)),
        peakKm: pkKm,
        kmList: [pkKm],
        roundTrip: false,
        lengthM: Math.max(20, Math.round(p.lengthM / 10) * 10),
        lat: Number(pk.info.lat.toFixed(5)),
        lon: Number(pk.info.lon.toFixed(5)),
        z: pk.info.z,
        slope: pk.info.slope,
        aspect8: pk.info.aspect8,
        rrNivo: Number(pk.info.rrNivo.toFixed(2)),
        dLocal: Number(pk.info.dLocal.toFixed(1)),
        info: pk.info,
      });
    }
  }
  const topPassages = mergedPassages.slice(0, 5).map(({ cat, ...rest }, idx) => ({ num: idx + 1, ...rest }));

  // Peak-preserving profile downsampling (<= 180 points)
  const MAX_PROF = 180;
  let profSamples = samples;
  if (samples.length > MAX_PROF) {
    profSamples = [samples[0]];
    const innerN = MAX_PROF - 2;
    for (let b = 0; b < innerN; b++) {
      const i0 = 1 + Math.floor((b * (samples.length - 2)) / innerN);
      const i1 = 1 + Math.floor(((b + 1) * (samples.length - 2)) / innerN);
      let best = samples[i0];
      for (let k = i0 + 1; k < Math.max(i1, i0 + 1) && k < samples.length - 1; k++) {
        const cand = samples[k];
        if (cand.rank > best.rank || (cand.rank === best.rank && cand.info.rrNivo > best.info.rrNivo)) {
          best = cand;
        }
      }
      profSamples.push(best);
    }
    profSamples.push(samples[samples.length - 1]);
  }
  const profile = profSamples.map((s) => ({
    d: Number(s.dKm.toFixed(2)),
    z: s.info.z,
    l: s.code,
    la: Number(s.info.lat.toFixed(5)),
    lo: Number(s.info.lon.toFixed(5)),
    s: s.info.slope,
    r: Number(s.info.rrNivo.toFixed(2)),
  }));

  const round10 = (v) => (v > 0 && v < 10 ? 10 : Math.round(v / 10) * 10);
  const exposure = {
    criticalM: round10(expM.critical),
    dangerM: round10(expM.danger),
    cautionM: round10(expM.caution),
    runoutM: round10(expM.runout),
    safeM: round10(expM.safe),
    snowFreeM: round10(expM.snowfree),
    totalM: Math.round(distKm * 1000),
  };

  return res.json({
    crux: chosen,
    waypointCount: pts.length,
    waypointElevs,
    distKm: Number(distKm.toFixed(1)),
    dplusM: Math.round(dplusM),
    maxSlope: Math.round(maxSlope),
    runoutHits,
    maxLevel: maxRank === 0 ? "safe" : maxLevel,
    exposure,
    passages: topPassages,
    totalPassages: mergedPassages.length,
    profile,
  });
});

// --- Fast 4-bit indexed PNG encoder (exact 7-color risk + runout palette) ---
const PNG_CRC_TAB = new Uint32Array(256);
for (let n = 0; n < 256; n++) {
  let c = n;
  for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
  PNG_CRC_TAB[n] = c >>> 0;
}

function pngCrc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = PNG_CRC_TAB[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function makePngChunk(type, payload) {
  const out = Buffer.allocUnsafe(12 + payload.length);
  out.writeUInt32BE(payload.length, 0);
  out.write(type, 4, 4, "ascii");
  payload.copy(out, 8);
  out.writeUInt32BE(pngCrc32(out.subarray(4, 8 + payload.length)), 8 + payload.length);
  return out;
}

const PNG_SIG = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
// Exact palette matching the risk & runout overlay RGBA values:
// 0=transparent, 1=orange, 2=red, 3=purple, 4=runout(BRA<=2), 5=runout(BRA=3), 6=runout(BRA>=4)
const TILE_PALETTE_RGBA = [
  [0, 0, 0, 0],
  [249, 115, 22, 160],
  [239, 68, 68, 185],
  [147, 51, 234, 205],
  [56, 189, 248, 125],
  [56, 189, 248, 160],
  [56, 189, 248, 185],
];
const TILE_IHDR_4BIT = (() => {
  const d = Buffer.alloc(13);
  d.writeUInt32BE(256, 0);
  d.writeUInt32BE(256, 4);
  d[8] = 4; // bit depth: 4-bit indexed (2 pixels/byte)
  d[9] = 3; // color type: indexed-color (PLTE + tRNS)
  return makePngChunk("IHDR", d);
})();
const TILE_PLTE_CHUNK = (() => {
  const d = Buffer.alloc(TILE_PALETTE_RGBA.length * 3);
  for (let i = 0; i < TILE_PALETTE_RGBA.length; i++) {
    d[i * 3] = TILE_PALETTE_RGBA[i][0];
    d[i * 3 + 1] = TILE_PALETTE_RGBA[i][1];
    d[i * 3 + 2] = TILE_PALETTE_RGBA[i][2];
  }
  return makePngChunk("PLTE", d);
})();
const TILE_TRNS_CHUNK = (() => {
  const d = Buffer.alloc(TILE_PALETTE_RGBA.length);
  for (let i = 0; i < TILE_PALETTE_RGBA.length; i++) d[i] = TILE_PALETTE_RGBA[i][3];
  return makePngChunk("tRNS", d);
})();
const TILE_IEND_CHUNK = makePngChunk("IEND", Buffer.alloc(0));
const TILE_PNG_HEADER = Buffer.concat([PNG_SIG, TILE_IHDR_4BIT, TILE_PLTE_CHUNK, TILE_TRNS_CHUNK]);

function encodeIndexed4Png(raw4) {
  const idat = makePngChunk("IDAT", zlib.deflateSync(raw4, { level: 1 }));
  return Buffer.concat([TILE_PNG_HEADER, idat, TILE_IEND_CHUNK]);
}

// --- Precompiled per-massif lookup cache (rebuilt only when BRA/AROME version changes) ---
let compiledMassifsVer = null;
let compiledMassifsRef = null;
let compiledMassifs = [];

function compileMassifSplit(m) {
  if (!m) {
    return { mode: 0, alt: 0, r1: 2, r2: 2, rDef: 2, latMid: NaN, lonMid: NaN, bandMode: 0 };
  }
  const alt = Number(m.alt || 0);
  const r1 = m.r1;
  const r2 = m.r2;
  const rDef = m.rmax ?? r1 ?? 2;
  const latMid = m.lat_mid ?? m.lat;
  const lonMid = m.lon_mid ?? m.lon;
  let mode = 0;
  let bandMode = 0;

  if (r1 != null && r2 != null && r1 !== r2) {
    if (alt > 0) {
      const l1 = String(m.loc1 || "").toLowerCase();
      const l2 = String(m.loc2 || "").toLowerCase();
      const l1Above = l1.includes(">") || l1.includes("dessus");
      const l2Below = l2.includes("<") || l2.includes("dessous");
      mode = l1Above && l2Below ? 1 : 2;
      bandMode = 1;
    } else {
      const u1 = String(m.loc1 || "").trim().toUpperCase();
      const u2 = String(m.loc2 || "").trim().toUpperCase();
      if (Number.isFinite(latMid)) {
        if ((u1 === "S" || u1 === "SUD") && (u2 === "N" || u2 === "NORD")) { mode = 3; bandMode = 3; }
        else if ((u1 === "N" || u1 === "NORD") && (u2 === "S" || u2 === "SUD")) { mode = 4; bandMode = 4; }
      }
      if (mode === 0 && Number.isFinite(lonMid)) {
        if ((u1 === "E" || u1 === "EST") && (u2 === "W" || u2 === "OUEST")) { mode = 5; bandMode = 5; }
        else if ((u1 === "W" || u1 === "OUEST") && (u2 === "E" || u2 === "EST")) { mode = 6; bandMode = 6; }
      }
    }
  }
  return { mode, alt, r1, r2, rDef, latMid, lonMid, bandMode };
}

function getCompiledMassifs() {
  const ver = bra.state.version;
  const liveRef = bra.state.liveMassifs;
  if (compiledMassifsVer === ver && compiledMassifsRef === liveRef && compiledMassifs.length === liveRef.length) {
    return compiledMassifs;
  }
  const baseMassifs = bra.state.baseMassifs;
  const baseCritSets = bra.state.baseCritSets;
  const liveCritSets = bra.state.liveCritSets;
  const out = new Array(liveRef.length);
  for (let i = 0; i < liveRef.length; i++) {
    const bm = baseMassifs[i];
    const lm = liveRef[i];
    const baseSplit = compileMassifSplit(bm);
    const liveSplit = compileMassifSplit(lm);
    const baseCritFrac = bm && Array.isArray(bm.aspects) && bm.aspects.length ? bm.aspects.length / 8 : 1;
    const liveCritFrac = lm && Array.isArray(lm.aspects) && lm.aspects.length ? lm.aspects.length / 8 : 1;
    const zN = Number((lm && lm.snowline_n) || 0);
    const zS = Number((lm && lm.snowline_s) || 0);
    const hasSnow = zN > 0 || zS > 0;
    const sn = zN > 0 ? zN : zS;
    const ss = zS > 0 ? zS : zN;
    const vwLive = Number((lm && lm.vw) || 0);
    const snowLive = Number((lm && lm.snow72) || 0);
    const meteoActive = vwLive > 4.0 && snowLive > 1.0;
    const windFactor = meteoActive ? Math.max(0, Math.min(1, (vwLive - 4.0) / 10.0)) : 0;
    const snowFactor = meteoActive ? Math.max(0, Math.min(1, snowLive / 30.0)) : 0;
    const windDir = (lm && lm.wind_dir != null) ? lm.wind_dir : (bm && bm.wind_dir != null ? bm.wind_dir : 270);
    out[i] = {
      baseCritMask: critSetToMask(baseCritSets[i]),
      liveCritMask: critSetToMask(liveCritSets[i]),
      critFracShift: liveCritFrac - baseCritFrac,
      baseSplit,
      liveSplit,
      hasSnow,
      snowMid: hasSnow ? 0.5 * (sn + ss) : 0,
      snowHalfDiff: hasSnow ? 0.5 * (sn - ss) : 0,
      snowMin: hasSnow ? Math.min(sn, ss) : 0,
      snowMax: hasSnow ? Math.max(sn, ss) : 0,
      snowMinD3: hasSnow ? Math.max(900, Math.min(sn, ss) - 250) : 0,
      snowMaxD3: hasSnow ? Math.max(900, Math.max(sn, ss) - 250) : 0,
      meteoActive,
      meteoCoeff: 0.22 * windFactor * snowFactor,
      windDir,
    };
  }
  compiledMassifsVer = ver;
  compiledMassifsRef = liveRef;
  compiledMassifs = out;
  return out;
}

function evalSplitDanger(sp, zElev, lat, lon) {
  switch (sp.mode) {
    case 1: return zElev >= sp.alt ? sp.r1 : sp.r2;
    case 2: return zElev < sp.alt ? sp.r1 : sp.r2;
    case 3: return lat <= sp.latMid ? sp.r1 : sp.r2;
    case 4: return lat >= sp.latMid ? sp.r1 : sp.r2;
    case 5: return lon >= sp.lonMid ? sp.r1 : sp.r2;
    case 6: return lon <= sp.lonMid ? sp.r1 : sp.r2;
    default: return sp.rDef;
  }
}

function evalSplitBand(sp, zElev, lat, lon) {
  switch (sp.bandMode) {
    case 1: return zElev >= sp.alt ? 1 : 0;
    case 3: return lat > sp.latMid ? 1 : 0;
    case 4: return lat < sp.latMid ? 1 : 0;
    case 5: return lon < sp.lonMid ? 1 : 0;
    case 6: return lon > sp.lonMid ? 1 : 0;
    default: return 0;
  }
}

function liveBaseRefProbFast(reg, mIdx, baseSplit, zElev, lat, lon) {
  const tbl = reg.pLiveRefTable;
  if (tbl) {
    const band = evalSplitBand(baseSplit, zElev, lat, lon);
    const baseOff = (mIdx * 2 + band) * LIVE_Z_BINS;
    if (tbl[baseOff] > 0) {
      const f = (zElev - (LIVE_Z_MIN + LIVE_Z_STEP * 0.5)) / LIVE_Z_STEP;
      if (f <= 0) return tbl[baseOff];
      if (f >= LIVE_Z_BINS - 1) return tbl[baseOff + LIVE_Z_BINS - 1];
      const i0 = f | 0;
      return tbl[baseOff + i0] + (tbl[baseOff + i0 + 1] - tbl[baseOff + i0]) * (f - i0);
    }
  }
  const dBase = evalSplitDanger(baseSplit, zElev, lat, lon);
  return BERA_REF_PROB[Math.max(1, Math.min(5, Math.round(dBase)))] || 0.114;
}

// --- Bounded server-side LRU tile cache (24 MB ≈ 2,500–3,500 indexed PNG tiles) ---
const TILE_CACHE_MAX_BYTES = 24 * 1024 * 1024;
const tileCache = new Map();
let tileCacheBytes = 0;
let tileCacheBraVer = null;

function clearTileCache() {
  tileCache.clear();
  tileCacheBytes = 0;
  tileCacheBraVer = bra.state.version;
}

function getTileCacheStats() {
  return { entries: tileCache.size, bytes: tileCacheBytes, maxBytes: TILE_CACHE_MAX_BYTES };
}

function getCachedTile(key, braVer) {
  if (tileCacheBraVer !== braVer) {
    tileCache.clear();
    tileCacheBytes = 0;
    tileCacheBraVer = braVer;
    return null;
  }
  const hit = tileCache.get(key);
  if (!hit) return null;
  // O(1) LRU promotion
  tileCache.delete(key);
  tileCache.set(key, hit);
  return hit;
}

function putCachedTile(key, buf, braVer) {
  if (tileCacheBraVer !== braVer) {
    tileCache.clear();
    tileCacheBytes = 0;
    tileCacheBraVer = braVer;
  }
  const prev = tileCache.get(key);
  if (prev) {
    tileCacheBytes -= prev.length;
    tileCache.delete(key);
  }
  if (buf.length > TILE_CACHE_MAX_BYTES) return;
  tileCache.set(key, buf);
  tileCacheBytes += buf.length;
  while (tileCacheBytes > TILE_CACHE_MAX_BYTES && tileCache.size > 0) {
    const oldestKey = tileCache.keys().next().value;
    const oldestBuf = tileCache.get(oldestKey);
    tileCache.delete(oldestKey);
    tileCacheBytes -= oldestBuf ? oldestBuf.length : 0;
  }
}

// Reusable scratch buffers (safe because tile renders execute strictly 1-at-a-time on the event loop)
const TILE_SIZE = 256;
const TILE_ROW_BYTES_4 = 1 + (TILE_SIZE >> 1); // 129 bytes per scanline (1 filter byte + 128 packed 4-bit bytes)
const TILE_RAW4 = Buffer.alloc(TILE_SIZE * TILE_ROW_BYTES_4);
const TILE_LONS = new Float64Array(TILE_SIZE);
const TILE_CCOORDS = new Float32Array(TILE_SIZE);
const TILE_HCCOORDS = new Float32Array(TILE_SIZE);
const DEG2RAD = Math.PI / 180;

function renderTilePng(z, x, y, activeRegions, isD3, frGroup, tracked, showRunout) {
  const compiled = getCompiledMassifs();
  const nMassifs = compiled.length;
  const pOff = isD3 ? 7 : 6;
  // Full 4x4 Catmull-Rom bicubic at z>=12 (pixel-identical); bilinear at z<=11 where 1 screen px >= 50 m
  const useBicubic = z >= 12;

  TILE_RAW4.fill(0);
  let hasAnyPixel = false;
  const pow2z = Math.pow(2, z);
  const invPow2z = 1 / pow2z;

  for (let px = 0; px < TILE_SIZE; px++) {
    TILE_LONS[px] = ((x + (px + 0.5) / TILE_SIZE) * invPow2z) * 360 - 180;
  }

  for (let ri = 0; ri < activeRegions.length; ri++) {
    const reg = activeRegions[ri];
    const {
      ny, nx, stride, buf, latMax, lonMin, rScale, cScale, rOff, cOff,
      hr, hrRScale, hrCScale, hrROff, hrCOff,
    } = reg;
    const regHasRunout = showRunout && stride >= 12;
    const hasForest = stride >= 12;

    for (let px = 0; px < TILE_SIZE; px++) {
      const dLon = TILE_LONS[px] - lonMin;
      TILE_CCOORDS[px] = dLon * cScale - cOff;
      if (hr) TILE_HCCOORDS[px] = dLon * hrCScale - hrCOff;
    }

    for (let py = 0; py < TILE_SIZE; py++) {
      const nMerc = Math.PI - (2 * Math.PI * (y + (py + 0.5) / TILE_SIZE)) * invPow2z;
      const lat = (180 / Math.PI) * Math.atan(0.5 * (Math.exp(nMerc) - Math.exp(-nMerc)));
      const dLat = latMax - lat;
      const rRaw = dLat * rScale - rOff;
      if (rRaw < -0.5 || rRaw > ny - 0.5) continue;
      const r = rRaw < 0 ? 0 : rRaw > ny - 1 ? ny - 1 : rRaw;

      const r0 = r | 0;
      const r1 = r0 < ny - 1 ? r0 + 1 : r0;
      const fr = r - r0;
      const rr = Math.round(r);
      const rowOff0 = r0 * nx;
      const rowOff1 = r1 * nx;
      const rowNear = rr * nx;
      const rowBase4 = py * TILE_ROW_BYTES_4 + 1;
      const hrCoord = hr ? dLat * hrRScale - hrROff : 0;

      for (let px = 0; px < TILE_SIZE; px++) {
        const cRaw = TILE_CCOORDS[px];
        if (cRaw < -0.5 || cRaw > nx - 0.5) continue;
        const c = cRaw < 0 ? 0 : cRaw > nx - 1 ? nx - 1 : cRaw;

        const oNear = (rowNear + Math.round(c)) * stride;
        const mIdx = buf[oNear + 5];
        if (mIdx === 255 || mIdx >= nMassifs) continue;

        const c0 = c | 0;
        const c1 = c0 < nx - 1 ? c0 + 1 : c0;
        const fc = c - c0;

        const o00 = (rowOff0 + c0) * stride;
        const o10 = (rowOff1 + c0) * stride;
        const o01 = (rowOff0 + c1) * stride;
        const o11 = (rowOff1 + c1) * stride;

        const w00 = (1 - fr) * (1 - fc);
        const w10 = fr * (1 - fc);
        const w01 = (1 - fr) * fc;
        const w11 = fr * fc;

        const cm = compiled[mIdx];
        const z00 = buf[o00] | (buf[o00 + 1] << 8);
        const z10 = buf[o10] | (buf[o10 + 1] << 8);
        const z01 = buf[o01] | (buf[o01 + 1] << 8);
        const z11 = buf[o11] | (buf[o11 + 1] << 8);
        const zElev = z00 * w00 + z10 * w10 + z01 * w01 + z11 * w11;

        if (cm.hasSnow && zElev < (isD3 ? cm.snowMinD3 : cm.snowMin)) continue;

        const runoutAlpha = regHasRunout
          ? buf[o00 + 11] * w00 + buf[o10 + 11] * w10 + buf[o01 + 11] * w01 + buf[o11 + 11] * w11
          : 0;
        const needRunout = regHasRunout && runoutAlpha >= 24.0;

        let sl = -1;
        let asp = -1;
        if (hr && sampleHrForTile(hr, hrCoord, TILE_HCCOORDS[px], useBicubic, needRunout)) {
          if (HR_TILE_OUT[1] === -2) continue;
          sl = HR_TILE_OUT[0];
          asp = HR_TILE_OUT[1];
        }
        if (sl < 0 || asp < 0) {
          sl = buf[o00 + 2] * w00 + buf[o10 + 2] * w10 + buf[o01 + 2] * w01 + buf[o11 + 2] * w11;
          if (sl < 30.0 && !needRunout) continue;
          asp = bilerpAspect(buf, o00, o10, o01, o11, oNear, w00, w10, w01, w11, 3);
        }

        if (cm.hasSnow) {
          if (isD3) {
            if (zElev < cm.snowMaxD3) {
              const sRaw = cm.snowMid + cm.snowHalfDiff * Math.cos(asp * DEG2RAD);
              const sEff = sRaw > 0 ? Math.max(900, sRaw - 250) : 0;
              if (sEff > 0 && zElev < sEff) continue;
            }
          } else if (zElev < cm.snowMax) {
            const sEff = cm.snowMid + cm.snowHalfDiff * Math.cos(asp * DEG2RAD);
            if (sEff > 0 && zElev < sEff) continue;
          }
        }

        const dBera = isD3 ? 3 : evalSplitDanger(cm.liveSplit, zElev, lat, TILE_LONS[px]);

        let palIdx = 0;
        if (sl < 30.0) {
          const runoutThresh = dBera >= 4 ? 24.0 : dBera >= 3 ? 26.0 : 28.0;
          if (dBera >= 2 && runoutAlpha >= runoutThresh && ((px + py) & 7) < 2) {
            palIdx = dBera >= 4 ? 6 : dBera >= 3 ? 5 : 4;
          }
        } else {
          let critW;
          if (isD3) {
            const lee = -Math.cos((asp - cm.windDir) * DEG2RAD);
            const leeW = lee <= -0.35 ? 0 : lee >= 0.05 ? 1 : (lee + 0.35) / 0.40;
            const northW = aspectCritWeightMask(asp, D3_NORTH_MASK);
            critW = leeW > northW ? leeW : northW;
          } else {
            critW = aspectCritWeightMask(asp, cm.liveCritMask);
          }

          const forestPct = hasForest
            ? buf[o00 + 10] * w00 + buf[o10 + 10] * w10 + buf[o01 + 10] * w01 + buf[o11 + 10] * w11
            : 0;

          const pd = MUNTER_PD[dBera] || 4;
          const frSlope = sl >= 40.0 ? 1.0 : Math.pow(2, (40.0 - sl) / 5.0);
          const frAspect = critW === 1 ? 1.0 : critW === 0 ? 2.0 : Math.pow(2, 1.0 - critW);
          const frTrack = tracked && (dBera === 2 || dBera === 3) ? 1.5 : 1;
          const frForest = forestPct <= 20.0 ? 1.0 : forestPct >= 65.0 ? 2.0 : 1.0 + (forestPct - 20.0) / 45.0;
          const rrBase = pd / (frSlope * frAspect * frGroup * frTrack * frForest);

          // Exact bound shortcut: mLocal is strictly clamped to [0.45, 2.5].
          // If rrBase * 2.5 <= 1.0, pixel is guaranteed transparent; if rrBase * 0.45 > 2.5, guaranteed purple.
          if (rrBase * 2.5 <= 1.0) {
            continue;
          }
          if (rrBase * 0.45 > 2.5) {
            palIdx = 3;
          } else {
            let p9;
            if (useBicubic) {
              p9 = sampleModelBicubicU8(buf, ny, nx, stride, r0, c0, fr, fc, mIdx, pOff, w00, w10, w01, w11, o00, o10, o01, o11, oNear) / 500.0;
            } else {
              const mw00 = buf[o00 + 5] === mIdx ? w00 : 0;
              const mw10 = buf[o10 + 5] === mIdx ? w10 : 0;
              const mw01 = buf[o01 + 5] === mIdx ? w01 : 0;
              const mw11 = buf[o11 + 5] === mIdx ? w11 : 0;
              const mwSum = mw00 + mw10 + mw01 + mw11;
              p9 = (mwSum > 1e-6
                ? (buf[o00 + pOff] * mw00 + buf[o10 + pOff] * mw10 + buf[o01 + pOff] * mw01 + buf[o11 + pOff] * mw11) / mwSum
                : buf[oNear + pOff]) / 500.0;
            }

            let mLocal;
            if (isD3) {
              const pRef = d3RefProb(reg, zElev, mIdx);
              const pc = p9 < 1e-4 ? 1e-4 : p9 > 0.999 ? 0.999 : p9;
              mLocal = (pc / (1 - pc)) / (pRef / (1 - pRef));
              if (mLocal < 0.45) mLocal = 0.45;
              else if (mLocal > 2.5) mLocal = 2.5;
            } else {
              const pRefBaseIn = liveBaseRefProbFast(reg, mIdx, cm.baseSplit, zElev, lat, TILE_LONS[px]);
              const pRefBase = pRefBaseIn < 0.015 ? 0.015 : pRefBaseIn > 0.49 ? 0.49 : pRefBaseIn;
              const pc = p9 < 1e-4 ? 1e-4 : p9 > 0.999 ? 0.999 : p9;
              const mPhys = (pc / (1 - pc)) / (pRefBase / (1 - pRefBase));

              const critWBase = aspectCritWeightMask(asp, cm.baseCritMask);
              const dCritCentered = (critW - critWBase) - cm.critFracShift;
              const mAspect = Math.abs(dCritCentered) < 1e-6 ? 1.0 : Math.pow(1.18, dCritCentered);

              let mMeteo = 1.0;
              if (cm.meteoActive) {
                const sx = (buf[o00 + 4] * w00 + buf[o10 + 4] * w10 + buf[o01 + 4] * w01 + buf[o11 + 4] * w11) - 40;
                const lee = -Math.cos((asp - cm.windDir) * DEG2RAD);
                const sxNorm = sx < -25 ? -1 : sx > 25 ? 1 : sx * 0.04;
                let deltaLog = cm.meteoCoeff * (0.65 * lee + 0.35 * sxNorm);
                if (deltaLog < -0.25) deltaLog = -0.25;
                else if (deltaLog > 0.25) deltaLog = 0.25;
                mMeteo = Math.exp(deltaLog);
              }

              mLocal = mPhys * mAspect * mMeteo;
              if (mLocal < 0.45) mLocal = 0.45;
              else if (mLocal > 2.5) mLocal = 2.5;
            }

            const rrNivo = rrBase * mLocal;
            if (rrNivo > 2.5) palIdx = 3;
            else if (rrNivo > 1.5) palIdx = 2;
            else if (rrNivo > 1.0) palIdx = 1;
          }
        }

        if (palIdx > 0) {
          hasAnyPixel = true;
          const bytePos = rowBase4 + (px >> 1);
          if ((px & 1) === 0) {
            TILE_RAW4[bytePos] = (TILE_RAW4[bytePos] & 0x0f) | (palIdx << 4);
          } else {
            TILE_RAW4[bytePos] = (TILE_RAW4[bytePos] & 0xf0) | palIdx;
          }
        }
      }
    }
  }

  return hasAnyPixel ? encodeIndexed4Png(TILE_RAW4) : EMPTY_TILE_PNG;
}

// --- Non-blocking single-tile-per-tick queue ---
// Yields 2 ms between queued uncached tile renders so libuv completes both accept() and read()
// for interactive /api/inspect, /api/route, and /api/meta requests without waiting for tile bursts,
// and skips tiles aborted by zoom/pan with zero CPU cost.
const tileRenderQueue = [];
let tileQueueHead = 0;
let tileQueueScheduled = false;

function drainTileQueue() {
  tileQueueScheduled = false;
  while (tileQueueHead < tileRenderQueue.length) {
    const job = tileRenderQueue[tileQueueHead++];
    if (tileQueueHead >= 64 && tileQueueHead * 2 >= tileRenderQueue.length) {
      tileRenderQueue.splice(0, tileQueueHead);
      tileQueueHead = 0;
    }
    if (job.cancelled || job.res.destroyed || job.res.writableEnded) {
      continue;
    }
    try {
      const braVer = bra.state.version;
      let outBuf = getCachedTile(job.cacheKey, braVer);
      if (!outBuf) {
        outBuf = renderTilePng(
          job.z, job.x, job.y, job.activeRegions, job.isD3, job.frGroup, job.tracked, job.showRunout
        );
        putCachedTile(job.cacheKey, outBuf, braVer);
      }
      if (!job.cancelled && !job.res.destroyed && !job.res.writableEnded) {
        job.res.set({ "Content-Type": "image/png", "Cache-Control": `public, max-age=${job.cacheMaxAge}` });
        job.res.send(outBuf);
      }
    } catch (err) {
      if (!job.res.destroyed && !job.res.writableEnded) {
        job.res.status(500).end();
      }
    }
    // Rendered one tile — yield through setImmediate (so libuv runs poll + refreshes uv_now())
    // and then a 3 ms timer (>1 ms integer timer quantization) so /api/inspect & /api/route
    // reliably complete accept()+read() and preempt queued tiles.
    if (tileQueueHead < tileRenderQueue.length) {
      tileQueueScheduled = true;
      setImmediate(() => setTimeout(drainTileQueue, 3));
      return;
    }
  }
  tileRenderQueue.length = 0;
  tileQueueHead = 0;
}

// On-demand Slippy Map PNG tile renderer (256x256 4-bit indexed PNG) across ALL French massifs (z=6..17)!
app.get("/api/tile/:z/:x/:y.png", (req, res) => {
  bra.maybeTriggerBackgroundRefresh();
  const z = parseInt(req.params.z, 10);
  const x = parseInt(req.params.x, 10);
  const y = parseInt(req.params.y, 10);
  if (!Number.isFinite(z) || !Number.isFinite(x) || !Number.isFinite(y) || z < 6 || z > 17) {
    res.set("Content-Type", "image/png");
    return res.send(EMPTY_TILE_PNG);
  }

  const lonW = tile2lon(x, z);
  const lonE = tile2lon(x + 1, z);
  const latN = tile2lat(y, z);
  const latS = tile2lat(y + 1, z);

  const activeRegions = REGIONS.filter(
    (reg) => !(latN < reg.latMin || latS > reg.latMax || lonE < reg.lonMin || lonW > reg.lonMax)
  );
  if (activeRegions.length === 0) {
    res.set({ "Content-Type": "image/png", "Cache-Control": "public, max-age=86400" });
    return res.send(EMPTY_TILE_PNG);
  }

  const isD3 = req.query.scen === "d3";
  const group = normalizeGroup(req.query.group);
  const tracked = req.query.tracked === "1" || req.query.tracked === "true";
  const showRunout = req.query.runout !== "0";
  const frGroup = groupReductionFR(group);
  const cacheMaxAge = req.query.v ? 3600 : 300;
  const braVer = bra.state.version;
  const cacheKey = `${isD3 ? "d3" : braVer}|${z}/${x}/${y}|${group}|${tracked ? 1 : 0}|${showRunout ? 1 : 0}`;

  // Fast path: serve cached tiles immediately without queuing
  const cached = getCachedTile(cacheKey, braVer);
  if (cached) {
    res.set({ "Content-Type": "image/png", "Cache-Control": `public, max-age=${cacheMaxAge}` });
    return res.send(cached);
  }

  const job = {
    z, x, y, activeRegions, isD3, frGroup, tracked, showRunout,
    cacheKey, cacheMaxAge, res, cancelled: false,
  };
  res.on("close", () => {
    if (!res.writableEnded) job.cancelled = true;
  });
  tileRenderQueue.push(job);
  if (!tileQueueScheduled) {
    tileQueueScheduled = true;
    setImmediate(drainTileQueue);
  }
});

app.use((req, res, next) => {
  if (req.method === "GET" && (req.path === "/" || req.path === "/index.html")) {
    stats.record("page", req);
    res.set("Cache-Control", "no-cache, no-store, must-revalidate");
  }
  next();
});

app.use(express.static(path.join(__dirname, "public")));

const port = Number(process.env.PORT || 8080);
const host = process.env.K_SERVICE ? "0.0.0.0" : "127.0.0.1";
if (require.main === module) {
  const server = app.listen(port, host, () => {
    console.log(
      `NivoDiff France (${REGIONS.length} regions, ${META.massifs.length} massifs) running at http://localhost:${port}`
    );
    bra.hydrateFromFirestore()
      .then(() => bra.refreshNow({ force: false }))
      .catch(() => {});
    stats.start();
  });
  const shutdown = () => {
    stats.stop();
    stats.flush().finally(() => {
      server.close(() => process.exit(0));
    });
  };
  process.once("SIGTERM", shutdown);
  process.once("SIGINT", shutdown);
}

module.exports = {
  app,
  bra,
  stats,
  REGIONS,
  samplePoint,
  aspectCritWeight,
  continuousAspectFR,
  continuousSlopeFR,
  forestReductionFR,
  normalizeGroup,
  groupReductionFR,
  formatSubLevel,
  computePixelLiveRisk,
  computeLiveBaseRefTable,
  liveBaseRefProb,
  parseHrGrid,
  sampleHrSlope,
  sampleHrAspect,
  sampleModelBicubicU8,
  bilerpAspect,
  d3RefProb,
  clearTileCache,
  getTileCacheStats,
};
