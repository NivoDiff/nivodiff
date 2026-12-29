"use strict";

const express = require("express");
const fs = require("fs");
const path = require("path");
const { Worker } = require("worker_threads");
const { createBraManager, dangerForElevation, snowlineForAspect, sampleWindAtElevation } = require("./bra_updater");
const { createGridUpdater, applyPlanarChannelsInPlace } = require("./grid_updater");
const { createStatsTracker } = require("./stats");
const { createPerfMonitor } = require("./perf_monitor");
const { createReportHandler } = require("./report_handler");
const { generateRoutePdf } = require("./pdf_export");
const {
  createIgnDemCache,
  latLonToMetaKey,
  sampleMetaTileAtLatLon,
  sampleMicroReliefAtLatLon,
  serializePatchForWorker,
} = require("./ign_dem");
const {
  EMPTY_TILE_PNG,
  parseHrGrid,
  sampleHrSlope,
  sampleHrAspect,
  sampleModelBicubicU8,
  bilerpAspect,
  critSetToMask,
  d3CurveAt,
  d3RefProb,
  fcstRefProbFast,
  computeFcstSnowDrop,
  computeFcstStormWeight,
  computeFcstCritWeight,
  computeWindDriftFactor,
  compileMassifsList,
  renderTilePng,
} = require("./tile_renderer");

function readFileIntoSharedBuffer(filePath) {
  const fd = fs.openSync(filePath, "r");
  try {
    const { size } = fs.fstatSync(fd);
    const sab = new SharedArrayBuffer(size);
    const view = Buffer.from(sab);
    let offset = 0;
    while (offset < size) {
      const n = fs.readSync(fd, view, offset, size - offset, offset);
      if (n <= 0) break;
      offset += n;
    }
    return view;
  } finally {
    fs.closeSync(fd);
  }
}

const app = express();
app.use(express.json({ limit: "256kb" }));
const stats = createStatsTracker();
const ignDem = createIgnDemCache();
const perfMonitor = createPerfMonitor();
const reportHandler = createReportHandler();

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

function computeFcstRefTable(buf, ny, nx, stride, nMassifs) {
  const nSlots = nMassifs * LIVE_Z_BINS;
  const binHists = new Array(nSlots);
  const binCounts = new Int32Array(nSlots);
  const mHists = new Array(nMassifs);
  const mCounts = new Int32Array(nMassifs);
  const total = ny * nx;

  for (let i = 0; i < total; i++) {
    const o = i * stride;
    const mIdx = buf[o + 5];
    if (mIdx === 255 || mIdx >= nMassifs) continue;
    const sl = buf[o + 2];
    if (sl < 30) continue;
    const z = buf[o] | (buf[o + 1] << 8);
    if (z < 900) continue;
    const pByte = buf[o + 7];
    let zb = Math.floor((z - LIVE_Z_MIN) / LIVE_Z_STEP);
    if (zb < 0) zb = 0;
    else if (zb >= LIVE_Z_BINS) zb = LIVE_Z_BINS - 1;
    const sKey = mIdx * LIVE_Z_BINS + zb;
    let h = binHists[sKey];
    if (!h) {
      h = new Uint32Array(256);
      binHists[sKey] = h;
    }
    h[pByte]++;
    binCounts[sKey]++;
    let mh = mHists[mIdx];
    if (!mh) {
      mh = new Uint32Array(256);
      mHists[mIdx] = mh;
    }
    mh[pByte]++;
    mCounts[mIdx]++;
  }

  const histMedian = (h, count) => {
    const half = count >> 1;
    let acc = 0;
    for (let v = 0; v < 256; v++) {
      acc += h[v];
      if (acc >= half) return Math.max(0.015, Math.min(0.49, v / 500.0));
    }
    return 0;
  };

  const table = new Float64Array(nSlots);
  for (let mi = 0; mi < nMassifs; mi++) {
    const baseOff = mi * LIVE_Z_BINS;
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
    } else if (mHists[mi] && mCounts[mi] >= 5) {
      const med = histMedian(mHists[mi], mCounts[mi]);
      for (let zb = 0; zb < LIVE_Z_BINS; zb++) table[baseOff + zb] = med;
    }
  }
  return table;
}

// Load all regional binary terrain+NivoDiff grids (+ optional ~30 m sparse NDHR slope/aspect grids) into SharedArrayBuffers
// so the background tile worker thread shares the exact same memory pages with zero extra RAM copy.
const isRealFcstMeta = () => META.forecast_mode === "snowpack_arome_jplus";

const REGIONS = process.env.NIVODIFF_SKIP_GRIDS === "1"
  ? []
  : Array.isArray(META.regions)
  ? META.regions.map((r) => {
      const [latMin, latMax, lonMin, lonMax] = r.bounds;
      const stride = r.stride || META.stride || 12;
      const buf = readFileIntoSharedBuffer(path.join(DATA_DIR, r.file));
      const hasPool = Number.isFinite(r.fy) && Number.isFinite(r.fx) && r.fy > 0 && r.fx > 0;
      const rScale = hasPool ? COP30_PPD / r.fy : (r.ny - 1) / (latMax - latMin);
      const cScale = hasPool ? COP30_PPD / r.fx : (r.nx - 1) / (lonMax - lonMin);
      const rOff = hasPool ? (r.fy - 1) / (2 * r.fy) : 0;
      const cOff = hasPool ? (r.fx - 1) / (2 * r.fx) : 0;

      let hr = null;
      let hrRScale = 0, hrCScale = 0, hrROff = 0, hrCOff = 0;
      if (r.hr_file && fs.existsSync(path.join(DATA_DIR, r.hr_file))) {
        hr = parseHrGrid(readFileIntoSharedBuffer(path.join(DATA_DIR, r.hr_file)), r.hr_ny, r.hr_nx);
        hrRScale = COP30_PPD / r.hr_fy;
        hrCScale = COP30_PPD / r.hr_fx;
        hrROff = (r.hr_fy - 1) / (2 * r.hr_fy);
        hrCOff = (r.hr_fx - 1) / (2 * r.hr_fx);
      }

      const pD3Curve = computeD3RefCurve(buf, r.ny, r.nx, stride);
      const nMassifsInit = (META.massifs || []).length;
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
        pD3MassifScale: computeD3MassifOddsScale(buf, r.ny, r.nx, stride, pD3Curve, nMassifsInit),
        pLiveRefTable: computeLiveBaseRefTable(
          buf, r.ny, r.nx, stride, META.massifs || [], latMax, lonMin, rScale, cScale, rOff, cOff
        ),
        pFcstRefTable: isRealFcstMeta() ? computeFcstRefTable(buf, r.ny, r.nx, stride, nMassifsInit) : null,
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
        const buf = readFileIntoSharedBuffer(path.join(DATA_DIR, "alpes_nord_grid.bin"));
        const rScale = (META.ny - 1) / (META.bounds[1] - META.bounds[0]);
        const cScale = (META.nx - 1) / (META.bounds[3] - META.bounds[2]);
        const pD3Curve = computeD3RefCurve(buf, META.ny, META.nx, stride);
        const nMassifsInit = (META.massifs || []).length;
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
          pD3MassifScale: computeD3MassifOddsScale(buf, META.ny, META.nx, stride, pD3Curve, nMassifsInit),
          pLiveRefTable: computeLiveBaseRefTable(
            buf, META.ny, META.nx, stride, META.massifs || [], META.bounds[1], META.bounds[2], rScale, cScale, 0, 0
          ),
          pFcstRefTable: isRealFcstMeta() ? computeFcstRefTable(buf, META.ny, META.nx, stride, nMassifsInit) : null,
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

// Automatic daily 16:00 Europe/Paris BRA + live AROME manager (zero external cron cost)
const bra = createBraManager(META);

function findRegion(lat, lon) {
  for (let i = 0; i < REGIONS.length; i++) {
    const reg = REGIONS[i];
    if (lat >= reg.latMin && lat <= reg.latMax && lon >= reg.lonMin && lon <= reg.lonMax) {
      return reg;
    }
  }
  return null;
}

function azToAsp8(deg) {
  return ASPECTS_8[Math.floor((((deg % 360) + 360) % 360 + 22.5) / 45) % 8];
}

// Smooth [0, 1] membership in the 8-sector BRA rose (1.0 at critical sector centers,
// 0.0 at non-critical sector centers, linearly blended across the 45 deg transition).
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

const IS_VOELLMY_RUNOUT = String(META.runout_model || "").startsWith("voellmy");

function runoutThresholdForDanger(danger) {
  if (IS_VOELLMY_RUNOUT) {
    if (danger >= 4) return 24.0;
    if (danger >= 3) return 45.0;
    return 70.0;
  }
  if (danger >= 4) return 24.0;
  if (danger >= 3) return 26.0;
  return 28.0;
}

function runoutRegimeForScore(score) {
  if (IS_VOELLMY_RUNOUT) {
    if (score >= 70.0) return "bra2";
    if (score >= 45.0) return "bra3";
    if (score >= 24.0) return "bra4";
    return "none";
  }
  if (score >= 28.0) return "bra2";
  if (score >= 26.0) return "bra3";
  if (score >= 24.0) return "bra4";
  return "none";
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

function windDegToFrCompass(deg) {
  const dirs = ["N", "NE", "E", "SE", "S", "SO", "O", "NO"];
  const d = ((Number(deg || 0) % 360) + 360) % 360;
  return dirs[Math.round(d / 45) % 8];
}

function computePixelLiveRisk(pBase, pRefBaseIn, critWBase, dLive, critWLive, asp, sx, baseM, liveM, zElev = 2500) {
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

  // Zero-mean altitude-stratified live wind-drift redistribution: scours windward/exposed slopes (<1)
  // and loads leeward/sheltered slopes (>1) without shifting the massif-wide mean off Météo-France's BRA level.
  const windHere = sampleWindAtElevation(liveM, zElev, false, baseM);
  const snowLive = Number(liveM.snow72 || 0);
  const lee = -Math.cos(((asp - windHere.dir) * Math.PI) / 180); // [-1, +1]
  const mMeteo = computeWindDriftFactor(windHere.vw, snowLive, lee, sx);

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

function samplePoint(lat, lon, scen, group, tracked, ignTile = null) {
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
  let z = z00 * w00 + z10 * w10 + z01 * w01 + z11 * w11;

  const baseM = bra.state.baseMassifs[rawMIdx];
  const liveM = bra.state.liveMassifs[rawMIdx];
  const isFcst = scen === "fcst" || scen === "d3";
  const isRealFcst = isFcst && Boolean(reg.pFcstRefTable);
  const isLegacyD3 = isFcst && !isRealFcst;

  let windHere = sampleWindAtElevation(liveM, z, isRealFcst, baseM);
  let windDirEff = windHere.dir;

  let sl = -1, asp = -1;
  let demSource = "copernicus_30m";
  let ignMicro = null;
  if (ignTile) {
    ignMicro = sampleMicroReliefAtLatLon(ignTile, lat, lon, windDirEff);
    if (ignMicro) {
      z = ignMicro.elev;
      sl = ignMicro.slope;
      asp = ignMicro.aspect;
      demSource = "ign_8m";
      // Re-sample altitude-stratified ridge wind at exact IGN ~8 m elevation
      const windExact = sampleWindAtElevation(liveM, z, isRealFcst, baseM);
      if (Math.abs(windExact.dir - windDirEff) >= 5) {
        ignMicro = sampleMicroReliefAtLatLon(ignTile, lat, lon, windExact.dir) || ignMicro;
      }
      windHere = windExact;
      windDirEff = windExact.dir;
    } else {
      const ignSample = sampleMetaTileAtLatLon(ignTile, lat, lon);
      if (ignSample) {
        sl = ignSample.slope;
        asp = ignSample.aspect;
        demSource = "ign_8m";
      }
    }
  }
  if ((sl < 0 || asp < 0) && reg.hr) {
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
  const sxGrid = bilerpU8(4) - 40;
  const sx = ignMicro ? ignMicro.sx8m : sxGrid;
  const windLee = -Math.cos(((asp - windDirEff) * Math.PI) / 180);

  const p9 = sampleModelBicubicU8(buf, ny, nx, stride, r0, c0, fr, fc, rawMIdx, isFcst ? 7 : 6, w00, w10, w01, w11, o00, o10, o01, o11, oNear) / 500.0;
  const ssk = bilerpModelU8(8) / 50.0;
  const ac = bilerpModelU8(9) / 100.0;
  const forestPct = stride >= 12 ? bilerpU8(10) : 0;
  const runoutAlpha = stride >= 12 ? bilerpU8(11) : 0;

  const fcstDangerRaw = Number(liveM.r_j2 ?? liveM.fcst_danger ?? liveM.rmax ?? baseM.r_j2 ?? baseM.fcst_danger ?? baseM.rmax ?? 2);
  const fcstDanger = Math.max(1, Math.min(5, Math.round(Number.isFinite(fcstDangerRaw) ? fcstDangerRaw : 2)));
  const liveRmaxRaw = Number(liveM.rmax ?? liveM.r1 ?? baseM.rmax ?? 2);
  const liveRmax = Math.max(1, Math.min(5, Math.round(Number.isFinite(liveRmaxRaw) ? liveRmaxRaw : 2)));
  const fcstDangerDelta = fcstDanger - liveRmax;
  const fcstSnow24 = Number(liveM.fcst_snow24 ?? baseM.fcst_snow24 ?? 0);
  const fcstSnow72 = Number(liveM.fcst_snow72 ?? baseM.fcst_snow72 ?? 0);
  const fcstWind = sampleWindAtElevation(liveM, z, true, baseM);
  const fcstVw = fcstWind.vw;
  const fcstWindDir = fcstWind.dir;
  const fcstTa24 = Number(liveM.fcst_ta24 ?? baseM.fcst_ta24 ?? 0);

  let danger, critW, dLocal, dLocalRaw, mLocal, pLive;
  if (isRealFcst) {
    const dLiveHere = dangerForElevation(liveM, z, lat, lon);
    danger = Math.max(1, Math.min(5, dLiveHere + fcstDangerDelta));
    const liveCritMask = critSetToMask(bra.state.liveCritSets[rawMIdx]);
    const fcstStormW = computeFcstStormWeight(fcstSnow72, fcstVw);
    critW = computeFcstCritWeight(asp, liveCritMask, fcstWindDir, fcstStormW);
    const pRef = fcstRefProbFast(reg, rawMIdx, z);
    const pc = Math.max(1e-4, Math.min(1 - 1e-4, p9));
    mLocal = Math.max(0.45, Math.min(2.50, (pc / (1 - pc)) / (pRef / (1 - pRef))));
    dLocalRaw = danger + Math.log2(mLocal);
    dLocal = Math.max(1.0, Math.min(5.0, dLocalRaw));
    const pRefLive = BERA_REF_PROB[danger] || 0.114;
    const oddsLive = (pRefLive / (1 - pRefLive)) * mLocal;
    pLive = oddsLive / (1 + oddsLive);
  } else if (isLegacyD3) {
    danger = 3;
    const lee = -Math.cos(((asp - windHere.dir) * Math.PI) / 180);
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
    const res = computePixelLiveRisk(p9, pRefBase, critWBase, danger, critW, asp, sxGrid, baseM, liveM, z);
    dLocal = res.dLocal;
    dLocalRaw = res.dLocalRaw;
    mLocal = res.mLocal;
    pLive = res.pLive;
  }
  const inCrit = critW >= 0.5;

  const snowlineRaw = snowlineForAspect(liveM, asp);
  const fcstSnowDrop = isRealFcst ? computeFcstSnowDrop(fcstSnow24, fcstTa24) : 250;
  const snowlineEff = snowlineRaw > 0 ? (isFcst ? Math.max(900, snowlineRaw - fcstSnowDrop) : snowlineRaw) : 0;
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

  const microRelief = ignMicro
    ? {
        source: "ign_8m",
        curv_prof: Number(ignMicro.curvProf.toFixed(2)),
        curv_plan: Number(ignMicro.curvPlan.toFixed(2)),
        tpi_25m: Number(ignMicro.tpi25.toFixed(1)),
        tpi_80m: Number(ignMicro.tpi80.toFixed(1)),
        slope_std_25m: Number(ignMicro.slopeStd25.toFixed(1)),
        slope_max_30m: Math.round(ignMicro.slopeMax30),
        sx_8m: Math.round(ignMicro.sx8m),
        trap_score: Number(ignMicro.trapScore.toFixed(2)),
        kind: ignMicro.kind,
      }
    : null;

  const forecastDateEff = liveM.date_r_j2 || META.forecast_date || bra.state.latestForecastDate || "";
  const forecastModeEff = isRealFcst ? "snowpack_arome_jplus" : (META.forecast_mode || "legacy_d3");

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
    forecast_mode: forecastModeEff,
    forecast_date: forecastDateEff,
    r_j2: liveM.r_j2 ?? null,
    fcst_danger: fcstDanger,
    fcst_snow24: Number(fcstSnow24.toFixed(1)),
    fcst_snow72: Number(fcstSnow72.toFixed(1)),
    fcst_vw: Number(fcstVw.toFixed(1)),
    fcst_wind_dir: Math.round(fcstWindDir),
    fcst_ta24: Number(fcstTa24.toFixed(1)),
    wind_speed_ms: windHere.vw,
    wind_speed_kmh: Math.round(windHere.vw * 3.6),
    wind_gust_kmh: Math.round(windHere.gust * 3.6),
    wind_dir_deg: windHere.dir,
    wind_dir_compass: windDegToFrCompass(windHere.dir),
    wind_band_m: windHere.band,
    wind_source: windHere.source,
    wind_lee: Number(windLee.toFixed(2)),
    wind_profile: windHere.profile,
    bera_accidentel: liveM.accidentel || "",
    bera_titre: liveM.titre || "",
    bera_comment: liveM.commentaire || "",
    bera_comment_j2: liveM.commentaire_j2 || "",
    bera_sat1: isLegacyD3 ? 2 : (liveM.sat1 ?? null),
    bera_sat2: isLegacyD3 ? 1 : (liveM.sat2 ?? null),
    bera_alt: isFcst ? null : liveM.alt,
    bera_loc1: isFcst ? "" : (liveM.loc1 || ""),
    bera_loc2: isFcst ? "" : (liveM.loc2 || ""),
    bera_r1: isFcst ? danger : liveM.r1,
    bera_r2: isFcst ? danger : liveM.r2,
    bera_r1_init: isFcst ? null : (liveM.r1_init ?? null),
    bera_evol1: isFcst ? null : (liveM.evol1 ?? null),
    bera_aspects: isLegacyD3 ? null : liveM.aspects,
    snowline_n: liveM.snowline_n || 0,
    snowline_s: liveM.snowline_s || 0,
    snowline_m: Math.round(snowlineEff),
    isSnowFree,
    forestPct: Math.round(forestPct),
    frForest: Number(frForest.toFixed(2)),
    runoutAlpha: Math.round(runoutAlpha),
    runoutModel: IS_VOELLMY_RUNOUT ? "voellmy_salm_60m" : "alpha_cone",
    runoutRegime: runoutRegimeForScore(runoutAlpha),
    isRunoutExposed,
    bra_version: bra.state.version,
    dem_source: demSource,
    micro_relief: microRelief,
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
  // If a startup SNOWPACK grid refresh is already in flight, wait briefly (<=1.5 s) so the
  // first cold-start visitor gets the freshest SNOWPACK immediately without blocking slow CDN hits.
  if (gridUpdater.state.inFlight) {
    await Promise.race([
      gridUpdater.state.inFlight.catch(() => {}),
      new Promise((resolve) => {
        const t = setTimeout(resolve, 1500);
        if (t.unref) t.unref();
      }),
    ]);
  }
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
    forecast_mode: META.forecast_mode || "legacy_d3",
    forecast_date: braSync.latestForecastDate || META.forecast_date || "",
    massifs: bra.state.liveMassifs,
    braSync,
    gridSync: gridUpdater.getSyncSummary(),
  });
});

app.get("/api/bra/status", (_req, res) => {
  bra.maybeTriggerBackgroundRefresh();
  res.set("Cache-Control", "no-store");
  res.json({
    snowpack_date: META.snowpack_date || "",
    forecast_mode: META.forecast_mode || "legacy_d3",
    forecast_date: bra.state.latestForecastDate || META.forecast_date || "",
    nivose_date: META.nivose_date || "",
    nivose_stations_active: Number(META.nivose_stations_active || 0),
    braSync: bra.getSyncSummary(),
    gridSync: gridUpdater.getSyncSummary(),
    ignDem: ignDem.stats(),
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
      r_j2: m.r_j2 ?? null,
      date_r_j2: m.date_r_j2 || "",
      commentaire_j2: m.commentaire_j2 || "",
      fcst_danger: m.fcst_danger ?? m.r_j2 ?? m.rmax,
      r1_init: m.r1_init ?? null,
      evol1: m.evol1 ?? null,
      alt: m.alt,
      loc1: m.loc1 || "",
      loc2: m.loc2 || "",
      snowline_n: m.snowline_n || 0,
      snowline_s: m.snowline_s || 0,
      aspects: m.aspects,
      accidentel: m.accidentel || "",
      sat1: m.sat1 ?? null,
      sat2: m.sat2 ?? null,
      snow72: m.snow72,
      vw: m.vw,
      vw_10m: m.vw_10m ?? null,
      vw_gust: m.vw_gust ?? null,
      vw_2000: m.vw_2000 ?? null,
      vw_2500: m.vw_2500 ?? null,
      vw_3000: m.vw_3000 ?? null,
      wind_dir: m.wind_dir,
      wind_dir_2000: m.wind_dir_2000 ?? null,
      wind_dir_2500: m.wind_dir_2500 ?? null,
      wind_dir_3000: m.wind_dir_3000 ?? null,
      wind_source: m.wind_source || "arome_10m",
      fcst_snow24: m.fcst_snow24 ?? null,
      fcst_snow72: m.fcst_snow72 ?? null,
      fcst_vw: m.fcst_vw ?? null,
      fcst_vw_gust: m.fcst_vw_gust ?? null,
      fcst_vw_2000: m.fcst_vw_2000 ?? null,
      fcst_vw_2500: m.fcst_vw_2500 ?? null,
      fcst_vw_3000: m.fcst_vw_3000 ?? null,
      fcst_wind_dir: m.fcst_wind_dir ?? null,
      fcst_wind_dir_2000: m.fcst_wind_dir_2000 ?? null,
      fcst_wind_dir_2500: m.fcst_wind_dir_2500 ?? null,
      fcst_wind_dir_3000: m.fcst_wind_dir_3000 ?? null,
      fcst_ta24: m.fcst_ta24 ?? null,
    })),
  });
});

app.get("/api/perf", async (_req, res) => {
  await bra.hydrateFromFirestore().catch(() => {});
  bra.maybeTriggerBackgroundRefresh();
  res.set("Cache-Control", "no-store");
  res.json(
    perfMonitor.getSnapshot({
      braSync: bra.getSyncSummary(),
      gridSync: gridUpdater.getSyncSummary(),
      ignStats: ignDem.stats(),
      snowpackDate: META.snowpack_date || "",
      nivoseDate: META.nivose_date || "",
      nivoseStationsActive: Number(META.nivose_stations_active || 0),
    })
  );
});

app.post("/api/report", async (req, res) => {
  const out = await reportHandler.submitReport(req.body, req);
  res.set("Cache-Control", "no-store");
  return res.status(out.status).json(out.payload);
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

app.get("/api/bra/history", async (_req, res) => {
  await bra.hydrateFromFirestore().catch(() => {});
  res.set("Cache-Control", "no-store");
  res.json(bra.getHistorySnapshot());
});

app.post("/api/bra/history/backfill", async (req, res) => {
  await bra.hydrateFromFirestore().catch(() => {});
  const force = req.query.force === "1" || req.query.force === "true";
  const days = Math.max(1, Math.min(14, Number(req.query.days) || 8));
  const result = await bra.backfillHistoryIfNeeded({ force, days });
  res.set("Cache-Control", "no-store");
  res.json({
    ...result,
    snapshot: bra.getHistorySnapshot(),
  });
});

app.post("/api/grids/refresh", async (_req, res) => {
  const result = await gridUpdater.checkAndApplyUpdate({ force: true });
  res.set("Cache-Control", "no-store");
  res.json({
    updated: Boolean(result && result.updated),
    reason: result ? result.reason : "unknown",
    error: result && result.error ? result.error : null,
    snowpack_date: META.snowpack_date || "",
    built_at_utc: META.built_at_utc || "",
    nivose_date: META.nivose_date || "",
    nivose_stations_active: Number(META.nivose_stations_active || 0),
    gridSync: gridUpdater.getSyncSummary(),
    braSync: bra.getSyncSummary(),
  });
});

// --- Lightweight French mountain place search (36 BRA massifs + IGN Géoplateforme PositionOfInterest) ---
const SEARCH_CACHE_MAX = 200;
const SEARCH_CACHE_TTL_MS = 10 * 60 * 1000;
const searchCache = new Map();
const MOUNTAIN_KINDS_BOOST = new Set([
  "sommet",
  "col",
  "refuge",
  "glacier",
  "cirque",
  "crête",
  "pic",
  "montagne",
  "lac",
  "station de ski",
  "domaine skiable",
  "vallée",
  "gorge",
]);

function normalizeSearchText(str) {
  return String(str || "")
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .trim();
}

function isInsideBraMassif(lat, lon) {
  const reg = findRegion(lat, lon);
  if (!reg) return false;
  const rr = Math.round((reg.latMax - lat) * reg.rScale - reg.rOff);
  const cc = Math.round((lon - reg.lonMin) * reg.cScale - reg.cOff);
  if (rr < 0 || rr >= reg.ny || cc < 0 || cc >= reg.nx) return false;
  const mIdx = reg.buf[(rr * reg.nx + cc) * reg.stride + 5];
  return mIdx !== 255 && mIdx < bra.state.liveMassifs.length;
}

function zoomForPlaceKind(kind) {
  const k = normalizeSearchText(kind);
  if (k === "massif") return 11;
  if (k === "administratif" || k === "commune" || k === "ville") return 13;
  return 14;
}

app.get("/api/search", async (req, res) => {
  const rawQ = String(req.query.q || "").trim();
  if (rawQ.length < 2 || rawQ.length > 80) {
    return res.json({ query: rawQ, results: [] });
  }
  const normQ = normalizeSearchText(rawQ);
  const cached = searchCache.get(normQ);
  if (cached && Date.now() - cached.ts < SEARCH_CACHE_TTL_MS) {
    res.set("Cache-Control", "public, max-age=300");
    return res.json({ query: rawQ, results: cached.results });
  }

  // 1) Instant local match against the 36 official BRA massifs
  const massifMatches = [];
  for (const m of bra.state.liveMassifs) {
    const nm = normalizeSearchText(m.name);
    if (nm.includes(normQ)) {
      const starts = nm.startsWith(normQ) ? 1 : 0;
      massifMatches.push({
        name: m.name,
        detail: `${m.mountain || "Massif BRA"} · BRA ${m.rmax || m.r1 || "?"}`,
        kind: "massif",
        massifKey: m.key,
        lat: Number(m.lat),
        lon: Number(m.lon),
        zoom: 11,
        inCoverage: true,
        _score: 120 + starts * 30,
      });
    }
  }

  // 2) IGN Géoplateforme Autocomplétion (zero-key official French peaks, cols, refuges, resorts, villages)
  let ignResults = [];
  if (process.env.NIVODIFF_DISABLE_IGN_SEARCH !== "1") {
    const ac = new AbortController();
    const timer = setTimeout(() => ac.abort(), 3500);
    if (timer.unref) timer.unref();
    try {
      const url = `https://data.geopf.fr/geocodage/completion/?text=${encodeURIComponent(rawQ)}&type=PositionOfInterest&maximumResponses=10`;
      const r = await fetch(url, {
        headers: { "User-Agent": "nivodiff-france-webapp/1.0", Accept: "application/json" },
        signal: ac.signal,
      });
      if (r.ok) {
        const data = await r.json();
        if (data && Array.isArray(data.results)) {
          ignResults = data.results
            .map((it, idx) => {
              const lat = Number(it.y);
              const lon = Number(it.x);
              if (!Number.isFinite(lat) || !Number.isFinite(lon)) return null;
              const full = String(it.fulltext || "").trim();
              if (!full) return null;
              const parts = full.split(",");
              const name = parts[0].trim();
              const detail = parts.slice(1).join(",").trim() || String(it.city || "").trim();
              const kind = String(it.kind || "lieu").trim();
              const kindNorm = normalizeSearchText(kind);
              const inRegion = findRegion(lat, lon) !== null;
              const inCov = inRegion && (REGIONS.length === 0 || isInsideBraMassif(lat, lon));
              let score = 50 - idx * 2;
              if (inCov) score += 80;
              else if (inRegion) score += 45;
              if (MOUNTAIN_KINDS_BOOST.has(kindNorm)) score += 35;
              else if (kindNorm === "administratif") score += 15;
              if (normalizeSearchText(name).startsWith(normQ)) score += 15;
              return {
                name,
                detail,
                kind,
                lat: Number(lat.toFixed(5)),
                lon: Number(lon.toFixed(5)),
                zoom: zoomForPlaceKind(kind),
                inCoverage: inCov,
                _score: score,
              };
            })
            .filter(Boolean);
        }
      }
    } catch {
      // Fall back gracefully to local massif matches if IGN is temporarily unreachable
    } finally {
      clearTimeout(timer);
    }
  }

  // Merge, rank (mountain coverage + alpine POI kinds first), and deduplicate
  const merged = massifMatches.concat(ignResults).sort((a, b) => b._score - a._score);
  const results = [];
  const seen = new Set();
  for (const item of merged) {
    const dedupKey = `${normalizeSearchText(item.name)}|${item.lat.toFixed(2)}|${item.lon.toFixed(2)}`;
    if (seen.has(dedupKey)) continue;
    seen.add(dedupKey);
    const { _score, ...clean } = item;
    results.push(clean);
    if (results.length >= 7) break;
  }

  if (searchCache.size >= SEARCH_CACHE_MAX) {
    const oldest = searchCache.keys().next().value;
    if (oldest !== undefined) searchCache.delete(oldest);
  }
  searchCache.set(normQ, { ts: Date.now(), results });

  res.set("Cache-Control", "public, max-age=300");
  return res.json({ query: rawQ, results });
});

app.get("/api/inspect", async (req, res) => {
  const t0 = performance.now();
  stats.record("inspect", req);
  bra.maybeTriggerBackgroundRefresh();
  const lat = parseFloat(req.query.lat);
  const lon = parseFloat(req.query.lon);
  if (!Number.isFinite(lat) || !Number.isFinite(lon)) {
    return res.status(400).json({ error: "lat and lon required" });
  }
  const scen = req.query.scen === "fcst" || req.query.scen === "d3" ? "fcst" : "live";
  const group = normalizeGroup(req.query.group);
  const tracked = req.query.tracked === "1" || req.query.tracked === "true";
  const useIgn = req.query.dem !== "30m";

  let ignTile = null;
  if (useIgn && findRegion(lat, lon)) {
    // 0 ms when already cached by map tiles; soft-capped at 1200 ms on cold clicks so /api/inspect never feels sluggish
    // (the background fetch still completes and populates the RAM cache for tiles).
    const tilePromise = ignDem.getMetaTileForLatLon(lat, lon, { priority: true }).catch(() => null);
    let softTimer = null;
    ignTile = await Promise.race([
      tilePromise,
      new Promise((resolve) => {
        softTimer = setTimeout(() => resolve(null), 1200);
        if (softTimer.unref) softTimer.unref();
      }),
    ]);
    if (softTimer) clearTimeout(softTimer);
  }

  const info = samplePoint(lat, lon, scen, group, tracked, ignTile);
  perfMonitor.recordInspect(performance.now() - t0);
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

function parseRoutePoints(rawPts) {
  if (!Array.isArray(rawPts) || rawPts.length < 2 || rawPts.length > 600) {
    return { error: "Provide between 2 and 600 waypoints" };
  }
  const pts = [];
  for (let i = 0; i < rawPts.length; i++) {
    const p = rawPts[i];
    if (!Array.isArray(p) || p.length < 2) {
      return { error: `Invalid waypoint at index ${i}` };
    }
    const la = Number(p[0]);
    const lo = Number(p[1]);
    if (!Number.isFinite(la) || !Number.isFinite(lo) || la < -90 || la > 90 || lo < -180 || lo > 180) {
      return { error: `Out-of-range coordinate at index ${i}` };
    }
    pts.push([la, lo]);
  }
  return { pts };
}

async function analyzeRoute({ pts, scen, group, tracked, useIgn }) {
  // Pre-fetch unique IGN ~8 m meta-tiles overlapped by the route (typically 1..4 tiles)
  const routeIgnTiles = new Map();
  if (useIgn) {
    const uniq = new Map();
    for (let i = 0; i < pts.length; i++) {
      if (!findRegion(pts[i][0], pts[i][1])) continue;
      const mk = latLonToMetaKey(pts[i][0], pts[i][1]);
      if (!uniq.has(mk.key) && uniq.size < 16) uniq.set(mk.key, mk);
    }
    await Promise.all(
      Array.from(uniq.values()).map(async (mk) => {
        const tile = await ignDem.getMetaTile(mk.mx, mk.my).catch(() => null);
        if (tile) routeIgnTiles.set(mk.key, tile);
      })
    );
  }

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
  let terrainTrapHits = 0;
  let convexRolloverHits = 0;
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
      const sLat = latA + (latB - latA) * t;
      const sLon = lonA + (lonB - lonA) * t;
      const sIgnTile = routeIgnTiles.size > 0 ? routeIgnTiles.get(latLonToMetaKey(sLat, sLon).key) || null : null;
      const info = samplePoint(sLat, sLon, scen, group, tracked, sIgnTile);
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
      if (info.micro_relief) {
        if (info.micro_relief.kind === "terrain_trap") terrainTrapHits++;
        else if (info.micro_relief.kind === "convex_rollover") convexRolloverHits++;
      }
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
  if (!chosen) return { outOfBounds: true };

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

  return {
    crux: chosen,
    waypointCount: pts.length,
    waypointElevs,
    distKm: Number(distKm.toFixed(1)),
    dplusM: Math.round(dplusM),
    maxSlope: Math.round(maxSlope),
    runoutHits,
    terrainTrapHits,
    convexRolloverHits,
    maxLevel: maxRank === 0 ? "safe" : maxLevel,
    exposure,
    passages: topPassages,
    totalPassages: mergedPassages.length,
    profile,
  };
}

app.post("/api/route", async (req, res) => {
  const routeT0 = performance.now();
  stats.record("route", req);
  bra.maybeTriggerBackgroundRefresh();
  const parsed = parseRoutePoints(req.body?.points);
  if (parsed.error) return res.status(400).json({ error: parsed.error });
  const scen = req.body.scen === "fcst" || req.body.scen === "d3" ? "fcst" : "live";
  const group = normalizeGroup(req.body.group);
  const tracked = Boolean(req.body.tracked);
  const useIgn = req.body.dem !== "30m";

  const data = await analyzeRoute({ pts: parsed.pts, scen, group, tracked, useIgn });
  if (data.outOfBounds) return res.json({ outOfBounds: true });
  perfMonitor.recordRoute(performance.now() - routeT0);
  return res.json(data);
});

app.post("/api/route/pdf", async (req, res) => {
  stats.record("route", req);
  bra.maybeTriggerBackgroundRefresh();
  const parsed = parseRoutePoints(req.body?.points);
  if (parsed.error) return res.status(400).json({ error: parsed.error });
  const scen = req.body.scen === "fcst" || req.body.scen === "d3" ? "fcst" : "live";
  const isD3 = scen === "fcst";
  const group = normalizeGroup(req.body.group);
  const frGroup = groupReductionFR(group);
  const tracked = Boolean(req.body.tracked);
  const showRunout = req.body.showRunout !== false && req.body.runout !== 0 && req.body.runout !== "0";
  const overlay = req.body.overlay === "slopes" ? "slopes" : "risk";
  const basemap = ["ign", "ortho", "otm"].includes(req.body.basemap) ? req.body.basemap : "ign";
  const opacity = Number.isFinite(Number(req.body.opacity)) ? Number(req.body.opacity) : 0.68;
  const traceName = String(req.body.traceName || "").trim().slice(0, 80);
  const useIgn = req.body.dem !== "30m" && ignDem.stats().enabled;

  const routeData = await analyzeRoute({ pts: parsed.pts, scen, group, tracked, useIgn });
  if (routeData.outOfBounds) {
    return res.status(400).json({ error: "Trace hors des 36 massifs BRA français." });
  }

  const { ver: braVer, compiled } = getCompiledMassifs();
  const renderOverlayTile = async (z, tx, ty) => {
    const lonW = tile2lon(tx, z);
    const lonE = tile2lon(tx + 1, z);
    const latN = tile2lat(ty, z);
    const latS = tile2lat(ty + 1, z);
    const activeRegions = [];
    for (let i = 0; i < REGIONS.length; i++) {
      const reg = REGIONS[i];
      if (!(latN < reg.latMin || latS > reg.latMax || lonE < reg.lonMin || lonW > reg.lonMax)) {
        activeRegions.push(reg);
      }
    }
    if (activeRegions.length === 0) return null;
    const demTag = z >= 14 && useIgn ? "ign" : "30m";
    const cacheKey = `${isD3 ? `fcst-${braVer}` : braVer}|${z}/${tx}/${ty}|${group}|${tracked ? 1 : 0}|${showRunout ? 1 : 0}|${demTag}`;
    const cached = getCachedTile(cacheKey, braVer);
    if (cached) return cached;
    let patch = null;
    if (z >= 14 && useIgn) {
      patch = await ignDem.getPatchForBbox(latS, latN, lonW, lonE).catch(() => null);
    }
    const pngBuf = renderTilePng(z, tx, ty, activeRegions, compiled, isD3, frGroup, tracked, showRunout, patch);
    if (patch || z < 14 || !useIgn) putCachedTile(cacheKey, pngBuf, braVer);
    return pngBuf;
  };

  try {
    const braSummary = bra.getSyncSummary();
    const pdfBuf = await generateRoutePdf({
      routeData,
      points: parsed.pts,
      traceName,
      scen,
      group,
      tracked,
      showRunout,
      overlay,
      basemap,
      opacity,
      braDate: braSummary.latestValidDate || META.target_date || "",
      forecastDate: braSummary.latestForecastDate || META.forecast_date || "",
      renderOverlayTile,
    });
    const slug =
      (traceName || `trace-nivodiff-${new Date().toISOString().slice(0, 10)}`)
        .toLowerCase()
        .normalize("NFD")
        .replace(/[\u0300-\u036f]/g, "")
        .replace(/[^a-z0-9]+/g, "-")
        .replace(/^-+|-+$/g, "") || "trace-nivodiff";
    res.set({
      "Content-Type": "application/pdf",
      "Content-Disposition": `attachment; filename="${slug}.pdf"`,
      "Cache-Control": "no-store",
    });
    return res.send(pdfBuf);
  } catch (err) {
    console.error("[NivoDiff PDF] generation error:", err && err.message ? err.message : err);
    return res.status(500).json({ error: "Impossible de générer le PDF pour le moment." });
  }
});

// --- Precompiled per-massif lookup cache (rebuilt only when BRA/AROME version changes) ---
let compiledMassifsVer = null;
let compiledMassifsRef = null;
let compiledMassifs = [];

function getCompiledMassifs() {
  const ver = bra.state.version;
  const liveRef = bra.state.liveMassifs;
  if (compiledMassifsVer === ver && compiledMassifsRef === liveRef && compiledMassifs.length === liveRef.length) {
    return { ver, compiled: compiledMassifs };
  }
  compiledMassifs = compileMassifsList(
    bra.state.baseMassifs,
    bra.state.baseCritSets,
    liveRef,
    bra.state.liveCritSets
  );
  compiledMassifsVer = ver;
  compiledMassifsRef = liveRef;
  return { ver, compiled: compiledMassifs };
}

// --- Bounded server-side LRU tile cache (20 MB ≈ 2,500–3,000 4-bit indexed PNG tiles) ---
const TILE_CACHE_MAX_BYTES = 20 * 1024 * 1024;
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

// --- Off-thread tile renderer (worker_threads + SharedArrayBuffer) ---
// Keeps Express's main event loop 100% free in epoll_wait so /api/inspect, /api/route,
// /api/meta, and cached tiles preempt uncached tile bursts immediately even on a 1 vCPU container.
const tileRenderQueue = [];
let tileQueueHead = 0;
let tileWorker = null;
let tileWorkerSentVer = null;
let tileWorkerSentRef = null;
let activeTileJob = null;
let nextTileJobId = 1;
let tileDispatchPaused = false;
let tileIdleWaiters = [];

function resolveTileIdleWaiters() {
  if (activeTileJob || tileIdleWaiters.length === 0) return;
  const list = tileIdleWaiters;
  tileIdleWaiters = [];
  for (const fn of list) fn();
}

function waitForTileWorkerIdle() {
  if (!activeTileJob) return Promise.resolve();
  return new Promise((resolve) => {
    tileIdleWaiters.push(resolve);
  });
}

function finishActiveTileJob(outBuf, err, cpuRenderMs = null) {
  const job = activeTileJob;
  activeTileJob = null;
  if (job && job.startedAtMs != null) {
    if (err) perfMonitor.recordError();
    else perfMonitor.recordTile(performance.now() - job.startedAtMs, false, cpuRenderMs);
  }
  if (job && !job.cancelled && !job.res.destroyed && !job.res.writableEnded) {
    if (err) {
      job.res.status(500).end();
    } else {
      if (!job.skipCache) putCachedTile(job.cacheKey, outBuf, job.braVer);
      job.res.set({ "Content-Type": "image/png", "Cache-Control": `public, max-age=${job.cacheMaxAge}` });
      job.res.send(outBuf);
    }
  } else if (job && !err && outBuf && !job.skipCache) {
    // Still cache the rendered tile even if the requester disconnected mid-render
    putCachedTile(job.cacheKey, outBuf, job.braVer);
  }
  resolveTileIdleWaiters();
  dispatchNextTileJob();
}

function getTileWorker() {
  if (tileWorker) return tileWorker;
  const workerRegions = REGIONS.map((reg) => ({
    key: reg.key,
    ny: reg.ny,
    nx: reg.nx,
    stride: reg.stride,
    latMin: reg.latMin,
    latMax: reg.latMax,
    lonMin: reg.lonMin,
    lonMax: reg.lonMax,
    rScale: reg.rScale,
    cScale: reg.cScale,
    rOff: reg.rOff,
    cOff: reg.cOff,
    sab: reg.buf.buffer,
    pD3Curve: reg.pD3Curve,
    pD3MassifScale: reg.pD3MassifScale,
    pLiveRefTable: reg.pLiveRefTable,
    pFcstRefTable: reg.pFcstRefTable || null,
    hrSab: reg.hr ? reg.hr.buf.buffer : null,
    hrNy: reg.hr ? reg.hr.ny : 0,
    hrNx: reg.hr ? reg.hr.nx : 0,
    hrRScale: reg.hrRScale,
    hrCScale: reg.hrCScale,
    hrROff: reg.hrROff,
    hrCOff: reg.hrCOff,
    isVoellmyRunout: IS_VOELLMY_RUNOUT,
  }));
  const w = new Worker(path.join(__dirname, "tile_worker.js"), {
    workerData: { regions: workerRegions },
  });
  tileWorker = w;
  tileWorkerSentVer = null;
  tileWorkerSentRef = null;
  w.on("message", (msg) => {
    if (!activeTileJob || !msg || msg.id !== activeTileJob.id) return;
    if (msg.error) {
      finishActiveTileJob(null, new Error(msg.error));
    } else {
      finishActiveTileJob(Buffer.from(msg.ab), null, Number.isFinite(msg.renderMs) ? msg.renderMs : null);
    }
  });
  w.on("error", (err) => {
    if (tileWorker === w) tileWorker = null;
    finishActiveTileJob(null, err);
  });
  w.on("exit", () => {
    if (tileWorker === w) tileWorker = null;
    if (activeTileJob) finishActiveTileJob(null, new Error("tile worker exited"));
    else resolveTileIdleWaiters();
  });
  w.unref();
  return w;
}

function dispatchNextTileJob() {
  if (activeTileJob || tileDispatchPaused) return;
  while (tileQueueHead < tileRenderQueue.length) {
    const job = tileRenderQueue[tileQueueHead++];
    if (tileQueueHead >= 64 && tileQueueHead * 2 >= tileRenderQueue.length) {
      tileRenderQueue.splice(0, tileQueueHead);
      tileQueueHead = 0;
    }
    if (job.cancelled || job.res.destroyed || job.res.writableEnded) {
      continue;
    }
    const braVer = bra.state.version;
    if (!job.skipCache) {
      const hit = getCachedTile(job.cacheKey, braVer);
      if (hit) {
        if (job.startedAtMs != null) perfMonitor.recordTile(performance.now() - job.startedAtMs, true);
        job.res.set({ "Content-Type": "image/png", "Cache-Control": `public, max-age=${job.cacheMaxAge}` });
        job.res.send(hit);
        continue;
      }
    }

    const w = getTileWorker();
    w.ref();
    const { ver, compiled } = getCompiledMassifs();
    const needCompiled = tileWorkerSentVer !== ver || tileWorkerSentRef !== bra.state.liveMassifs;
    if (needCompiled) {
      tileWorkerSentVer = ver;
      tileWorkerSentRef = bra.state.liveMassifs;
    }
    job.id = nextTileJobId++;
    job.braVer = ver;
    activeTileJob = job;
    w.postMessage({
      type: "render",
      id: job.id,
      z: job.z,
      x: job.x,
      y: job.y,
      regionIndices: job.regionIndices,
      isD3: job.isD3,
      frGroup: job.frGroup,
      tracked: job.tracked,
      showRunout: job.showRunout,
      ignPatch: job.ignPatch || null,
      ver,
      compiled: needCompiled ? compiled : null,
    });
    return;
  }
  tileRenderQueue.length = 0;
  tileQueueHead = 0;
  if (tileWorker) tileWorker.unref();
}

function terminateTileWorker() {
  if (!tileWorker) return Promise.resolve();
  const w = tileWorker;
  tileWorker = null;
  return w.terminate().catch(() => {});
}

async function applyLiveGridPatch({ manifest, staged }) {
  tileDispatchPaused = true;
  try {
    await waitForTileWorkerIdle();

    for (let i = 0; i < REGIONS.length; i++) {
      const reg = REGIONS[i];
      const item = staged.get(reg.key);
      if (!item) throw new Error(`Missing staged patch for region ${reg.key}`);
      applyPlanarChannelsInPlace(reg.buf, reg.stride, item.spec.channels, item.planarBuf);
    }

    META.snowpack_date = manifest.snowpack_date;
    if (manifest.built_at_utc) META.built_at_utc = manifest.built_at_utc;
    if (manifest.forecast_mode) META.forecast_mode = manifest.forecast_mode;
    if (manifest.forecast_date) META.forecast_date = manifest.forecast_date;
    if (manifest.nivose_date) META.nivose_date = manifest.nivose_date;
    if (Number.isFinite(manifest.nivose_stations_active)) {
      META.nivose_stations_active = Number(manifest.nivose_stations_active);
    }
    if (Array.isArray(manifest.snowpack_elevations_m) && manifest.snowpack_elevations_m.length) {
      META.snowpack_elevations_m = manifest.snowpack_elevations_m.slice();
    }
    if (manifest.model_version) META.model_version = manifest.model_version;
    if (manifest.forcing_pipeline) META.forcing_pipeline = manifest.forcing_pipeline;
    if (manifest.calib && typeof manifest.calib === "object" && Object.keys(manifest.calib).length) {
      META.calib = manifest.calib;
    }
    META.grid_patch_id = manifest.patch_id;

    bra.updateBaselineMassifs(manifest.massifs, manifest.patch_id);
    const nMassifs = bra.state.baseMassifs.length;

    for (let i = 0; i < REGIONS.length; i++) {
      const reg = REGIONS[i];
      const pD3Curve = computeD3RefCurve(reg.buf, reg.ny, reg.nx, reg.stride);
      reg.pD3Curve = pD3Curve;
      reg.pD3MassifScale = computeD3MassifOddsScale(reg.buf, reg.ny, reg.nx, reg.stride, pD3Curve, nMassifs);
      reg.pLiveRefTable = computeLiveBaseRefTable(
        reg.buf,
        reg.ny,
        reg.nx,
        reg.stride,
        bra.state.baseMassifs,
        reg.latMax,
        reg.lonMin,
        reg.rScale,
        reg.cScale,
        reg.rOff,
        reg.cOff
      );
      reg.pFcstRefTable = isRealFcstMeta() ? computeFcstRefTable(reg.buf, reg.ny, reg.nx, reg.stride, nMassifs) : null;
    }

    compiledMassifsVer = null;
    compiledMassifsRef = null;
    tileWorkerSentVer = null;
    tileWorkerSentRef = null;
    clearTileCache();

    if (tileWorker) {
      tileWorker.postMessage({
        type: "grid_update",
        regions: REGIONS.map((reg) => ({
          key: reg.key,
          pD3Curve: reg.pD3Curve,
          pD3MassifScale: reg.pD3MassifScale,
          pLiveRefTable: reg.pLiveRefTable,
          pFcstRefTable: reg.pFcstRefTable || null,
        })),
      });
    }
  } finally {
    tileDispatchPaused = false;
    dispatchNextTileJob();
  }
}

const gridUpdater = createGridUpdater({
  meta: META,
  regions: REGIONS,
  onApplyPatch: applyLiveGridPatch,
});

// On-demand Slippy Map PNG tile renderer (256x256 4-bit indexed PNG) across ALL French massifs (z=6..17)!
app.get("/api/tile/:z/:x/:y.png", async (req, res) => {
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

  const regionIndices = [];
  for (let i = 0; i < REGIONS.length; i++) {
    const reg = REGIONS[i];
    if (!(latN < reg.latMin || latS > reg.latMax || lonE < reg.lonMin || lonW > reg.lonMax)) {
      regionIndices.push(i);
    }
  }
  if (regionIndices.length === 0) {
    res.set({ "Content-Type": "image/png", "Cache-Control": "public, max-age=86400" });
    return res.send(EMPTY_TILE_PNG);
  }

  const isD3 = req.query.scen === "fcst" || req.query.scen === "d3";
  const group = normalizeGroup(req.query.group);
  const tracked = req.query.tracked === "1" || req.query.tracked === "true";
  const showRunout = req.query.runout !== "0";
  const useIgn = z >= 14 && req.query.dem !== "30m" && ignDem.stats().enabled;
  const frGroup = groupReductionFR(group);
  const baseCacheMaxAge = req.query.v ? 3600 : 300;
  const braVer = bra.state.version;
  const demTag = useIgn ? "ign" : "30m";
  const cacheKey = `${isD3 ? `fcst-${braVer}` : braVer}|${z}/${x}/${y}|${group}|${tracked ? 1 : 0}|${showRunout ? 1 : 0}|${demTag}`;

  // Fast path: serve cached tiles immediately on main thread
  const tileT0 = performance.now();
  const cached = getCachedTile(cacheKey, braVer);
  if (cached) {
    perfMonitor.recordTile(performance.now() - tileT0, true);
    res.set({ "Content-Type": "image/png", "Cache-Control": `public, max-age=${baseCacheMaxAge}` });
    return res.send(cached);
  }

  let aborted = false;
  let activeJobRef = null;
  res.on("close", () => {
    if (!res.writableEnded) {
      aborted = true;
      if (activeJobRef) activeJobRef.cancelled = true;
    }
  });

  // For z >= 14, fetch IGN ~8 m native EPSG:4326 meta-tiles on demand (only if tile touches a French BRA massif)
  let workerIgnPatch = null;
  let ignFallback = false;
  if (useIgn) {
    const nMassifs = bra.state.liveMassifs.length;
    let touchesMassif = false;
    outerProbe: for (let ri = 0; ri < regionIndices.length; ri++) {
      const reg = REGIONS[regionIndices[ri]];
      for (let py = 0; py < 4; py++) {
        const latP = latN + ((py + 0.5) / 4) * (latS - latN);
        const rr = Math.round((reg.latMax - latP) * reg.rScale - reg.rOff);
        if (rr < 0 || rr >= reg.ny) continue;
        for (let px = 0; px < 4; px++) {
          const lonP = lonW + ((px + 0.5) / 4) * (lonE - lonW);
          const cc = Math.round((lonP - reg.lonMin) * reg.cScale - reg.cOff);
          if (cc < 0 || cc >= reg.nx) continue;
          const mIdx = reg.buf[(rr * reg.nx + cc) * reg.stride + 5];
          if (mIdx !== 255 && mIdx < nMassifs) {
            touchesMassif = true;
            break outerProbe;
          }
        }
      }
    }
    if (touchesMassif) {
      const patch = await ignDem.getPatchForBbox(latS, latN, lonW, lonE).catch(() => null);
      if (aborted || res.destroyed || res.writableEnded) return;
      if (patch) {
        workerIgnPatch = serializePatchForWorker(patch);
      } else {
        // Temporary IGN miss/timeout: serve clean 30 m fallback without poisoning the `ign` LRU key
        ignFallback = true;
      }
    }
  }

  const job = {
    id: 0,
    startedAtMs: tileT0,
    z,
    x,
    y,
    regionIndices,
    isD3,
    frGroup,
    tracked,
    showRunout,
    ignPatch: workerIgnPatch,
    cacheKey,
    cacheMaxAge: ignFallback ? 60 : baseCacheMaxAge,
    skipCache: ignFallback,
    braVer,
    res,
    cancelled: aborted,
  };
  activeJobRef = job;
  if (job.cancelled || res.destroyed || res.writableEnded) return;
  tileRenderQueue.push(job);
  dispatchNextTileJob();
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
    gridUpdater.checkAndApplyUpdate({ force: false }).catch(() => {});
    gridUpdater.startPolling();
    bra.hydrateFromFirestore()
      .then(() => bra.refreshNow({ force: false }))
      .catch(() => {});
    stats.start();
  });
  const shutdown = () => {
    stats.stop();
    gridUpdater.stopPolling();
    Promise.all([stats.flush().catch(() => {}), terminateTileWorker()]).finally(() => {
      server.close(() => process.exit(0));
    });
  };
  process.once("SIGTERM", shutdown);
  process.once("SIGINT", shutdown);
}

module.exports = {
  app,
  bra,
  gridUpdater,
  applyLiveGridPatch,
  stats,
  perfMonitor,
  reportHandler,
  ignDem,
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
  computeFcstRefTable,
  liveBaseRefProb,
  fcstRefProbFast,
  parseHrGrid,
  sampleHrSlope,
  sampleHrAspect,
  sampleModelBicubicU8,
  bilerpAspect,
  d3RefProb,
  clearTileCache,
  getTileCacheStats,
};
