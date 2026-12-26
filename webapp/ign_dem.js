"use strict";

/**
 * On-demand IGN Geoplateforme RGE ALTI / LiDAR HD (~8 m native WGS84G: ~9.5 m N-S x ~6.8 m E-W at 45°N)
 * meta-tile DEM cache backed by SharedArrayBuffer for zero-copy sharing with tile_worker.js.
 *
 * Queries IGN WMS-R in its native CRS=EPSG:4326 aligned strictly to the WGS84G level-13 pixel grid
 * (span = 180 / 2^12 = 0.0439453125 deg, 512x512 inner pixels + 2-px halo = 516x516 float32 BIL,
 * ~4.88 km x ~3.45 km = ~16.8 km^2 per meta-tile). Requesting native EPSG:4326 avoids IGN's
 * nearest-neighbor reprojection striping in EPSG:3857 while giving exact Horn 3x3 slopes (0.5 deg)
 * and aspects (2 deg) with C0 continuity across meta-tile boundaries (+1 px overlap stored).
 */

const DEG2RAD = Math.PI / 180.0;
const RAD2DEG = 180.0 / Math.PI;
const EARTH_M_PER_DEG = 111319.49079327358; // R_EQ * pi / 180

const META_Z = 12; // 2^12 = 4096 rows from 90N to 90S -> span = 180 / 4096 = 0.0439453125 deg
const META_NY = 1 << META_Z; // 4096
const META_NX = 1 << (META_Z + 1); // 8192
const SPAN_DEG = 180.0 / META_NY;
const META_SIZE = 512;
const STEP_DEG = SPAN_DEG / META_SIZE; // Exact WGS84G level-13 pixel pitch (8.58306884765625e-5 deg)

const OUT_PAD = 2; // +2 px slope/aspect overlap on each side for seamless C1 clamped Catmull-Rom borders
const OUT_SIZE = META_SIZE + 2 * OUT_PAD; // 516
const RAW_PAD = OUT_PAD + 1; // +3 px raw elevation halo on each side (Horn 3x3 + 4x4 bicubic overlap)
const RAW_SIZE = META_SIZE + 2 * RAW_PAD; // 518

const IGN_WMS_BASE =
  "https://data.geopf.fr/wms-r/wms?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap" +
  "&LAYERS=ELEVATION.ELEVATIONGRIDCOVERAGE.HIGHRES&STYLES=&CRS=EPSG:4326" +
  `&WIDTH=${RAW_SIZE}&HEIGHT=${RAW_SIZE}&FORMAT=image/x-bil;bits=32`;

const NODATA_U8 = 255;

// Precomputed unit-circle LUT for aspect bytes (stored as deg / 2 in 0..179)
const SIN_A2 = new Float32Array(256);
const COS_A2 = new Float32Array(256);
for (let i = 0; i < 180; i++) {
  const rad = (i * 2 * Math.PI) / 180;
  SIN_A2[i] = Math.sin(rad);
  COS_A2[i] = Math.cos(rad);
}

function latLonToMetaKey(lat, lon) {
  const my = Math.max(0, Math.min(META_NY - 1, Math.floor((90.0 - lat) / SPAN_DEG)));
  const mx = Math.max(0, Math.min(META_NX - 1, Math.floor((lon + 180.0) / SPAN_DEG)));
  return { mx, my, key: `${mx}_${my}` };
}

function metaTileBboxDeg(mx, my) {
  const latMax = 90.0 - my * SPAN_DEG;
  const latMin = latMax - SPAN_DEG;
  const lonMin = -180.0 + mx * SPAN_DEG;
  const lonMax = lonMin + SPAN_DEG;
  return { latMin, latMax, lonMin, lonMax };
}

function buildIgnWmsUrl(mx, my) {
  const { latMin, latMax, lonMin, lonMax } = metaTileBboxDeg(mx, my);
  const padDeg = RAW_PAD * STEP_DEG;
  // WMS 1.3.0 CRS=EPSG:4326 uses latMin,lonMin,latMax,lonMax axis order
  const bLatMin = (latMin - padDeg).toFixed(10);
  const bLonMin = (lonMin - padDeg).toFixed(10);
  const bLatMax = (latMax + padDeg).toFixed(10);
  const bLonMax = (lonMax + padDeg).toFixed(10);
  return `${IGN_WMS_BASE}&BBOX=${bLatMin},${bLonMin},${bLatMax},${bLonMax}`;
}

/**
 * Compute Horn 3x3 slope (0.5 deg u8, 255=nodata) & aspect (2 deg u8, 255=nodata)
 * from a (size+4)x(size+4) float32 elevation buffer aligned to WGS84G EPSG:4326 meta-tile (mx, my).
 * Output stores (size+2)x(size+2) pixels in a SharedArrayBuffer (1-px border overlap for C0 continuity).
 */
function computeHornSlopeAspectFromBil(rawBuf, mx, my, size = META_SIZE) {
  const outSize = size + 2 * OUT_PAD;
  const rawW = size + 2 * RAW_PAD;
  const expectedBytes = rawW * rawW * 4;
  if (!rawBuf || rawBuf.byteLength !== expectedBytes) {
    throw new Error(`Invalid BIL byte length: got ${rawBuf ? rawBuf.byteLength : 0}, expected ${expectedBytes}`);
  }
  const f32 =
    (rawBuf.byteOffset & 3) === 0
      ? new Float32Array(rawBuf.buffer, rawBuf.byteOffset, rawW * rawW)
      : new Float32Array(Uint8Array.from(rawBuf).buffer);
  const sab = new SharedArrayBuffer(outSize * outSize * 2);
  const out = new Uint8Array(sab);
  const elevU16 = new Uint16Array(outSize * outSize);
  elevU16.fill(65535);
  const { latMax } = metaTileBboxDeg(mx, my);
  const stepDeg = SPAN_DEG / size;
  const dyGround = stepDeg * EARTH_M_PER_DEG;
  const inv8Dy = 1.0 / (8.0 * dyGround);
  let validCount = 0;

  for (let or = 0; or < outSize; or++) {
    const innerR = or - OUT_PAD;
    const latRow = latMax - (innerR + 0.5) * stepDeg;
    const dxGround = dyGround * Math.cos(latRow * DEG2RAD);
    const inv8Dx = 1.0 / (8.0 * dxGround);

    const rr = or + 1;
    const rowPrev = (rr - 1) * rawW;
    const rowCur = rr * rawW;
    const rowNext = (rr + 1) * rawW;
    const outRow = or * outSize;

    for (let oc = 0; oc < outSize; oc++) {
      const cc = oc + 1;
      const a = f32[rowPrev + cc - 1];
      const b = f32[rowPrev + cc];
      const d = f32[rowPrev + cc + 1];
      const e = f32[rowCur + cc - 1];
      const f = f32[rowCur + cc];
      const g = f32[rowCur + cc + 1];
      const h = f32[rowNext + cc - 1];
      const i = f32[rowNext + cc];
      const j = f32[rowNext + cc + 1];

      const idx1 = outRow + oc;
      if (f > -500 && f < 6000) {
        elevU16[idx1] = Math.min(65534, Math.max(0, Math.round(f * 10.0)));
      }

      const o = idx1 * 2;
      if (
        !(a > -1000 && a < 9000) ||
        !(b > -1000 && b < 9000) ||
        !(d > -1000 && d < 9000) ||
        !(e > -1000 && e < 9000) ||
        !(f > -1000 && f < 9000) ||
        !(g > -1000 && g < 9000) ||
        !(h > -1000 && h < 9000) ||
        !(i > -1000 && i < 9000) ||
        !(j > -1000 && j < 9000)
      ) {
        out[o] = NODATA_U8;
        out[o + 1] = NODATA_U8;
        continue;
      }

      // zx > 0 when terrain rises eastward; zy > 0 when terrain rises northward
      const zx = ((d + 2 * g + j) - (a + 2 * e + h)) * inv8Dx;
      const zy = ((a + 2 * b + d) - (h + 2 * i + j)) * inv8Dy;
      const slDeg = Math.atan(Math.hypot(zx, zy)) * RAD2DEG;
      let aspDeg = Math.atan2(-zx, -zy) * RAD2DEG;
      if (aspDeg < 0) aspDeg += 360.0;

      out[o] = Math.min(180, Math.max(0, Math.round(slDeg * 2.0)));
      out[o + 1] = Math.round(aspDeg * 0.5) % 180;
      validCount++;
    }
  }

  return {
    mx,
    my,
    size,
    outSize,
    outPad: OUT_PAD,
    latMax,
    lonMin: -180.0 + mx * SPAN_DEG,
    stepDeg,
    buf: out,
    elevU16,
    sab,
    validCount,
  };
}

function cubic1D(p0, p1, p2, p3, t) {
  return p1 + 0.5 * t * (p2 - p0 + t * (2 * p0 - 5 * p1 + 4 * p2 - p3 + t * (3 * (p1 - p2) + p3 - p0)));
}

/**
 * Clamped Catmull-Rom bicubic slope interpolation (in degrees, from 0.5-deg u8 cells).
 * Strictly bounded within [min(s00..s11), max(s00..s11)] so steep cliffs adjacent to ridges
 * produce smooth C1 contours with zero phantom overshoot or undershoot.
 */
function sampleSlopeBicubicU8(buf, outSize, r0, c0, fr, fc, s00, s10, s01, s11) {
  if (s00 === s10 && s00 === s01 && s00 === s11) return s00 * 0.5;
  let cMin = s00 < s01 ? s00 : s01;
  if (s10 < cMin) cMin = s10;
  if (s11 < cMin) cMin = s11;
  let cMax = s00 > s01 ? s00 : s01;
  if (s10 > cMax) cMax = s10;
  if (s11 > cMax) cMax = s11;

  if (r0 >= 1 && r0 + 2 < outSize && c0 >= 1 && c0 + 2 < outSize) {
    const rowStep = outSize << 1;
    const o11 = (r0 * outSize + c0) << 1;
    const o01 = o11 - rowStep;
    const o21 = o11 + rowStep;
    const o31 = o21 + rowStep;

    const p00 = buf[o01 - 2], p01 = buf[o01], p02 = buf[o01 + 2], p03 = buf[o01 + 4];
    const p10 = buf[o11 - 2], p13 = buf[o11 + 4];
    const p20 = buf[o21 - 2], p23 = buf[o21 + 4];
    const p30 = buf[o31 - 2], p31 = buf[o31], p32 = buf[o31 + 2], p33 = buf[o31 + 4];

    if (
      p00 !== NODATA_U8 && p01 !== NODATA_U8 && p02 !== NODATA_U8 && p03 !== NODATA_U8 &&
      p10 !== NODATA_U8 && p13 !== NODATA_U8 &&
      p20 !== NODATA_U8 && p23 !== NODATA_U8 &&
      p30 !== NODATA_U8 && p31 !== NODATA_U8 && p32 !== NODATA_U8 && p33 !== NODATA_U8
    ) {
      const q0 = cubic1D(p00, p01, p02, p03, fc);
      const q1 = cubic1D(p10, s00, s01, p13, fc);
      const q2 = cubic1D(p20, s10, s11, p23, fc);
      const q3 = cubic1D(p30, p31, p32, p33, fc);
      const val = cubic1D(q0, q1, q2, q3, fr);
      const clamped = val < cMin ? cMin : val > cMax ? cMax : val;
      return clamped * 0.5;
    }
  }

  const w00 = (1 - fr) * (1 - fc);
  const w10 = fr * (1 - fc);
  const w01 = (1 - fr) * fc;
  const w11 = fr * fc;
  return (s00 * w00 + s10 * w10 + s01 * w01 + s11 * w11) * 0.5;
}

/**
 * Sample slope (deg) and aspect (deg) from a packed meta-tile at inner floating-point pixel coords
 * (mr, mc) in [-0.5, size-0.5]. Returns null if any corner is nodata (caller falls back to 30 m).
 */
function sampleMetaTileAtPixel(tile, mr, mc) {
  if (!tile || !tile.buf) return null;
  const outSize = tile.outSize;
  const buf = tile.buf;
  const pr = mr + tile.outPad;
  const pc = mc + tile.outPad;
  const r = pr < 0 ? 0 : pr > outSize - 1 ? outSize - 1 : pr;
  const c = pc < 0 ? 0 : pc > outSize - 1 ? outSize - 1 : pc;
  const r0 = r | 0;
  const c0 = c | 0;
  const r1 = r0 < outSize - 1 ? r0 + 1 : r0;
  const c1 = c0 < outSize - 1 ? c0 + 1 : c0;
  const fr = r - r0;
  const fc = c - c0;

  const o00 = (r0 * outSize + c0) * 2;
  const o10 = (r1 * outSize + c0) * 2;
  const o01 = (r0 * outSize + c1) * 2;
  const o11 = (r1 * outSize + c1) * 2;

  const s00 = buf[o00], s10 = buf[o10], s01 = buf[o01], s11 = buf[o11];
  if (s00 === NODATA_U8 || s10 === NODATA_U8 || s01 === NODATA_U8 || s11 === NODATA_U8) {
    return null;
  }

  const slope = sampleSlopeBicubicU8(buf, outSize, r0, c0, fr, fc, s00, s10, s01, s11);

  const w00 = (1 - fr) * (1 - fc);
  const w10 = fr * (1 - fc);
  const w01 = (1 - fr) * fc;
  const w11 = fr * fc;

  const a00 = buf[o00 + 1], a10 = buf[o10 + 1], a01 = buf[o01 + 1], a11 = buf[o11 + 1];
  const sx = SIN_A2[a00] * w00 + SIN_A2[a10] * w10 + SIN_A2[a01] * w01 + SIN_A2[a11] * w11;
  const cx = COS_A2[a00] * w00 + COS_A2[a10] * w10 + COS_A2[a01] * w01 + COS_A2[a11] * w11;
  let aspect;
  if (sx * sx + cx * cx < 1e-4) {
    const oNear = (Math.round(r) * outSize + Math.round(c)) * 2;
    aspect = (buf[oNear + 1] * 2) % 360;
  } else {
    aspect = Math.atan2(sx, cx) * RAD2DEG;
    if (aspect < 0) aspect += 360;
  }

  return { slope, aspect };
}

/**
 * Zero-allocation fast sampler for tile_renderer.js hot loop.
 * Writes [slope, aspect] into `outPair`. Sets outPair[1] = -2 when slope < 30 and !needRunout
 * so the caller skips transparent flat pixels without running bicubic or aspect trig.
 * Returns false if any corner is nodata (caller falls back to 30 m HR grid).
 */
function sampleMetaTileForTile(tile, mr, mc, needRunout, outPair) {
  if (!tile || !tile.buf) return false;
  const outSize = tile.outSize;
  const buf = tile.buf;
  const pr = mr + tile.outPad;
  const pc = mc + tile.outPad;
  const r = pr < 0 ? 0 : pr > outSize - 1 ? outSize - 1 : pr;
  const c = pc < 0 ? 0 : pc > outSize - 1 ? outSize - 1 : pc;
  const r0 = r | 0;
  const c0 = c | 0;
  const r1 = r0 < outSize - 1 ? r0 + 1 : r0;
  const c1 = c0 < outSize - 1 ? c0 + 1 : c0;
  const fr = r - r0;
  const fc = c - c0;

  const o00 = (r0 * outSize + c0) * 2;
  const o10 = (r1 * outSize + c0) * 2;
  const o01 = (r0 * outSize + c1) * 2;
  const o11 = (r1 * outSize + c1) * 2;

  const s00 = buf[o00], s10 = buf[o10], s01 = buf[o01], s11 = buf[o11];
  if (s00 === NODATA_U8 || s10 === NODATA_U8 || s01 === NODATA_U8 || s11 === NODATA_U8) {
    return false;
  }

  // Exact fast-exit: clamped Catmull-Rom is guaranteed <= max(s00..s11), so cells strictly < 30 deg (60)
  // skip both 4x4 bicubic evaluation and circular aspect trig.
  if (!needRunout && s00 < 60 && s10 < 60 && s01 < 60 && s11 < 60) {
    outPair[0] = s00 * 0.5;
    outPair[1] = -2;
    return true;
  }

  const slope = sampleSlopeBicubicU8(buf, outSize, r0, c0, fr, fc, s00, s10, s01, s11);
  if (slope < 30.0 && !needRunout) {
    outPair[0] = slope;
    outPair[1] = -2;
    return true;
  }

  const w00 = (1 - fr) * (1 - fc);
  const w10 = fr * (1 - fc);
  const w01 = (1 - fr) * fc;
  const w11 = fr * fc;

  const a00 = buf[o00 + 1], a10 = buf[o10 + 1], a01 = buf[o01 + 1], a11 = buf[o11 + 1];
  const sx = SIN_A2[a00] * w00 + SIN_A2[a10] * w10 + SIN_A2[a01] * w01 + SIN_A2[a11] * w11;
  const cx = COS_A2[a00] * w00 + COS_A2[a10] * w10 + COS_A2[a01] * w01 + COS_A2[a11] * w11;
  let aspect;
  if (sx * sx + cx * cx < 1e-4) {
    const oNear = (Math.round(r) * outSize + Math.round(c)) * 2;
    aspect = (buf[oNear + 1] * 2) % 360;
  } else {
    aspect = Math.atan2(sx, cx) * RAD2DEG;
    if (aspect < 0) aspect += 360;
  }

  outPair[0] = slope;
  outPair[1] = aspect;
  return true;
}

function sampleMetaTileAtLatLon(tile, lat, lon) {
  if (!tile) return null;
  const mr = (tile.latMax - lat) / tile.stepDeg - 0.5;
  const mc = (lon - tile.lonMin) / tile.stepDeg - 0.5;
  if (mr < -1 || mr > tile.size || mc < -1 || mc > tile.size) return null;
  return sampleMetaTileAtPixel(tile, mr, mc);
}

/**
 * On-demand IGN ~8 m multi-scale avalanche micro-relief sampler (< 0.08 ms per point).
 * Exact mathematical parity with `src/nivodiff/data/ign_terrain_8m.py`:
 *   - elev (bilinear 0.1 m), slope & aspect (clamped Catmull-Rom Horn 3x3),
 *   - curvProf & curvPlan on 3x3 box-smoothed ~24 m surface [100 m^-1],
 *   - tpi25 (~25 m) & tpi80 (~80 m) [m], slopeStd25 & slopeMax30 [deg],
 *   - sx8m (Winstral upwind 16..200 m wind-shelter angle along windFromDeg) [deg],
 *   - trapScore (geometric couloir/bowl confinement gated by adjacent steep walls >= 26..36 deg) [0..1].
 */
function sampleMicroReliefAtLatLon(tile, lat, lon, windFromDeg = 270.0) {
  if (!tile || !tile.buf || !tile.elevU16) return null;
  const mr = (tile.latMax - lat) / tile.stepDeg - 0.5;
  const mc = (lon - tile.lonMin) / tile.stepDeg - 0.5;
  if (mr < -1 || mr > tile.size || mc < -1 || mc > tile.size) return null;
  const base = sampleMetaTileAtPixel(tile, mr, mc);
  if (!base) return null;

  const outSize = tile.outSize;
  const elevU16 = tile.elevU16;
  const buf = tile.buf;
  const pr = Math.max(0, Math.min(outSize - 1, mr + tile.outPad));
  const pc = Math.max(0, Math.min(outSize - 1, mc + tile.outPad));
  const r0 = pr | 0;
  const c0 = pc | 0;
  const r1 = r0 < outSize - 1 ? r0 + 1 : r0;
  const c1 = c0 < outSize - 1 ? c0 + 1 : c0;
  const fr = pr - r0;
  const fc = pc - c0;

  const e00 = elevU16[r0 * outSize + c0];
  const e10 = elevU16[r1 * outSize + c0];
  const e01 = elevU16[r0 * outSize + c1];
  const e11 = elevU16[r1 * outSize + c1];
  if (e00 === 65535 || e10 === 65535 || e01 === 65535 || e11 === 65535) return null;

  const elev =
    (e00 * (1 - fr) * (1 - fc) +
      e10 * fr * (1 - fc) +
      e01 * (1 - fr) * fc +
      e11 * fr * fc) *
    0.1;

  const rc = Math.max(0, Math.min(outSize - 1, Math.round(pr)));
  const cc = Math.max(0, Math.min(outSize - 1, Math.round(pc)));
  const zcRaw = elevU16[rc * outSize + cc];
  const zc = zcRaw === 65535 ? elev : zcRaw * 0.1;

  const dyM = tile.stepDeg * EARTH_M_PER_DEG;
  const dxM = dyM * Math.cos(lat * DEG2RAD);

  const boxMeanElev = (cr, cc2, rad) => {
    const rMin = Math.max(0, cr - rad);
    const rMax = Math.min(outSize - 1, cr + rad);
    const cMin = Math.max(0, cc2 - rad);
    const cMax = Math.min(outSize - 1, cc2 + rad);
    let sum = 0;
    let cnt = 0;
    for (let rr = rMin; rr <= rMax; rr++) {
      const rowOff = rr * outSize;
      for (let kk = cMin; kk <= cMax; kk++) {
        const v = elevU16[rowOff + kk];
        if (v !== 65535) {
          sum += v;
          cnt++;
        }
      }
    }
    return cnt > 0 ? (sum / cnt) * 0.1 : zc;
  };

  // 1) Profile & plan curvature on 3x3 smoothed (~24 m) surface, 2-px central stencil
  const zSm = (dr, dc) => boxMeanElev(Math.max(0, Math.min(outSize - 1, rc + dr)), Math.max(0, Math.min(outSize - 1, cc + dc)), 1);
  const z0 = zSm(0, 0);
  const ze = zSm(0, 2);
  const zw = zSm(0, -2);
  const zn = zSm(-2, 0);
  const zs = zSm(2, 0);
  const zne = zSm(-2, 2);
  const znw = zSm(-2, -2);
  const zse = zSm(2, 2);
  const zsw = zSm(2, -2);

  const hx = 2.0 * dxM;
  const hy = 2.0 * dyM;
  const fx = (ze - zw) / (2.0 * hx);
  const fy = (zn - zs) / (2.0 * hy);
  const fxx = (ze - 2.0 * z0 + zw) / (hx * hx);
  const fyy = (zn - 2.0 * z0 + zs) / (hy * hy);
  const fxy = (zne - znw - zse + zsw) / (4.0 * hx * hy);
  const p = fx * fx + fy * fy;
  let curvProf = 0.0;
  let curvPlan = 0.0;
  if (p > 1e-6) {
    const cp = (-100.0 * (fxx * fx * fx + 2.0 * fxy * fx * fy + fyy * fy * fy)) / (p * Math.pow(1.0 + p, 1.5));
    const cl = (-100.0 * (fxx * fy * fy - 2.0 * fxy * fx * fy + fyy * fx * fx)) / (p * Math.sqrt(1.0 + p));
    curvProf = Math.max(-4.0, Math.min(4.0, cp));
    curvPlan = Math.max(-4.0, Math.min(4.0, cl));
  }

  // 2) Multi-scale TPI: micro (~25 m = r=3) & slope-scale (~80 m = r=10)
  const tpi25 = Math.max(-20.0, Math.min(20.0, zc - boxMeanElev(rc, cc, 3)));
  const tpi80 = Math.max(-50.0, Math.min(50.0, zc - boxMeanElev(rc, cc, 10)));

  // 3) Local slope roughness (std in r=3) & max steepness in ~30 m radius (r=4)
  let slSum = 0;
  let slSq = 0;
  let slCnt = 0;
  let slopeMax30 = base.slope;
  const rMin4 = Math.max(0, rc - 4);
  const rMax4 = Math.min(outSize - 1, rc + 4);
  const cMin4 = Math.max(0, cc - 4);
  const cMax4 = Math.min(outSize - 1, cc + 4);
  for (let rr = rMin4; rr <= rMax4; rr++) {
    const in3R = Math.abs(rr - rc) <= 3;
    const rowOff = rr * outSize;
    for (let kk = cMin4; kk <= cMax4; kk++) {
      const sb = buf[(rowOff + kk) * 2];
      if (sb === NODATA_U8) continue;
      const sv = sb * 0.5;
      if (sv > slopeMax30) slopeMax30 = sv;
      if (in3R && Math.abs(kk - cc) <= 3) {
        slSum += sv;
        slSq += sv * sv;
        slCnt++;
      }
    }
  }
  const slMean = slCnt > 0 ? slSum / slCnt : base.slope;
  const slopeStd25 = slCnt > 1 ? Math.sqrt(Math.max(0.0, slSq / slCnt - slMean * slMean)) : 0.0;

  // 4) High-res IGN ~8 m Winstral Sx wind-shelter angle [deg] (upwind 16..200 m, +-15 deg sector)
  const wdir = Number.isFinite(windFromDeg) ? Number(windFromDeg) : 270.0;
  let raySum = 0;
  let rayCnt = 0;
  const stepM = 8.0;
  const nSteps = 25; // 200 m
  for (const dAng of [-15.0, 0.0, 15.0]) {
    const az = (((wdir + dAng) % 360.0) + 360.0) % 360.0 * DEG2RAD;
    const drPerM = -Math.cos(az) / dyM;
    const dcPerM = Math.sin(az) / dxM;
    let maxAng = -45.0;
    let anyOk = false;
    for (let k = 2; k <= nSteps; k++) {
      const dist = k * stepM;
      const rr = Math.round(pr + drPerM * dist);
      const kk = Math.round(pc + dcPerM * dist);
      if (rr < 0 || rr >= outSize || kk < 0 || kk >= outSize) break;
      const ev = elevU16[rr * outSize + kk];
      if (ev === 65535) continue;
      const ang = Math.atan2(ev * 0.1 - zc, dist) * RAD2DEG;
      if (ang > maxAng) maxAng = ang;
      anyOk = true;
    }
    if (anyOk) {
      raySum += maxAng;
      rayCnt++;
    }
  }
  const sx8m = rayCnt > 0 ? Math.max(-35.0, Math.min(45.0, raySum / rayCnt)) : 0.0;

  // 5) Geometric terrain-trap confinement score [0..1] (exact parity with compute_terrain_trap_score)
  const gully = Math.max(0.0, Math.min(1.0, -curvPlan / 1.5));
  const hollow25 = Math.max(0.0, Math.min(1.0, -tpi25 / 4.0));
  const hollow80 = Math.max(0.0, Math.min(1.0, -tpi80 / 12.0));
  const concaveProf = Math.max(0.0, Math.min(1.0, -curvProf / 1.5));
  const wallGate = Math.max(0.0, Math.min(1.0, (slopeMax30 - 26.0) / 10.0));
  const trapScore = Math.max(
    0.0,
    Math.min(1.0, (0.40 * gully + 0.25 * hollow25 + 0.20 * hollow80 + 0.15 * concaveProf) * wallGate)
  );

  let kind = "planar";
  if (trapScore >= 0.48 && slopeMax30 >= 30.0) {
    kind = "terrain_trap";
  } else if (curvProf >= 0.75 && base.slope >= 28.0) {
    kind = "convex_rollover";
  } else if (tpi25 >= 2.0 && curvPlan >= 0.45) {
    kind = "micro_ridge";
  } else if (curvPlan <= -0.55 && tpi25 <= -1.2) {
    kind = "gully";
  }

  return {
    elev,
    slope: base.slope,
    aspect: base.aspect,
    curvProf,
    curvPlan,
    tpi25,
    tpi80,
    slopeStd25,
    slopeMax30,
    sx8m,
    trapScore,
    kind,
  };
}

/**
 * Serialize a meta-tile patch for zero-copy postMessage to tile_worker.js via SharedArrayBuffer.
 */
function serializePatchForWorker(patch) {
  if (!patch) return null;
  return {
    mx0: patch.mx0,
    my0: patch.my0,
    nX: patch.nX,
    nY: patch.nY,
    tiles: patch.tiles.map((t) =>
      t
        ? {
            mx: t.mx,
            my: t.my,
            size: t.size,
            outSize: t.outSize,
            outPad: t.outPad,
            latMax: t.latMax,
            lonMin: t.lonMin,
            stepDeg: t.stepDeg,
            sab: t.sab,
          }
        : null
    ),
  };
}

/**
 * Reconstruct lightweight Uint8Array views over SharedArrayBuffers inside tile_worker.js.
 */
function hydrateWorkerPatch(patch) {
  if (!patch) return null;
  return {
    mx0: patch.mx0,
    my0: patch.my0,
    nX: patch.nX,
    nY: patch.nY,
    tiles: patch.tiles.map((t) =>
      t
        ? {
            ...t,
            buf: new Uint8Array(t.sab),
          }
        : null
    ),
  };
}

function createIgnDemCache(options = {}) {
  const maxTiles = Number.isFinite(options.maxTiles) ? options.maxTiles : 60; // ~64 MB max RAM (~1,008 km^2 hot, slope/aspect + 0.1m elev)
  const timeoutMs = Number.isFinite(options.timeoutMs) ? options.timeoutMs : 3500;
  const maxConcurrent = Number.isFinite(options.maxConcurrent) ? options.maxConcurrent : 6;
  const failCooldownMs = Number.isFinite(options.failCooldownMs) ? options.failCooldownMs : 15000;
  const enabled =
    options.enabled !== undefined
      ? Boolean(options.enabled)
      : process.env.NIVODIFF_DISABLE_IGN_DEM !== "1" && process.env.NIVODIFF_SKIP_GRIDS !== "1";

  const fetcher =
    options.fetcher ||
    (async (url, signal) => {
      const res = await fetch(url, {
        signal,
        headers: { "User-Agent": "NivoDiff/1.0 (+https://nivodiff.cloud.run)" },
      });
      if (!res.ok) throw new Error(`IGN WMS HTTP ${res.status}`);
      const ab = await res.arrayBuffer();
      return Buffer.from(ab);
    });

  // JavaScript Map preserves insertion order -> O(1) LRU cache
  const cache = new Map();
  const inFlight = new Map();
  const failedAt = new Map();
  const queue = [];
  let activeFetches = 0;

  const metrics = {
    hits: 0,
    misses: 0,
    errors: 0,
    evictions: 0,
    lastFetchMs: 0,
  };

  function getCached(key) {
    const entry = cache.get(key);
    if (!entry) return null;
    cache.delete(key);
    cache.set(key, entry);
    return entry;
  }

  function putCached(key, tile) {
    if (cache.has(key)) cache.delete(key);
    cache.set(key, tile);
    while (cache.size > maxTiles) {
      const oldestKey = cache.keys().next().value;
      cache.delete(oldestKey);
      metrics.evictions++;
    }
  }

  function acquireSlot(priority = false) {
    if (activeFetches < maxConcurrent) {
      activeFetches++;
      return Promise.resolve();
    }
    return new Promise((resolve) => {
      if (priority) queue.unshift(resolve);
      else queue.push(resolve);
    });
  }

  function releaseSlot() {
    if (queue.length > 0) {
      const next = queue.shift();
      next();
    } else {
      activeFetches = Math.max(0, activeFetches - 1);
    }
  }

  async function getMetaTile(mx, my, reqOpts = {}) {
    if (!enabled) return null;
    if (mx < 0 || mx >= META_NX || my < 0 || my >= META_NY) return null;
    const key = `${mx}_${my}`;

    const cached = getCached(key);
    if (cached) {
      metrics.hits++;
      return cached;
    }

    const lastFail = failedAt.get(key);
    if (lastFail && Date.now() - lastFail < failCooldownMs) {
      return null;
    }

    if (inFlight.has(key)) {
      return inFlight.get(key);
    }

    metrics.misses++;
    const promise = (async () => {
      await acquireSlot(Boolean(reqOpts && reqOpts.priority));
      const t0 = Date.now();
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), timeoutMs);
      if (timer.unref) timer.unref();
      try {
        const url = buildIgnWmsUrl(mx, my);
        const rawBuf = await fetcher(url, ctrl.signal);
        const tile = computeHornSlopeAspectFromBil(rawBuf, mx, my, META_SIZE);
        metrics.lastFetchMs = Date.now() - t0;
        if (tile.validCount === 0) {
          failedAt.set(key, Date.now());
          return null;
        }
        failedAt.delete(key);
        putCached(key, tile);
        return tile;
      } catch (_err) {
        metrics.errors++;
        failedAt.set(key, Date.now());
        return null;
      } finally {
        clearTimeout(timer);
        releaseSlot();
        inFlight.delete(key);
      }
    })();

    inFlight.set(key, promise);
    return promise;
  }

  /**
   * Fetch all native EPSG:4326 meta-tiles overlapping [latS, latN] x [lonW, lonE] (typically 1, at most 4
   * for any Leaflet tile at z >= 14). Returns a lightweight tile-patch object or null if none succeeded.
   */
  async function getPatchForBbox(latS, latN, lonW, lonE) {
    if (!enabled) return null;
    const topLeft = latLonToMetaKey(latN, lonW);
    const botRight = latLonToMetaKey(latS, lonE);
    const mx0 = topLeft.mx;
    const mx1 = botRight.mx;
    const my0 = topLeft.my;
    const my1 = botRight.my;
    const nX = mx1 - mx0 + 1;
    const nY = my1 - my0 + 1;
    if (nX <= 0 || nY <= 0 || nX * nY > 4) return null;

    const tasks = [];
    for (let my = my0; my <= my1; my++) {
      for (let mx = mx0; mx <= mx1; mx++) {
        tasks.push(getMetaTile(mx, my));
      }
    }
    const tiles = await Promise.all(tasks);
    if (!tiles.some(Boolean)) return null;
    return { mx0, my0, nX, nY, tiles };
  }

  async function getMetaTileForLatLon(lat, lon, reqOpts = {}) {
    if (!enabled) return null;
    const { mx, my } = latLonToMetaKey(lat, lon);
    return getMetaTile(mx, my, reqOpts);
  }

  function stats() {
    return {
      enabled,
      cachedTiles: cache.size,
      maxTiles,
      approxMemMB: Number(((cache.size * OUT_SIZE * OUT_SIZE * 4) / (1024 * 1024)).toFixed(1)),
      inFlight: inFlight.size,
      ...metrics,
    };
  }

  return {
    getMetaTile,
    getPatchForBbox,
    getMetaTileForLatLon,
    stats,
  };
}

module.exports = {
  META_Z,
  META_NY,
  META_NX,
  SPAN_DEG,
  META_SIZE,
  STEP_DEG,
  OUT_PAD,
  OUT_SIZE,
  RAW_PAD,
  RAW_SIZE,
  EARTH_M_PER_DEG,
  NODATA_U8,
  latLonToMetaKey,
  metaTileBboxDeg,
  buildIgnWmsUrl,
  computeHornSlopeAspectFromBil,
  sampleMetaTileAtPixel,
  sampleMetaTileForTile,
  sampleMetaTileAtLatLon,
  sampleMicroReliefAtLatLon,
  serializePatchForWorker,
  hydrateWorkerPatch,
  createIgnDemCache,
};
