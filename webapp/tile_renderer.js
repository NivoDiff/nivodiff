"use strict";

const zlib = require("zlib");
const {
  SPAN_DEG: IGN_SPAN_DEG,
  STEP_DEG: IGN_STEP_DEG,
  sampleMetaTileForTile,
} = require("./ign_dem");

const ASPECTS_8 = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
const D3_NORTH_SET = new Set(["N", "NE", "NW"]);
const MUNTER_PD = { 1: 2, 2: 4, 3: 8, 4: 16, 5: 32 };
const BERA_REF_PROB = { 1: 0.060, 2: 0.088, 3: 0.155, 4: 0.235, 5: 0.350 };

const D3_Z_MIN = 1400;
const D3_Z_STEP = 200;
const D3_Z_BINS = 6;
const LIVE_Z_MIN = 1200;
const LIVE_Z_STEP = 200;
const LIVE_Z_BINS = 7;

// Precomputed unit-circle LUT for aspect bytes (stored as deg / 2 in 0..180)
const SIN_A2 = new Float32Array(256);
const COS_A2 = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  const rad = ((i * 2) * Math.PI) / 180;
  SIN_A2[i] = Math.sin(rad);
  COS_A2[i] = Math.cos(rad);
}

// --- CRC32 + Fast 4-bit indexed PNG encoder (exact 7-color risk + runout palette) ---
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
  d[8] = 4; // 4-bit indexed (2 pixels/byte)
  d[9] = 3; // indexed-color (PLTE + tRNS)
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

// Precomputed 1x1 transparent PNG (valid 4-bit indexed) for empty/out-of-bounds tiles
const EMPTY_TILE_PNG = (() => {
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(1, 0);
  ihdr.writeUInt32BE(1, 4);
  ihdr[8] = 4;
  ihdr[9] = 3;
  const idat = makePngChunk("IDAT", zlib.deflateSync(Buffer.from([0, 0]), { level: 1 }));
  return Buffer.concat([PNG_SIG, makePngChunk("IHDR", ihdr), TILE_PLTE_CHUNK, TILE_TRNS_CHUNK, idat, TILE_IEND_CHUNK]);
})();

function encodeIndexed4Png(raw4) {
  const idat = makePngChunk("IDAT", zlib.deflateSync(raw4, { level: 1 }));
  return Buffer.concat([TILE_PNG_HEADER, idat, TILE_IEND_CHUNK]);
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

function bilerpAspect(buf, o00, o10, o01, o11, oNear, w00, w10, w01, w11, aspOff = 3) {
  const a00 = buf[o00 + aspOff], a10 = buf[o10 + aspOff], a01 = buf[o01 + aspOff], a11 = buf[o11 + aspOff];
  if (a00 === a10 && a00 === a01 && a00 === a11) return (a00 * 2) % 360;
  const sx = SIN_A2[a00] * w00 + SIN_A2[a10] * w10 + SIN_A2[a01] * w01 + SIN_A2[a11] * w11;
  const cx = COS_A2[a00] * w00 + COS_A2[a10] * w10 + COS_A2[a01] * w01 + COS_A2[a11] * w11;
  if (sx * sx + cx * cx < 1e-4) return (buf[oNear + aspOff] * 2) % 360;
  const deg = (Math.atan2(sx, cx) * 180) / Math.PI;
  return deg < 0 ? deg + 360 : deg;
}

function sampleHrSlope(hr, rCoord, cCoord) {
  const ny = hr.ny;
  const nx = hr.nx;
  const r = rCoord < 0 ? 0 : rCoord > ny - 1 ? ny - 1 : rCoord;
  const c = cCoord < 0 ? 0 : cCoord > nx - 1 ? nx - 1 : cCoord;
  const r0 = r | 0;
  const c0 = c | 0;
  const b = hr.buf;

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

const HR_TILE_OUT = new Float64Array(2);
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
          HR_TILE_OUT[1] = -2;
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

function critSetToMask(critSet) {
  let mask = 0;
  if (!critSet) return mask;
  for (let i = 0; i < 8; i++) {
    if (critSet.has(ASPECTS_8[i])) mask |= 1 << i;
  }
  return mask;
}

const D3_NORTH_MASK = critSetToMask(D3_NORTH_SET);

function aspectCritWeightMask(deg, mask) {
  let d = deg % 360;
  if (d < 0) d += 360;
  const f = d * (1 / 45);
  const i0 = f | 0;
  const v0 = (mask >> (i0 & 7)) & 1;
  const v1 = (mask >> ((i0 + 1) & 7)) & 1;
  return v0 === v1 ? v0 : v0 + (v1 - v0) * (f - i0);
}

function d3CurveAt(curve, zElev) {
  const f = (zElev - (D3_Z_MIN + D3_Z_STEP * 0.5)) / D3_Z_STEP;
  if (f <= 0) return curve[0];
  if (f >= D3_Z_BINS - 1) return curve[D3_Z_BINS - 1];
  const i0 = f | 0;
  const t = f - i0;
  return curve[i0] + (curve[i0 + 1] - curve[i0]) * t;
}

function d3RefProb(reg, zElev, mIdx = -1) {
  const baseP = d3CurveAt(reg.pD3Curve, zElev);
  if (mIdx < 0 || !reg.pD3MassifScale || mIdx >= reg.pD3MassifScale.length) return baseP;
  const s = reg.pD3MassifScale[mIdx];
  if (s === 1.0) return baseP;
  const odds = (baseP / (1 - baseP)) * s;
  return Math.max(0.02, Math.min(0.49, odds / (1 + odds)));
}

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

function computeFcstSnowDrop(fcstSnow24, fcstTa24) {
  const sn24 = Number(fcstSnow24 || 0);
  const ta24 = Number(fcstTa24 ?? 0);
  if (sn24 >= 5.0 && ta24 <= 0.5) {
    return Math.min(250, Math.round(sn24 * 10));
  }
  return 0;
}

function computeFcstStormWeight(fcstSnow72, fcstVw) {
  const sn72 = Number(fcstSnow72 || 0);
  const vw = Number(fcstVw || 0);
  if (sn72 < 5.0 || vw < 4.0) return 0;
  const snF = Math.min(1, (sn72 - 5.0) / 20.0);
  const vwF = Math.min(1, (vw - 4.0) / 8.0);
  return snF * vwF;
}

function computeFcstCritWeight(aspDeg, liveCritMask, fcstWindDir, fcstStormW) {
  const liveW = aspectCritWeightMask(aspDeg, liveCritMask);
  if (fcstStormW <= 0) return liveW;
  const lee = -Math.cos((aspDeg - fcstWindDir) * (Math.PI / 180));
  const leeW = lee <= -0.35 ? 0 : lee >= 0.05 ? 1 : (lee + 0.35) / 0.40;
  const stormLee = fcstStormW * leeW;
  return stormLee > liveW ? stormLee : liveW;
}

function fcstRefProbFast(reg, mIdx, zElev) {
  const tbl = reg && reg.pFcstRefTable;
  if (tbl && mIdx >= 0) {
    const baseOff = mIdx * LIVE_Z_BINS;
    if (baseOff + LIVE_Z_BINS <= tbl.length && tbl[baseOff] > 0) {
      const f = (zElev - (LIVE_Z_MIN + LIVE_Z_STEP * 0.5)) / LIVE_Z_STEP;
      if (f <= 0) return tbl[baseOff];
      if (f >= LIVE_Z_BINS - 1) return tbl[baseOff + LIVE_Z_BINS - 1];
      const i0 = f | 0;
      return tbl[baseOff + i0] + (tbl[baseOff + i0 + 1] - tbl[baseOff + i0]) * (f - i0);
    }
  }
  return 0.114;
}

function computeWindDriftFactor(vwAtZ, snowLive, lee, sx) {
  if (!(vwAtZ > 4.5)) return 1.0;
  const windFactor = vwAtZ >= 16.5 ? 1.0 : (vwAtZ - 4.5) / 12.0;
  const freshFactor = snowLive > 0 ? (snowLive >= 25.0 ? 1.0 : snowLive / 25.0) : 0;
  const dryFactor = vwAtZ > 9.0 ? 0.35 * (vwAtZ >= 17.0 ? 1.0 : (vwAtZ - 9.0) / 8.0) : 0;
  const snowFactor = freshFactor > dryFactor ? freshFactor : dryFactor;
  if (snowFactor <= 0) return 1.0;
  const sxNorm = sx < -25 ? -1 : sx > 25 ? 1 : sx * 0.04;
  let deltaLog = 0.24 * windFactor * snowFactor * (0.65 * lee + 0.35 * sxNorm);
  if (deltaLog < -0.25) deltaLog = -0.25;
  else if (deltaLog > 0.25) deltaLog = 0.25;
  return Math.exp(deltaLog);
}

function pickBandNum(lm, bm, key, fallback) {
  if (lm && lm[key] != null && Number.isFinite(Number(lm[key]))) return Number(lm[key]);
  if (bm && bm[key] != null && Number.isFinite(Number(bm[key]))) return Number(bm[key]);
  return fallback;
}

function interpBandSpeed(v2000, v2500, v3000, zElev) {
  if (zElev <= 2000) {
    const s = 1.0 - (2000 - zElev) / 2150;
    return v2000 * (s < 0.72 ? 0.72 : s);
  }
  if (zElev <= 2500) return v2000 + ((zElev - 2000) * 0.002) * (v2500 - v2000);
  if (zElev <= 3000) return v2500 + ((zElev - 2500) * 0.002) * (v3000 - v2500);
  const s = 1.0 + (zElev - 3000) / 4500;
  return v3000 * (s > 1.12 ? 1.12 : s);
}

function interpBandDir(d2000, sx2000, cy2000, d2500, sx2500, cy2500, d3000, sx3000, cy3000, zElev) {
  if (zElev <= 2000) return d2000;
  if (zElev >= 3000) return d3000;
  let x, y;
  if (zElev <= 2500) {
    const t = (zElev - 2000) * 0.002;
    x = (1 - t) * sx2000 + t * sx2500;
    y = (1 - t) * cy2000 + t * cy2500;
  } else {
    const t = (zElev - 2500) * 0.002;
    x = (1 - t) * sx2500 + t * sx3000;
    y = (1 - t) * cy2500 + t * cy3000;
  }
  if (Math.abs(x) < 1e-6 && Math.abs(y) < 1e-6) return d2500;
  const deg = (Math.atan2(x, y) * 180) / Math.PI;
  return deg < 0 ? deg + 360 : deg;
}

function compileMassifsList(baseMassifs, baseCritSets, liveMassifs, liveCritSets) {
  const out = new Array(liveMassifs.length);
  for (let i = 0; i < liveMassifs.length; i++) {
    const bm = baseMassifs[i];
    const lm = liveMassifs[i];
    const baseSplit = compileMassifSplit(bm);
    const liveSplit = compileMassifSplit(lm);
    const baseCritFrac = bm && Array.isArray(bm.aspects) && bm.aspects.length ? bm.aspects.length / 8 : 1;
    const liveCritFrac = lm && Array.isArray(lm.aspects) && lm.aspects.length ? lm.aspects.length / 8 : 1;
    const zN = Number((lm && lm.snowline_n) || 0);
    const zS = Number((lm && lm.snowline_s) || 0);
    const hasSnow = zN > 0 || zS > 0;
    const sn = zN > 0 ? zN : zS;
    const ss = zS > 0 ? zS : zN;

    const vwLive = pickBandNum(lm, bm, "vw", 0);
    const snowLive = Number((lm && lm.snow72) || 0);
    const windDir = pickBandNum(lm, bm, "wind_dir", 270);
    const vw2000 = pickBandNum(lm, bm, "vw_2000", Math.max(0, vwLive * 0.72));
    const vw2500 = pickBandNum(lm, bm, "vw_2500", vwLive);
    const vw3000 = pickBandNum(lm, bm, "vw_3000", Math.max(vwLive, vwLive * 1.18));
    const wd2000 = pickBandNum(lm, bm, "wind_dir_2000", windDir);
    const wd2500 = pickBandNum(lm, bm, "wind_dir_2500", windDir);
    const wd3000 = pickBandNum(lm, bm, "wind_dir_3000", windDir);
    const maxBandVw = Math.max(vw2000, vw2500, vw3000 * 1.12);
    const meteoActive = maxBandVw > 4.5 && (snowLive > 0.5 || maxBandVw > 9.0);

    const fcstDangerRaw = Number(lm?.r_j2 ?? lm?.fcst_danger ?? lm?.rmax ?? bm?.r_j2 ?? bm?.fcst_danger ?? bm?.rmax ?? 2);
    const fcstDanger = Math.max(1, Math.min(5, Math.round(Number.isFinite(fcstDangerRaw) ? fcstDangerRaw : 2)));
    const liveRmaxRaw = Number(lm?.rmax ?? lm?.r1 ?? bm?.rmax ?? 2);
    const liveRmax = Math.max(1, Math.min(5, Math.round(Number.isFinite(liveRmaxRaw) ? liveRmaxRaw : 2)));
    const fcstDangerDelta = fcstDanger - liveRmax;
    const fcstSnow24 = Number(lm?.fcst_snow24 ?? bm?.fcst_snow24 ?? 0);
    const fcstSnow72 = Number(lm?.fcst_snow72 ?? bm?.fcst_snow72 ?? 0);
    const fcstVw = pickBandNum(lm, bm, "fcst_vw", vwLive);
    const fcstWindDir = pickBandNum(lm, bm, "fcst_wind_dir", windDir);
    const fcstVw2000 = pickBandNum(lm, bm, "fcst_vw_2000", Math.max(0, fcstVw * 0.72));
    const fcstVw2500 = pickBandNum(lm, bm, "fcst_vw_2500", fcstVw);
    const fcstVw3000 = pickBandNum(lm, bm, "fcst_vw_3000", Math.max(fcstVw, fcstVw * 1.18));
    const fcstWd2000 = pickBandNum(lm, bm, "fcst_wind_dir_2000", fcstWindDir);
    const fcstWd2500 = pickBandNum(lm, bm, "fcst_wind_dir_2500", fcstWindDir);
    const fcstWd3000 = pickBandNum(lm, bm, "fcst_wind_dir_3000", fcstWindDir);
    const fcstTa24 = Number(lm?.fcst_ta24 ?? bm?.fcst_ta24 ?? 0);
    const fcstSnowDrop = computeFcstSnowDrop(fcstSnow24, fcstTa24);
    const fcstStormW = computeFcstStormWeight(fcstSnow72, fcstVw);
    const r2000 = wd2000 * DEG2RAD;
    const r2500 = wd2500 * DEG2RAD;
    const r3000 = wd3000 * DEG2RAD;
    const fr2000 = fcstWd2000 * DEG2RAD;
    const fr2500 = fcstWd2500 * DEG2RAD;
    const fr3000 = fcstWd3000 * DEG2RAD;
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
      snowMinFcst: hasSnow ? Math.max(900, Math.min(sn, ss) - fcstSnowDrop) : 0,
      snowMaxFcst: hasSnow ? Math.max(900, Math.max(sn, ss) - fcstSnowDrop) : 0,
      fcstDanger,
      fcstDangerDelta,
      fcstWindDir,
      fcstSnow72,
      fcstVw2000,
      fcstVw2500,
      fcstVw3000,
      fcstWd2000,
      fcstWd2500,
      fcstWd3000,
      fcstSx2000: Math.sin(fr2000),
      fcstCy2000: Math.cos(fr2000),
      fcstSx2500: Math.sin(fr2500),
      fcstCy2500: Math.cos(fr2500),
      fcstSx3000: Math.sin(fr3000),
      fcstCy3000: Math.cos(fr3000),
      fcstSnowDrop,
      fcstStormW,
      meteoActive,
      snowLive,
      vw2000,
      vw2500,
      vw3000,
      wd2000,
      wd2500,
      wd3000,
      sx2000: Math.sin(r2000),
      cy2000: Math.cos(r2000),
      sx2500: Math.sin(r2500),
      cy2500: Math.cos(r2500),
      sx3000: Math.sin(r3000),
      cy3000: Math.cos(r3000),
      windDir,
    };
  }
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

const TILE_SIZE = 256;
const TILE_ROW_BYTES_4 = 1 + (TILE_SIZE >> 1);
const TILE_RAW4 = Buffer.alloc(TILE_SIZE * TILE_ROW_BYTES_4);
const TILE_LONS = new Float64Array(TILE_SIZE);
const TILE_CCOORDS = new Float32Array(TILE_SIZE);
const TILE_HCCOORDS = new Float32Array(TILE_SIZE);
const TILE_IGN_DX = new Int8Array(TILE_SIZE);
const TILE_IGN_MC = new Float32Array(TILE_SIZE);
const DEG2RAD = Math.PI / 180;

function renderTilePng(z, x, y, activeRegions, compiled, isD3, frGroup, tracked, showRunout, ignPatch = null) {
  const nMassifs = compiled.length;
  const pOff = isD3 ? 7 : 6;
  const useBicubic = z >= 12;

  TILE_RAW4.fill(0);
  let hasAnyPixel = false;
  const pow2z = Math.pow(2, z);
  const invPow2z = 1 / pow2z;

  for (let px = 0; px < TILE_SIZE; px++) {
    TILE_LONS[px] = ((x + (px + 0.5) / TILE_SIZE) * invPow2z) * 360 - 180;
  }

  if (ignPatch) {
    const { mx0, nX } = ignPatch;
    for (let px = 0; px < TILE_SIZE; px++) {
      const lon = TILE_LONS[px];
      const mx = Math.floor((lon + 180.0) / IGN_SPAN_DEG);
      const dx = mx - mx0;
      if (dx >= 0 && dx < nX) {
        TILE_IGN_DX[px] = dx;
        const tileLonMin = -180.0 + mx * IGN_SPAN_DEG;
        TILE_IGN_MC[px] = (lon - tileLonMin) / IGN_STEP_DEG - 0.5;
      } else {
        TILE_IGN_DX[px] = -1;
      }
    }
  }

  for (let ri = 0; ri < activeRegions.length; ri++) {
    const reg = activeRegions[ri];
    const {
      ny, nx, stride, buf, latMax, lonMin, rScale, cScale, rOff, cOff,
      hr, hrRScale, hrCScale, hrROff, hrCOff,
    } = reg;
    const regHasRunout = showRunout && stride >= 12;
    const isVoellmyRunout = Boolean(reg.isVoellmyRunout);
    const hasForest = stride >= 12;
    const isRealFcst = Boolean(isD3 && reg.pFcstRefTable);
    const isLegacyD3 = Boolean(isD3 && !isRealFcst);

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

      let ignRowBase = -1;
      let ignMr = 0;
      if (ignPatch) {
        const my = Math.floor((90.0 - lat) / IGN_SPAN_DEG);
        const dy = my - ignPatch.my0;
        if (dy >= 0 && dy < ignPatch.nY) {
          ignRowBase = dy * ignPatch.nX;
          const tileLatMax = 90.0 - my * IGN_SPAN_DEG;
          ignMr = (tileLatMax - lat) / IGN_STEP_DEG - 0.5;
        }
      }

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

        if (cm.hasSnow && zElev < (isRealFcst ? cm.snowMinFcst : isLegacyD3 ? cm.snowMinD3 : cm.snowMin)) continue;

        const runoutAlpha = regHasRunout
          ? buf[o00 + 11] * w00 + buf[o10 + 11] * w10 + buf[o01 + 11] * w01 + buf[o11 + 11] * w11
          : 0;
        const needRunout = regHasRunout && runoutAlpha >= 24.0;

        let sl = -1;
        let asp = -1;
        if (ignRowBase >= 0) {
          const dx = TILE_IGN_DX[px];
          if (dx >= 0) {
            const tile = ignPatch.tiles[ignRowBase + dx];
            if (tile && sampleMetaTileForTile(tile, ignMr, TILE_IGN_MC[px], needRunout, HR_TILE_OUT)) {
              if (HR_TILE_OUT[1] === -2) continue;
              sl = HR_TILE_OUT[0];
              asp = HR_TILE_OUT[1];
            }
          }
        }
        if ((sl < 0 || asp < 0) && hr && sampleHrForTile(hr, hrCoord, TILE_HCCOORDS[px], useBicubic, needRunout)) {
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
          if (isRealFcst) {
            if (zElev < cm.snowMaxFcst) {
              const sRaw = cm.snowMid + cm.snowHalfDiff * Math.cos(asp * DEG2RAD);
              const sEff = sRaw > 0 ? Math.max(900, sRaw - cm.fcstSnowDrop) : 0;
              if (sEff > 0 && zElev < sEff) continue;
            }
          } else if (isLegacyD3) {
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

        const dLiveHere = evalSplitDanger(cm.liveSplit, zElev, lat, TILE_LONS[px]);
        let dBera;
        if (isRealFcst) {
          const dShifted = dLiveHere + cm.fcstDangerDelta;
          dBera = dShifted < 1 ? 1 : dShifted > 5 ? 5 : dShifted;
        } else {
          dBera = isLegacyD3 ? 3 : dLiveHere;
        }

        let palIdx = 0;
        if (sl < 30.0) {
          const runoutThresh = isVoellmyRunout
            ? (dBera >= 4 ? 24.0 : dBera >= 3 ? 45.0 : 70.0)
            : (dBera >= 4 ? 24.0 : dBera >= 3 ? 26.0 : 28.0);
          if (dBera >= 2 && runoutAlpha >= runoutThresh && ((px + py) & 7) < 2) {
            palIdx = dBera >= 4 ? 6 : dBera >= 3 ? 5 : 4;
          }
        } else {
          let critW;
          if (isRealFcst) {
            const fcstDirZ = interpBandDir(
              cm.fcstWd2000, cm.fcstSx2000, cm.fcstCy2000,
              cm.fcstWd2500, cm.fcstSx2500, cm.fcstCy2500,
              cm.fcstWd3000, cm.fcstSx3000, cm.fcstCy3000,
              zElev
            );
            const fcstVwZ = interpBandSpeed(cm.fcstVw2000, cm.fcstVw2500, cm.fcstVw3000, zElev);
            const fcstStormWZ = computeFcstStormWeight(cm.fcstSnow72, fcstVwZ);
            critW = computeFcstCritWeight(asp, cm.liveCritMask, fcstDirZ, fcstStormWZ);
          } else if (isLegacyD3) {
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
            if (isRealFcst) {
              const pRef = fcstRefProbFast(reg, mIdx, zElev);
              const pc = p9 < 1e-4 ? 1e-4 : p9 > 0.999 ? 0.999 : p9;
              mLocal = (pc / (1 - pc)) / (pRef / (1 - pRef));
              if (mLocal < 0.45) mLocal = 0.45;
              else if (mLocal > 2.5) mLocal = 2.5;
            } else if (isLegacyD3) {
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
                const vwAtZ = interpBandSpeed(cm.vw2000, cm.vw2500, cm.vw3000, zElev);
                const dirAtZ = interpBandDir(
                  cm.wd2000, cm.sx2000, cm.cy2000,
                  cm.wd2500, cm.sx2500, cm.cy2500,
                  cm.wd3000, cm.sx3000, cm.cy3000,
                  zElev
                );
                const sx = (buf[o00 + 4] * w00 + buf[o10 + 4] * w10 + buf[o01 + 4] * w01 + buf[o11 + 4] * w11) - 40;
                const lee = -Math.cos((asp - dirAtZ) * DEG2RAD);
                mMeteo = computeWindDriftFactor(vwAtZ, cm.snowLive, lee, sx);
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

module.exports = {
  EMPTY_TILE_PNG,
  parseHrGrid,
  sampleHrSlope,
  sampleHrAspect,
  sampleModelBicubicU8,
  bilerpAspect,
  critSetToMask,
  aspectCritWeightMask,
  d3CurveAt,
  d3RefProb,
  fcstRefProbFast,
  computeFcstSnowDrop,
  computeFcstStormWeight,
  computeFcstCritWeight,
  computeWindDriftFactor,
  compileMassifsList,
  renderTilePng,
};
