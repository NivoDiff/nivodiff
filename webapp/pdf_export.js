"use strict";

/**
 * Self-contained A4 PDF briefing generator for NivoDiff routes & GPX tracks.
 *
 * Produces a single-page A4 vector+raster PDF containing:
 *   1. Header with route title, massif, BRA/Forecast date, Munter reduction hypothesis, and verdict badge.
 *   2. High-res composited map (IGN Plan IGN / Ortho / OSM Topo + NivoDiff risk overlay or IGN 5 m slopes)
 *      with crisp vector risk-colored route polyline, green "D" start pin, numbered critical passage pins,
 *      North arrow, scale bar, and color legend.
 *   3. KPI summary strip (Distance, D+, Altitudes, Max slope) & color-coded exposure breakdown pills.
 *   4. Vector color-coded elevation & risk profile chart with gridlines and passage markers.
 *   5. Critical passages table (#1..#5) + Crux & BRA summary + safety disclaimer footer.
 *
 * Zero Chromium/headless-browser dependency: uses only Node built-in `zlib`, `pngjs`, and `jpeg-js`.
 */

const zlib = require("zlib");
const { PNG } = require("pngjs");
const jpeg = require("jpeg-js");

const PAGE_W = 595.28; // A4 portrait width in pt
const PAGE_H = 841.89; // A4 portrait height in pt

const RISK_CODE_META = {
  N: { label: "Hors neige", rgb: [148, 163, 184] },
  G: { label: "Acceptable", rgb: [34, 197, 94] },
  B: { label: "Coulee amont", rgb: [56, 189, 248] },
  O: { label: "Vigilance", rgb: [249, 115, 22] },
  R: { label: "Deconseille", rgb: [239, 68, 68] },
  P: { label: "Critique", rgb: [147, 51, 234] },
};

const RISK_LEVEL_META = {
  safe: { badge: "Acceptable", rgb: [22, 163, 74] },
  snowfree: { badge: "Hors neige", rgb: [100, 116, 139] },
  runout: { badge: "Coulée amont", rgb: [2, 132, 199] },
  caution: { badge: "Vigilance", rgb: [234, 88, 12] },
  danger: { badge: "Déconseillé", rgb: [220, 38, 38] },
  critical: { badge: "Critique", rgb: [147, 51, 234] },
};

const GROUP_LABELS = {
  small_spaced: "<= 4 espacés (FR x3)",
  small_unspaced: "<= 4 serrés (FR x2)",
  large_spaced: ">= 5 espacés (FR x2)",
  large_unspaced: ">= 5 serrés / neutre (FR x1)",
};

// --- Web Mercator helpers ---
function lonToWorldX(lon, z) {
  return ((lon + 180) / 360) * 256 * (1 << z);
}
function latToWorldY(lat, z) {
  const rad = (Math.max(-85.0511, Math.min(85.0511, lat)) * Math.PI) / 180;
  return ((1 - Math.log(Math.tan(rad) + 1 / Math.cos(rad)) / Math.PI) / 2) * 256 * (1 << z);
}

// --- WinAnsi (CP1252) encoder for PDF built-in Helvetica / Helvetica-Bold ---
const CP1252_MAP = {
  0x20ac: 0x80, // €
  0x201a: 0x82, // ‚
  0x0192: 0x83, // ƒ
  0x201e: 0x84, // „
  0x2026: 0x85, // …
  0x2020: 0x86, // †
  0x2021: 0x87, // ‡
  0x02c6: 0x88, // ˆ
  0x2030: 0x89, // ‰
  0x0160: 0x8a, // Š
  0x2039: 0x8b, // ‹
  0x0152: 0x8c, // Œ
  0x017d: 0x8e, // Ž
  0x2018: 0x91, // ‘
  0x2019: 0x92, // ’
  0x201c: 0x93, // “
  0x201d: 0x94, // ”
  0x2022: 0x95, // •
  0x2013: 0x96, // –
  0x2014: 0x97, // —
  0x02dc: 0x98, // ˜
  0x2122: 0x99, // ™
  0x0161: 0x9a, // š
  0x203a: 0x9b, // ›
  0x0153: 0x9c, // œ
  0x017e: 0x9e, // ž
  0x0178: 0x9f, // Ÿ
};

function normalizePdfText(str) {
  return String(str ?? "")
    .replace(/[\u00a0\u202f\u2009]/g, " ")
    .replace(/≤/g, "<=")
    .replace(/≥/g, ">=")
    .replace(/→/g, "->")
    .replace(/≈/g, "~")
    .replace(/−/g, "-")
    .replace(/×/g, "x")
    .replace(/⇄/g, "<->");
}

function pdfStr(str) {
  const s = normalizePdfText(str);
  const bytes = [];
  for (let i = 0; i < s.length; i++) {
    const code = s.charCodeAt(i);
    let b;
    if (code >= 0x20 && code <= 0x7e) {
      b = code;
    } else if (code >= 0xa0 && code <= 0xff) {
      b = code;
    } else if (CP1252_MAP[code] !== undefined) {
      b = CP1252_MAP[code];
    } else {
      b = 0x20;
    }
    if (b === 0x28 || b === 0x29 || b === 0x5c) {
      bytes.push(0x5c, b);
    } else if (b < 0x20 || b > 0x7e) {
      const oct = b.toString(8).padStart(3, "0");
      bytes.push(0x5c, oct.charCodeAt(0), oct.charCodeAt(1), oct.charCodeAt(2));
    } else {
      bytes.push(b);
    }
  }
  return "(" + Buffer.from(bytes).toString("latin1") + ")";
}

// Approximate Helvetica average glyph width factor for clean truncation & wrapping
function approxTextWidthPt(str, fontSize, bold = false) {
  const s = normalizePdfText(str);
  let units = 0;
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if ("ilI1.,:;!'| ".includes(c)) units += 0.28;
    else if ("fjrt()-/".includes(c)) units += 0.35;
    else if ("mwMW%@#".includes(c)) units += 0.82;
    else if (c >= "A" && c <= "Z") units += 0.68;
    else units += 0.54;
  }
  return units * fontSize * (bold ? 1.05 : 1.0);
}

function truncateText(str, maxWidthPt, fontSize, bold = false) {
  const s = normalizePdfText(str).trim();
  if (approxTextWidthPt(s, fontSize, bold) <= maxWidthPt) return s;
  let out = s;
  while (out.length > 3 && approxTextWidthPt(out + "...", fontSize, bold) > maxWidthPt) {
    out = out.slice(0, -1);
  }
  return out.trimEnd() + "...";
}

function wrapText(str, maxWidthPt, fontSize, maxLines = 3, bold = false) {
  const words = normalizePdfText(str).trim().split(/\s+/).filter(Boolean);
  if (!words.length) return [];
  const lines = [];
  let cur = words[0];
  for (let i = 1; i < words.length; i++) {
    const cand = cur + " " + words[i];
    if (approxTextWidthPt(cand, fontSize, bold) <= maxWidthPt) {
      cur = cand;
    } else {
      lines.push(cur);
      cur = words[i];
      if (lines.length === maxLines - 1) {
        const rest = [cur].concat(words.slice(i + 1)).join(" ");
        lines.push(truncateText(rest, maxWidthPt, fontSize, bold));
        return lines;
      }
    }
  }
  lines.push(cur);
  return lines.slice(0, maxLines);
}

function fmtNumFr(n) {
  return Math.round(Number(n) || 0)
    .toString()
    .replace(/\B(?=(\d{3})+(?!\d))/g, " ");
}
function fmtKmFr(km) {
  return Number(km || 0).toFixed(1).replace(".", ",");
}
function fmtDistM(m) {
  const v = Math.round(Number(m) || 0);
  if (v >= 1000) return `${(v / 1000).toFixed(1).replace(".", ",")} km`;
  return `${v} m`;
}

// --- Tile fetching & compositing ---
function getBasemapTileUrl(basemap, z, x, y) {
  if (basemap === "ortho") {
    return `https://data.geopf.fr/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&LAYER=ORTHOIMAGERY.ORTHOPHOTOS&STYLE=normal&FORMAT=image/jpeg&TILEMATRIXSET=PM&TILEMATRIX=${z}&TILEROW=${y}&TILECOL=${x}`;
  }
  if (basemap === "otm") {
    const sub = ["a", "b", "c"][(x + y) % 3];
    return `https://${sub}.tile.opentopomap.org/${z}/${x}/${y}.png`;
  }
  return `https://data.geopf.fr/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&LAYER=GEOGRAPHICALGRIDSYSTEMS.PLANIGNV2&STYLE=normal&FORMAT=image/png&TILEMATRIXSET=PM&TILEMATRIX=${z}&TILEROW=${y}&TILECOL=${x}`;
}

function getIgnSlopesTileUrl(z, x, y) {
  return `https://data.geopf.fr/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&LAYER=GEOGRAPHICALGRIDSYSTEMS.SLOPES.MOUNTAIN&STYLE=normal&FORMAT=image/png&TILEMATRIXSET=PM&TILEMATRIX=${z}&TILEROW=${y}&TILECOL=${x}`;
}

async function fetchImageTileRgba(url, fetchFn = globalThis.fetch, timeoutMs = 4500) {
  const ac = new AbortController();
  const timer = setTimeout(() => ac.abort(), timeoutMs);
  if (timer.unref) timer.unref();
  try {
    const res = await fetchFn(url, {
      headers: { "User-Agent": "NivoDiff-PDF/1.0 (+https://nivodiff.cloud.run)" },
      signal: ac.signal,
    });
    if (!res || !res.ok) return null;
    const buf = Buffer.from(await res.arrayBuffer());
    if (buf.length < 16) return null;
    // PNG magic
    if (buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47) {
      const parsed = PNG.sync.read(buf);
      return { width: parsed.width, height: parsed.height, data: parsed.data };
    }
    // JPEG magic
    if (buf[0] === 0xff && buf[1] === 0xd8) {
      const decoded = jpeg.decode(buf, { useTArray: true, formatAsRGBA: true });
      return { width: decoded.width, height: decoded.height, data: decoded.data };
    }
    return null;
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

function decodePngBufferRgba(buf) {
  if (!buf || buf.length < 16) return null;
  try {
    const parsed = PNG.sync.read(buf);
    return { width: parsed.width, height: parsed.height, data: parsed.data };
  } catch {
    return null;
  }
}

function chooseMapViewport(pts, outW, outH) {
  let minLat = Infinity, maxLat = -Infinity, minLon = Infinity, maxLon = -Infinity;
  for (const p of pts) {
    if (p[0] < minLat) minLat = p[0];
    if (p[0] > maxLat) maxLat = p[0];
    if (p[1] < minLon) minLon = p[1];
    if (p[1] > maxLon) maxLon = p[1];
  }
  const padLat = Math.max(0.0025, (maxLat - minLat) * 0.22);
  const padLon = Math.max(0.0035, (maxLon - minLon) * 0.22);
  const bMinLat = minLat - padLat;
  const bMaxLat = maxLat + padLat;
  const bMinLon = minLon - padLon;
  const bMaxLon = maxLon + padLon;

  let chosenZ = 14;
  for (let z = 15; z >= 9; z--) {
    const dx = lonToWorldX(bMaxLon, z) - lonToWorldX(bMinLon, z);
    const dy = latToWorldY(bMinLat, z) - latToWorldY(bMaxLat, z);
    if (dx <= outW * 0.9 && dy <= outH * 0.9) {
      chosenZ = z;
      break;
    }
    chosenZ = z;
  }
  const cLat = (minLat + maxLat) * 0.5;
  const cLon = (minLon + maxLon) * 0.5;
  const centerX = lonToWorldX(cLon, chosenZ);
  const centerY = latToWorldY(cLat, chosenZ);
  const originX = centerX - outW / 2;
  const originY = centerY - outH / 2;
  return { z: chosenZ, originX, originY, centerLat: cLat, outW, outH };
}

async function compositeMapRgb({
  pts,
  outW = 1086,
  outH = 630,
  basemap = "ign",
  overlay = "risk",
  opacity = 0.68,
  renderOverlayTile = null,
  fetchFn = globalThis.fetch,
}) {
  const vp = chooseMapViewport(pts, outW, outH);
  const { z, originX, originY } = vp;
  const maxTile = (1 << z) - 1;
  const txMin = Math.max(0, Math.floor(originX / 256));
  const txMax = Math.min(maxTile, Math.floor((originX + outW - 1) / 256));
  const tyMin = Math.max(0, Math.floor(originY / 256));
  const tyMax = Math.min(maxTile, Math.floor((originY + outH - 1) / 256));

  const rgb = Buffer.alloc(outW * outH * 3);
  // Light alpine topo canvas fallback background (#e2e8f0)
  for (let i = 0; i < outW * outH; i++) {
    rgb[i * 3] = 226;
    rgb[i * 3 + 1] = 232;
    rgb[i * 3 + 2] = 240;
  }

  const jobs = [];
  for (let ty = tyMin; ty <= tyMax; ty++) {
    for (let tx = txMin; tx <= txMax; tx++) {
      jobs.push({ tx, ty });
    }
  }

  const clampedOpacity = Math.max(0.1, Math.min(1.0, Number(opacity) || 0.68));

  const tileResults = await Promise.all(
    jobs.map(async ({ tx, ty }) => {
      const baseUrl = getBasemapTileUrl(basemap, z, tx, ty);
      const basePromise = fetchImageTileRgba(baseUrl, fetchFn, 4500).then(async (img) => {
        if (img || basemap === "ign") return img;
        return fetchImageTileRgba(getBasemapTileUrl("ign", z, tx, ty), fetchFn, 3500);
      });

      let ovPromise = Promise.resolve(null);
      if (overlay === "slopes") {
        ovPromise = fetchImageTileRgba(getIgnSlopesTileUrl(z, tx, ty), fetchFn, 4500);
      } else if (typeof renderOverlayTile === "function") {
        ovPromise = Promise.resolve()
          .then(() => renderOverlayTile(z, tx, ty))
          .then((buf) => decodePngBufferRgba(buf))
          .catch(() => null);
      }

      const [baseImg, ovImg] = await Promise.all([basePromise, ovPromise]);
      return { tx, ty, baseImg, ovImg };
    })
  );

  for (const { tx, ty, baseImg, ovImg } of tileResults) {
    const destX0 = Math.round(tx * 256 - originX);
    const destY0 = Math.round(ty * 256 - originY);
    const xStart = Math.max(0, -destX0);
    const yStart = Math.max(0, -destY0);
    const xEnd = Math.min(256, outW - destX0);
    const yEnd = Math.min(256, outH - destY0);

    if (baseImg && baseImg.width === 256 && baseImg.height === 256) {
      const bd = baseImg.data;
      for (let py = yStart; py < yEnd; py++) {
        const dy = destY0 + py;
        for (let px = xStart; px < xEnd; px++) {
          const dx = destX0 + px;
          const si = (py * 256 + px) * 4;
          const di = (dy * outW + dx) * 3;
          const a = bd[si + 3] / 255;
          if (a >= 0.995) {
            rgb[di] = bd[si];
            rgb[di + 1] = bd[si + 1];
            rgb[di + 2] = bd[si + 2];
          } else if (a > 0) {
            rgb[di] = Math.round(bd[si] * a + rgb[di] * (1 - a));
            rgb[di + 1] = Math.round(bd[si + 1] * a + rgb[di + 1] * (1 - a));
            rgb[di + 2] = Math.round(bd[si + 2] * a + rgb[di + 2] * (1 - a));
          }
        }
      }
    }

    if (ovImg && ovImg.width === 256 && ovImg.height === 256) {
      const od = ovImg.data;
      for (let py = yStart; py < yEnd; py++) {
        const dy = destY0 + py;
        for (let px = xStart; px < xEnd; px++) {
          const dx = destX0 + px;
          const si = (py * 256 + px) * 4;
          const a = (od[si + 3] / 255) * clampedOpacity;
          if (a <= 0.004) continue;
          const di = (dy * outW + dx) * 3;
          const inv = 1 - a;
          rgb[di] = Math.round(od[si] * a + rgb[di] * inv);
          rgb[di + 1] = Math.round(od[si + 1] * a + rgb[di + 1] * inv);
          rgb[di + 2] = Math.round(od[si + 2] * a + rgb[di + 2] * inv);
        }
      }
    }
  }

  return { rgb, width: outW, height: outH, viewport: vp };
}

// --- Lightweight Vector PDF 1.4 Writer ---
function rgbCmd(rgb, stroke = false) {
  const r = (rgb[0] / 255).toFixed(3);
  const g = (rgb[1] / 255).toFixed(3);
  const b = (rgb[2] / 255).toFixed(3);
  return `${r} ${g} ${b} ${stroke ? "RG" : "rg"}`;
}

function pdfY(topY) {
  return (PAGE_H - topY).toFixed(2);
}

function roundedRectPath(x, topY, w, h, r) {
  const y0 = PAGE_H - topY - h;
  const y1 = PAGE_H - topY;
  const k = r * 0.55228;
  return [
    `${(x + r).toFixed(2)} ${y0.toFixed(2)} m`,
    `${(x + w - r).toFixed(2)} ${y0.toFixed(2)} l`,
    `${(x + w - r + k).toFixed(2)} ${y0.toFixed(2)} ${(x + w).toFixed(2)} ${(y0 + r - k).toFixed(2)} ${(x + w).toFixed(2)} ${(y0 + r).toFixed(2)} c`,
    `${(x + w).toFixed(2)} ${(y1 - r).toFixed(2)} l`,
    `${(x + w).toFixed(2)} ${(y1 - r + k).toFixed(2)} ${(x + w - r + k).toFixed(2)} ${y1.toFixed(2)} ${(x + w - r).toFixed(2)} ${y1.toFixed(2)} c`,
    `${(x + r).toFixed(2)} ${y1.toFixed(2)} l`,
    `${(x + r - k).toFixed(2)} ${y1.toFixed(2)} ${x.toFixed(2)} ${(y1 - r + k).toFixed(2)} ${x.toFixed(2)} ${(y1 - r).toFixed(2)} c`,
    `${x.toFixed(2)} ${(y0 + r).toFixed(2)} l`,
    `${x.toFixed(2)} ${(y0 + r - k).toFixed(2)} ${(x + r - k).toFixed(2)} ${y0.toFixed(2)} ${(x + r).toFixed(2)} ${y0.toFixed(2)} c`,
    `h`,
  ].join("\n");
}

function circlePath(cx, topY, r) {
  const cy = PAGE_H - topY;
  const k = r * 0.55228;
  return [
    `${(cx + r).toFixed(2)} ${cy.toFixed(2)} m`,
    `${(cx + r).toFixed(2)} ${(cy + k).toFixed(2)} ${(cx + k).toFixed(2)} ${(cy + r).toFixed(2)} ${cx.toFixed(2)} ${(cy + r).toFixed(2)} c`,
    `${(cx - k).toFixed(2)} ${(cy + r).toFixed(2)} ${(cx - r).toFixed(2)} ${(cy + k).toFixed(2)} ${(cx - r).toFixed(2)} ${cy.toFixed(2)} c`,
    `${(cx - r).toFixed(2)} ${(cy - k).toFixed(2)} ${(cx - k).toFixed(2)} ${(cy - r).toFixed(2)} ${cx.toFixed(2)} ${(cy - r).toFixed(2)} c`,
    `${(cx + k).toFixed(2)} ${(cy - r).toFixed(2)} ${(cx + r).toFixed(2)} ${(cy - k).toFixed(2)} ${(cx + r).toFixed(2)} ${cy.toFixed(2)} c`,
    `h`,
  ].join("\n");
}

function drawText(ops, text, x, topBaselineY, size, rgb, bold = false) {
  ops.push(`BT ${bold ? "/F2" : "/F1"} ${size.toFixed(1)} Tf ${rgbCmd(rgb)} 1 0 0 1 ${x.toFixed(2)} ${pdfY(topBaselineY)} Tm ${pdfStr(text)} Tj ET`);
}

function drawTextRight(ops, text, rightX, topBaselineY, size, rgb, bold = false) {
  const w = approxTextWidthPt(text, size, bold);
  drawText(ops, text, rightX - w, topBaselineY, size, rgb, bold);
}

function drawTextCenter(ops, text, centerX, topBaselineY, size, rgb, bold = false) {
  const w = approxTextWidthPt(text, size, bold);
  drawText(ops, text, centerX - w / 2, topBaselineY, size, rgb, bold);
}

function formatShortDateFr(ymd) {
  if (!ymd || !/^\d{4}-\d{2}-\d{2}/.test(ymd)) return "";
  const [y, m, d] = ymd.slice(0, 10).split("-");
  const months = ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."];
  return `${Number(d)} ${months[Number(m) - 1] || m} ${y}`;
}

function buildPdfBytes(contentStreamBuf, imageRgbBuf, imgW, imgH) {
  const compressedStream = zlib.deflateSync(contentStreamBuf);
  // Encode raster map as crisp quality-90 JPEG (cuts PDF from ~1.2 MB to ~260 KB while keeping all vectors lossless)
  const rgba = Buffer.allocUnsafe(imgW * imgH * 4);
  for (let i = 0, j = 0; i < imgW * imgH * 3; i += 3, j += 4) {
    rgba[j] = imageRgbBuf[i];
    rgba[j + 1] = imageRgbBuf[i + 1];
    rgba[j + 2] = imageRgbBuf[i + 2];
    rgba[j + 3] = 255;
  }
  const jpgBuf = jpeg.encode({ data: rgba, width: imgW, height: imgH }, 90).data;

  const objects = [];
  const addObj = (body) => {
    objects.push(body);
    return objects.length; // 1-indexed PDF object number
  };

  // 1: Catalog, 2: Pages, 3: Page, 4: Font F1, 5: Font F2, 6: Image Im1, 7: Content stream, 8/9: ExtGState (alpha)
  addObj(Buffer.from("<< /Type /Catalog /Pages 2 0 R >>", "ascii"));
  addObj(Buffer.from("<< /Type /Pages /Kids [3 0 R] /Count 1 >>", "ascii"));
  addObj(
    Buffer.from(
      `<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ${PAGE_W.toFixed(2)} ${PAGE_H.toFixed(2)}] ` +
        `/Resources << /Font << /F1 4 0 R /F2 5 0 R >> /XObject << /Im1 6 0 R >> /ExtGState << /GSa 8 0 R /GSn 9 0 R >> >> ` +
        `/Contents 7 0 R >>`,
      "ascii"
    )
  );
  addObj(Buffer.from("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>", "ascii"));
  addObj(Buffer.from("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>", "ascii"));
  addObj(
    Buffer.concat([
      Buffer.from(
        `<< /Type /XObject /Subtype /Image /Width ${imgW} /Height ${imgH} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${jpgBuf.length} >>\nstream\n`,
        "ascii"
      ),
      jpgBuf,
      Buffer.from("\nendstream", "ascii"),
    ])
  );
  addObj(
    Buffer.concat([
      Buffer.from(`<< /Filter /FlateDecode /Length ${compressedStream.length} >>\nstream\n`, "ascii"),
      compressedStream,
      Buffer.from("\nendstream", "ascii"),
    ])
  );
  addObj(Buffer.from("<< /Type /ExtGState /ca 0.30 /CA 1.0 >>", "ascii"));
  addObj(Buffer.from("<< /Type /ExtGState /ca 1.0 /CA 1.0 >>", "ascii"));

  const chunks = [Buffer.from("%PDF-1.4\n%\xFF\xFF\xFF\xFF\n", "latin1")];
  let offset = chunks[0].length;
  const offsets = [0];

  for (let i = 0; i < objects.length; i++) {
    offsets.push(offset);
    const head = Buffer.from(`${i + 1} 0 obj\n`, "ascii");
    const tail = Buffer.from("\nendobj\n", "ascii");
    chunks.push(head, objects[i], tail);
    offset += head.length + objects[i].length + tail.length;
  }

  const xrefOffset = offset;
  let xref = `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`;
  for (let i = 1; i <= objects.length; i++) {
    xref += `${String(offsets[i]).padStart(10, "0")} 00000 n \n`;
  }
  const trailer = `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xrefOffset}\n%%EOF\n`;
  chunks.push(Buffer.from(xref + trailer, "ascii"));
  return Buffer.concat(chunks);
}

/**
 * Generates a complete A4 PDF Buffer for an analyzed route.
 */
async function generateRoutePdf({
  routeData,
  points,
  traceName = "",
  scen = "live",
  group = "large_unspaced",
  tracked = false,
  showRunout = true,
  overlay = "risk",
  basemap = "ign",
  opacity = 0.68,
  braDate = "",
  forecastDate = "",
  renderOverlayTile = null,
  fetchFn = globalThis.fetch,
}) {
  const M = 26; // page margin
  const CW = PAGE_W - M * 2; // 543.28 pt
  const mapTop = 84;
  const mapW = CW;
  const mapH = 304;
  const imgW = 1086;
  const imgH = 608;

  // 1) Composite map image (basemap + active overlay)
  const mapRes = await compositeMapRgb({
    pts: points,
    outW: imgW,
    outH: imgH,
    basemap,
    overlay,
    opacity,
    renderOverlayTile,
    fetchFn,
  });

  const vp = mapRes.viewport;
  const scaleX = mapW / imgW;
  const scaleY = mapH / imgH;
  const latLonToPdf = (lat, lon) => {
    const px = lonToWorldX(lon, vp.z) - vp.originX;
    const py = latToWorldY(lat, vp.z) - vp.originY;
    return [M + px * scaleX, mapTop + py * scaleY];
  };

  const ops = [];
  const verdict = RISK_LEVEL_META[routeData.maxLevel] || RISK_LEVEL_META.safe;
  const titleTxt = (traceName && traceName.trim()) || "Trace personnalisée";
  const massifName = routeData.crux?.massif || "Massifs français";
  const condStr =
    (GROUP_LABELS[group] || GROUP_LABELS.large_unspaced) + (tracked ? " + très tracé" : "");
  const scenTxt =
    scen === "fcst"
      ? `Prévision ${formatShortDateFr(forecastDate) || "J+1"}`
      : `BRA ${formatShortDateFr(braDate) || "du jour"}`;
  const genStamp = new Intl.DateTimeFormat("fr-FR", {
    timeZone: "Europe/Paris",
    day: "2-digit",
    month: "2-digit",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  }).format(new Date());

  // --- PAGE BACKGROUND (crisp white) ---
  ops.push(`${rgbCmd([255, 255, 255])} 0 0 ${PAGE_W.toFixed(2)} ${PAGE_H.toFixed(2)} re f`);

  // --- 1) HEADER BANNER ---
  const hdrH = 48;
  ops.push(`${rgbCmd([15, 23, 42])} ${roundedRectPath(M, 26, CW, hdrH, 8)} f`);
  drawText(ops, "NIVODIFF", M + 12, 41, 8, [96, 165, 250], true);
  drawText(
    ops,
    truncateText(titleTxt, CW - 140, 13.5, true),
    M + 12,
    56.5,
    13.5,
    [248, 250, 252],
    true
  );
  drawText(
    ops,
    truncateText(`${massifName}  ·  ${scenTxt}  ·  Munter : ${condStr}`, CW - 140, 8.2, false),
    M + 12,
    68,
    8.2,
    [148, 163, 184],
    false
  );

  // Verdict badge pill on right of header
  const badgeW = Math.max(76, approxTextWidthPt(verdict.badge, 9.5, true) + 22);
  const badgeX = M + CW - badgeW - 12;
  ops.push(`${rgbCmd(verdict.rgb)} ${roundedRectPath(badgeX, 34, badgeW, 19, 9.5)} f`);
  drawTextCenter(ops, verdict.badge, badgeX + badgeW / 2, 46.8, 9.5, [255, 255, 255], true);
  drawTextRight(ops, `Édité le ${genStamp}`, M + CW - 12, 68, 7.2, [148, 163, 184], false);

  // --- 2) COMPOSITED MAP + VECTOR ROUTE OVERLAY ---
  ops.push("q");
  ops.push(`${roundedRectPath(M, mapTop, mapW, mapH, 6)} W n`);
  ops.push(
    `q ${mapW.toFixed(2)} 0 0 ${mapH.toFixed(2)} ${M.toFixed(2)} ${(PAGE_H - mapTop - mapH).toFixed(2)} cm /Im1 Do Q`
  );

  const profile = Array.isArray(routeData.profile) ? routeData.profile : [];
  if (profile.length >= 2) {
    // Dark casing underneath colored risk route
    ops.push(`q 1 J 1 j 3.2 w ${rgbCmd([2, 6, 23], true)}`);
    const [sx0, sy0] = latLonToPdf(profile[0].la, profile[0].lo);
    ops.push(`${sx0.toFixed(2)} ${pdfY(sy0)} m`);
    for (let i = 1; i < profile.length; i++) {
      const [sx, sy] = latLonToPdf(profile[i].la, profile[i].lo);
      ops.push(`${sx.toFixed(2)} ${pdfY(sy)} l`);
    }
    ops.push("S Q");

    // Color-coded risk segments
    let runStart = 0;
    for (let i = 1; i <= profile.length; i++) {
      if (i === profile.length || profile[i].l !== profile[runStart].l) {
        const code = profile[runStart].l;
        const col = (RISK_CODE_META[code] || RISK_CODE_META.G).rgb;
        const fromIdx = Math.max(0, runStart - 1);
        ops.push(`q 1 J 1 j 1.9 w ${code === "B" ? "[4 3] 0 d " : ""}${rgbCmd(col, true)}`);
        const [x0, y0] = latLonToPdf(profile[fromIdx].la, profile[fromIdx].lo);
        ops.push(`${x0.toFixed(2)} ${pdfY(y0)} m`);
        for (let k = fromIdx + 1; k < i; k++) {
          const [xk, yk] = latLonToPdf(profile[k].la, profile[k].lo);
          ops.push(`${xk.toFixed(2)} ${pdfY(yk)} l`);
        }
        ops.push("S Q");
        runStart = i;
      }
    }
  }

  // Small clicked waypoint dots for manual traces (not cluttered GPX)
  if (!traceName && Array.isArray(points) && points.length > 1 && points.length <= 45) {
    for (let i = 1; i < points.length; i++) {
      const [wx, wy] = latLonToPdf(points[i][0], points[i][1]);
      ops.push(`q 1.1 w ${rgbCmd([255, 255, 255])} ${rgbCmd([29, 78, 216], true)} ${circlePath(wx, wy, 2.7)} B Q`);
    }
  }

  // Numbered critical passage pins (#1..#5)
  const passages = Array.isArray(routeData.passages) ? routeData.passages : [];
  for (let i = passages.length - 1; i >= 0; i--) {
    const p = passages[i];
    const [px, py] = latLonToPdf(p.lat, p.lon);
    const col = (RISK_LEVEL_META[p.level] || RISK_LEVEL_META.caution).rgb;
    ops.push(`q 1.3 w ${rgbCmd(col)} ${rgbCmd([255, 255, 255], true)} ${circlePath(px, py, 6.5)} B Q`);
    drawTextCenter(ops, String(p.num), px, py + 2.7, 7.6, [255, 255, 255], true);
  }

  // Green "D" start pin on first point
  if (points.length >= 1) {
    const [dx0, dy0] = latLonToPdf(points[0][0], points[0][1]);
    ops.push(`q 1.5 w ${rgbCmd([22, 163, 74])} ${rgbCmd([255, 255, 255], true)} ${circlePath(dx0, dy0, 7.5)} B Q`);
    drawTextCenter(ops, "D", dx0, dy0 + 2.9, 8.2, [255, 255, 255], true);
  }

  // North arrow badge (top-right inside map)
  const nx = M + mapW - 18;
  const ny = mapTop + 18;
  ops.push(`q 0.8 w ${rgbCmd([15, 23, 42])} ${rgbCmd([255, 255, 255], true)} ${circlePath(nx, ny, 9.5)} B Q`);
  drawTextCenter(ops, "N", nx, ny + 3.0, 8.5, [255, 255, 255], true);

  // Scale bar (bottom-left inside map)
  const mPerPx = (156543.03392 * Math.cos((vp.centerLat * Math.PI) / 180)) / (1 << vp.z);
  const mPerPt = mPerPx / scaleX;
  const niceMeters = [100, 200, 250, 500, 1000, 2000, 5000, 10000];
  let scaleM = 500;
  for (const cand of niceMeters) {
    const ptLen = cand / mPerPt;
    if (ptLen >= 42 && ptLen <= 110) {
      scaleM = cand;
      break;
    }
  }
  const scalePt = Math.max(36, Math.min(120, scaleM / mPerPt));
  const sbX = M + 10;
  const sbY = mapTop + mapH - 18;
  ops.push(`${rgbCmd([15, 23, 42])} ${roundedRectPath(sbX - 5, sbY - 5, scalePt + 10, 16, 4)} f`);
  ops.push(`q 1.4 w ${rgbCmd([248, 250, 252], true)} ${sbX.toFixed(2)} ${pdfY(sbY + 6.5)} m ${(sbX + scalePt).toFixed(2)} ${pdfY(sbY + 6.5)} l S Q`);
  drawTextCenter(ops, scaleM >= 1000 ? `${scaleM / 1000} km` : `${scaleM} m`, sbX + scalePt / 2, sbY + 3.2, 7, [248, 250, 252], true);

  // Attribution pill (bottom-right inside map)
  const attrTxt = basemap === "otm" ? "OpenTopoMap · NivoDiff" : "IGN Geoplateforme · NivoDiff";
  const attrW = approxTextWidthPt(attrTxt, 6.8, false) + 10;
  ops.push(`${rgbCmd([15, 23, 42])} ${roundedRectPath(M + mapW - attrW - 6, mapTop + mapH - 16, attrW, 12, 3)} f`);
  drawText(ops, attrTxt, M + mapW - attrW - 1, mapTop + mapH - 7.5, 6.8, [203, 213, 225], false);

  ops.push("Q"); // end map clip
  // Crisp outer border around map
  ops.push(`q 0.8 w ${rgbCmd([203, 213, 225], true)} ${roundedRectPath(M, mapTop, mapW, mapH, 6)} S Q`);

  // --- 2b) LEGEND BAR RIGHT BELOW MAP ---
  const legY = mapTop + mapH + 6;
  ops.push(`${rgbCmd([248, 250, 252])} ${rgbCmd([226, 232, 240], true)} 0.6 w ${roundedRectPath(M, legY, CW, 17, 4)} B`);
  let lx = M + 8;
  const legendItems =
    overlay === "slopes"
      ? [
          { rgb: [250, 204, 21], label: "30-35°" },
          { rgb: [251, 146, 60], label: "35-40°" },
          { rgb: [239, 68, 68], label: "40-45°" },
          { rgb: [168, 85, 247], label: "> 45°" },
        ]
      : [
          { rgb: [34, 197, 94], label: "<= 1,0 Acceptable" },
          { rgb: [249, 115, 22], label: "1,0-1,5 Vigilance" },
          { rgb: [239, 68, 68], label: "1,5-2,5 Déconseillé" },
          { rgb: [147, 51, 234], label: "> 2,5 Critique" },
          ...(showRunout ? [{ rgb: [56, 189, 248], label: "Coulée amont" }] : []),
        ];
  drawText(ops, overlay === "slopes" ? "Pentes IGN 5 m :" : "Risque résiduel :", lx, legY + 11.2, 7.5, [71, 85, 105], true);
  lx += overlay === "slopes" ? 68 : 70;
  for (const it of legendItems) {
    ops.push(`${rgbCmd(it.rgb)} ${roundedRectPath(lx, legY + 5.2, 6.5, 6.5, 1.5)} f`);
    drawText(ops, it.label, lx + 9, legY + 11.2, 7.4, [30, 41, 59], false);
    lx += approxTextWidthPt(it.label, 7.4, false) + 20;
  }

  // --- 3) KPI SUMMARY STRIP + EXPOSURE PILLS ---
  let zMin = Infinity, zMax = -Infinity;
  for (const pt of profile) {
    if (pt.z < zMin) zMin = pt.z;
    if (pt.z > zMax) zMax = pt.z;
  }
  if (!Number.isFinite(zMin)) {
    zMin = routeData.crux?.z || 0;
    zMax = zMin;
  }

  const kpiTop = legY + 23;
  const kpiGap = 8;
  const kpiW = (CW - kpiGap * 3) / 4;
  const kpiH = 36;
  const kpis = [
    { lbl: "Distance", val: `${fmtKmFr(routeData.distKm)} km` },
    { lbl: "Dénivelé D+", val: `+${fmtNumFr(routeData.dplusM)} m` },
    { lbl: "Altitudes", val: `${fmtNumFr(zMin)} -> ${fmtNumFr(zMax)} m` },
    { lbl: "Pente max (IGN ~8 m)", val: `${Math.round(routeData.maxSlope || 0)}°` },
  ];
  kpis.forEach((k, idx) => {
    const kx = M + idx * (kpiW + kpiGap);
    ops.push(`0.6 w ${rgbCmd([248, 250, 252])} ${rgbCmd([226, 232, 240], true)} ${roundedRectPath(kx, kpiTop, kpiW, kpiH, 6)} B`);
    drawText(ops, k.lbl, kx + 9, kpiTop + 12, 7.4, [100, 116, 139], false);
    drawText(ops, k.val, kx + 9, kpiTop + 27.5, 11.5, [15, 23, 42], true);
  });

  // Exposure breakdown pills
  const exp = routeData.exposure || {};
  const expTop = kpiTop + kpiH + 6;
  const expDefs = [
    { val: exp.criticalM, label: "critique", rgb: [147, 51, 234] },
    { val: exp.dangerM, label: "déconseillé", rgb: [239, 68, 68] },
    { val: exp.cautionM, label: "vigilance", rgb: [249, 115, 22] },
    { val: exp.runoutM, label: "coulée amont", rgb: [56, 189, 248] },
    { val: exp.safeM, label: "acceptable", rgb: [34, 197, 94] },
  ].filter((d) => d.val && d.val > 0);

  let ex = M;
  drawText(ops, "Exposition :", ex, expTop + 10.5, 7.8, [71, 85, 105], true);
  ex += 52;
  for (const cd of expDefs) {
    const txt = `${fmtDistM(cd.val)} ${cd.label}`;
    const pw = approxTextWidthPt(txt, 7.5, true) + 18;
    if (ex + pw > M + CW) break;
    ops.push(`0.6 w ${rgbCmd([248, 250, 252])} ${rgbCmd([203, 213, 225], true)} ${roundedRectPath(ex, expTop, pw, 15, 7.5)} B`);
    ops.push(`${rgbCmd(cd.rgb)} ${circlePath(ex + 7.5, expTop + 7.5, 3.0)} f`);
    drawText(ops, txt, ex + 13.5, expTop + 10.2, 7.5, [30, 41, 59], true);
    ex += pw + 6;
  }

  // --- 4) VECTOR COLOR-CODED ELEVATION & RISK PROFILE CHART ---
  const chartTop = expTop + 21;
  const chartH = 98;
  ops.push(`0.6 w ${rgbCmd([248, 250, 252])} ${rgbCmd([226, 232, 240], true)} ${roundedRectPath(M, chartTop, CW, chartH, 6)} B`);
  drawText(ops, "Profil altimétrique & risque le long de la trace", M + 10, chartTop + 13, 8.5, [15, 23, 42], true);
  drawTextRight(ops, `${fmtNumFr(zMin)} m — ${fmtNumFr(zMax)} m`, M + CW - 10, chartTop + 13, 7.8, [100, 116, 139], false);

  const pLeft = M + 36;
  const pRight = M + CW - 12;
  const pTop = chartTop + 21;
  const pBot = chartTop + chartH - 16;
  const pW = pRight - pLeft;
  const pH = pBot - pTop;

  if (profile.length >= 2) {
    const dMax = Math.max(profile[profile.length - 1].d, 0.01);
    const zPad = Math.max(25, (zMax - zMin) * 0.14);
    const yLo = zMin - zPad;
    const yHi = zMax + zPad;
    const xOf = (d) => pLeft + (d / dMax) * pW;
    const yOf = (z) => pBot - ((z - yLo) / Math.max(1, yHi - yLo)) * pH;

    // Subtle horizontal gridlines + altitude axis labels
    const zTicks = [zMin, Math.round((zMin + zMax) * 0.5), zMax];
    for (const zt of zTicks) {
      const gy = yOf(zt);
      ops.push(`q 0.4 w [2 2] 0 d ${rgbCmd([203, 213, 225], true)} ${pLeft.toFixed(2)} ${pdfY(gy)} m ${pRight.toFixed(2)} ${pdfY(gy)} l S Q`);
      drawTextRight(ops, `${fmtNumFr(zt)} m`, pLeft - 4, gy + 2.5, 6.8, [100, 116, 139], false);
    }

    // Translucent colored risk polygons under curve
    ops.push("q /GSa gs");
    for (let i = 0; i < profile.length - 1; i++) {
      const a = profile[i];
      const b = profile[i + 1];
      const col = (RISK_CODE_META[a.l] || RISK_CODE_META.G).rgb;
      const x1 = xOf(a.d).toFixed(2);
      const y1 = pdfY(yOf(a.z));
      const x2 = xOf(b.d).toFixed(2);
      const y2 = pdfY(yOf(b.z));
      const yb = pdfY(pBot);
      ops.push(`${rgbCmd(col)} ${x1} ${y1} m ${x2} ${y2} l ${x2} ${yb} l ${x1} ${yb} l h f`);
    }
    ops.push("/GSn gs Q");

    // Crisp colored top stroke
    for (let i = 0; i < profile.length - 1; i++) {
      const a = profile[i];
      const b = profile[i + 1];
      const col = (RISK_CODE_META[a.l] || RISK_CODE_META.G).rgb;
      ops.push(
        `q 1.6 w 1 J ${a.l === "B" ? "[3 2] 0 d " : ""}${rgbCmd(col, true)} ` +
          `${xOf(a.d).toFixed(2)} ${pdfY(yOf(a.z))} m ${xOf(b.d).toFixed(2)} ${pdfY(yOf(b.z))} l S Q`
      );
    }

    // Plot numbered passage dots on the elevation profile
    for (const p of passages) {
      const px = xOf(Math.max(0, Math.min(dMax, Number(p.peakKm) || 0)));
      const py = yOf(Number(p.z) || zMin);
      const col = (RISK_LEVEL_META[p.level] || RISK_LEVEL_META.caution).rgb;
      ops.push(`q 0.9 w ${rgbCmd(col)} ${rgbCmd([255, 255, 255], true)} ${circlePath(px, py, 5.2)} B Q`);
      drawTextCenter(ops, String(p.num), px, py + 2.2, 6.5, [255, 255, 255], true);
    }

    // Distance X-axis labels
    const nTicks = 5;
    for (let i = 0; i <= nTicks; i++) {
      const dk = (dMax * i) / nTicks;
      const tx = xOf(dk);
      drawTextCenter(ops, `${fmtKmFr(dk)} km`, tx, pBot + 10.5, 6.8, [100, 116, 139], false);
    }
  }

  // --- 5) PASSAGES EXPOSÉS + POINT CLÉ / CONTEXTE ---
  const secTop = chartTop + chartH + 10;
  const colGap = 10;
  const leftW = Math.round(CW * 0.58);
  const rightW = CW - leftW - colGap;
  const secH = Math.max(150, PAGE_H - M - 24 - secTop);

  // Left card: Critical Passages
  ops.push(`0.6 w ${rgbCmd([248, 250, 252])} ${rgbCmd([226, 232, 240], true)} ${roundedRectPath(M, secTop, leftW, secH, 6)} B`);
  drawText(ops, "Passages exposés repérés", M + 10, secTop + 14.5, 9, [15, 23, 42], true);
  if (passages.length === 0) {
    drawText(
      ops,
      "Aucun passage exposé (> 1,0 ou coulée amont) détecté",
      M + 10,
      secTop + 34,
      8.2,
      [22, 163, 74],
      true
    );
    drawText(
      ops,
      "pour les réglages Munter et le BRA sélectionnés.",
      M + 10,
      secTop + 46,
      8,
      [71, 85, 105],
      false
    );
  } else {
    let py = secTop + 23;
    const rowH = Math.min(28, (secH - 30) / Math.max(passages.length, 1));
    for (const p of passages) {
      const col = (RISK_LEVEL_META[p.level] || RISK_LEVEL_META.caution).rgb;
      ops.push(`${rgbCmd([255, 255, 255])} ${rgbCmd([226, 232, 240], true)} 0.5 w ${roundedRectPath(M + 8, py, leftW - 16, rowH - 3.5, 4)} B`);
      ops.push(`${rgbCmd(col)} ${circlePath(M + 18, py + (rowH - 3.5) / 2, 6.2)} f`);
      drawTextCenter(ops, String(p.num), M + 18, py + (rowH - 3.5) / 2 + 2.4, 7.4, [255, 255, 255], true);

      const kmLabel = p.roundTrip && Array.isArray(p.kmList) && p.kmList.length >= 2
        ? `A/R km ${fmtKmFr(p.kmList[0])} & ${fmtKmFr(p.kmList[p.kmList.length - 1])}`
        : `km ${fmtKmFr(p.peakKm)}`;
      const riskLabel =
        p.level === "runout"
          ? "Coulée amont"
          : `risque rés. ${Number(p.rrNivo).toFixed(2).replace(".", ",")}`;
      drawText(ops, kmLabel, M + 29, py + 10.5, 8.2, [15, 23, 42], true);
      drawTextRight(ops, riskLabel, M + leftW - 13, py + 10.5, 8.0, col, true);
      const subTxt = `${fmtNumFr(p.z)} m  ·  ${Math.round(p.slope)}° ${p.aspect8}  ·  ~${fmtDistM(p.lengthM)}  ·  D_loc ${Number(p.dLocal).toFixed(1).replace(".", ",")}`;
      drawText(ops, truncateText(subTxt, leftW - 44, 7.3, false), M + 29, py + 20, 7.3, [100, 116, 139], false);
      py += rowH;
    }
    if (typeof routeData.totalPassages === "number" && routeData.totalPassages > passages.length) {
      drawText(
        ops,
        `+ ${routeData.totalPassages - passages.length} autre(s) passage(s) moins marqué(s) sur la trace.`,
        M + 10,
        secTop + secH - 6,
        7.0,
        [100, 116, 139],
        false
      );
    }
  }

  // Right card: Crux & BRA / Munter Context
  const rx = M + leftW + colGap;
  ops.push(`0.6 w ${rgbCmd([248, 250, 252])} ${rgbCmd([226, 232, 240], true)} ${roundedRectPath(rx, secTop, rightW, secH, 6)} B`);
  drawText(ops, "Point clé (crux) & contexte", rx + 10, secTop + 14.5, 9, [15, 23, 42], true);

  const crux = routeData.crux || {};
  let cy = secTop + 28;
  const beraRiskStr =
    crux.bera_r1 && crux.bera_r2 && crux.bera_r1 !== crux.bera_r2
      ? (crux.bera_alt ? `BRA ${crux.bera_r1}/${crux.bera_r2} (${fmtNumFr(crux.bera_alt)} m)` : `BRA ${crux.bera_r1}/${crux.bera_r2}`)
      : (crux.bera_r1 ? `BRA ${crux.bera_r1}/5` : "");
  const aspList = Array.isArray(crux.bera_aspects) && crux.bera_aspects.length
    ? crux.bera_aspects.join(", ")
    : "";
  const infoRows = [
    ["Massif", `${crux.massif || "—"}${beraRiskStr ? ` · ${beraRiskStr}` : ""}`],
    ["Position", Number.isFinite(crux.lat) ? `${crux.lat.toFixed(5)}, ${crux.lon.toFixed(5)}` : "—"],
    ["Terrain", `${fmtNumFr(crux.z)} m · ${Math.round(crux.slope || 0)}° ${crux.aspect8 || ""}`],
    [
      "Risque",
      `Rés. ${Number(crux.rrNivo || 0).toFixed(2).replace(".", ",")} (Munter ${Number(crux.rrMunter || 0).toFixed(2).replace(".", ",")}) · D_loc ${Number(crux.dLocal || 0).toFixed(1).replace(".", ",")}`,
    ],
    ["Munter", condStr],
  ];
  if (Number.isFinite(crux.wind_speed_kmh)) {
    const dirTxt = crux.wind_dir_compass ? ` ${crux.wind_dir_compass}` : "";
    infoRows.push(["Vent / Sx", `${Math.round(crux.wind_speed_kmh)} km/h${dirTxt} · Sx ${crux.sx >= 0 ? "+" : ""}${crux.sx}°`]);
  }
  if (aspList) {
    infoRows.push(["Rose BRA", aspList]);
  }
  for (const [k, v] of infoRows) {
    drawText(ops, `${k} :`, rx + 10, cy, 7.5, [100, 116, 139], true);
    drawText(ops, truncateText(v, rightW - 64, 7.5, false), rx + 56, cy, 7.5, [15, 23, 42], false);
    cy += 12.2;
  }

  // Official BERA summary wrapped cleanly in remaining space
  const braParts = [];
  if (scen === "fcst" && crux.bera_comment_j2) braParts.push(crux.bera_comment_j2);
  if (crux.bera_titre) braParts.push(crux.bera_titre);
  if (crux.bera_accidentel) braParts.push(crux.bera_accidentel);
  if (!braParts.length && (crux.bera_comment || crux.bra_summary)) {
    braParts.push(crux.bera_comment || crux.bra_summary);
  }
  const braSummary = braParts.join(" — ").trim();
  if (braSummary && cy + 16 < secTop + secH) {
    ops.push(`0.5 w ${rgbCmd([226, 232, 240], true)} ${(rx + 10).toFixed(2)} ${pdfY(cy - 3)} m ${(rx + rightW - 10).toFixed(2)} ${pdfY(cy - 3)} l S`);
    cy += 7;
    const maxL = Math.max(2, Math.floor((secTop + secH - cy - 4) / 9.4));
    const lines = wrapText(braSummary, rightW - 20, 7.1, maxL, false);
    for (const ln of lines) {
      drawText(ops, ln, rx + 10, cy, 7.1, [71, 85, 105], false);
      cy += 9.4;
    }
  }

  // --- 6) FOOTER DISCLAIMER ---
  const footY = PAGE_H - 14;
  drawText(
    ops,
    "NivoDiff (open-source, plaques sèches) : ne remplace ni le BERA Météo-France complet ni l'observation terrain. Pentes IGN ~8 m, fond modèle 60 m.",
    M,
    footY,
    6.8,
    [100, 116, 139],
    false
  );
  drawTextRight(ops, "nivodiff.cloud.run", M + CW, footY, 7.0, [59, 130, 246], true);

  const streamBuf = Buffer.from(ops.join("\n"), "latin1");
  return buildPdfBytes(streamBuf, mapRes.rgb, imgW, imgH);
}

module.exports = {
  generateRoutePdf,
  compositeMapRgb,
  chooseMapViewport,
  pdfStr,
};
