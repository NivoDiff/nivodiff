"use strict";

const { parentPort, workerData } = require("worker_threads");
const { parseHrGrid, renderTilePng } = require("./tile_renderer");
const { hydrateWorkerPatch } = require("./ign_dem");

// Reconstruct lightweight region descriptors pointing directly into the parent's
// SharedArrayBuffers (zero bytes copied for the ~155 MB binary DEM/model grids).
const REGIONS = (workerData.regions || []).map((r) => ({
  key: r.key,
  ny: r.ny,
  nx: r.nx,
  stride: r.stride,
  latMin: r.latMin,
  latMax: r.latMax,
  lonMin: r.lonMin,
  lonMax: r.lonMax,
  rScale: r.rScale,
  cScale: r.cScale,
  rOff: r.rOff,
  cOff: r.cOff,
  buf: Buffer.from(r.sab),
  pD3Curve: r.pD3Curve,
  pD3MassifScale: r.pD3MassifScale,
  pLiveRefTable: r.pLiveRefTable,
  pFcstRefTable: r.pFcstRefTable || null,
  hr: r.hrSab ? parseHrGrid(Buffer.from(r.hrSab), r.hrNy, r.hrNx) : null,
  hrRScale: r.hrRScale,
  hrCScale: r.hrCScale,
  hrROff: r.hrROff,
  hrCOff: r.hrCOff,
  isVoellmyRunout: Boolean(r.isVoellmyRunout),
}));

let compiledVer = null;
let compiledMassifs = [];

parentPort.on("message", (msg) => {
  if (!msg) return;
  if (msg.type === "massifs") {
    compiledVer = msg.ver;
    compiledMassifs = msg.compiled;
    return;
  }
  if (msg.type === "grid_update" && Array.isArray(msg.regions)) {
    for (let i = 0; i < msg.regions.length && i < REGIONS.length; i++) {
      const upd = msg.regions[i];
      if (!upd || REGIONS[i].key !== upd.key) continue;
      REGIONS[i].pD3Curve = upd.pD3Curve;
      REGIONS[i].pD3MassifScale = upd.pD3MassifScale;
      REGIONS[i].pLiveRefTable = upd.pLiveRefTable;
      REGIONS[i].pFcstRefTable = upd.pFcstRefTable || null;
    }
    return;
  }
  if (msg.type === "render") {
    try {
      if (msg.compiled) {
        compiledVer = msg.ver;
        compiledMassifs = msg.compiled;
      }
      const activeRegions = msg.regionIndices.map((i) => REGIONS[i]);
      const ignPatch = msg.ignPatch ? hydrateWorkerPatch(msg.ignPatch) : null;
      const t0 = performance.now();
      const pngBuf = renderTilePng(
        msg.z,
        msg.x,
        msg.y,
        activeRegions,
        compiledMassifs,
        msg.isD3,
        msg.frGroup,
        msg.tracked,
        msg.showRunout,
        ignPatch
      );
      const renderMs = performance.now() - t0;
      // Copy into a dedicated transferable ArrayBuffer (tiny ~5-12 KB) for zero-copy return
      const ab = pngBuf.buffer.slice(pngBuf.byteOffset, pngBuf.byteOffset + pngBuf.byteLength);
      parentPort.postMessage({ id: msg.id, ver: compiledVer, ab, renderMs }, [ab]);
    } catch (err) {
      parentPort.postMessage({ id: msg.id, error: err && err.message ? err.message : String(err) });
    }
  }
});
