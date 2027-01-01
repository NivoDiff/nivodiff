"use strict";

/**
 * Zero-downtime live SNOWPACK dynamic grid patch updater.
 *
 * Fetches compact 5-channel planar gzip patches (`sx`, `p_live`, `p_d3`, `s_sk`, `ac`)
 * published twice daily by GitHub Actions to the rolling `live-grids` GitHub Release
 * (~7.6 MB total across all 36 French massifs), verifies exact grid dimensions and
 * SHA-256 checksums for every region BEFORE mutating memory, then applies the updated
 * bytes in-place into the existing SharedArrayBuffers with zero Cloud Run redeploy.
 */

const crypto = require("crypto");
const zlib = require("zlib");
const { promisify } = require("util");

const gunzipAsync = promisify(zlib.gunzip);

const DEFAULT_BASE_URL = "https://github.com/NivoDiff/nivodiff/releases/download/live-grids";
const ALLOWED_CHANNELS = new Set([4, 6, 7, 8, 9]);
const USER_AGENT = "nivodiff-france-webapp/1.0";

function sha256Hex(buf) {
  return crypto.createHash("sha256").update(buf).digest("hex");
}

/**
 * Scatter planar channel array `(C, N)` uint8 into interleaved `dstBuf` `(N, stride)` in-place.
 */
function applyPlanarChannelsInPlace(dstBuf, stride, channels, planarBuf) {
  const nCh = channels.length;
  if (nCh === 0) return;
  const nPix = (dstBuf.length / stride) | 0;
  if (planarBuf.length !== nPix * nCh) {
    throw new Error(`Planar buffer length mismatch: got ${planarBuf.length}, expected ${nPix * nCh}`);
  }
  for (let c = 0; c < nCh; c++) {
    const chOff = channels[c];
    const srcOff = c * nPix;
    for (let i = 0; i < nPix; i++) {
      dstBuf[i * stride + chOff] = planarBuf[srcOff + i];
    }
  }
}

function validateManifest(manifest, regions, currentMassifs) {
  if (!manifest || typeof manifest !== "object") {
    throw new Error("Manifest is not a JSON object");
  }
  if (manifest.schema_version !== 1) {
    throw new Error(`Unsupported manifest schema_version=${manifest.schema_version}`);
  }
  if (typeof manifest.patch_id !== "string" || !manifest.patch_id.trim()) {
    throw new Error("Manifest missing patch_id");
  }
  if (typeof manifest.snowpack_date !== "string" || manifest.snowpack_date.length < 10) {
    throw new Error(`Manifest invalid snowpack_date=${manifest.snowpack_date}`);
  }
  if (!Array.isArray(manifest.massifs) || manifest.massifs.length !== currentMassifs.length) {
    throw new Error(
      `Manifest massif count mismatch: ${Array.isArray(manifest.massifs) ? manifest.massifs.length : 0} != ${currentMassifs.length}`
    );
  }
  for (let i = 0; i < currentMassifs.length; i++) {
    if (!manifest.massifs[i] || manifest.massifs[i].key !== currentMassifs[i].key) {
      throw new Error(`Manifest massif key mismatch at index ${i}`);
    }
  }
  if (!Array.isArray(manifest.regions) || manifest.regions.length !== regions.length) {
    throw new Error(
      `Manifest region count mismatch: ${Array.isArray(manifest.regions) ? manifest.regions.length : 0} != ${regions.length}`
    );
  }
  const byKey = new Map(regions.map((r) => [r.key, r]));
  const seen = new Set();
  for (const rm of manifest.regions) {
    if (!rm || typeof rm.key !== "string" || seen.has(rm.key)) {
      throw new Error("Manifest contains invalid or duplicate region key");
    }
    seen.add(rm.key);
    const local = byKey.get(rm.key);
    if (!local) {
      throw new Error(`Manifest unknown region ${rm.key}`);
    }
    if (rm.ny !== local.ny || rm.nx !== local.nx || rm.stride !== local.stride) {
      throw new Error(
        `Region ${rm.key} shape mismatch: manifest ${rm.ny}x${rm.nx}x${rm.stride} != local ${local.ny}x${local.nx}x${local.stride}`
      );
    }
    if (!Array.isArray(rm.channels) || rm.channels.length === 0) {
      throw new Error(`Region ${rm.key} missing channels`);
    }
    for (const ch of rm.channels) {
      if (!Number.isInteger(ch) || !ALLOWED_CHANNELS.has(ch)) {
        throw new Error(`Region ${rm.key} disallowed dynamic channel offset ${ch}`);
      }
    }
    const expectedRaw = local.ny * local.nx * rm.channels.length;
    if (rm.raw_bytes !== expectedRaw) {
      throw new Error(`Region ${rm.key} raw_bytes=${rm.raw_bytes} != expected ${expectedRaw}`);
    }
    if (typeof rm.file !== "string" || !/^[a-z0-9_.-]+\.bin\.gz$/i.test(rm.file)) {
      throw new Error(`Region ${rm.key} invalid asset filename ${rm.file}`);
    }
    if (typeof rm.raw_sha256 !== "string" || rm.raw_sha256.length !== 64) {
      throw new Error(`Region ${rm.key} missing raw_sha256`);
    }
  }
}

function createGridUpdater({ meta, regions, onApplyPatch, opts = {} }) {
  const baseUrl = String(opts.baseUrl || process.env.NIVODIFF_LIVE_GRIDS_URL || DEFAULT_BASE_URL).replace(/\/+$/, "");
  const enabled =
    opts.enabled !== undefined
      ? Boolean(opts.enabled)
      : process.env.NIVODIFF_LIVE_GRIDS_DISABLED !== "1" && regions.length > 0;
  const fetchFn = typeof opts.fetchFn === "function" ? opts.fetchFn : globalThis.fetch;
  const manifestTimeoutMs = Number(opts.manifestTimeoutMs || 8000);
  const assetTimeoutMs = Number(opts.assetTimeoutMs || 25000);
  const minForceIntervalMs = Number(opts.minForceIntervalMs ?? 5_000);
  const autoPollMs = Number(opts.autoPollMs ?? 30 * 60 * 1000);

  const state = {
    enabled,
    baseUrl,
    appliedPatchId: meta.grid_patch_id || null,
    snowpackDate: meta.snowpack_date || "",
    builtAtUtc: meta.built_at_utc || "",
    nivoseDate: meta.nivose_date || "",
    nivoseStationsActive: Number(meta.nivose_stations_active || 0),
    manifestEtag: null,
    lastCheckedMs: 0,
    lastUpdatedMs: 0,
    status: enabled ? "baseline" : "disabled",
    lastError: null,
    inFlight: null,
  };

  async function fetchWithTimeout(url, headers, timeoutMs) {
    const ac = new AbortController();
    const timer = setTimeout(() => ac.abort(), timeoutMs);
    if (timer.unref) timer.unref();
    try {
      return await fetchFn(url, {
        headers: { "User-Agent": USER_AGENT, ...headers },
        redirect: "follow",
        signal: ac.signal,
      });
    } finally {
      clearTimeout(timer);
    }
  }

  function shouldApplyManifest(manifest, force) {
    if (state.appliedPatchId && manifest.patch_id === state.appliedPatchId) {
      return { apply: false, reason: "up_to_date" };
    }
    const localFcstMode = String(meta.forecast_mode || "");
    if (localFcstMode === "snowpack_arome_jplus" && manifest.forecast_mode !== "snowpack_arome_jplus") {
      return { apply: false, reason: "incompatible_forecast_mode" };
    }
    const localSp = String(meta.snowpack_date || "");
    if (localSp && manifest.snowpack_date < localSp) {
      return { apply: false, reason: "stale_remote_date" };
    }
    const localBuilt = String(meta.built_at_utc || "");
    if (
      !force &&
      localSp &&
      manifest.snowpack_date === localSp &&
      localBuilt &&
      manifest.built_at_utc &&
      manifest.built_at_utc <= localBuilt
    ) {
      return { apply: false, reason: "up_to_date" };
    }
    return { apply: true, reason: "newer_available" };
  }

  async function checkAndApplyUpdate({ force = false, skipCooldown = false } = {}) {
    if (!state.enabled) {
      return { updated: false, reason: "disabled", gridSync: getSyncSummary() };
    }
    if (state.inFlight) return state.inFlight;

    const nowMs = Date.now();
    if (force && !skipCooldown && minForceIntervalMs > 0 && state.lastCheckedMs > 0 && nowMs - state.lastCheckedMs < minForceIntervalMs) {
      return { updated: false, reason: "cooldown", gridSync: getSyncSummary() };
    }

    state.inFlight = (async () => {
      state.lastCheckedMs = Date.now();
      state.lastError = null;
      try {
        const reqHeaders = { Accept: "application/json" };
        if (force) {
          reqHeaders["Cache-Control"] = "no-cache";
          reqHeaders["Pragma"] = "no-cache";
        } else if (state.manifestEtag) {
          reqHeaders["If-None-Match"] = state.manifestEtag;
        }
        const cbSuffix = force ? `?cb=${Date.now()}` : "";
        const mRes = await fetchWithTimeout(`${baseUrl}/live_patch_manifest.json${cbSuffix}`, reqHeaders, manifestTimeoutMs);
        if (mRes.status === 304) {
          state.status = state.appliedPatchId ? "ok" : "baseline";
          return { updated: false, reason: "not_modified", gridSync: getSyncSummary() };
        }
        if (mRes.status === 404) {
          state.status = state.appliedPatchId ? "ok" : "no_remote_release";
          return { updated: false, reason: "not_found", gridSync: getSyncSummary() };
        }
        if (!mRes.ok) {
          throw new Error(`Manifest HTTP ${mRes.status}`);
        }
        const etag = mRes.headers && typeof mRes.headers.get === "function" ? mRes.headers.get("etag") : null;
        const manifest = await mRes.json();
        validateManifest(manifest, regions, meta.massifs || []);

        const decision = shouldApplyManifest(manifest, force);
        if (!decision.apply) {
          if (etag) state.manifestEtag = etag;
          state.status = state.appliedPatchId ? "ok" : "baseline";
          return { updated: false, reason: decision.reason, gridSync: getSyncSummary() };
        }

        // Stage and verify ALL regional payloads sequentially before touching any live SharedArrayBuffer
        const staged = new Map();
        for (const rm of manifest.regions) {
          const assetHeaders = force ? { "Cache-Control": "no-cache" } : {};
          const aRes = await fetchWithTimeout(`${baseUrl}/${rm.file}${cbSuffix}`, assetHeaders, assetTimeoutMs);
          if (!aRes.ok) {
            throw new Error(`Asset ${rm.file} HTTP ${aRes.status}`);
          }
          const gzBuf = Buffer.from(await aRes.arrayBuffer());
          if (rm.gz_sha256 && sha256Hex(gzBuf) !== rm.gz_sha256) {
            throw new Error(`Asset ${rm.file} gz_sha256 mismatch`);
          }
          const rawBuf = await gunzipAsync(gzBuf);
          if (rawBuf.length !== rm.raw_bytes) {
            throw new Error(`Asset ${rm.file} raw length ${rawBuf.length} != ${rm.raw_bytes}`);
          }
          if (sha256Hex(rawBuf) !== rm.raw_sha256) {
            throw new Error(`Asset ${rm.file} raw_sha256 mismatch`);
          }
          staged.set(rm.key, { spec: rm, planarBuf: rawBuf });
        }

        await onApplyPatch({ manifest, staged });

        if (etag) state.manifestEtag = etag;
        state.appliedPatchId = manifest.patch_id;
        state.snowpackDate = manifest.snowpack_date;
        state.builtAtUtc = manifest.built_at_utc || "";
        state.nivoseDate = manifest.nivose_date || "";
        state.nivoseStationsActive = Number(manifest.nivose_stations_active || 0);
        state.lastUpdatedMs = Date.now();
        state.status = "ok";
        console.log(
          `[Grid Sync] Applied live SNOWPACK patch ${manifest.patch_id} ` +
            `(snowpack_date=${manifest.snowpack_date}, nivose=${state.nivoseStationsActive})`
        );
        return { updated: true, reason: "applied", gridSync: getSyncSummary() };
      } catch (err) {
        const msg = err && err.message ? err.message : String(err);
        state.lastError = msg;
        state.status = state.appliedPatchId ? "ok_stale_check" : "error_fallback";
        console.warn("[Grid Sync] Check/apply error:", msg);
        return { updated: false, reason: "error", error: msg, gridSync: getSyncSummary() };
      } finally {
        state.inFlight = null;
      }
    })();

    return state.inFlight;
  }

  function getSyncSummary() {
    return {
      enabled: state.enabled,
      status: state.status,
      appliedPatchId: state.appliedPatchId,
      snowpackDate: state.snowpackDate || meta.snowpack_date || "",
      builtAtUtc: state.builtAtUtc || meta.built_at_utc || "",
      nivoseDate: state.nivoseDate || meta.nivose_date || "",
      nivoseStationsActive: state.nivoseStationsActive || Number(meta.nivose_stations_active || 0),
      lastCheckedIso: state.lastCheckedMs ? new Date(state.lastCheckedMs).toISOString() : null,
      lastUpdatedIso: state.lastUpdatedMs ? new Date(state.lastUpdatedMs).toISOString() : null,
      syncInProgress: Boolean(state.inFlight),
      lastError: state.lastError,
    };
  }

  let pollTimer = null;
  function startPolling() {
    if (!state.enabled || pollTimer || autoPollMs <= 0) return;
    pollTimer = setInterval(() => {
      checkAndApplyUpdate({ force: false }).catch(() => {});
    }, autoPollMs);
    if (typeof pollTimer.unref === "function") pollTimer.unref();
  }

  function stopPolling() {
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  }

  return {
    state,
    checkAndApplyUpdate,
    getSyncSummary,
    startPolling,
    stopPolling,
  };
}

module.exports = {
  DEFAULT_BASE_URL,
  applyPlanarChannelsInPlace,
  validateManifest,
  createGridUpdater,
};
