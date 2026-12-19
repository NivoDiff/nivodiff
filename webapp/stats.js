"use strict";

const crypto = require("crypto");

/**
 * Lightweight, privacy-first, zero-dependency daily traffic counter backed by
 * Firestore REST API (batched atomic upserts; zero IPs stored; zero client JS).
 *
 * - Enabled automatically on Cloud Run (K_SERVICE set) unless STATS_DISABLED=1.
 * - Flushes at most once every flushIntervalMs (default 60s) and on SIGTERM.
 * - Never blocks or throws on incoming HTTP requests.
 */

const BOT_RE =
  /bot|crawler|spider|googlehc|curl\/|python|discourse|whatsapp|telegram|slack|facebook|preview|headless|uptime|probe|wget|go-http/i;
const MOBILE_RE = /Mobile|Android|iPhone|iPad/i;
const SELF_HOST_RE = /(?:^|\.)(?:nivodiff\.cloud\.run|nivodiff-france\.cloud\.run|run\.app|localhost)$/;
const METADATA_URL =
  "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token";
const MAX_REF_KEYS_PER_DAY = 50;
const MAX_HASHES_PER_DAY = 10000;

function isBot(ua) {
  return !ua || BOT_RE.test(ua);
}

function isMobile(ua) {
  return Boolean(ua && MOBILE_RE.test(ua));
}

function clientIp(req) {
  const xff = req && req.headers && req.headers["x-forwarded-for"];
  if (typeof xff === "string" && xff.trim()) {
    return xff.split(",")[0].trim();
  }
  return (req && req.socket && req.socket.remoteAddress) || "";
}

function dailyVisitorHash(day, ip, ua) {
  // 48-bit hash rotating at 00:00 UTC: non-reversible, no IP stored, no cross-day tracking.
  return crypto
    .createHash("sha256")
    .update(`nivodiff-stats-v1:${day}:${ip}|${ua || ""}`)
    .digest("hex")
    .slice(0, 12);
}

function sanitizeRefererKey(referer) {
  if (typeof referer !== "string" || !referer.trim()) return null;
  try {
    const host = new URL(referer).hostname.toLowerCase().replace(/^www\./, "");
    if (!host || SELF_HOST_RE.test(host)) return null;
    const clean = host.replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 40);
    return clean ? `ref_${clean}` : null;
  } catch {
    return null;
  }
}

function createStatsTracker(opts = {}) {
  const projectId = opts.projectId || process.env.GOOGLE_CLOUD_PROJECT || process.env.GCLOUD_PROJECT || process.env.GCP_PROJECT || "";
  const databaseId = opts.databaseId || process.env.FIRESTORE_DATABASE_ID || "nivodiff-db";
  const collection = opts.collection || "daily_stats";
  const flushIntervalMs = Number(opts.flushIntervalMs || 60_000);
  const enabled =
    Boolean(projectId) &&
    (opts.enabled !== undefined
      ? Boolean(opts.enabled)
      : Boolean(process.env.K_SERVICE) && process.env.STATS_DISABLED !== "1");

  // Map<day, { counts: Map<string, number>, hashes: Set<string>, refCount: number }>
  const pending = new Map();
  let cachedToken = null;
  let tokenExpiresAt = 0;
  let flushing = false;
  let timer = null;

  function bucket(day) {
    let b = pending.get(day);
    if (!b) {
      b = { counts: new Map(), hashes: new Set(), refCount: 0 };
      pending.set(day, b);
    }
    return b;
  }

  function inc(b, key, delta = 1) {
    b.counts.set(key, (b.counts.get(key) || 0) + delta);
  }

  function record(kind, req, now = new Date()) {
    try {
      const ua = (req && req.headers && req.headers["user-agent"]) || "";
      if (isBot(ua)) return false;

      const iso = now.toISOString();
      const day = iso.slice(0, 10);
      const hour = iso.slice(11, 13);
      const b = bucket(day);

      if (kind === "page") {
        inc(b, "pageViews");
        const refKey = sanitizeRefererKey(req && req.headers && req.headers.referer);
        if (refKey && (b.counts.has(refKey) || b.refCount < MAX_REF_KEYS_PER_DAY)) {
          if (!b.counts.has(refKey)) b.refCount += 1;
          inc(b, refKey);
        }
      } else if (kind === "open") {
        inc(b, "opens");
        inc(b, `h_${hour}`);
        inc(b, isMobile(ua) ? "mobile" : "desktop");
        if (b.hashes.size < MAX_HASHES_PER_DAY) {
          b.hashes.add(dailyVisitorHash(day, clientIp(req), ua));
        }
      } else if (kind === "inspect") {
        inc(b, "inspects");
      } else if (kind === "route") {
        inc(b, "routes");
      } else {
        return false;
      }
      return true;
    } catch {
      return false;
    }
  }

  async function getAccessToken() {
    const now = Date.now();
    if (cachedToken && now < tokenExpiresAt - 60_000) return cachedToken;
    const ac = new AbortController();
    const t = setTimeout(() => ac.abort(), 1500);
    if (t.unref) t.unref();
    try {
      const res = await fetch(METADATA_URL, {
        headers: { "Metadata-Flavor": "Google" },
        signal: ac.signal,
      });
      if (!res.ok) return null;
      const data = await res.json();
      if (!data || !data.access_token) return null;
      cachedToken = data.access_token;
      tokenExpiresAt = now + Number(data.expires_in || 300) * 1000;
      return cachedToken;
    } catch {
      return null;
    } finally {
      clearTimeout(t);
    }
  }

  function buildCommitPayload(day, b) {
    const docName = `projects/${projectId}/databases/${databaseId}/documents/${collection}/${day}`;
    const transforms = [];
    for (const [k, v] of b.counts.entries()) {
      if (v > 0) {
        transforms.push({ fieldPath: k, increment: { integerValue: String(v) } });
      }
    }
    if (b.hashes.size > 0) {
      // Firestore limits appendMissingElements to 500 values per write transform
      const hashBatch = Array.from(b.hashes).slice(0, 500);
      transforms.push({
        fieldPath: "visitorHashes",
        appendMissingElements: {
          values: hashBatch.map((h) => ({ stringValue: h })),
        },
      });
    }
    if (transforms.length === 0) return null;
    return {
      writes: [
        {
          update: {
            name: docName,
            fields: { date: { stringValue: day } },
          },
          updateMask: { fieldPaths: ["date"] },
          updateTransforms: transforms,
        },
      ],
    };
  }

  function requeueBucket(day, b) {
    const cur = bucket(day);
    for (const [k, v] of b.counts.entries()) {
      if (k.startsWith("ref_") && !cur.counts.has(k)) {
        if (cur.refCount >= MAX_REF_KEYS_PER_DAY) continue;
        cur.refCount += 1;
      }
      inc(cur, k, v);
    }
    for (const h of b.hashes) {
      if (cur.hashes.size >= MAX_HASHES_PER_DAY) break;
      cur.hashes.add(h);
    }
  }

  async function flush() {
    if (!enabled || flushing || pending.size === 0) return false;
    flushing = true;
    const snapshot = Array.from(pending.entries());
    pending.clear();
    let ok = true;
    try {
      const token = await getAccessToken();
      if (!token) {
        for (const [day, b] of snapshot) requeueBucket(day, b);
        return false;
      }
      const url = `https://firestore.googleapis.com/v1/projects/${projectId}/databases/${databaseId}/documents:commit`;
      for (const [day, b] of snapshot) {
        const payload = buildCommitPayload(day, b);
        if (!payload) continue;
        const leftoverHashes = b.hashes.size > 500 ? Array.from(b.hashes).slice(500) : [];
        const ac = new AbortController();
        const t = setTimeout(() => ac.abort(), 4000);
        if (t.unref) t.unref();
        try {
          const res = await fetch(url, {
            method: "POST",
            headers: {
              Authorization: `Bearer ${token}`,
              "Content-Type": "application/json",
            },
            body: JSON.stringify(payload),
            signal: ac.signal,
          });
          if (!res.ok) {
            const msg = await res.text().catch(() => "");
            console.warn(`[stats] Firestore commit failed (${res.status}): ${msg.slice(0, 200)}`);
            if (res.status >= 500 || res.status === 429) requeueBucket(day, b);
            ok = false;
          } else if (leftoverHashes.length > 0) {
            const cur = bucket(day);
            for (const h of leftoverHashes) {
              if (cur.hashes.size >= MAX_HASHES_PER_DAY) break;
              cur.hashes.add(h);
            }
          }
        } catch (err) {
          requeueBucket(day, b);
          ok = false;
        } finally {
          clearTimeout(t);
        }
      }
      return ok;
    } catch (err) {
      console.warn(`[stats] Flush error: ${err && err.message ? err.message : err}`);
      return false;
    } finally {
      flushing = false;
    }
  }

  function start() {
    if (!enabled || timer) return;
    timer = setInterval(() => {
      flush().catch(() => {});
    }, flushIntervalMs);
    if (timer.unref) timer.unref();
  }

  function stop() {
    if (timer) {
      clearInterval(timer);
      timer = null;
    }
  }

  return {
    enabled,
    record,
    flush,
    start,
    stop,
    _pending: pending,
    _buildCommitPayload: buildCommitPayload,
  };
}

module.exports = {
  createStatsTracker,
  isBot,
  isMobile,
  dailyVisitorHash,
  sanitizeRefererKey,
};
