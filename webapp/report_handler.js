"use strict";

/**
 * Lightweight, privacy-safe problem-report backend for NivoDiff.
 *
 * Security & anti-spam:
 *   - Recipient email (e.g. nivodiff@gmail.com) is NEVER exposed in client HTML/JS.
 *   - Honeypot field (`website`) silently discards bot submissions.
 *   - Sliding-window per-IP rate limiter (default max 5 reports / hour).
 *
 * Delivery (zero external npm dependencies):
 *   1. Persists every report into Firestore collection `bug_reports` (same `nivodiff-db`
 *      used by `daily_stats` and `bra_cache`), viewable anytime via `scripts/show_reports.py`.
 *   2. Optionally forwards immediately by email via EITHER:
 *        - `REPORT_WEBHOOK_URL` (e.g. 10-line Google Apps Script bound to nivodiff@gmail.com), OR
 *        - `RESEND_API_KEY` (+ server-side `REPORT_EMAIL_TO`, default `nivodiff@gmail.com`).
 */

const crypto = require("crypto");

const METADATA_URL =
  "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token";

const VALID_CATEGORIES = new Set(["bug", "carte", "gpx", "bra", "autre"]);
const RATE_WINDOW_MS = 60 * 60 * 1000;
const MAX_REPORTS_PER_IP = 5;

function getClientIp(req) {
  const xff = req && req.headers && req.headers["x-forwarded-for"];
  if (typeof xff === "string" && xff.trim()) return xff.split(",")[0].trim();
  return (req && req.socket && req.socket.remoteAddress) || "unknown";
}

function createReportHandler(opts = {}) {
  const projectId =
    opts.projectId ||
    process.env.GOOGLE_CLOUD_PROJECT ||
    process.env.GCLOUD_PROJECT ||
    process.env.GCP_PROJECT ||
    "";
  const databaseId = opts.databaseId || process.env.FIRESTORE_DATABASE_ID || "nivodiff-db";
  const collection = opts.collection || "bug_reports";
  const firestoreEnabled =
    Boolean(projectId) &&
    (opts.firestoreEnabled !== undefined
      ? Boolean(opts.firestoreEnabled)
      : Boolean(process.env.K_SERVICE) && process.env.REPORTS_FIRESTORE_DISABLED !== "1");
  const webhookUrl = String(opts.webhookUrl ?? process.env.REPORT_WEBHOOK_URL ?? "").trim();
  const webhookSecret = String(opts.webhookSecret ?? process.env.REPORT_WEBHOOK_SECRET ?? "").trim();
  const resendApiKey = String(opts.resendApiKey ?? process.env.RESEND_API_KEY ?? "").trim();
  const emailTo = String(opts.emailTo ?? process.env.REPORT_EMAIL_TO ?? "nivodiff@gmail.com").trim();
  const emailFrom = String(opts.emailFrom ?? process.env.REPORT_EMAIL_FROM ?? "NivoDiff <onboarding@resend.dev>").trim();
  const fetchFn = typeof opts.fetchFn === "function" ? opts.fetchFn : globalThis.fetch;

  const ipBuckets = new Map();
  let cachedToken = null;
  let tokenExpiresAt = 0;

  function checkRateLimit(ip, nowMs = Date.now()) {
    const arr = (ipBuckets.get(ip) || []).filter((ts) => nowMs - ts < RATE_WINDOW_MS);
    if (arr.length >= MAX_REPORTS_PER_IP) {
      ipBuckets.set(ip, arr);
      return false;
    }
    arr.push(nowMs);
    ipBuckets.set(ip, arr);
    if (ipBuckets.size > 2000) {
      for (const [k, v] of ipBuckets.entries()) {
        if (!v.some((ts) => nowMs - ts < RATE_WINDOW_MS)) ipBuckets.delete(k);
      }
    }
    return true;
  }

  function validatePayload(body) {
    if (!body || typeof body !== "object") {
      return { error: "Requête invalide." };
    }
    // Silent honeypot for spam bots
    if (typeof body.website === "string" && body.website.trim().length > 0) {
      return { honeypot: true };
    }
    const rawCat = String(body.category || "bug").trim().toLowerCase();
    const category = VALID_CATEGORIES.has(rawCat) ? rawCat : "autre";
    const message = String(body.message || "").trim();
    if (message.length < 5) {
      return { error: "Merci de décrire brièvement le problème (au moins 5 caractères)." };
    }
    if (message.length > 2000) {
      return { error: "Message trop long (2000 caractères maximum)." };
    }
    const contact = String(body.contact || "").trim().slice(0, 160);
    if (contact && !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(contact)) {
      return { error: "Adresse e-mail de contact invalide (champ facultatif)." };
    }
    const ctxRaw = body.context && typeof body.context === "object" ? body.context : {};
    const context = {
      url: String(ctxRaw.url || "").slice(0, 400),
      massif: String(ctxRaw.massif || "").slice(0, 80),
      scen: String(ctxRaw.scen || "").slice(0, 20),
      viewport: String(ctxRaw.viewport || "").slice(0, 32),
      lat: Number.isFinite(Number(ctxRaw.lat)) ? Number(Number(ctxRaw.lat).toFixed(5)) : null,
      lon: Number.isFinite(Number(ctxRaw.lon)) ? Number(Number(ctxRaw.lon).toFixed(5)) : null,
    };
    return { ok: true, category, message, contact, context };
  }

  async function getFirestoreToken() {
    const now = Date.now();
    if (cachedToken && now < tokenExpiresAt - 60_000) return cachedToken;
    const ac = new AbortController();
    const t = setTimeout(() => ac.abort(), 2500);
    if (t.unref) t.unref();
    try {
      const res = await fetchFn(METADATA_URL, {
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

  async function persistToFirestore(record) {
    if (typeof opts.persistFn === "function") {
      await opts.persistFn(record);
      return true;
    }
    if (!firestoreEnabled) return false;
    const token = await getFirestoreToken();
    if (!token) return false;
    const docUrl = `https://firestore.googleapis.com/v1/projects/${projectId}/databases/${databaseId}/documents/${collection}/${record.id}`;
    const body = {
      fields: {
        id: { stringValue: record.id },
        createdAtIso: { stringValue: record.createdAtIso },
        category: { stringValue: record.category },
        message: { stringValue: record.message },
        contact: { stringValue: record.contact || "" },
        userAgent: { stringValue: record.userAgent || "" },
        contextJson: { stringValue: JSON.stringify(record.context || {}) },
        emailed: { booleanValue: Boolean(record.emailed) },
      },
    };
    const ac = new AbortController();
    const t = setTimeout(() => ac.abort(), 4000);
    if (t.unref) t.unref();
    try {
      const res = await fetchFn(docUrl, {
        method: "PATCH",
        headers: {
          Authorization: `Bearer ${token}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify(body),
        signal: ac.signal,
      });
      return Boolean(res && res.ok);
    } catch {
      return false;
    } finally {
      clearTimeout(t);
    }
  }

  async function sendEmailNotification(record) {
    const subject = `[NivoDiff] Signalement (${record.category})${record.context?.massif ? ` — ${record.context.massif}` : ""}`;
    const lines = [
      `Catégorie : ${record.category}`,
      `Date UTC  : ${record.createdAtIso}`,
      record.contact ? `Contact   : ${record.contact}` : "Contact   : (non renseigné)",
      record.context?.massif ? `Massif    : ${record.context.massif}` : null,
      record.context?.lat != null ? `Point     : ${record.context.lat}, ${record.context.lon}` : null,
      record.context?.scen ? `Scénario  : ${record.context.scen}` : null,
      record.context?.viewport ? `Écran     : ${record.context.viewport}` : null,
      record.context?.url ? `URL       : ${record.context.url}` : null,
      record.userAgent ? `Navigateur: ${record.userAgent}` : null,
      "",
      "Message :",
      record.message,
    ].filter((l) => l !== null);
    const textBody = lines.join("\n");

    if (webhookUrl) {
      const ac = new AbortController();
      const t = setTimeout(() => ac.abort(), 6000);
      if (t.unref) t.unref();
      try {
        const res = await fetchFn(webhookUrl, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            secret: webhookSecret || undefined,
            to: emailTo,
            subject,
            text: textBody,
            replyTo: record.contact || undefined,
            report: record,
          }),
          redirect: "follow",
          signal: ac.signal,
        });
        if (res && res.ok) return { sent: true, channel: "webhook" };
      } catch {
        // Fall through to Resend or Firestore-only
      } finally {
        clearTimeout(t);
      }
    }

    if (resendApiKey && emailTo) {
      const ac = new AbortController();
      const t = setTimeout(() => ac.abort(), 6000);
      if (t.unref) t.unref();
      try {
        const res = await fetchFn("https://api.resend.com/emails", {
          method: "POST",
          headers: {
            Authorization: `Bearer ${resendApiKey}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            from: emailFrom,
            to: [emailTo],
            reply_to: record.contact || undefined,
            subject,
            text: textBody,
          }),
          signal: ac.signal,
        });
        if (res && res.ok) return { sent: true, channel: "resend" };
        if (res) {
          const errTxt = typeof res.text === "function" ? await res.text().catch(() => "") : "";
          console.warn("[NivoDiff Report] Resend HTTP error", res.status, errTxt.slice(0, 240));
        }
      } catch (err) {
        console.warn("[NivoDiff Report] Resend network error", err && err.message ? err.message : String(err));
      } finally {
        clearTimeout(t);
      }
    }

    return { sent: false, channel: "none" };
  }

  async function submitReport(body, req) {
    const check = validatePayload(body);
    if (check.honeypot) {
      return { status: 200, payload: { ok: true, id: "ignored" } };
    }
    if (check.error) {
      return { status: 400, payload: { ok: false, error: check.error } };
    }
    const ip = getClientIp(req);
    if (!checkRateLimit(ip)) {
      return {
        status: 429,
        payload: { ok: false, error: "Trop de signalements envoyés récemment. Réessaie un peu plus tard." },
      };
    }
    const nowIso = new Date().toISOString();
    const id = `${nowIso.slice(0, 10)}_${nowIso.slice(11, 19).replace(/:/g, "")}_${crypto.randomBytes(3).toString("hex")}`;
    const ua = String((req && req.headers && req.headers["user-agent"]) || "").slice(0, 240);
    const record = {
      id,
      createdAtIso: nowIso,
      category: check.category,
      message: check.message,
      contact: check.contact,
      context: check.context,
      userAgent: ua,
      emailed: false,
    };

    const emailRes = await sendEmailNotification(record);
    record.emailed = Boolean(emailRes.sent);
    const stored = await persistToFirestore(record).catch(() => false);
    if (!record.emailed && !stored) {
      // Log structured report to Cloud Run stdout logs so it is never lost even on staging/local
      console.log("[NivoDiff Report]", JSON.stringify(record));
    }

    return {
      status: 200,
      payload: {
        ok: true,
        id: record.id,
        emailed: record.emailed,
        stored,
      },
    };
  }

  return {
    validatePayload,
    submitReport,
    hasEmailChannel: Boolean(webhookUrl || resendApiKey),
  };
}

module.exports = {
  createReportHandler,
};
