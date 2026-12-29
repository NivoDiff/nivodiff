"use strict";

/**
 * Automatic daily Météo-France BRA (BERA) + Open-Meteo AROME updater.
 *
 * - Runs zero-cost inside the Cloud Run Node.js server (no Cloud Scheduler or extra GCP services needed).
 * - Targets Météo-France's daily ~16:00 Europe/Paris publication cycle:
 *     * Before 16:00 Paris on day D -> expects bulletin valid for D (issued D-1 at ~16:00).
 *     * At/after 16:00 Paris on day D -> expects bulletin valid for D+1 (issued D at ~16:00).
 * - Fetches official Météo-France XML from:
 *     1) Optional DPBRA API if process.env.METEOFRANCE_API_KEY is set.
 *     2) Official Météo-France live XML feed (api.meteofrance.com/files/mountain/bulletins/BRA<id>.xml, zero-key, real-time ~16h).
 *     3) Fallback to Météo-France open archive on files.data.gouv.fr.
 * - Also pulls lightweight 72h AROME wind/snow summary from Open-Meteo (2 batched HTTP calls).
 */

const MF_LIVE_BRA_BASE = "https://api.meteofrance.com/files/mountain/bulletins";
const BRA_ARCHIVE_BASE = "https://files.data.gouv.fr/meteofrance/data/BULLETIN/BRA";
const DPBRA_API_BASE = "https://public-api.meteofrance.fr/public/DPBRA/v1/massif/BRA";
const OPEN_METEO_MF_URL = "https://api.open-meteo.com/v1/meteofrance";
const USER_AGENT = "nivodiff-france-webapp/1.0";

const ASPECTS_8 = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];

// Official Météo-France massif IDs, filename tokens (incl. historical/accent variants), and representative 2500m coordinates
const MASSIF_SPECS = {
  // --- ALPES DU NORD ---
  chablais:             { id: 1,  tokens: ["chablais"], lat: 46.132, lon: 6.720 },
  aravis:               { id: 2,  tokens: ["aravis"], lat: 45.907, lon: 6.502 },
  mont_blanc:           { id: 3,  tokens: ["mont_blanc", "mont-blanc", "mont blanc"], lat: 45.870, lon: 6.822 },
  bauges:               { id: 4,  tokens: ["bauges"], lat: 45.688, lon: 6.202 },
  beaufortain:          { id: 5,  tokens: ["beaufortain"], lat: 45.612, lon: 6.532 },
  haute_tarentaise:     { id: 6,  tokens: ["haute_tarentaise", "haute-tarentaise", "haute tarentaise"], lat: 45.569, lon: 6.945 },
  chartreuse:           { id: 7,  tokens: ["chartreuse"], lat: 45.395, lon: 5.819 },
  belledonne:           { id: 8,  tokens: ["belledonne"], lat: 45.226, lon: 6.029 },
  maurienne:            { id: 9,  tokens: ["maurienne"], lat: 45.189, lon: 6.367 },
  vanoise:              { id: 10, tokens: ["vanoise"], lat: 45.395, lon: 6.666 },
  haute_maurienne:      { id: 11, tokens: ["haute_maurienne", "haute-maurienne", "haute maurienne"], lat: 45.260, lon: 6.922 },
  grandes_rousses:      { id: 12, tokens: ["grandes_rousses", "grandes-rousses", "grandes rousses"], lat: 45.112, lon: 6.181 },
  vercors:              { id: 14, tokens: ["vercors"], lat: 44.958, lon: 5.551 },
  oisans:               { id: 15, tokens: ["oisans"], lat: 44.969, lon: 6.032 },
  // --- ALPES DU SUD ---
  thabor:               { id: 13, tokens: ["thabor"], lat: 44.999, lon: 6.576 },
  pelvoux:              { id: 16, tokens: ["pelvoux"], lat: 44.877, lon: 6.485 },
  queyras:              { id: 17, tokens: ["queyras"], lat: 44.747, lon: 6.808 },
  devoluy:              { id: 18, tokens: ["devoluy", "dévoluy"], lat: 44.727, lon: 5.868 },
  champsaur:            { id: 19, tokens: ["champsaur"], lat: 44.702, lon: 6.230 },
  embrunais_parpaillon: { id: 20, tokens: ["embrunais_parpaillon", "embrunnais_parpaillon", "embrunais-parpaillon", "embrunnais parpaillon"], lat: 44.592, lon: 6.491 },
  ubaye:                { id: 21, tokens: ["ubaye"], lat: 44.420, lon: 6.630 },
  haut_var_haut_verdon: { id: 22, tokens: ["haut_var_haut_verdon", "haut-var haut-verdon", "haut-var_haut-verdon"], lat: 44.164, lon: 6.697 },
  mercantour:           { id: 23, tokens: ["mercantour"], lat: 44.123, lon: 7.252 },
  // --- CORSE ---
  cinto_rotondo:        { id: 40, tokens: ["cinto_rotondo", "cinto rotondo", "cinto-rotondo"], lat: 42.334, lon: 8.991 },
  renoso_incudine:      { id: 41, tokens: ["renoso_incudine", "renoso incudine", "renoso-incudine"], lat: 41.945, lon: 9.163 },
  // --- PYRÉNÉES & ANDORRE ---
  pays_basque:          { id: 64, tokens: ["pays_basque", "pays-basque", "pays basque"], lat: 43.028, lon: -1.004 },
  aspe_ossau:           { id: 65, tokens: ["aspe_ossau", "aspe ossau", "aspe-ossau"], lat: 42.888, lon: -0.501 },
  haute_bigorre:        { id: 66, tokens: ["haute_bigorre", "haute-bigorre", "haute bigorre"], lat: 42.843, lon: 0.002 },
  aure_louron:          { id: 67, tokens: ["aure_louron", "aure louron", "aure-louron"], lat: 42.807, lon: 0.355 },
  luchonnais:           { id: 68, tokens: ["luchonnais"], lat: 42.797, lon: 0.623 },
  couserans:            { id: 69, tokens: ["couserans"], lat: 42.851, lon: 1.065 },
  haute_ariege:         { id: 70, tokens: ["haute_ariege", "haute-ariege", "haute ariège"], lat: 42.724, lon: 1.663 },
  andorre:              { id: 71, tokens: ["andorre", "andorre_massif", "andorre (massif)"], lat: 42.527, lon: 1.572 },
  orlu_st_barthelemy:   { id: 72, tokens: ["orlu_st_barthelemy", "orlu st-barthelemy", "orlu__st_barthelemy"], lat: 42.735, lon: 1.835 },
  capcir_puymorens:     { id: 73, tokens: ["capcir_puymorens", "capcir puymorens", "capcir-puymorens"], lat: 42.581, lon: 2.111 },
  cerdagne_canigou:     { id: 74, tokens: ["cerdagne_canigou", "cerdagne canigou", "cerdagne-canigou"], lat: 42.476, lon: 2.388 },
};

function stripAccents(str) {
  return String(str || "")
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "");
}

function normToken(str) {
  return stripAccents(decodeURIComponent(String(str || "")))
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "");
}

function getParisNowParts(now = new Date()) {
  const fmt = new Intl.DateTimeFormat("en-CA", {
    timeZone: "Europe/Paris",
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  });
  const parts = {};
  for (const p of fmt.formatToParts(now)) {
    parts[p.type] = p.value;
  }
  const hour = Number(parts.hour === "24" ? 0 : parts.hour);
  const minute = Number(parts.minute);
  return {
    year: Number(parts.year),
    month: Number(parts.month),
    day: Number(parts.day),
    hour,
    minute,
    dateStr: `${parts.year}-${parts.month}-${parts.day}`,
  };
}

function addDaysYmd(ymd, deltaDays) {
  const [y, m, d] = ymd.split("-").map(Number);
  const dt = new Date(Date.UTC(y, m - 1, d + deltaDays));
  const yy = dt.getUTCFullYear();
  const mm = String(dt.getUTCMonth() + 1).padStart(2, "0");
  const dd = String(dt.getUTCDate()).padStart(2, "0");
  return `${yy}-${mm}-${dd}`;
}

/**
 * Returns the expected BRA bulletin issue date and validity date ("YYYY-MM-DD") for Paris time.
 * Météo-France publishes around 16:00 Paris time for the next day (e.g. Dec 18 16:00 -> valid Dec 19).
 */
function getExpectedBraCycle(now = new Date()) {
  const p = getParisNowParts(now);
  const after16h = p.hour > 16 || (p.hour === 16 && p.minute >= 0);
  const expectedBulletinDate = after16h ? p.dateStr : addDaysYmd(p.dateStr, -1);
  const expectedValidDate = after16h ? addDaysYmd(p.dateStr, 1) : p.dateStr;
  return {
    parisDate: p.dateStr,
    parisTime: `${String(p.hour).padStart(2, "0")}:${String(p.minute).padStart(2, "0")}`,
    after16h,
    expectedBulletinDate,
    expectedValidDate,
  };
}

/**
 * Canonical BRA validity date ("YYYY-MM-DD") for a massif record.
 * A bulletin issued Dec 18 at 16:00 has DATEVALIDITE="2026-12-19T18:00:00" -> "2026-12-19".
 */
function getMassifValidDate(m) {
  if (!m) return "";
  if (m.date_validite && String(m.date_validite).length >= 10) {
    return String(m.date_validite).slice(0, 10);
  }
  if (m.date && String(m.date).length >= 10 && m.accidentel) {
    return addDaysYmd(String(m.date).slice(0, 10), 1);
  }
  return "";
}

function parseXmlAttr(tagStr, attrName) {
  if (!tagStr) return "";
  const re = new RegExp(`\\b${attrName}\\s*=\\s*"([^"]*)"`, "i");
  const m = tagStr.match(re);
  if (!m) return "";
  return m[1]
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&amp;/g, "&")
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .trim();
}

function parseXmlCdataOrText(xml, tagName) {
  const re = new RegExp(`<${tagName}\\b[^>]*>\\s*(?:<!\\[CDATA\\[([\\s\\S]*?)\\]\\]>|([\\s\\S]*?))\\s*</${tagName}>`, "i");
  const m = xml.match(re);
  if (!m) return "";
  const raw = (m[1] !== undefined ? m[1] : m[2]) || "";
  return raw
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/\s+/g, " ")
    .trim();
}

function toIntOrNull(v) {
  if (v === undefined || v === null || v === "") return null;
  const n = parseInt(String(v), 10);
  return Number.isFinite(n) ? n : null;
}

function toDangerOrNull(v) {
  const n = toIntOrNull(v);
  return n !== null && n >= 1 && n <= 5 ? n : null;
}

function isGeoLocToken(s) {
  const t = String(s || "").trim().toUpperCase();
  return t === "N" || t === "S" || t === "E" || t === "W" || t === "NORD" || t === "SUD" || t === "EST" || t === "OUEST";
}

/**
 * Parse a Météo-France <BULLETINS_NEIGE_AVALANCHE> XML document.
 * Accurately distinguishes:
 *   1) Elevation splits (ALTITUDE > 0, LOC1/LOC2 "<1800" / ">1800", optional EVOLURISQUE1/2),
 *   2) Geographic splits (ALTITUDE="", LOC1/LOC2 "S"/"N" or "E"/"W", e.g. Haute-Maurienne / Queyras),
 *   3) Uniform massif bulletins with or without temporal evolution (ALTITUDE="", RISQUE1="2" EVOLURISQUE1="3").
 */
function parseBeraXml(xmlText) {
  if (!xmlText || !xmlText.includes("BULLETINS_NEIGE_AVALANCHE")) return null;
  const rootMatch = xmlText.match(/<BULLETINS_NEIGE_AVALANCHE\b[^>]*>/i);
  if (!rootMatch) return null;
  const rootTag = rootMatch[0];

  const risqueMatch = xmlText.match(/<RISQUE\b[^>]*>/i);
  const risqueTag = risqueMatch ? risqueMatch[0] : "";
  const penteMatch = xmlText.match(/<PENTE\b[^>]*>/i);
  const penteTag = penteMatch ? penteMatch[0] : "";
  const satMatch = xmlText.match(/<SitAvalTyp\b[^>]*>/i);
  const satTag = satMatch ? satMatch[0] : "";
  const ennMatch = xmlText.match(/<ENNEIGEMENT\b[^>]*>/i);
  const ennTag = ennMatch ? ennMatch[0] : "";

  const dateBulletin = parseXmlAttr(rootTag, "DATEBULLETIN");
  const dateValidite =
    parseXmlAttr(rootTag, "DATEVALIDITE") ||
    parseXmlAttr(rootTag, "DATEECHEANCE") ||
    parseXmlCdataOrText(xmlText, "DateValidite");
  const dateDiffusion = parseXmlAttr(rootTag, "DATEDIFFUSION");

  const rMaxRaw = toDangerOrNull(parseXmlAttr(risqueTag, "RISQUEMAXI"));
  const r1Init = toDangerOrNull(parseXmlAttr(risqueTag, "RISQUE1"));
  const ev1 = toDangerOrNull(parseXmlAttr(risqueTag, "EVOLURISQUE1"));
  const r2Init = toDangerOrNull(parseXmlAttr(risqueTag, "RISQUE2"));
  const ev2 = toDangerOrNull(parseXmlAttr(risqueTag, "EVOLURISQUE2"));
  const altRaw = toIntOrNull(parseXmlAttr(risqueTag, "ALTITUDE"));
  const alt = altRaw !== null && altRaw > 0 ? altRaw : null;
  const loc1 = parseXmlAttr(risqueTag, "LOC1");
  const loc2 = parseXmlAttr(risqueTag, "LOC2");
  const commentaire = parseXmlAttr(risqueTag, "COMMENTAIRE");
  const rJ2 = toDangerOrNull(parseXmlAttr(risqueTag, "RISQUEMAXIJ2"));
  const dateRJ2Raw = parseXmlAttr(risqueTag, "DATE_RISQUE_J2");
  const dateRJ2 = dateRJ2Raw ? dateRJ2Raw.slice(0, 10) : "";

  const r1Peak = r1Init !== null && ev1 !== null ? Math.max(r1Init, ev1) : (r1Init ?? ev1);
  const r2Peak = r2Init !== null && ev2 !== null ? Math.max(r2Init, ev2) : (r2Init ?? ev2);
  const geoSplit = alt === null && r2Peak !== null && (isGeoLocToken(loc1) || isGeoLocToken(loc2));

  let r1, r2, rmax;
  if (alt !== null) {
    r1 = r1Peak ?? rMaxRaw ?? 2;
    r2 = r2Peak ?? rMaxRaw ?? r1;
    rmax = rMaxRaw ?? Math.max(r1, r2);
  } else if (geoSplit) {
    r1 = r1Peak ?? rMaxRaw ?? 2;
    r2 = r2Peak;
    rmax = rMaxRaw ?? Math.max(r1, r2);
  } else {
    rmax = rMaxRaw ?? r1Peak ?? 2;
    r1 = rmax;
    r2 = rmax;
  }

  const aspects = [];
  for (const asp of ASPECTS_8) {
    if (parseXmlAttr(penteTag, asp).toLowerCase() === "true") {
      aspects.push(asp);
    }
  }

  const accidentel = parseXmlCdataOrText(xmlText, "ACCIDENTEL");
  const naturel = parseXmlCdataOrText(xmlText, "NATUREL");
  const titre = parseXmlCdataOrText(xmlText, "TITRE");
  const commentaireJ2 = parseXmlCdataOrText(xmlText, "CommentaireRisqueJ2");
  const sat1 = toIntOrNull(parseXmlAttr(satTag, "SAT1"));
  const sat2 = toIntOrNull(parseXmlAttr(satTag, "SAT2"));
  const snowlineN = toIntOrNull(parseXmlAttr(ennTag, "LimiteNord"));
  const snowlineS = toIntOrNull(parseXmlAttr(ennTag, "LimiteSud"));

  return {
    date: dateBulletin ? dateBulletin.slice(0, 10) : "",
    date_bulletin: dateBulletin,
    date_validite: dateValidite,
    date_diffusion: dateDiffusion,
    r1,
    r2,
    rmax,
    r1_init: r1Init,
    evol1: ev1,
    r2_init: r2Init,
    evol2: ev2,
    alt,
    loc1,
    loc2,
    commentaire,
    r_j2: rJ2,
    date_r_j2: dateRJ2,
    commentaire_j2: commentaireJ2,
    aspects: aspects.length > 0 ? aspects : ASPECTS_8.slice(),
    accidentel,
    naturel,
    titre,
    sat1,
    sat2,
    snowline_n: snowlineN,
    snowline_s: snowlineS,
  };
}

/**
 * Smooth cosine aspect interpolation of the BRA snowline between LimiteNord (0°) and LimiteSud (180°).
 * Returns 0 if no snowline is provided (disables masking safely).
 */
function snowlineForAspect(mInfo, aspDeg) {
  const zN = Number(mInfo.snowline_n || 0);
  const zS = Number(mInfo.snowline_s || 0);
  if (zN <= 0 && zS <= 0) return 0;
  const n = zN > 0 ? zN : zS;
  const s = zS > 0 ? zS : zN;
  return 0.5 * (n + s) + 0.5 * (n - s) * Math.cos((aspDeg * Math.PI) / 180);
}

/**
 * Evaluate elevation- and geography-aware BERA danger matching Météo-France LOC1 / LOC2 rules.
 * Supports:
 *   - Elevation splits (alt > 0, LOC1="<1800", LOC2=">1800" or vice versa),
 *   - Geographic splits (alt == null, LOC1="S" & LOC2="N" or LOC1="E" & LOC2="W" when lat/lon provided),
 *   - Uniform / temporally evolving bulletins (returns rmax).
 */
function dangerForElevation(mInfo, zElev, lat = null, lon = null) {
  if (!mInfo) return 2;
  const alt = Number(mInfo.alt || 0);
  if (alt > 0 && mInfo.r1 != null && mInfo.r2 != null && mInfo.r1 !== mInfo.r2) {
    const l1 = String(mInfo.loc1 || "").toLowerCase();
    const l2 = String(mInfo.loc2 || "").toLowerCase();
    const l1Above = l1.includes(">") || l1.includes("dessus");
    const l2Below = l2.includes("<") || l2.includes("dessous");
    if (l1Above && l2Below) {
      return zElev >= alt ? mInfo.r1 : mInfo.r2;
    }
    return zElev < alt ? mInfo.r1 : mInfo.r2;
  }
  if (alt <= 0 && mInfo.r1 != null && mInfo.r2 != null && mInfo.r1 !== mInfo.r2) {
    const u1 = String(mInfo.loc1 || "").trim().toUpperCase();
    const u2 = String(mInfo.loc2 || "").trim().toUpperCase();
    const latMid = mInfo.lat_mid ?? mInfo.lat;
    const lonMid = mInfo.lon_mid ?? mInfo.lon;
    if (lat !== null && Number.isFinite(lat) && Number.isFinite(latMid)) {
      if ((u1 === "S" || u1 === "SUD") && (u2 === "N" || u2 === "NORD")) {
        return lat <= latMid ? mInfo.r1 : mInfo.r2;
      }
      if ((u1 === "N" || u1 === "NORD") && (u2 === "S" || u2 === "SUD")) {
        return lat >= latMid ? mInfo.r1 : mInfo.r2;
      }
    }
    if (lon !== null && Number.isFinite(lon) && Number.isFinite(lonMid)) {
      if ((u1 === "E" || u1 === "EST") && (u2 === "W" || u2 === "OUEST")) {
        return lon >= lonMid ? mInfo.r1 : mInfo.r2;
      }
      if ((u1 === "W" || u1 === "OUEST") && (u2 === "E" || u2 === "EST")) {
        return lon <= lonMid ? mInfo.r1 : mInfo.r2;
      }
    }
  }
  return mInfo.rmax ?? mInfo.r1 ?? 2;
}

async function fetchWithTimeout(url, options = {}, timeoutMs = 9000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, {
      ...options,
      redirect: "follow",
      signal: controller.signal,
      headers: {
        "User-Agent": USER_AGENT,
        ...(options.headers || {}),
      },
    });
  } finally {
    clearTimeout(timer);
  }
}

async function fetchFromDpbraApi(massifKey, apiKey) {
  const spec = MASSIF_SPECS[massifKey];
  if (!spec || !apiKey) return null;
  const url = `${DPBRA_API_BASE}?id-massif=${spec.id}&format=xml`;
  const resp = await fetchWithTimeout(url, { headers: { apikey: apiKey } }, 9000);
  if (!resp.ok) return null;
  const xml = await resp.text();
  return parseBeraXml(xml);
}

/**
 * Fetch real-time official Météo-France BRA XMLs from api.meteofrance.com/files/mountain/bulletins/BRA<id>.xml.
 * Zero API key required; updated live around 16:00 Europe/Paris.
 * Rejects stale/discontinued bulletins older than maxAgeDays (e.g. discontinued Andorra XML from prior season).
 */
async function fetchFromLiveMfFiles(massifKeys, parisDate, maxAgeDays = 14) {
  const found = {};
  const minValidYmd = addDaysYmd(parisDate, -maxAgeDays);
  const queue = massifKeys.filter((mk) => MASSIF_SPECS[mk]);
  let cursor = 0;

  async function fetchOne(mk) {
    const spec = MASSIF_SPECS[mk];
    const code = String(spec.id).padStart(2, "0");
    const url = `${MF_LIVE_BRA_BASE}/BRA${code}.xml`;
    for (let attempt = 0; attempt < 2; attempt++) {
      try {
        const resp = await fetchWithTimeout(
          url,
          { cache: "no-store", headers: { "Cache-Control": "no-cache", Pragma: "no-cache" } },
          12000
        );
        if (!resp.ok) {
          if (attempt === 0 && (resp.status >= 500 || resp.status === 429)) {
            await new Promise((r) => setTimeout(r, 400));
            continue;
          }
          return;
        }
        const xml = await resp.text();
        const parsed = parseBeraXml(xml);
        const validYmd = getMassifValidDate(parsed);
        if (parsed && validYmd && validYmd >= minValidYmd) {
          found[mk] = parsed;
        }
        return;
      } catch {
        if (attempt === 0) {
          await new Promise((r) => setTimeout(r, 400));
        }
      }
    }
  }

  const workers = Array.from({ length: Math.min(5, queue.length) }, async () => {
    while (cursor < queue.length) {
      const mk = queue[cursor++];
      await fetchOne(mk);
    }
  });
  await Promise.all(workers);
  return found;
}

async function listAvailableDaysForMonth(yyyy, mm) {
  const monthUrl = `${BRA_ARCHIVE_BASE}/${yyyy}/${mm}/`;
  try {
    const resp = await fetchWithTimeout(monthUrl, {}, 12000);
    if (!resp.ok) return [];
    const html = await resp.text();
    const days = new Set();
    for (const m of html.matchAll(/href="[^"]*\/(\d{2})\/"/g)) {
      days.add(`${yyyy}-${mm}-${m[1]}`);
    }
    return [...days].sort().reverse();
  } catch {
    return [];
  }
}

async function fetchLatestFromDataGouv(massifKeys, startYmd, maxLookbackDays = 6) {
  const found = {};
  const remaining = new Set(massifKeys);

  // Discover existing day folders in 1 HTTP request instead of probing empty days sequentially
  const [startY, startM] = startYmd.split("-");
  let candidateDays = (await listAvailableDaysForMonth(startY, startM)).filter((d) => d <= startYmd);
  if (candidateDays.length < 3) {
    const prevYmd = addDaysYmd(`${startY}-${startM}-01`, -1);
    const [pY, pM] = prevYmd.split("-");
    candidateDays = candidateDays.concat(await listAvailableDaysForMonth(pY, pM));
  }
  // Fallback to explicit lookback list only if month index failed
  if (candidateDays.length === 0) {
    for (let delta = 0; delta <= maxLookbackDays; delta++) {
      candidateDays.push(addDaysYmd(startYmd, -delta));
    }
  } else {
    candidateDays = candidateDays.slice(0, maxLookbackDays);
  }

  for (const ymd of candidateDays) {
    if (remaining.size === 0) break;
    const [yyyy, mm, dd] = ymd.split("-");
    const dirUrl = `${BRA_ARCHIVE_BASE}/${yyyy}/${mm}/${dd}/xml/`;

    let html = "";
    try {
      const resp = await fetchWithTimeout(dirUrl, {}, 12000);
      if (!resp.ok) continue;
      html = await resp.text();
    } catch {
      continue;
    }

    const hrefs = [...html.matchAll(/href="([^"]+\.xml)"/gi)].map((m) => m[1]);
    if (hrefs.length === 0) continue;

    // Pick newest timestamped XML per remaining massif
    const toFetch = [];
    for (const mk of [...remaining]) {
      const spec = MASSIF_SPECS[mk];
      let bestHref = null;
      let bestName = "";
      for (const href of hrefs) {
        const fname = href.split("/").pop() || "";
        const norm = normToken(fname.replace(/_\d{8,14}\.xml$/i, ""));
        if (spec.tokens.some((tok) => norm === normToken(tok))) {
          if (!bestHref || fname > bestName) {
            bestHref = href;
            bestName = fname;
          }
        }
      }
      if (bestHref) {
        const fullUrl = bestHref.startsWith("http")
          ? bestHref
          : bestHref.startsWith("/")
            ? `https://files.data.gouv.fr${bestHref}`
            : `${dirUrl}${bestHref}`;
        toFetch.push({ mk, fullUrl });
      }
    }

    // Fetch with bounded concurrency (6 workers) so files.data.gouv.fr never drops connections across 36 massifs
    let cursor = 0;
    const workers = Array.from({ length: Math.min(6, toFetch.length) }, async () => {
      while (cursor < toFetch.length) {
        const { mk, fullUrl } = toFetch[cursor++];
        try {
          const r = await fetchWithTimeout(fullUrl, {}, 12000);
          if (!r.ok) continue;
          const xml = await r.text();
          const parsed = parseBeraXml(xml);
          if (parsed && parsed.date) {
            found[mk] = parsed;
            remaining.delete(mk);
          }
        } catch {
          // Ignore single-massif transient error; fallback keeps prior day or baseline
        }
      }
    });
    await Promise.all(workers);
  }

  return found;
}

const DEG2RAD_WIND = Math.PI / 180;
const RAD2DEG_WIND = 180 / Math.PI;

function finiteNonNeg(v) {
  const n = Number(v);
  return Number.isFinite(n) && n >= 0 ? n : null;
}

function finiteAngle(v) {
  const n = Number(v);
  return Number.isFinite(n) ? ((n % 360) + 360) % 360 : null;
}

function blendWindDirections(d1, w1, d2, w2) {
  const a1 = finiteAngle(d1);
  const a2 = finiteAngle(d2);
  if (a1 === null) return a2;
  if (a2 === null) return a1;
  const x = w1 * Math.sin(a1 * DEG2RAD_WIND) + w2 * Math.sin(a2 * DEG2RAD_WIND);
  const y = w1 * Math.cos(a1 * DEG2RAD_WIND) + w2 * Math.cos(a2 * DEG2RAD_WIND);
  if (Math.abs(x) < 1e-9 && Math.abs(y) < 1e-9) return a1;
  return ((Math.atan2(x, y) * RAD2DEG_WIND) + 360) % 360;
}

/**
 * Derive physically calibrated alpine ridge wind at 2000 / 2500 / 3000 m from
 * AROME/ARPEGE 10 m surface wind, 10 m gusts, and 800 / 750 / 700 hPa pressure levels.
 *
 * Guards against underground / boundary-layer-damped pressure levels inside high-alpine
 * AROME orography (e.g. 800 hPa in Belledonne/Mont-Blanc where model DEM > 2100 m) by
 * smoothly referencing free-atmosphere ridge flow (750/700 hPa) with crest friction factors.
 */
function computeMultiLevelWindStep(v10Raw, d10Raw, g10Raw, v800Raw, d800Raw, v750Raw, d750Raw, v700Raw, d700Raw) {
  const v10 = finiteNonNeg(v10Raw) ?? 0;
  const g10 = finiteNonNeg(g10Raw) ?? v10;
  const d10 = finiteAngle(d10Raw);
  const v800 = finiteNonNeg(v800Raw);
  const d800 = finiteAngle(d800Raw);
  const v750 = finiteNonNeg(v750Raw);
  const d750 = finiteAngle(d750Raw);
  const v700 = finiteNonNeg(v700Raw);
  const d700 = finiteAngle(d700Raw);

  const gustFloor2500 = Math.max(v10, 0.58 * g10);
  const gustFloor2000 = Math.max(v10, 0.50 * g10);

  // 3000 m (~700 hPa): ~18% crest friction reduction vs free atmosphere
  const v3000 = v700 !== null ? Math.max(v10, 0.82 * v700) : Math.max(v10, 0.68 * g10);
  const d3000 = d700 !== null ? d700 : (d750 !== null ? d750 : d10);

  // 2500 m (~750 hPa): detect when 750 hPa is damped near/inside model terrain
  let v2500;
  let d2500;
  if (v750 !== null) {
    const ridgeFrom750 = 0.78 * v750;
    const is750Damped = v700 !== null && v700 > 3.0 && v750 < 0.55 * v700;
    if (is750Damped) {
      v2500 = Math.max(ridgeFrom750, gustFloor2500, 0.72 * v3000);
      d2500 = blendWindDirections(d700, 0.7, d750, 0.3);
    } else {
      v2500 = Math.max(v10, ridgeFrom750);
      d2500 = d750 !== null ? d750 : d3000;
    }
  } else {
    v2500 = Math.max(gustFloor2500, 0.78 * v3000);
    d2500 = d3000;
  }

  // 2000 m (~800 hPa): detect when 800 hPa is underground in alpine massifs
  let v2000;
  let d2000;
  if (v800 !== null) {
    const ridgeFrom800 = 0.72 * v800;
    const is800Damped = v2500 > 3.0 && ridgeFrom800 < 0.55 * v2500;
    if (is800Damped) {
      v2000 = Math.max(ridgeFrom800, gustFloor2000, 0.58 * v2500);
      d2000 = blendWindDirections(d2500, 0.75, d800 ?? d10, 0.25);
    } else {
      v2000 = Math.max(v10, ridgeFrom800);
      d2000 = d800 !== null ? d800 : d2500;
    }
  } else {
    v2000 = Math.max(gustFloor2000, 0.65 * v2500);
    d2000 = blendWindDirections(d2500, 0.7, d10, 0.3);
  }

  return { v2000, d2000, v2500, d2500, v3000, d3000 };
}

/**
 * Summarize an hourly wind band into sustained peak speed (top-3-hour mean, robust
 * against 1-hour spikes) and saltation-weighted dominant direction (Liston & Sturm
 * cubic flux above 4 m/s drift threshold, falling back to v^3 on calm periods).
 */
function summarizeWindBand(speeds, dirs) {
  if (!speeds || speeds.length === 0) return { vw: 0, dir: null };
  const sorted = speeds.slice().sort((a, b) => b - a);
  const k = Math.min(3, sorted.length);
  let topSum = 0;
  for (let i = 0; i < k; i++) topSum += sorted[i];
  const vw = topSum / k;

  let wxSalt = 0, wySalt = 0;
  let wxAll = 0, wyAll = 0;
  for (let i = 0; i < speeds.length; i++) {
    const v = speeds[i];
    const d = dirs[i];
    if (d === null || d === undefined || !Number.isFinite(d)) continue;
    const rad = d * DEG2RAD_WIND;
    const s = Math.sin(rad);
    const c = Math.cos(rad);
    const w3 = v * v * v;
    wxAll += w3 * s;
    wyAll += w3 * c;
    if (v > 4.0) {
      const ex = v - 4.0;
      const ws = ex * ex * ex;
      wxSalt += ws * s;
      wySalt += ws * c;
    }
  }
  let dir = null;
  if (Math.abs(wxSalt) > 1e-6 || Math.abs(wySalt) > 1e-6) {
    dir = ((Math.atan2(wxSalt, wySalt) * RAD2DEG_WIND) + 360) % 360;
  } else if (Math.abs(wxAll) > 1e-6 || Math.abs(wyAll) > 1e-6) {
    dir = ((Math.atan2(wxAll, wyAll) * RAD2DEG_WIND) + 360) % 360;
  }
  return {
    vw: Number(vw.toFixed(1)),
    dir: dir !== null ? Math.round(dir) % 360 : null,
  };
}

/**
 * Smoothly interpolate real ridge wind (speed m/s + circular direction deg) at any
 * target elevation zElev across the 2000 / 2500 / 3000 m massif wind bands.
 */
function sampleWindAtElevation(mInfo, zElev, isFcst = false, fallbackInfo = null) {
  const m = mInfo || fallbackInfo || {};
  const fb = fallbackInfo || {};
  const pick = (k, fk) => {
    const key = isFcst ? fk : k;
    const v = m[key];
    if (v !== null && v !== undefined && Number.isFinite(Number(v))) return Number(v);
    const v2 = fb[key];
    if (v2 !== null && v2 !== undefined && Number.isFinite(Number(v2))) return Number(v2);
    return null;
  };
  const vDef = pick("vw", "fcst_vw") ?? Number(m.vw ?? fb.vw ?? 0);
  const dDef = pick("wind_dir", "fcst_wind_dir") ?? Number(m.wind_dir ?? fb.wind_dir ?? 270);
  const v2000 = pick("vw_2000", "fcst_vw_2000") ?? Math.max(0, vDef * 0.72);
  const v2500 = pick("vw_2500", "fcst_vw_2500") ?? vDef;
  const v3000 = pick("vw_3000", "fcst_vw_3000") ?? Math.max(vDef, vDef * 1.18);
  const d2000 = pick("wind_dir_2000", "fcst_wind_dir_2000") ?? dDef;
  const d2500 = pick("wind_dir_2500", "fcst_wind_dir_2500") ?? dDef;
  const d3000 = pick("wind_dir_3000", "fcst_wind_dir_3000") ?? dDef;
  const gust = pick("vw_gust", "fcst_vw_gust") ?? Math.max(vDef, v2500 * 1.25);

  const z = Number.isFinite(Number(zElev)) ? Number(zElev) : 2500;
  let vw, dir, band;
  if (z <= 2000) {
    // Gentle linear attenuation below 2000 m (valley sheltering floor at 0.72x around 1400 m)
    const scale = Math.max(0.72, Math.min(1.0, 1.0 - (2000 - z) / 2150));
    vw = v2000 * scale;
    dir = d2000;
    band = 2000;
  } else if (z <= 2500) {
    const t = (z - 2000) / 500;
    vw = v2000 + t * (v2500 - v2000);
    dir = blendWindDirections(d2000, 1 - t, d2500, t) ?? dDef;
    band = t < 0.5 ? 2000 : 2500;
  } else if (z <= 3000) {
    const t = (z - 2500) / 500;
    vw = v2500 + t * (v3000 - v2500);
    dir = blendWindDirections(d2500, 1 - t, d3000, t) ?? dDef;
    band = t < 0.5 ? 2500 : 3000;
  } else {
    const scale = Math.min(1.12, 1.0 + (z - 3000) / 4500);
    vw = v3000 * scale;
    dir = d3000;
    band = 3000;
  }

  return {
    vw: Number(vw.toFixed(1)),
    dir: Math.round(((dir % 360) + 360) % 360) % 360,
    gust: Number(Math.max(vw, gust).toFixed(1)),
    band,
    source: m.wind_source || fb.wind_source || "arome_10m",
    profile: {
      z2000: { vw: Number(v2000.toFixed(1)), dir: Math.round(d2000) % 360 },
      z2500: { vw: Number(v2500.toFixed(1)), dir: Math.round(d2500) % 360 },
      z3000: { vw: Number(v3000.toFixed(1)), dir: Math.round(d3000) % 360 },
    },
  };
}

/**
 * Fetch 72h Météo-France AROME/ARPEGE multi-level wind (10 m + gusts + 800/750/700 hPa)
 * and snowfall summary for all massifs (chunked by 18), covering both the past 72h live
 * window and the full-day forward J+1/J+2 forecast window (zero extra HTTP calls).
 */
async function fetchLiveAromeSummary(massifKeys, forecastDateYmd = "") {
  const out = {};
  const nowMs = Date.now();
  const cutoffMs = nowMs - 72 * 3600 * 1000;
  // End of ski day (18:00 UTC) on target forecast date so daytime J+2 ridge winds are captured
  const parsedFcstEnd = forecastDateYmd ? Date.parse(`${forecastDateYmd.slice(0, 10)}T18:00:00Z`) : NaN;
  const fcstEndMs = Number.isFinite(parsedFcstEnd) ? parsedFcstEnd : nowMs + 48 * 3600 * 1000;
  const fcstCut72Ms = fcstEndMs - 72 * 3600 * 1000;
  const fcstCut24Ms = fcstEndMs - 24 * 3600 * 1000;
  const chunkSize = 18;
  const hourlyVars =
    "temperature_2m,precipitation,snowfall," +
    "wind_speed_10m,wind_direction_10m,wind_gusts_10m," +
    "wind_speed_800hPa,wind_direction_800hPa," +
    "wind_speed_750hPa,wind_direction_750hPa," +
    "wind_speed_700hPa,wind_direction_700hPa";

  for (let s = 0; s < massifKeys.length; s += chunkSize) {
    const chunk = massifKeys.slice(s, s + chunkSize).filter((k) => MASSIF_SPECS[k]);
    if (chunk.length === 0) continue;
    const lats = chunk.map((k) => MASSIF_SPECS[k].lat).join(",");
    const lons = chunk.map((k) => MASSIF_SPECS[k].lon).join(",");
    const elevs = chunk.map(() => 2500).join(",");
    const url =
      `${OPEN_METEO_MF_URL}?latitude=${lats}&longitude=${lons}&elevation=${elevs}` +
      `&hourly=${hourlyVars}` +
      `&past_days=3&forecast_days=3&wind_speed_unit=ms&timezone=UTC`;

    try {
      const resp = await fetchWithTimeout(url, {}, 12000);
      if (!resp.ok) continue;
      const raw = await resp.json();
      const list = Array.isArray(raw) ? raw : [raw];

      chunk.forEach((mk, idx) => {
        const item = list[idx];
        const h = item?.hourly;
        if (!h || !Array.isArray(h.time)) return;
        const hasPressureLevels =
          Array.isArray(h.wind_speed_750hPa) || Array.isArray(h.wind_speed_700hPa);

        let snow72 = 0;
        let vw10Max = 0;
        let gustMax = 0;
        const lV2000 = [], lD2000 = [], lV2500 = [], lD2500 = [], lV3000 = [], lD3000 = [];

        let fSnow24 = 0;
        let fSnow72 = 0;
        let fGustMax = 0;
        const fV2000 = [], fD2000 = [], fV2500 = [], fD2500 = [], fV3000 = [], fD3000 = [];
        let fTaSum = 0;
        let fTaCount = 0;
        let fCount = 0;

        for (let i = 0; i < h.time.length; i++) {
          const tMs = Date.parse(h.time[i] + "Z");
          if (!Number.isFinite(tMs)) continue;
          const sf = Number(h.snowfall?.[i] || 0);
          const pr = Number(h.precipitation?.[i] || 0);
          const ta = Number(h.temperature_2m?.[i] ?? 0);
          // Open-Meteo snowfall is in cm (1 cm fresh snow ≈ 1 mm SWE); fall back to cold precip (mm) if snowfall missing
          const snowCm = Math.max(0, sf > 0 ? sf : ta <= 1.0 ? pr : 0);
          const v10 = finiteNonNeg(h.wind_speed_10m?.[i]) ?? 0;
          const d10 = finiteAngle(h.wind_direction_10m?.[i]);
          const g10 = finiteNonNeg(h.wind_gusts_10m?.[i]) ?? v10;
          const step = computeMultiLevelWindStep(
            v10,
            d10,
            g10,
            h.wind_speed_800hPa?.[i],
            h.wind_direction_800hPa?.[i],
            h.wind_speed_750hPa?.[i],
            h.wind_direction_750hPa?.[i],
            h.wind_speed_700hPa?.[i],
            h.wind_direction_700hPa?.[i]
          );

          if (tMs >= cutoffMs && tMs <= nowMs + 6 * 3600 * 1000) {
            snow72 += snowCm;
            if (v10 > vw10Max) vw10Max = v10;
            if (g10 > gustMax) gustMax = g10;
            lV2000.push(step.v2000); lD2000.push(step.d2000);
            lV2500.push(step.v2500); lD2500.push(step.d2500);
            lV3000.push(step.v3000); lD3000.push(step.d3000);
          }
          if (tMs >= fcstCut72Ms && tMs <= fcstEndMs) {
            fCount++;
            fSnow72 += snowCm;
            if (g10 > fGustMax) fGustMax = g10;
            fV2000.push(step.v2000); fD2000.push(step.d2000);
            fV2500.push(step.v2500); fD2500.push(step.d2500);
            fV3000.push(step.v3000); fD3000.push(step.d3000);
            if (tMs >= fcstCut24Ms) {
              fSnow24 += snowCm;
              if (Number.isFinite(ta)) {
                fTaSum += ta;
                fTaCount++;
              }
            }
          }
        }

        const b2000 = summarizeWindBand(lV2000, lD2000);
        const b2500 = summarizeWindBand(lV2500, lD2500);
        const b3000 = summarizeWindBand(lV3000, lD3000);
        const entry = {
          snow72: Number(snow72.toFixed(1)),
          vw: b2500.vw,
          vw_10m: Number(vw10Max.toFixed(1)),
          vw_gust: Number(gustMax.toFixed(1)),
          vw_2000: b2000.vw,
          vw_2500: b2500.vw,
          vw_3000: b3000.vw,
          wind_dir: b2500.dir,
          wind_dir_2000: b2000.dir,
          wind_dir_2500: b2500.dir,
          wind_dir_3000: b3000.dir,
          wind_source: hasPressureLevels ? "arome_multilevel" : "arome_10m",
        };
        if (fCount >= 12) {
          const fb2000 = summarizeWindBand(fV2000, fD2000);
          const fb2500 = summarizeWindBand(fV2500, fD2500);
          const fb3000 = summarizeWindBand(fV3000, fD3000);
          entry.fcst_snow24 = Number(fSnow24.toFixed(1));
          entry.fcst_snow72 = Number(fSnow72.toFixed(1));
          entry.fcst_vw = fb2500.vw;
          entry.fcst_vw_gust = Number(fGustMax.toFixed(1));
          entry.fcst_vw_2000 = fb2000.vw;
          entry.fcst_vw_2500 = fb2500.vw;
          entry.fcst_vw_3000 = fb3000.vw;
          entry.fcst_wind_dir = fb2500.dir !== null ? fb2500.dir : entry.wind_dir;
          entry.fcst_wind_dir_2000 = fb2000.dir !== null ? fb2000.dir : entry.fcst_wind_dir;
          entry.fcst_wind_dir_2500 = fb2500.dir !== null ? fb2500.dir : entry.fcst_wind_dir;
          entry.fcst_wind_dir_3000 = fb3000.dir !== null ? fb3000.dir : entry.fcst_wind_dir;
          if (fTaCount > 0) entry.fcst_ta24 = Number((fTaSum / fTaCount).toFixed(1));
        }
        out[mk] = entry;
      });
    } catch {
      // Continue with remaining chunks
    }
  }
  return out;
}

function computeRepresentativeBulletinDate(massifs) {
  // Prefer massifs that carry real bulletin metadata (date_validite or accidentel) so missing/fallback massifs never spoof the date.
  const realDates = massifs
    .filter((m) => m && m.date && (m.date_validite || m.accidentel))
    .map((m) => m.date)
    .sort();
  const pool = realDates.length > 0 ? realDates : massifs.filter((m) => m && m.date).map((m) => m.date).sort();
  if (pool.length === 0) return "";
  return pool[Math.floor(pool.length / 2)];
}

function computeRepresentativeValidDate(massifs) {
  // Canonical validity date (e.g. Dec 18 16:00 bulletin -> "2026-12-19"), median across real bulletins.
  const validDates = massifs
    .map((m) => getMassifValidDate(m))
    .filter(Boolean)
    .sort();
  if (validDates.length === 0) return "";
  return validDates[Math.floor(validDates.length / 2)];
}

function computeRepresentativeForecastDate(massifs, fallbackValidDate = "") {
  const j2Dates = massifs
    .map((m) => (m && m.date_r_j2 ? String(m.date_r_j2).slice(0, 10) : ""))
    .filter((s) => /^\d{4}-\d{2}-\d{2}$/.test(s))
    .sort();
  if (j2Dates.length > 0) return j2Dates[Math.floor(j2Dates.length / 2)];
  const vd = fallbackValidDate || computeRepresentativeValidDate(massifs);
  return vd ? addDaysYmd(vd, 1) : "";
}

/**
 * Compute per-massif coverage against expectedValidDate across active massifs (those with a real recent bulletin).
 * Prevents staggered Météo-France regional offices (e.g. Grenoble vs Chamonix) from being left behind once >50% publish.
 */
function computeCoverageStats(massifs, expectedValidDate) {
  const active = massifs.filter((m) => Boolean(getMassifValidDate(m)));
  const laggingKeys = [];
  let upToDateCount = 0;
  for (const m of active) {
    const vd = getMassifValidDate(m);
    if (expectedValidDate && vd >= expectedValidDate) {
      upToDateCount++;
    } else {
      laggingKeys.push(m.key);
    }
  }
  const activeMassifCount = active.length;
  const allUpToDate = activeMassifCount > 0 && upToDateCount === activeMassifCount;
  return { activeMassifCount, upToDateCount, allUpToDate, laggingKeys };
}

function isInDailyPublishWindow(now = new Date()) {
  const p = getParisNowParts(now);
  const mins = p.hour * 60 + p.minute;
  // Météo-France regional centres publish staggered bulletins between 15:45 and 19:00 Europe/Paris
  return mins >= 15 * 60 + 45 && mins <= 19 * 60;
}

function ymdToEpochDays(ymd) {
  if (!ymd || typeof ymd !== "string" || ymd.length < 10) return null;
  const parts = ymd.slice(0, 10).split("-").map(Number);
  if (parts.length !== 3 || parts.some((n) => !Number.isFinite(n))) return null;
  return Math.floor(Date.UTC(parts[0], parts[1] - 1, parts[2]) / 86400000);
}

/**
 * Merge `(valid_date -> rmax)` entries into `history` and prune dates older than `maxDays`
 * behind the newest stored date so the Firestore snapshot stays bounded (< 6 KB).
 */
function mergeDangerHistory(history, incomingByMassif, maxDays = 14) {
  if (!incomingByMassif || typeof incomingByMassif !== "object") return history;
  let newestDay = -Infinity;
  for (const [mk, entries] of Object.entries(incomingByMassif)) {
    if (!entries || typeof entries !== "object") continue;
    if (!history[mk] || typeof history[mk] !== "object") history[mk] = {};
    for (const [d, rawVal] of Object.entries(entries)) {
      const ed = ymdToEpochDays(d);
      const v = toDangerOrNull(rawVal);
      if (ed === null || v === null) continue;
      history[mk][d.slice(0, 10)] = v;
      if (ed > newestDay) newestDay = ed;
    }
  }
  for (const entries of Object.values(history)) {
    if (!entries || typeof entries !== "object") continue;
    for (const d of Object.keys(entries)) {
      const ed = ymdToEpochDays(d);
      if (ed !== null && ed > newestDay) newestDay = ed;
    }
  }
  if (Number.isFinite(newestDay) && maxDays > 0) {
    const cutoff = newestDay - maxDays;
    for (const entries of Object.values(history)) {
      if (!entries || typeof entries !== "object") continue;
      for (const d of Object.keys(entries)) {
        const ed = ymdToEpochDays(d);
        if (ed === null || ed < cutoff) delete entries[d];
      }
    }
  }
  return history;
}

function recordMassifHistory(history, massifs, maxDays = 14) {
  const incoming = {};
  for (const m of massifs || []) {
    if (!m || !m.key) continue;
    const vd = getMassifValidDate(m);
    const r = toDangerOrNull(m.rmax ?? Math.max(Number(m.r1 || 0), Number(m.r2 || 0)));
    if (vd && r !== null) {
      incoming[m.key] = { [vd]: r };
    }
  }
  return mergeDangerHistory(history, incoming, maxDays);
}

function recordForecastHistory(fcstHistory, massifs, maxDays = 14) {
  const incoming = {};
  for (const m of massifs || []) {
    if (!m || !m.key) continue;
    const fd = m.date_r_j2 ? String(m.date_r_j2).slice(0, 10) : "";
    const r = toDangerOrNull(m.r_j2);
    if (fd && /^\d{4}-\d{2}-\d{2}$/.test(fd) && r !== null) {
      incoming[m.key] = { [fd]: r };
    }
  }
  return mergeDangerHistory(fcstHistory, incoming, maxDays);
}

/**
 * Evaluate realized J+2 forecast skill against actual observed BERA danger levels
 * stored in the rolling Firestore history.
 */
function computeForecastSkillSummary(fcstHistory, dangerHistory) {
  let nPairs = 0;
  let exact = 0;
  let within1 = 0;
  let absErrSum = 0;
  let biasSum = 0;
  const datesSet = new Set();

  for (const [mk, fMap] of Object.entries(fcstHistory || {})) {
    const oMap = dangerHistory && dangerHistory[mk];
    if (!fMap || !oMap) continue;
    for (const [d, rawPred] of Object.entries(fMap)) {
      const pred = toDangerOrNull(rawPred);
      const obs = toDangerOrNull(oMap[d]);
      if (pred === null || obs === null) continue;
      const err = pred - obs;
      nPairs++;
      if (err === 0) exact++;
      if (Math.abs(err) <= 1) within1++;
      absErrSum += Math.abs(err);
      biasSum += err;
      datesSet.add(d);
    }
  }

  return {
    n_pairs: nPairs,
    n_days: datesSet.size,
    exact_match_pct: nPairs > 0 ? Number(((100 * exact) / nPairs).toFixed(1)) : null,
    within_1_pct: nPairs > 0 ? Number(((100 * within1) / nPairs).toFixed(1)) : null,
    mae: nPairs > 0 ? Number((absErrSum / nPairs).toFixed(3)) : null,
    bias: nPairs > 0 ? Number((biasSum / nPairs).toFixed(3)) : null,
  };
}

function countHistoryDays(history) {
  const uniq = new Set();
  for (const entries of Object.values(history || {})) {
    if (!entries || typeof entries !== "object") continue;
    for (const d of Object.keys(entries)) {
      if (d && d.length >= 10) uniq.add(d.slice(0, 10));
    }
  }
  return uniq.size;
}

/**
 * Compute strictly causal 4-feature BERA danger trends matching `nivodiff.data.bera_text.build_bera_enriched_table`:
 *   - bera_trend_1d: r(T) - r(T-1d)  (0 if T-1d missing)
 *   - bera_trend_3d: r(T) - mean(r(T-3d..T-1d))  (0 if none)
 *   - bera_max_3d: max(r(T-3d..T))
 *   - bera_days_ge3_7d: fraction of days in [T-6d..T] with r >= 3
 */
function computeBeraTrendForMassif(histMap, currentValidDate, currentRmax) {
  const rCur = toDangerOrNull(currentRmax) ?? 2;
  const dCur = ymdToEpochDays(currentValidDate);
  if (dCur === null || !histMap || typeof histMap !== "object") {
    return {
      bera_trend_1d: 0,
      bera_trend_3d: 0,
      bera_max_3d: rCur,
      bera_days_ge3_7d: rCur >= 3 ? 1 : 0,
      history_days: 0,
    };
  }
  let prev1 = null;
  const prev3 = [];
  const win3 = [rCur];
  let ge3 = rCur >= 3 ? 1 : 0;
  let tot7 = 1;
  let histCount = 0;

  for (const [dStr, rawVal] of Object.entries(histMap)) {
    const ed = ymdToEpochDays(dStr);
    const rv = toDangerOrNull(rawVal);
    if (ed === null || rv === null) continue;
    const gap = dCur - ed;
    if (gap <= 0 || gap > 6) continue;
    histCount++;
    if (gap === 1) prev1 = rv;
    if (gap <= 3) {
      prev3.push(rv);
      win3.push(rv);
    }
    tot7++;
    if (rv >= 3) ge3++;
  }

  const trend1d = prev1 !== null ? rCur - prev1 : 0;
  const trend3d = prev3.length > 0 ? rCur - prev3.reduce((a, b) => a + b, 0) / prev3.length : 0;
  const max3d = Math.max(...win3);
  const daysGe3 = ge3 / Math.max(tot7, 1);

  return {
    bera_trend_1d: Number(trend1d.toFixed(4)),
    bera_trend_3d: Number(trend3d.toFixed(4)),
    bera_max_3d: Number(max3d.toFixed(4)),
    bera_days_ge3_7d: Number(daysGe3.toFixed(4)),
    history_days: histCount + 1,
  };
}

/**
 * One-time bootstrap helper: fetch the last `days` calendar days from data.gouv.fr open archive
 * to populate Firestore's rolling 14-day history on first deploy (never needed once warm).
 */
async function fetchHistoryBackfillFromDataGouv(massifKeys, referenceYmd, days = 8) {
  const out = {};
  for (let delta = 1; delta <= days; delta++) {
    const ymd = addDaysYmd(referenceYmd, -delta);
    const [yyyy, mm, dd] = ymd.split("-");
    const dirUrl = `${BRA_ARCHIVE_BASE}/${yyyy}/${mm}/${dd}/xml/`;
    let html = "";
    try {
      const resp = await fetchWithTimeout(dirUrl, {}, 10000);
      if (!resp.ok) continue;
      html = await resp.text();
    } catch {
      continue;
    }
    const hrefs = [...html.matchAll(/href="([^"]+\.xml)"/gi)].map((m) => m[1]);
    if (hrefs.length === 0) continue;

    const toFetch = [];
    for (const mk of massifKeys) {
      const spec = MASSIF_SPECS[mk];
      if (!spec) continue;
      let bestHref = null;
      let bestName = "";
      for (const href of hrefs) {
        const fname = href.split("/").pop() || "";
        const norm = normToken(fname.replace(/_\d{8,14}\.xml$/i, ""));
        if (spec.tokens.some((tok) => norm === normToken(tok))) {
          if (!bestHref || fname > bestName) {
            bestHref = href;
            bestName = fname;
          }
        }
      }
      if (bestHref) {
        const fullUrl = bestHref.startsWith("http")
          ? bestHref
          : bestHref.startsWith("/")
            ? `https://files.data.gouv.fr${bestHref}`
            : `${dirUrl}${bestHref}`;
        toFetch.push({ mk, fullUrl });
      }
    }

    let cursor = 0;
    const workers = Array.from({ length: Math.min(8, toFetch.length) }, async () => {
      while (cursor < toFetch.length) {
        const { mk, fullUrl } = toFetch[cursor++];
        try {
          const r = await fetchWithTimeout(fullUrl, {}, 10000);
          if (!r.ok) continue;
          const parsed = parseBeraXml(await r.text());
          const vd = getMassifValidDate(parsed);
          const rm = parsed ? toDangerOrNull(parsed.rmax) : null;
          if (vd && rm !== null) {
            if (!out[mk]) out[mk] = {};
            out[mk][vd] = rm;
          }
        } catch {
          // Ignore transient single-file errors during backfill
        }
      }
    });
    await Promise.all(workers);
  }
  return out;
}

/**
 * Create a live BRA manager bound to the static baseline metadata.
 */
const FS_METADATA_URL =
  "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token";

function createBraManager(baseMeta, opts = {}) {
  const projectId = opts.projectId || process.env.GOOGLE_CLOUD_PROJECT || process.env.GCLOUD_PROJECT || process.env.GCP_PROJECT || "";
  const databaseId = opts.databaseId || process.env.FIRESTORE_DATABASE_ID || "nivodiff-db";
  const firestoreEnabled =
    Boolean(projectId) &&
    (opts.firestoreEnabled !== undefined
      ? Boolean(opts.firestoreEnabled)
      : Boolean(process.env.K_SERVICE) && process.env.BRA_CACHE_DISABLED !== "1");

  const baseMassifs = baseMeta.massifs.map((m) => {
    const rec = {
      ...m,
      aspects: Array.isArray(m.aspects) ? m.aspects.slice() : ASPECTS_8.slice(),
      loc1: m.loc1 || "",
      loc2: m.loc2 || "",
      accidentel: m.accidentel || "",
      titre: m.titre || "",
      snowline_n: m.snowline_n || 0,
      snowline_s: m.snowline_s || 0,
    };
    rec.valid_date = getMassifValidDate(rec);
    return rec;
  });
  const baseCritSets = baseMassifs.map((m) => new Set(m.aspects));

  const initValidDate = computeRepresentativeValidDate(baseMassifs);
  const state = {
    baseMassifs,
    baseCritSets,
    liveMassifs: baseMassifs.map((m) => ({ ...m, aspects: m.aspects.slice() })),
    liveCritSets: baseMassifs.map((m) => new Set(m.aspects)),
    version: `base-${initValidDate || baseMeta.target_date || "init"}`,
    lastCheckedMs: 0,
    lastSuccessMs: 0,
    lastMeteoMs: 0,
    lastCycleChecked: "",
    latestBulletinDate: computeRepresentativeBulletinDate(baseMassifs),
    latestValidDate: initValidDate,
    latestForecastDate: baseMeta.forecast_date || computeRepresentativeForecastDate(baseMassifs, initValidDate),
    source: "baseline",
    status: "initial",
    meteoUpdated: false,
    persistedAtIso: null,
    hydratedFromCache: false,
    inFlight: null,
    aromeInFlight: null,
    hydratePromise: null,
    hydrateSettled: false,
    gridRevisionTag: baseMeta.grid_patch_id || "",
    dangerHistory: recordMassifHistory({}, baseMassifs, 14),
    forecastHistory: recordForecastHistory({}, baseMassifs, 14),
    backfillInFlight: null,
  };

  let cachedToken = null;
  let tokenExpiresAt = 0;

  async function getFirestoreToken() {
    const now = Date.now();
    if (cachedToken && now < tokenExpiresAt - 60_000) return cachedToken;
    const ac = new AbortController();
    const t = setTimeout(() => ac.abort(), 3000);
    if (t.unref) t.unref();
    try {
      const res = await fetch(FS_METADATA_URL, {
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

  function firestoreDocUrl() {
    return `https://firestore.googleapis.com/v1/projects/${projectId}/databases/${databaseId}/documents/bra_cache/latest`;
  }

  function buildCacheSnapshot() {
    recordMassifHistory(state.dangerHistory, state.liveMassifs, 14);
    recordForecastHistory(state.forecastHistory, state.liveMassifs, 14);
    return {
      savedAtIso: new Date().toISOString(),
      source: state.source,
      lastMeteoMs: state.lastMeteoMs || 0,
      meteoUpdated: Boolean(state.meteoUpdated),
      dangerHistory: state.dangerHistory,
      forecastHistory: state.forecastHistory,
      massifs: state.liveMassifs.map((m) => ({
        key: m.key,
        r1: m.r1,
        r2: m.r2,
        rmax: m.rmax,
        r1_init: m.r1_init ?? null,
        evol1: m.evol1 ?? null,
        r2_init: m.r2_init ?? null,
        evol2: m.evol2 ?? null,
        alt: m.alt,
        loc1: m.loc1 || "",
        loc2: m.loc2 || "",
        commentaire: m.commentaire || "",
        r_j2: m.r_j2 ?? null,
        date_r_j2: m.date_r_j2 || "",
        commentaire_j2: m.commentaire_j2 || "",
        fcst_danger: m.fcst_danger ?? m.r_j2 ?? m.rmax,
        date: m.date || "",
        date_bulletin: m.date_bulletin || "",
        date_validite: m.date_validite || "",
        date_diffusion: m.date_diffusion || "",
        aspects: Array.isArray(m.aspects) ? m.aspects : ASPECTS_8.slice(),
        accidentel: m.accidentel || "",
        titre: m.titre || "",
        sat1: m.sat1 ?? null,
        sat2: m.sat2 ?? null,
        snowline_n: m.snowline_n || 0,
        snowline_s: m.snowline_s || 0,
        snow72: m.snow72,
        vw: m.vw,
        vw_10m: m.vw_10m,
        vw_gust: m.vw_gust,
        vw_2000: m.vw_2000,
        vw_2500: m.vw_2500,
        vw_3000: m.vw_3000,
        wind_dir: m.wind_dir,
        wind_dir_2000: m.wind_dir_2000,
        wind_dir_2500: m.wind_dir_2500,
        wind_dir_3000: m.wind_dir_3000,
        wind_source: m.wind_source || "",
        fcst_snow24: m.fcst_snow24,
        fcst_snow72: m.fcst_snow72,
        fcst_vw: m.fcst_vw,
        fcst_vw_gust: m.fcst_vw_gust,
        fcst_vw_2000: m.fcst_vw_2000,
        fcst_vw_2500: m.fcst_vw_2500,
        fcst_vw_3000: m.fcst_vw_3000,
        fcst_wind_dir: m.fcst_wind_dir,
        fcst_wind_dir_2000: m.fcst_wind_dir_2000,
        fcst_wind_dir_2500: m.fcst_wind_dir_2500,
        fcst_wind_dir_3000: m.fcst_wind_dir_3000,
        fcst_ta24: m.fcst_ta24,
      })),
    };
  }

  function computeVersion() {
    const sig =
      `${state.gridRevisionTag || ""}|` +
      state.liveMassifs
        .map(
          (m) =>
            `${m.key}:${m.valid_date || m.date}:${m.date_diffusion || ""}:${m.r1}-${m.r2}-${m.rmax ?? ""}-${m.r_j2 ?? ""}-${m.alt}-${m.loc1 || ""}-${m.loc2 || ""}:` +
            `${m.snowline_n || 0}-${m.snowline_s || 0}:${m.aspects.join("")}:` +
            `${Math.round(m.snow72 || 0)}-${Math.round(m.wind_dir ?? 270)}-${Math.round((m.vw || 0) * 10)}:` +
            `${Math.round(m.fcst_snow72 || 0)}-${Math.round(m.fcst_wind_dir ?? 270)}`
        )
        .join("|");
    // Simple fast deterministic hex hash
    let h = 2166136261;
    for (let i = 0; i < sig.length; i++) {
      h ^= sig.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return `${state.latestValidDate || state.latestBulletinDate || "base"}-${(h >>> 0).toString(36)}`;
  }

  /**
   * Update the baseline massifs after a live SNOWPACK grid hot-reload while preserving
   * live Météo-France BRA bulletins and AROME weather in `state.liveMassifs`.
   */
  function updateBaselineMassifs(newMassifs, gridRevisionTag = "") {
    if (!Array.isArray(newMassifs) || newMassifs.length !== baseMassifs.length) {
      throw new Error("updateBaselineMassifs: massif count mismatch");
    }
    for (let i = 0; i < baseMassifs.length; i++) {
      const m = newMassifs[i];
      const prevBase = baseMassifs[i];
      if (!m || m.key !== prevBase.key) {
        throw new Error(`updateBaselineMassifs: key mismatch at ${i}`);
      }
      const nextBase = {
        ...m,
        aspects: Array.isArray(m.aspects) ? m.aspects.slice() : ASPECTS_8.slice(),
        loc1: m.loc1 || "",
        loc2: m.loc2 || "",
        accidentel: m.accidentel || "",
        titre: m.titre || "",
        snowline_n: m.snowline_n || 0,
        snowline_s: m.snowline_s || 0,
        lat_mid: prevBase.lat_mid,
        lon_mid: prevBase.lon_mid,
      };
      nextBase.valid_date = getMassifValidDate(nextBase);
      baseMassifs[i] = nextBase;
      baseCritSets[i] = new Set(nextBase.aspects);
    }
    state.baseMassifs = baseMassifs;
    state.baseCritSets = baseCritSets;
    state.gridRevisionTag = String(gridRevisionTag || "");
    state.version = computeVersion();
    return state.version;
  }

  function applyUpdates(fetched, arome, sourceUsed, updateOpts = {}) {
    let appliedBra = 0;
    const hasArome = arome && Object.keys(arome).length > 0;
    state.liveMassifs = baseMassifs.map((bm, idx) => {
      const prev = state.liveMassifs[idx] || bm;
      const bRaw = fetched ? fetched[bm.key] : null;
      const prevValid = getMassifValidDate(prev);
      const rawValid = getMassifValidDate(bRaw);
      const isNewerOrAmended =
        bRaw &&
        (!prevValid ||
          (rawValid && rawValid > prevValid) ||
          (rawValid &&
            rawValid === prevValid &&
            (!prev.date_diffusion || !bRaw.date_diffusion || bRaw.date_diffusion >= prev.date_diffusion)));
      const b = isNewerOrAmended ? bRaw : null;
      if (b) appliedBra++;
      const met = hasArome ? arome[bm.key] : null;
      const nextRJ2 = b ? (b.r_j2 ?? null) : (prev.r_j2 ?? null);
      const nextRmax = b ? b.rmax : prev.rmax;
      const merged = {
        ...prev,
        ...(b
          ? {
              r1: b.r1,
              r2: b.r2,
              rmax: b.rmax,
              r1_init: b.r1_init ?? null,
              evol1: b.evol1 ?? null,
              r2_init: b.r2_init ?? null,
              evol2: b.evol2 ?? null,
              alt: b.alt,
              loc1: b.loc1,
              loc2: b.loc2,
              commentaire: b.commentaire || "",
              r_j2: nextRJ2,
              date_r_j2: b.date_r_j2 || prev.date_r_j2 || "",
              commentaire_j2: b.commentaire_j2 || "",
              fcst_danger: nextRJ2 ?? nextRmax,
              date: b.date || prev.date,
              date_bulletin: b.date_bulletin || prev.date_bulletin || "",
              date_validite: b.date_validite || prev.date_validite || "",
              date_diffusion: b.date_diffusion || prev.date_diffusion || "",
              aspects: Array.isArray(b.aspects) && b.aspects.length ? b.aspects : prev.aspects,
              accidentel: b.accidentel || prev.accidentel || "",
              titre: b.titre || prev.titre || "",
              sat1: b.sat1,
              sat2: b.sat2,
              snowline_n: b.snowline_n ?? prev.snowline_n ?? 0,
              snowline_s: b.snowline_s ?? prev.snowline_s ?? 0,
            }
          : {}),
        ...(met
          ? {
              snow72: met.snow72,
              vw: met.vw,
              ...(Number.isFinite(met.vw_10m) ? { vw_10m: met.vw_10m } : {}),
              ...(Number.isFinite(met.vw_gust) ? { vw_gust: met.vw_gust } : {}),
              ...(Number.isFinite(met.vw_2000) ? { vw_2000: met.vw_2000 } : {}),
              ...(Number.isFinite(met.vw_2500) ? { vw_2500: met.vw_2500 } : {}),
              ...(Number.isFinite(met.vw_3000) ? { vw_3000: met.vw_3000 } : {}),
              wind_dir: met.wind_dir !== null && met.wind_dir !== undefined ? met.wind_dir : prev.wind_dir,
              ...(met.wind_dir_2000 != null ? { wind_dir_2000: met.wind_dir_2000 } : {}),
              ...(met.wind_dir_2500 != null ? { wind_dir_2500: met.wind_dir_2500 } : {}),
              ...(met.wind_dir_3000 != null ? { wind_dir_3000: met.wind_dir_3000 } : {}),
              ...(met.wind_source ? { wind_source: met.wind_source } : {}),
              ...(Number.isFinite(met.fcst_snow24) ? { fcst_snow24: met.fcst_snow24 } : {}),
              ...(Number.isFinite(met.fcst_snow72) ? { fcst_snow72: met.fcst_snow72 } : {}),
              ...(Number.isFinite(met.fcst_vw) ? { fcst_vw: met.fcst_vw } : {}),
              ...(Number.isFinite(met.fcst_vw_gust) ? { fcst_vw_gust: met.fcst_vw_gust } : {}),
              ...(Number.isFinite(met.fcst_vw_2000) ? { fcst_vw_2000: met.fcst_vw_2000 } : {}),
              ...(Number.isFinite(met.fcst_vw_2500) ? { fcst_vw_2500: met.fcst_vw_2500 } : {}),
              ...(Number.isFinite(met.fcst_vw_3000) ? { fcst_vw_3000: met.fcst_vw_3000 } : {}),
              ...(met.fcst_wind_dir !== null && met.fcst_wind_dir !== undefined
                ? { fcst_wind_dir: met.fcst_wind_dir }
                : {}),
              ...(met.fcst_wind_dir_2000 != null ? { fcst_wind_dir_2000: met.fcst_wind_dir_2000 } : {}),
              ...(met.fcst_wind_dir_2500 != null ? { fcst_wind_dir_2500: met.fcst_wind_dir_2500 } : {}),
              ...(met.fcst_wind_dir_3000 != null ? { fcst_wind_dir_3000: met.fcst_wind_dir_3000 } : {}),
              ...(Number.isFinite(met.fcst_ta24) ? { fcst_ta24: met.fcst_ta24 } : {}),
            }
          : {}),
      };
      merged.valid_date = getMassifValidDate(merged);
      if (merged.fcst_danger == null) merged.fcst_danger = merged.r_j2 ?? merged.rmax;
      return merged;
    });
    state.liveCritSets = state.liveMassifs.map((m) => new Set(m.aspects));
    recordMassifHistory(state.dangerHistory, state.liveMassifs, 14);
    recordForecastHistory(state.forecastHistory, state.liveMassifs, 14);
    state.latestBulletinDate = computeRepresentativeBulletinDate(state.liveMassifs);
    state.latestValidDate = computeRepresentativeValidDate(state.liveMassifs);
    state.latestForecastDate = computeRepresentativeForecastDate(state.liveMassifs, state.latestValidDate);
    if (sourceUsed) state.source = sourceUsed;
    if (hasArome) {
      state.meteoUpdated = true;
      const ts =
        updateOpts && Number.isFinite(updateOpts.meteoTimestampMs) ? Number(updateOpts.meteoTimestampMs) : Date.now();
      if (ts > 0) state.lastMeteoMs = Math.max(state.lastMeteoMs, ts);
    }
    state.version = computeVersion();
    return appliedBra;
  }

  async function fetchSnapshotFromPersistence(timeoutMs = 5000) {
    if (typeof opts.persistLoadFn === "function") {
      try {
        const snap = await opts.persistLoadFn();
        return { ok: true, snap: snap || null };
      } catch (err) {
        return { ok: false, snap: null, error: err && err.message ? err.message : String(err) };
      }
    }
    if (!firestoreEnabled) return { ok: true, snap: null };
    try {
      const token = await getFirestoreToken();
      if (!token) return { ok: false, snap: null, error: "metadata token unavailable" };
      const ac = new AbortController();
      const t = setTimeout(() => ac.abort(), timeoutMs);
      if (t.unref) t.unref();
      try {
        const res = await fetch(firestoreDocUrl(), {
          headers: { Authorization: `Bearer ${token}` },
          signal: ac.signal,
        });
        if (res.status === 404) return { ok: true, snap: null };
        if (!res.ok) return { ok: false, snap: null, error: `HTTP ${res.status}` };
        const doc = await res.json();
        const raw = doc && doc.fields && doc.fields.payloadJson && doc.fields.payloadJson.stringValue;
        return { ok: true, snap: raw ? JSON.parse(raw) : null };
      } finally {
        clearTimeout(t);
      }
    } catch (err) {
      return { ok: false, snap: null, error: err && err.message ? err.message : String(err) };
    }
  }

  async function saveSnapshotToFirestore() {
    // Read-before-write guard: never clobber persisted rolling BERA history before hydrating it first!
    if (!state.hydratedFromCache && (firestoreEnabled || typeof opts.persistLoadFn === "function")) {
      await hydrateFromFirestore().catch(() => {});
      if (!state.hydratedFromCache) {
        console.warn("[BRA Cache] Skipping Firestore write: prior history not hydrated yet");
        return false;
      }
    }
    const snap = buildCacheSnapshot();
    if (typeof opts.persistSaveFn === "function") {
      try {
        await opts.persistSaveFn(snap);
        state.persistedAtIso = snap.savedAtIso;
        return true;
      } catch {
        return false;
      }
    }
    if (!firestoreEnabled) return false;
    try {
      const token = await getFirestoreToken();
      if (!token) return false;
      const ac = new AbortController();
      const t = setTimeout(() => ac.abort(), 5000);
      if (t.unref) t.unref();
      try {
        const res = await fetch(firestoreDocUrl(), {
          method: "PATCH",
          headers: {
            Authorization: `Bearer ${token}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            fields: {
              latestValidDate: { stringValue: String(state.latestValidDate || "") },
              updatedAtIso: { stringValue: snap.savedAtIso },
              payloadJson: { stringValue: JSON.stringify(snap) },
            },
          }),
          signal: ac.signal,
        });
        if (!res.ok) return false;
        state.persistedAtIso = snap.savedAtIso;
        return true;
      } finally {
        clearTimeout(t);
      }
    } catch {
      return false;
    }
  }

  async function hydrateFromFirestore() {
    if (state.hydratePromise) return state.hydratePromise;
    let shouldResetPromise = false;
    state.hydratePromise = (async () => {
      try {
        const fetched = await fetchSnapshotFromPersistence(5000);
        if (!fetched.ok) {
          shouldResetPromise = true;
          console.warn(`[BRA Cache] Hydrate failed (${fetched.error || "unknown"}); will retry`);
          return false;
        }
        const snap = fetched.snap;
        if (!snap || !Array.isArray(snap.massifs) || snap.massifs.length === 0) {
          state.hydratedFromCache = true;
          return false;
        }

        if (snap.dangerHistory && typeof snap.dangerHistory === "object") {
          mergeDangerHistory(state.dangerHistory, snap.dangerHistory, 14);
        }
        if (snap.forecastHistory && typeof snap.forecastHistory === "object") {
          mergeDangerHistory(state.forecastHistory, snap.forecastHistory, 14);
        }
        const byKey = {};
        const metByKey = {};
        for (const m of snap.massifs) {
          if (m && m.key) {
            byKey[m.key] = m;
            if (Number.isFinite(m.snow72) && Number.isFinite(m.vw)) {
              metByKey[m.key] = {
                snow72: m.snow72,
                vw: m.vw,
                ...(Number.isFinite(m.vw_10m) ? { vw_10m: m.vw_10m } : {}),
                ...(Number.isFinite(m.vw_gust) ? { vw_gust: m.vw_gust } : {}),
                ...(Number.isFinite(m.vw_2000) ? { vw_2000: m.vw_2000 } : {}),
                ...(Number.isFinite(m.vw_2500) ? { vw_2500: m.vw_2500 } : {}),
                ...(Number.isFinite(m.vw_3000) ? { vw_3000: m.vw_3000 } : {}),
                wind_dir: m.wind_dir ?? null,
                ...(m.wind_dir_2000 != null ? { wind_dir_2000: m.wind_dir_2000 } : {}),
                ...(m.wind_dir_2500 != null ? { wind_dir_2500: m.wind_dir_2500 } : {}),
                ...(m.wind_dir_3000 != null ? { wind_dir_3000: m.wind_dir_3000 } : {}),
                ...(m.wind_source ? { wind_source: m.wind_source } : {}),
                ...(Number.isFinite(m.fcst_snow24) ? { fcst_snow24: m.fcst_snow24 } : {}),
                ...(Number.isFinite(m.fcst_snow72) ? { fcst_snow72: m.fcst_snow72 } : {}),
                ...(Number.isFinite(m.fcst_vw) ? { fcst_vw: m.fcst_vw } : {}),
                ...(Number.isFinite(m.fcst_vw_gust) ? { fcst_vw_gust: m.fcst_vw_gust } : {}),
                ...(Number.isFinite(m.fcst_vw_2000) ? { fcst_vw_2000: m.fcst_vw_2000 } : {}),
                ...(Number.isFinite(m.fcst_vw_2500) ? { fcst_vw_2500: m.fcst_vw_2500 } : {}),
                ...(Number.isFinite(m.fcst_vw_3000) ? { fcst_vw_3000: m.fcst_vw_3000 } : {}),
                ...(m.fcst_wind_dir !== null && m.fcst_wind_dir !== undefined
                  ? { fcst_wind_dir: m.fcst_wind_dir }
                  : {}),
                ...(m.fcst_wind_dir_2000 != null ? { fcst_wind_dir_2000: m.fcst_wind_dir_2000 } : {}),
                ...(m.fcst_wind_dir_2500 != null ? { fcst_wind_dir_2500: m.fcst_wind_dir_2500 } : {}),
                ...(m.fcst_wind_dir_3000 != null ? { fcst_wind_dir_3000: m.fcst_wind_dir_3000 } : {}),
                ...(Number.isFinite(m.fcst_ta24) ? { fcst_ta24: m.fcst_ta24 } : {}),
              };
            }
          }
        }
        const savedMs = snap.savedAtIso ? Date.parse(snap.savedAtIso) : 0;
        const rawSnapMeteoMs = Number(snap.lastMeteoMs);
        const snapMeteoMs =
          Number.isFinite(rawSnapMeteoMs) && rawSnapMeteoMs > 0
            ? rawSnapMeteoMs
            : snap.meteoUpdated && Number.isFinite(savedMs) && savedMs > 0
            ? savedMs
            : 0;
        const applied = applyUpdates(
          byKey,
          snap.meteoUpdated ? metByKey : {},
          snap.source || "firestore-cache",
          { meteoTimestampMs: snapMeteoMs }
        );
        if (snapMeteoMs > 0) {
          state.lastMeteoMs = Math.max(state.lastMeteoMs, snapMeteoMs);
          state.meteoUpdated = true;
        }
        state.hydratedFromCache = true;
        state.persistedAtIso = snap.savedAtIso || null;
        const now = new Date();
        const cycle = getExpectedBraCycle(now);
        const cov = computeCoverageStats(state.liveMassifs, cycle.expectedValidDate);
        if (applied > 0 && cov.allUpToDate) {
          state.lastSuccessMs = savedMs || Date.now();
          state.lastCheckedMs = savedMs || Date.now();
          state.lastCycleChecked = cycle.expectedValidDate;
          state.status = "ok";
        }
        console.log(
          `[BRA Cache] Hydrated ${applied} massifs from Firestore ` +
            `(historyDays=${countHistoryDays(state.dangerHistory)}, ` +
            `upToDate=${cov.upToDateCount}/${cov.activeMassifCount} for ${cycle.expectedValidDate}, version=${state.version})`
        );
        return applied > 0 || countHistoryDays(state.dangerHistory) > 0;
      } finally {
        state.hydrateSettled = true;
        if (shouldResetPromise) {
          state.hydratePromise = null;
        }
      }
    })();
    return state.hydratePromise;
  }

  function needsRefresh(now = new Date()) {
    const cycle = getExpectedBraCycle(now);
    const nowMs = now.getTime();
    if (state.lastCheckedMs === 0) return true;

    // New post-16h Paris cycle started!
    if (state.lastCycleChecked !== cycle.expectedValidDate) return true;

    // Check per-massif completeness: even if >50% of massifs published, keep polling lagging offices (e.g. Isère/Pyrénées-Est)!
    const cov = computeCoverageStats(state.liveMassifs, cycle.expectedValidDate);
    if (!cov.allUpToDate) {
      const intervalMs = isInDailyPublishWindow(now) ? 2 * 60 * 1000 : 15 * 60 * 1000;
      return nowMs - state.lastCheckedMs >= intervalMs;
    }

    // Even when 100% up to date, re-check every 2 hours for potential Météo-France amendments or AROME updates
    return nowMs - state.lastCheckedMs >= 2 * 3600 * 1000;
  }

  function triggerAromeBackground(allMassifKeys, forceArome = false) {
    if (state.aromeInFlight) return state.aromeInFlight;
    const nowMs = Date.now();
    if (!forceArome && state.lastMeteoMs > 0 && nowMs - state.lastMeteoMs < 30 * 60 * 1000) {
      return Promise.resolve();
    }
    const fetchArome = typeof opts.fetchAromeFn === "function" ? opts.fetchAromeFn : fetchLiveAromeSummary;
    state.aromeInFlight = (async () => {
      try {
        const arome = await fetchArome(allMassifKeys, state.latestForecastDate || "");
        if (arome && Object.keys(arome).length > 0) {
          applyUpdates(null, arome, state.source);
          saveSnapshotToFirestore().catch(() => {});
        }
      } catch {
        // Non-fatal: AROME weather never blocks BRA bulletins
      } finally {
        state.aromeInFlight = null;
      }
    })();
    return state.aromeInFlight;
  }

  async function refreshNow({ force = false, waitArome = false } = {}) {
    const now = new Date();
    const nowMs = now.getTime();
    if (state.inFlight) return state.inFlight;
    // Rate-limit forced refreshes to avoid spamming Météo-France (min 30s between manual calls)
    if (force && state.lastCheckedMs > 0 && nowMs - state.lastCheckedMs < 30 * 1000) {
      if (waitArome) {
        const ap = triggerAromeBackground(baseMassifs.map((m) => m.key), false);
        await Promise.race([ap, new Promise((resolve) => setTimeout(resolve, 15000))]);
      }
      return getSyncSummary(now);
    }
    if (!force && !needsRefresh(now)) {
      return getSyncSummary(now);
    }

    const cycle = getExpectedBraCycle(now);
    const allMassifKeys = baseMassifs.map((m) => m.key);
    const covBefore = computeCoverageStats(state.liveMassifs, cycle.expectedValidDate);
    // Partial fast-poll: if we already fetched this cycle and only a subset of massifs lag, re-fetch only the lagging ones!
    const isPartialPoll =
      !force &&
      state.lastSuccessMs > 0 &&
      state.lastCycleChecked === cycle.expectedValidDate &&
      covBefore.laggingKeys.length > 0 &&
      covBefore.laggingKeys.length < allMassifKeys.length;
    const targetKeys = isPartialPoll ? covBefore.laggingKeys : allMassifKeys;
    const apiKey = (process.env.METEOFRANCE_API_KEY || "").trim();

    state.inFlight = (async () => {
      state.lastCheckedMs = Date.now();
      state.lastCycleChecked = cycle.expectedValidDate;

      let fetched = {};
      let sourceUsed = state.source;

      try {
        if (typeof opts.fetchBraFn === "function") {
          const custom = await opts.fetchBraFn(targetKeys, cycle);
          if (custom && typeof custom === "object") {
            fetched = custom;
            sourceUsed = "meteofrance-live";
          }
        } else {
          // 1) Optional DPBRA API if an explicit API key is configured
          if (apiKey) {
            const results = await Promise.all(targetKeys.map((mk) => fetchFromDpbraApi(mk, apiKey)));
            targetKeys.forEach((mk, i) => {
              if (results[i]) fetched[mk] = results[i];
            });
            if (Object.keys(fetched).length > 0) sourceUsed = "meteofrance-dpbra";
          }

          // 2) Official Météo-France real-time XML feed (zero-key, live at ~16:00 Paris)
          const missingAfterDpbra = targetKeys.filter((mk) => !fetched[mk]);
          if (missingAfterDpbra.length > 0) {
            const liveMf = await fetchFromLiveMfFiles(missingAfterDpbra, cycle.parisDate, 14);
            Object.assign(fetched, liveMf);
            if (Object.keys(liveMf).length > 0) {
              sourceUsed = sourceUsed === "meteofrance-dpbra" ? "dpbra+meteofrance-live" : "meteofrance-live";
            }
          }

          // 3) Fallback to data.gouv.fr open archive only on full refresh if live feed failed broadly (<10 massifs)
          if (!isPartialPoll && Object.keys(fetched).length < 10) {
            const stillMissing = targetKeys.filter((mk) => !fetched[mk]);
            const arch = await fetchLatestFromDataGouv(stillMissing, cycle.parisDate, 6);
            Object.assign(fetched, arch);
            if (Object.keys(arch).length > 0) {
              sourceUsed = "meteofrance-data.gouv.fr";
            }
          }
        }

        const updatedCount = Object.keys(fetched).length;
        if (updatedCount > 0) {
          applyUpdates(fetched, null, sourceUsed);
          state.lastSuccessMs = Date.now();
          state.status = "ok";
          const covAfter = computeCoverageStats(state.liveMassifs, cycle.expectedValidDate);
          console.log(
            `[BRA Sync] ${isPartialPoll ? "Partial" : "Full"} checked ${updatedCount}/${targetKeys.length} ` +
              `(upToDate=${covAfter.upToDateCount}/${covAfter.activeMassifCount} for ${cycle.expectedValidDate}, ` +
              `source=${state.source}, version=${state.version})`
          );
          // Persist immediately so subsequent Cloud Run cold starts wake up already up-to-date in ~50 ms
          await saveSnapshotToFirestore();
        } else if (state.lastSuccessMs === 0) {
          state.status = "fallback_baseline";
        }

        // Launch 72h AROME weather refresh asynchronously — NEVER block web visitors on Open-Meteo!
        // Scheduled cron calls pass waitArome=true so Cloud Run keeps CPU allocated until AROME is also persisted.
        if (waitArome || !isPartialPoll || nowMs - state.lastMeteoMs >= 30 * 60 * 1000) {
          const aromePromise = triggerAromeBackground(allMassifKeys, Boolean(waitArome));
          if (waitArome) {
            await Promise.race([aromePromise, new Promise((resolve) => setTimeout(resolve, 15000))]);
          }
        }
      } catch (err) {
        console.warn("[BRA Sync] Refresh error:", err && err.message ? err.message : err);
        state.status = "error_fallback";
      } finally {
        state.inFlight = null;
      }

      return getSyncSummary(new Date());
    })();

    return state.inFlight;
  }

  function maybeTriggerBackgroundRefresh() {
    if (state.inFlight) return;
    if (state.hydratePromise && !state.hydrateSettled) {
      state.hydratePromise
        .then(() => {
          if (!state.inFlight && needsRefresh(new Date())) {
            refreshNow({ force: false }).catch(() => {});
          }
        })
        .catch(() => {});
      return;
    }
    if (needsRefresh(new Date())) {
      refreshNow({ force: false }).catch(() => {});
    }
  }

  function getSyncSummary(now = new Date()) {
    const cycle = getExpectedBraCycle(now);
    const cov = computeCoverageStats(state.liveMassifs, cycle.expectedValidDate);
    const nextSchedule = cycle.after16h
      ? `${addDaysYmd(cycle.parisDate, 1)} 16:05 (Europe/Paris)`
      : `${cycle.parisDate} 16:05 (Europe/Paris)`;
    return {
      version: state.version,
      latestValidDate: state.latestValidDate,
      expectedValidDate: cycle.expectedValidDate,
      latestForecastDate: state.latestForecastDate,
      latestBulletinDate: state.latestBulletinDate,
      expectedBulletinDate: cycle.expectedBulletinDate,
      parisTime: `${cycle.parisDate} ${cycle.parisTime}`,
      nextAutoRefreshParis: nextSchedule,
      lastCheckedIso: state.lastCheckedMs ? new Date(state.lastCheckedMs).toISOString() : null,
      lastSuccessIso: state.lastSuccessMs ? new Date(state.lastSuccessMs).toISOString() : null,
      lastMeteoIso: state.lastMeteoMs ? new Date(state.lastMeteoMs).toISOString() : null,
      persistedAtIso: state.persistedAtIso,
      hydratedFromCache: state.hydratedFromCache,
      syncInProgress: Boolean(state.inFlight),
      source: state.source,
      meteoUpdated: state.meteoUpdated,
      status: state.status,
      activeMassifCount: cov.activeMassifCount,
      upToDateCount: cov.upToDateCount,
      allUpToDate: cov.allUpToDate,
      laggingMassifs: cov.laggingKeys,
      upToDate: cov.allUpToDate,
      historyDaysStored: countHistoryDays(state.dangerHistory),
      windMultilevelCount: state.liveMassifs.filter((m) => m && m.wind_source === "arome_multilevel").length,
      forecastSkill: computeForecastSkillSummary(state.forecastHistory, state.dangerHistory),
    };
  }

  function getHistorySnapshot() {
    recordMassifHistory(state.dangerHistory, state.liveMassifs, 14);
    recordForecastHistory(state.forecastHistory, state.liveMassifs, 14);
    const trends = {};
    for (const m of state.liveMassifs) {
      const vd = getMassifValidDate(m) || state.latestValidDate || "";
      trends[m.key] = computeBeraTrendForMassif(state.dangerHistory[m.key], vd, m.rmax);
    }
    return {
      latestValidDate: state.latestValidDate || "",
      daysStored: countHistoryDays(state.dangerHistory),
      persistedAtIso: state.persistedAtIso,
      history: state.dangerHistory,
      forecastHistory: state.forecastHistory,
      forecastSkill: computeForecastSkillSummary(state.forecastHistory, state.dangerHistory),
      trends,
    };
  }

  async function backfillHistoryIfNeeded({ force = false, days = 8 } = {}) {
    if (state.backfillInFlight) return state.backfillInFlight;
    const curDays = countHistoryDays(state.dangerHistory);
    if (!force && curDays >= 6) {
      return { backfilled: false, daysStored: curDays, addedEntries: 0 };
    }
    state.backfillInFlight = (async () => {
      try {
        const cycle = getExpectedBraCycle(new Date());
        const keys = state.liveMassifs.map((m) => m.key).filter((k) => MASSIF_SPECS[k]);
        const fetchedHist =
          typeof opts.backfillFetchFn === "function"
            ? await opts.backfillFetchFn(keys, cycle.parisDate, days)
            : await fetchHistoryBackfillFromDataGouv(keys, cycle.parisDate, days);
        let added = 0;
        for (const entries of Object.values(fetchedHist || {})) {
          added += Object.keys(entries || {}).length;
        }
        if (added > 0) {
          mergeDangerHistory(state.dangerHistory, fetchedHist, 14);
          recordMassifHistory(state.dangerHistory, state.liveMassifs, 14);
          await saveSnapshotToFirestore();
        }
        return {
          backfilled: added > 0,
          daysStored: countHistoryDays(state.dangerHistory),
          addedEntries: added,
        };
      } finally {
        state.backfillInFlight = null;
      }
    })();
    return state.backfillInFlight;
  }

  // Lightweight background timer while instance is warm (unref'd so Cloud Run scales to zero cleanly)
  const timer = setInterval(() => {
    maybeTriggerBackgroundRefresh();
  }, 2 * 60 * 1000);
  if (typeof timer.unref === "function") timer.unref();

  return {
    state,
    needsRefresh,
    hydrateFromFirestore,
    saveSnapshotToFirestore,
    refreshNow,
    maybeTriggerBackgroundRefresh,
    updateBaselineMassifs,
    getSyncSummary,
    getHistorySnapshot,
    backfillHistoryIfNeeded,
  };
}

module.exports = {
  ASPECTS_8,
  MASSIF_SPECS,
  parseBeraXml,
  snowlineForAspect,
  dangerForElevation,
  computeMultiLevelWindStep,
  summarizeWindBand,
  sampleWindAtElevation,
  getExpectedBraCycle,
  getMassifValidDate,
  computeRepresentativeBulletinDate,
  computeRepresentativeValidDate,
  computeCoverageStats,
  mergeDangerHistory,
  recordMassifHistory,
  recordForecastHistory,
  computeForecastSkillSummary,
  countHistoryDays,
  computeBeraTrendForMassif,
  createBraManager,
};
