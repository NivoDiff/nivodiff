"""Tests for multi-level real ridge wind and continuous performance monitoring."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
WEBAPP_DIR = ROOT / "webapp"


def test_multilevel_wind_and_perf_monitor_node() -> None:
    """Verify multi-level ridge wind physics, point/tile parity, forecast skill, and perfMonitor."""
    js_test = r"""
    const assert = require("assert");
    const fs = require("fs");
    const path = require("path");
    const {
      computeMultiLevelWindStep,
      summarizeWindBand,
      sampleWindAtElevation,
      computeForecastSkillSummary,
      recordForecastHistory,
      createBraManager,
    } = require("./bra_updater");
    const { computeWindDriftFactor, compileMassifsList, renderTilePng } = require("./tile_renderer");
    const { createPerfMonitor } = require("./perf_monitor");

    // 1) Multi-level wind step guards underground 800/750 hPa in high-alpine massifs (e.g. Belledonne)
    const belle = computeMultiLevelWindStep(
      4.0, 219, 12.0,  // 10m + gust
      3.8, 233,        // 800 hPa underground
      5.5, 225,        // 750 hPa damped
      18.7, 224        // 700 hPa free ridge flow (SW)
    );
    assert.ok(belle.v3000 > 14.5 && belle.v3000 < 16.0, `Expected ~15.3 m/s at 3000m, got ${belle.v3000}`);
    assert.ok(belle.v2500 > 10.0 && belle.v2500 < 13.0, `Expected damped 750hPa guarded to ~11 m/s, got ${belle.v2500}`);
    assert.ok(belle.v2000 > 5.5 && belle.v2000 < 8.5, `Expected 2000m > 10m surface, got ${belle.v2000}`);
    assert.ok(belle.v3000 > belle.v2500 && belle.v2500 > belle.v2000, "Wind must increase monotonically with altitude");
    assert.ok(Math.abs(belle.d2500 - 224) <= 5, `Expected SW (~224°) at 2500m, got ${belle.d2500}`);

    // 2) Free-atmosphere Vercors (800 & 750 hPa above model DEM)
    const vercors = computeMultiLevelWindStep(
      4.0, 190, 11.0,
      13.8, 197,
      14.0, 222,
      16.4, 246
    );
    assert.ok(vercors.v2000 > 9.5 && vercors.v2000 < 10.5, `Expected ~9.9 m/s at 2000m, got ${vercors.v2000}`);
    assert.ok(vercors.v2500 > 10.5 && vercors.v2500 < 11.5, `Expected ~10.9 m/s at 2500m, got ${vercors.v2500}`);
    assert.ok(Math.abs(vercors.d2500 - 222) <= 1, `Expected 222° SW at 2500m, got ${vercors.d2500}`);

    // 3) Saltation-weighted summary ignores low-wind direction noise and resists 1h outlier
    const band = summarizeWindBand(
      [1.5, 1.5, 1.5, 1.5, 12.0, 11.0, 10.0, 2.0],
      [90, 90, 90, 90, 225, 225, 225, 90]
    );
    assert.strictEqual(band.vw, 11.0);
    assert.strictEqual(band.dir, 225);

    // 4) Altitude interpolation smoothly transitions speed & circular direction across 350°/10° wrap
    const mockM = {
      vw: 10.0, wind_dir: 355, vw_gust: 16.0, wind_source: "arome_multilevel",
      vw_2000: 7.0, vw_2500: 10.0, vw_3000: 15.0,
      wind_dir_2000: 350, wind_dir_2500: 0, wind_dir_3000: 10,
    };
    const wLow = sampleWindAtElevation(mockM, 2000, false);
    const wMid = sampleWindAtElevation(mockM, 2750, false);
    const wHigh = sampleWindAtElevation(mockM, 3000, false);
    assert.strictEqual(wLow.vw, 7.0);
    assert.strictEqual(wMid.vw, 12.5);
    assert.strictEqual(wHigh.vw, 15.0);
    assert.ok(wMid.dir >= 3 && wMid.dir <= 7, `Circular wrap interp failed: ${wMid.dir}`);

    // 5) computeWindDriftFactor is strictly zero-mean / symmetric across lee vs windward & bounded
    const fCalm = computeWindDriftFactor(3.5, 20, 1.0, 15);
    assert.strictEqual(fCalm, 1.0, "Below saltation threshold must be exact 1.0");
    const fLee = computeWindDriftFactor(14.0, 25, 1.0, 15);
    const fWindward = computeWindDriftFactor(14.0, 25, -1.0, -15);
    assert.ok(fLee > 1.15 && fLee <= Math.exp(0.25), `Expected bounded lee load, got ${fLee}`);
    assert.ok(Math.abs(fLee * fWindward - 1.0) < 1e-9, "Lee and windward factors must be exact inverses");
    const fDryStrong = computeWindDriftFactor(14.0, 0, 1.0, 10);
    assert.ok(fDryStrong > 1.02 && fDryStrong < 1.12, `Expected gentle dry transport load, got ${fDryStrong}`);

    // 6) Forecast skill summary computes exact match, within ±1, MAE, and bias accurately
    const fcstHist = {};
    recordForecastHistory(fcstHist, [
      { key: "vercors", date_r_j2: "2026-12-30", r_j2: 2 },
      { key: "belledonne", date_r_j2: "2026-12-30", r_j2: 3 },
      { key: "vanoise", date_r_j2: "2026-12-30", r_j2: 4 },
    ]);
    const obsHist = {
      vercors: { "2026-12-30": 2 },
      belledonne: { "2026-12-30": 2 },
      vanoise: { "2026-12-30": 4 },
    };
    const skill = computeForecastSkillSummary(fcstHist, obsHist);
    assert.strictEqual(skill.n_pairs, 3);
    assert.strictEqual(skill.n_days, 1);
    assert.strictEqual(skill.exact_match_pct, 66.7);
    assert.strictEqual(skill.within_1_pct, 100.0);
    assert.ok(Math.abs(skill.mae - 0.333) < 0.002);
    assert.ok(Math.abs(skill.bias - 0.333) < 0.002);

    // 7) perfMonitor tracks pure CPU tile latency separately from end-to-end IGN/queue wait
    const todayIso = new Date().toISOString().slice(0, 10);
    const pm = createPerfMonitor({ reportPath: path.join(__dirname, "data", "perf_monitor.json") });
    for (let i = 1; i <= 10; i++) {
      // Simulate burst/IGN fetch wall time (up to 2500ms) while pure CPU render stays fast (~20-38ms)
      pm.recordTile(i === 10 ? 2500 : i * 40, false, 18 + i * 2);
      pm.recordTile(0.5, true);
      pm.recordInspect(2.5);
    }
    pm.recordRoute(18.0);
    const snap = pm.getSnapshot({
      braSync: {
        activeMassifCount: 36,
        upToDateCount: 36,
        windMultilevelCount: 36,
        meteoUpdated: true,
        latestValidDate: todayIso,
        historyDaysStored: 10,
        forecastSkill: skill,
      },
      gridSync: { appliedPatchId: "test-patch" },
      ignStats: { cachedTiles: 12, hits: 45, misses: 12, errors: 0, lastFetchMs: 1120 },
      snowpackDate: todayIso,
      nivoseDate: todayIso,
      nivoseStationsActive: 27,
    });
    assert.strictEqual(snap.health.level, "ok");
    assert.strictEqual(snap.runtime.tile_cache_hit_pct, 50.0);
    assert.strictEqual(snap.runtime.tile_render.n, 10);
    assert.ok(snap.runtime.tile_render.p95_ms < 50, `Expected pure CPU p95 < 50ms, got ${snap.runtime.tile_render.p95_ms}`);
    assert.ok(snap.runtime.tile_total.p95_ms >= 360, `Expected end-to-end total p95 to reflect burst/IGN wait, got ${snap.runtime.tile_total.p95_ms}`);
    assert.strictEqual(snap.runtime.inspect.n, 10);
    assert.strictEqual(snap.runtime.route.n, 1);

    // Genuine CPU tile slowdown MUST still flag degraded
    const pmSlow = createPerfMonitor({ reportPath: path.join(__dirname, "data", "perf_monitor.json") });
    for (let i = 0; i < 10; i++) pmSlow.recordTile(650, false, 600);
    const snapSlow = pmSlow.getSnapshot({
      braSync: { activeMassifCount: 36, upToDateCount: 36, windMultilevelCount: 36, meteoUpdated: true, latestValidDate: todayIso },
      snowpackDate: todayIso,
    });
    assert.strictEqual(snapSlow.health.level, "degraded");

    // 8) UI hooks always checked; server.js live-grid integration checked when binary grids exist locally
    const html = fs.readFileSync(path.join(__dirname, "public", "index.html"), "utf8");
    assert.ok(html.includes('id="m-wind-sub"'), "Missing m-wind-sub in index.html");
    assert.ok(html.includes('id="perf-modal"'), "Missing perf-modal in index.html");
    assert.ok(html.includes('id="btn-perf-modal"'), "Missing btn-perf-modal in index.html");
    assert.ok(html.includes('id="mobile-profile-dock"'), "Missing mobile-profile-dock in index.html");
    assert.ok(html.includes('id="mob-profile-svg"'), "Missing mob-profile-svg in index.html");
    assert.ok(html.includes(".massif-bar .region-pill { display: none; }"), "Missing mobile region-pill hiding rule");
    assert.ok(html.includes("svg.onpointerdown") && html.includes("svg.onpointermove"), "Missing touch/pointer profile scrubbing");

    if (fs.existsSync(path.join(__dirname, "data", "alpes_grid.bin"))) {
      const srv = require("./server");
      const ptLow = srv.samplePoint(45.16, 5.95, "live", "large_unspaced", false);
      const ptFcst = srv.samplePoint(45.16, 5.95, "fcst", "large_unspaced", false);
      assert.ok(ptLow && Number.isFinite(ptLow.wind_speed_kmh), "samplePoint must expose wind_speed_kmh");
      assert.ok(ptLow.wind_profile && ptLow.wind_profile.z2000 && ptLow.wind_profile.z3000);
      assert.ok(ptFcst && Number.isFinite(ptFcst.wind_dir_deg), "fcst samplePoint must expose wind_dir_deg");

      // 9) Tile renders cleanly with 3-band compiled wind
      const compiled = compileMassifsList(
        srv.bra.state.baseMassifs,
        srv.bra.state.baseCritSets,
        srv.bra.state.liveMassifs,
        srv.bra.state.liveCritSets
      );
      const png = renderTilePng(13, 4233, 2943, srv.REGIONS, compiled, false, 1.0, false, true, null);
      assert.strictEqual(png[0], 0x89);
      assert.strictEqual(png.toString("ascii", 1, 4), "PNG");
    }

    console.log("REAL_WIND_AND_PERF_OK");
    """
    proc = subprocess.run(
        ["node", "-e", js_test],
        cwd=str(WEBAPP_DIR),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"Node test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "REAL_WIND_AND_PERF_OK" in proc.stdout


def test_track_live_performance_offline(tmp_path: Path) -> None:
    """Verify track_live_performance.py builds a valid schema offline."""
    out_file = tmp_path / "perf_monitor.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "track_live_performance.py"),
            "--out",
            str(out_file),
            "--skip-network",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"Script failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["schema_version"] == 1
    assert data["historical_9y"]["c2c"]["spatial_auroc_bra"] >= 0.68
    assert data["historical_9y"]["skitour"]["spatial_auroc_bra"] >= 0.69
    assert len(data["historical_9y"]["calibration_bins"]) == 5
    assert len(data["daily_log"]) == 1


def test_report_handler_and_map_trace_ux() -> None:
    """Verify problem report backend (anti-spam, hidden recipient, webhook/Resend/Firestore) and floating map trace UX."""
    js_test = r"""
    const assert = require("assert");
    const fs = require("fs");
    const path = require("path");
    const { createReportHandler } = require("./report_handler");

    (async () => {
      // 1) Privacy invariant: recipient email must NEVER appear in client HTML/JS
      const html = fs.readFileSync(path.join(__dirname, "public", "index.html"), "utf8");
      assert.ok(!html.toLowerCase().includes("nivodiff@gmail.com"), "Recipient email must NOT be exposed in client HTML");

      // 2) Floating map trace controls, enlarged undo/redo, start pin & waypoint dots, report modal
      const mapStageIdx = html.indexOf('<div id="map-stage">');
      const asideIdx = html.indexOf("<aside>");
      const traceBarIdx = html.indexOf('id="trace-map-bar"');
      assert.ok(mapStageIdx > 0 && traceBarIdx > mapStageIdx && traceBarIdx < asideIdx, "trace-map-bar must live inside #map-stage above <aside>");
      assert.ok(html.includes('class="pill trace-hist-btn"'), "Undo/redo buttons must have enlarged trace-hist-btn class");
      assert.ok(html.includes("trace-start-pin") && html.includes("function renderTraceWaypoints()"), "Start pin and waypoint dot renderer missing");
      assert.ok(html.includes('id="btn-report-modal"') && html.includes('id="report-modal"'), "Report button or modal missing");
      assert.ok(html.includes('id="btn-share-trace"'), "Share trace button missing");
      assert.ok(html.includes('id="btn-export-pdf"') && html.includes("window.exportPdf"), "Exporter PDF button/handler missing");
      assert.ok(!html.includes('id="trace-count"'), "trace-count (X jalons) pill should be removed from UI");
      assert.ok(html.includes('id="analysis-cards"') && html.includes('id="point-verdict-card"') && html.includes("function setAnalysisPriority("), "Point vs GPX card priority swap missing");
      const runoutIdx = html.indexOf('id="chk-runout"');
      const munterIdx = html.indexOf('id="munter-factors-card"');
      assert.ok(runoutIdx > 0 && munterIdx > 0 && runoutIdx < munterIdx, "chk-runout must be outside and above #munter-factors-card");
      if (fs.existsSync(path.join(__dirname, "data", "alpes_grid.bin"))) {
        const srv = require("./server");
        assert.ok(srv.reportHandler && typeof srv.reportHandler.submitReport === "function", "server.js must export reportHandler");
      }

      // 2a) Offline unit test of pdf_export.js (valid %PDF-1.4 header, %%EOF trailer, WinAnsi accents, map + profile + passages)
      const { generateRoutePdf, pdfStr } = require("./pdf_export");
      assert.ok(pdfStr("Col de la Pra — 37° · <= 4 espacés").startsWith("("));
      const mockPdf = await generateRoutePdf({
        routeData: {
          distKm: 8.4,
          dplusM: 940,
          maxSlope: 38,
          maxLevel: "danger",
          exposure: { criticalM: 0, dangerM: 420, cautionM: 880, runoutM: 310, safeM: 6790, totalM: 8400 },
          crux: {
            massif: "Belledonne",
            lat: 45.145,
            lon: 5.955,
            z: 2150,
            slope: 38,
            aspect8: "NE",
            dLocal: 2.6,
            rrNivo: 1.85,
            rrMunter: 1.5,
            wind_speed_kmh: 34,
            sx: 9.2,
            bra_summary: "Plaques à vent en versants Nord à Est au-dessus de 2000 m.",
          },
          passages: [
            { num: 1, level: "danger", peakKm: 4.2, kmList: [4.2], roundTrip: false, lengthM: 420, lat: 45.145, lon: 5.955, z: 2150, slope: 38, aspect8: "NE", rrNivo: 1.85, dLocal: 2.6 },
          ],
          totalPassages: 1,
          profile: [
            { d: 0.0, z: 1350, l: "G", la: 45.130, lo: 5.940, s: 18, r: 0.3 },
            { d: 2.5, z: 1750, l: "O", la: 45.138, lo: 5.948, s: 33, r: 1.2 },
            { d: 4.2, z: 2150, l: "R", la: 45.145, lo: 5.955, s: 38, r: 1.85 },
            { d: 6.4, z: 2290, l: "B", la: 45.150, lo: 5.962, s: 24, r: 0.6 },
            { d: 8.4, z: 1350, l: "G", la: 45.130, lo: 5.940, s: 18, r: 0.3 },
          ],
        },
        points: [[45.130, 5.940], [45.145, 5.955], [45.150, 5.962]],
        traceName: "Col de la Pra — Belledonne",
        scen: "live",
        group: "large_unspaced",
        braDate: "2026-12-29",
        fetchFn: async () => ({ ok: false }), // offline fallback
        renderOverlayTile: async () => null,
      });
      assert.ok(Buffer.isBuffer(mockPdf) && mockPdf.length > 4000, `PDF too small: ${mockPdf.length}`);
      assert.strictEqual(mockPdf.subarray(0, 8).toString("ascii"), "%PDF-1.4");
      assert.ok(mockPdf.subarray(mockPdf.length - 16).toString("ascii").includes("%%EOF"));

      // 2b) Extract and round-trip test v2 encodeTraceParam / decodeTraceParam (settings + UTF-8 name + Alps/Pyrenees + large GPX)
      const codecStart = html.indexOf("function simplifyTraceDouglasPeucker(");
      const codecEnd = html.indexOf("const sharedTrace = decodeTraceParam(");
      assert.ok(codecStart > 0 && codecEnd > codecStart, "Trace URL codec functions missing");
      const codecFn = new Function(html.slice(codecStart, codecEnd) + "\nreturn { encodeTraceParam, decodeTraceParam };");
      const { encodeTraceParam, decodeTraceParam } = codecFn();

      const samplePts = [
        [45.19234, 6.01234],
        [45.20111, 6.02876],
        [42.87451, -0.43219],
        [42.88102, -0.44987],
      ];
      const enc = encodeTraceParam(samplePts, {
        scen: "fcst",
        group: "small_spaced",
        tracked: true,
        showRunout: false,
        overlay: "slopes",
        basemap: "ortho",
        dem: "30m",
        name: "Col de la Pra — Belledonne",
      });
      assert.ok(enc.length > 0 && /^[A-Za-z0-9_-]+$/.test(enc), `Encoded trace must be URL-safe base64url: ${enc}`);
      const dec = decodeTraceParam(enc);
      assert.strictEqual(dec.pts.length, samplePts.length);
      assert.strictEqual(dec.name, "Col de la Pra — Belledonne");
      assert.deepStrictEqual(dec.settings, {
        scen: "fcst",
        group: "small_spaced",
        tracked: true,
        showRunout: false,
        overlay: "slopes",
        basemap: "ortho",
        dem: "30m",
      });
      for (let i = 0; i < samplePts.length; i++) {
        assert.ok(Math.abs(dec.pts[i][0] - samplePts[i][0]) < 2e-5, "Lat precision mismatch");
        assert.ok(Math.abs(dec.pts[i][1] - samplePts[i][1]) < 2e-5, "Lon precision mismatch");
      }

      // Large 360-point synthetic GPX simplifies cleanly to compact URL (< 1400 chars)
      const bigGpx = [];
      for (let i = 0; i < 360; i++) {
        bigGpx.push([45.15 + i * 0.00025 + Math.sin(i * 0.12) * 0.001, 5.95 + i * 0.0003]);
      }
      const encBig = encodeTraceParam(bigGpx, { group: "large_spaced", showRunout: true });
      assert.ok(encBig.length < 1400, `Big GPX encoded length too long: ${encBig.length}`);
      const decBig = decodeTraceParam(encBig);
      assert.ok(decBig.pts.length >= 2 && decBig.pts.length <= 180, `Unexpected decoded count: ${decBig.pts.length}`);
      assert.strictEqual(decBig.settings.group, "large_spaced");
      assert.strictEqual(decBig.settings.showRunout, true);

      // Backward compatibility with v1 tokens (no embedded settings)
      const decV1 = decodeTraceParam("AcyPqQSc6UitPNSrAbE81KsB");
      assert.strictEqual(decV1.pts.length, 3);
      assert.strictEqual(decV1.settings, null);

      // Corrupt strings return empty safely without throwing
      assert.deepStrictEqual(decodeTraceParam("").pts, []);
      assert.deepStrictEqual(decodeTraceParam("!!!invalid!!!").pts, []);
      assert.deepStrictEqual(decodeTraceParam("AAAA").pts, []);

      // 3) Validation, honeypot, webhook forwarding, Firestore persist callback, and rate limiting
      const persisted = [];
      const fetched = [];
      const rh = createReportHandler({
        webhookUrl: "https://script.google.com/macros/s/fake-test/exec",
        webhookSecret: "s3cr3t",
        emailTo: "nivodiff@gmail.com",
        persistFn: async (rec) => { persisted.push(rec); },
        fetchFn: async (url, init) => {
          fetched.push({ url, body: JSON.parse(init.body) });
          return { ok: true, status: 200 };
        },
      });

      const fakeReq = { headers: { "x-forwarded-for": "203.0.113.10", "user-agent": "PytestUA/1.0" } };

      // Too short message -> 400
      const rShort = await rh.submitReport({ category: "bug", message: "hi" }, fakeReq);
      assert.strictEqual(rShort.status, 400);
      assert.strictEqual(rShort.payload.ok, false);

      // Invalid email contact -> 400
      const rBadMail = await rh.submitReport({ category: "bug", message: "Problème de tracé", contact: "pas-un-mail" }, fakeReq);
      assert.strictEqual(rBadMail.status, 400);

      // Honeypot filled -> silent 200, nothing persisted or emailed
      const rBot = await rh.submitReport({ category: "bug", message: "Spam message here", website: "http://spam.example" }, fakeReq);
      assert.strictEqual(rBot.status, 200);
      assert.strictEqual(rBot.payload.id, "ignored");
      assert.strictEqual(persisted.length, 0);
      assert.strictEqual(fetched.length, 0);

      // Valid submission -> persisted + forwarded via webhook to nivodiff@gmail.com
      const rOk = await rh.submitReport({
        category: "gpx",
        message: "Le bouton annuler est super sur mobile !",
        contact: "skieur@example.fr",
        context: { massif: "Belledonne", scen: "live", viewport: "390x844", lat: 45.2, lon: 6.02 },
      }, fakeReq);
      assert.strictEqual(rOk.status, 200);
      assert.strictEqual(rOk.payload.ok, true);
      assert.strictEqual(rOk.payload.emailed, true);
      assert.strictEqual(rOk.payload.stored, true);
      assert.strictEqual(persisted.length, 1);
      assert.strictEqual(fetched.length, 1);
      assert.strictEqual(fetched[0].body.to, "nivodiff@gmail.com");
      assert.strictEqual(fetched[0].body.secret, "s3cr3t");
      assert.strictEqual(fetched[0].body.replyTo, "skieur@example.fr");
      assert.ok(fetched[0].body.subject.includes("gpx") && fetched[0].body.subject.includes("Belledonne"));

      // Rate limit: 5 total accepted per IP/hour -> 6th returns 429
      for (let i = 0; i < 4; i++) {
        const rr = await rh.submitReport({ category: "bug", message: `Report number ${i + 2}` }, fakeReq);
        assert.strictEqual(rr.status, 200);
      }
      const rLimited = await rh.submitReport({ category: "bug", message: "Sixth report should be limited" }, fakeReq);
      assert.strictEqual(rLimited.status, 429);

      // Resend API fallback test
      const resendCalls = [];
      const rhResend = createReportHandler({
        resendApiKey: "re_test_123",
        emailTo: "nivodiff@gmail.com",
        firestoreEnabled: false,
        fetchFn: async (url, init) => {
          resendCalls.push({ url, auth: init.headers.Authorization, body: JSON.parse(init.body) });
          return { ok: true, status: 200 };
        },
      });
      const rResend = await rhResend.submitReport({ category: "bra", message: "BRA Vercors absent" }, { headers: { "x-forwarded-for": "198.51.100.7" } });
      assert.strictEqual(rResend.status, 200);
      assert.strictEqual(rResend.payload.emailed, true);
      assert.strictEqual(resendCalls.length, 1);
      assert.strictEqual(resendCalls[0].url, "https://api.resend.com/emails");
      assert.deepStrictEqual(resendCalls[0].body.to, ["nivodiff@gmail.com"]);

      console.log("REPORT_AND_TRACE_UX_OK");
    })().catch((err) => {
      console.error(err);
      process.exit(1);
    });
    """
    proc = subprocess.run(
        ["node", "-e", js_test],
        cwd=str(WEBAPP_DIR),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"Node test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "REPORT_AND_TRACE_UX_OK" in proc.stdout

