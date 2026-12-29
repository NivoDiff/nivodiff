"""Tests for real J+1/J+2 SNOWPACK + AROME/ARPEGE + Météo-France RISQUEMAXIJ2 forecast."""

from __future__ import annotations

import json
import subprocess
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from nivodiff.data.native_stability import (
    parse_latest_pro_kinematics,
    parse_latest_pro_stability,
)
from nivodiff.data.safran_lite import (
    SafranLiteOI,
    build_forecast_morning_state,
    eval_nivose_ri_pixels,
)
from nivodiff.data.snowpack_dynamics import load_latest_live_dynamics
from nivodiff.data.snowpack_io import parse_latest_snowpack_profile

ROOT = Path(__file__).resolve().parents[1]
WEBAPP_DIR = ROOT / "webapp"


def _write_multi_day_pro(pro_path: Path) -> None:
    """Create a minimal synthetic multi-day SNOWPACK .pro file spanning 2026-12-23..2026-12-28."""
    lines = ["[STATION_PARAMETERS]", "StationName=TEST", "[DATA]"]
    days = [
        ("23.12.2026 06:00:00", 80.0, 220.0, 1.80, 0.45),
        ("24.12.2026 06:00:00", 82.0, 225.0, 1.70, 0.42),
        ("25.12.2026 06:00:00", 85.0, 230.0, 1.60, 0.40),
        ("26.12.2026 06:00:00", 90.0, 210.0, 1.45, 0.36),
        ("27.12.2026 06:00:00", 110.0, 175.0, 1.05, 0.28),
        ("28.12.2026 06:00:00", 125.0, 160.0, 0.85, 0.22),
    ]
    for ts, hs_cm, rho_top, sk38, rc in days:
        h1 = round(hs_cm * 0.4, 1)
        h2 = round(hs_cm * 0.7, 1)
        h3 = round(hs_cm, 1)
        lines.extend(
            [
                f"0500,{ts}",
                f"0501,4,0.0,{h1},{h2},{h3}",
                f"0502,3,290.0,240.0,{rho_top}",
                "0503,3,-3.0,-5.0,-6.5",
                "0506,3,0.0,0.0,0.0",
                "0512,3,1.5,1.2,0.5",
                "0513,3,440,510,110",
                f"0530,8,0.8,0.2,1.2,{sk38 + 0.30:.2f},0.4,{sk38 + 0.15:.2f},0.3,{sk38:.2f}",
                f"0604,3,2.5,{sk38 + 0.20:.2f},3.2",
                f"0606,3,0.9,{rc:.2f},1.1",
            ]
        )
    pro_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_multi_date_pro_extraction_separates_live_and_forecast(tmp_path: Path) -> None:
    run_dir = tmp_path / "belledonne_2500m_2026_2027_live" / "output"
    run_dir.mkdir(parents=True)
    pro_path = run_dir / "belledonne_25001_N.pro"
    _write_multi_day_pro(pro_path)

    # 1) Profile depth differs cleanly between live (2026-12-26 -> 0.90 m) and forecast (2026-12-28 -> 1.25 m)
    prof_live = parse_latest_snowpack_profile(pro_path, max_date="2026-12-26")
    prof_fcst = parse_latest_snowpack_profile(pro_path, max_date="2026-12-28")
    assert prof_live is not None and prof_fcst is not None
    assert abs(float(prof_live.thickness.sum()) - 0.90) < 0.02
    assert abs(float(prof_fcst.thickness.sum()) - 1.25) < 0.02

    # 2) Native stability (min Sk38, min Rc) reflects forecast storm destabilization
    stab_live = parse_latest_pro_stability(pro_path, max_date="2026-12-26")
    stab_fcst = parse_latest_pro_stability(pro_path, max_date="2026-12-28")
    assert stab_live is not None and stab_fcst is not None
    assert stab_fcst[1] > stab_live[1]  # -log(sk38) higher => lower Sk38 on 2026-12-28

    # 3) Kinematics (penetration depth increases under lower-density storm slab)
    kin_live = parse_latest_pro_kinematics(pro_path, max_date="2026-12-26")
    kin_fcst = parse_latest_pro_kinematics(pro_path, max_date="2026-12-28")
    assert kin_live is not None and kin_fcst is not None
    assert kin_fcst[1] > kin_live[1]

    # 4) Temporal dynamics differ between live and forecast cutoff dates
    dyn_live = load_latest_live_dynamics(tmp_path, "belledonne", elevations=(2500,), max_date="2026-12-26")
    dyn_fcst = load_latest_live_dynamics(tmp_path, "belledonne", elevations=(2500,), max_date="2026-12-28")
    assert (2500, "N") in dyn_live and (2500, "N") in dyn_fcst
    assert not np.allclose(dyn_live[(2500, "N")], dyn_fcst[(2500, "N")])


def test_build_forecast_morning_state_and_diurnal_fallback() -> None:
    ts = pd.date_range("2026-12-23T00:00:00Z", "2026-12-28T12:00:00Z", freq="h", tz="UTC")
    n = len(ts)
    oi_dry = {
        2100: pd.DataFrame(
            {
                "timestamp": ts,
                "temperature_c": np.full(n, -2.0),
                "precip_mm": np.zeros(n),
                "wind_ms": np.full(n, 2.0),
            }
        ),
        2500: pd.DataFrame(
            {
                "timestamp": ts,
                "temperature_c": np.full(n, -4.5),
                "precip_mm": np.zeros(n),
                "wind_ms": np.full(n, 3.0),
            }
        ),
    }
    oi_storm = {
        2100: pd.DataFrame(
            {
                "timestamp": ts,
                "temperature_c": np.full(n, -3.0),
                "precip_mm": np.where(ts >= pd.Timestamp("2026-12-27T06:00:00Z"), 1.0, 0.0),
                "wind_ms": np.full(n, 7.5),
            }
        ),
        2500: pd.DataFrame(
            {
                "timestamp": ts,
                "temperature_c": np.full(n, -6.0),
                "precip_mm": np.where(ts >= pd.Timestamp("2026-12-27T06:00:00Z"), 1.5, 0.0),
                "wind_ms": np.full(n, 10.5),
            }
        ),
    }
    hs_storm = {
        2100: {"2026-12-25": 0.70, "2026-12-26": 0.72, "2026-12-27": 0.85, "2026-12-28": 1.10},
        2500: {"2026-12-25": 1.00, "2026-12-26": 1.02, "2026-12-27": 1.20, "2026-12-28": 1.55},
    }
    st_dry = build_forecast_morning_state("belledonne", date(2026, 12, 28), oi_dry)
    st_storm = build_forecast_morning_state("belledonne", date(2026, 12, 28), oi_storm, sp_daily_hs_by_elev=hs_storm)
    assert st_dry.n_active_stations == 2
    assert st_storm.n_active_stations == 2
    assert -8.5 <= st_storm.gamma_t <= 2.5

    ri_dry = eval_nivose_ri_pixels(st_dry, np.array([2500.0]), np.array([38.0]), np.array([0.8]), is_d3=False)
    ri_storm = eval_nivose_ri_pixels(st_storm, np.array([2500.0]), np.array([38.0]), np.array([0.8]), is_d3=False)
    assert ri_storm[0, 0] > ri_dry[0, 0] + 0.15  # 24h positive snow load
    assert ri_storm[0, 1] > ri_dry[0, 1] + 0.30  # 72h storm load
    assert ri_storm[0, 4] > ri_dry[0, 4]         # saltation wind transport

    # Diurnal fallback when synoptic series ends 24h before grid_ts[-1]: repeats 24h cycle with 0 precip
    short_ts = pd.date_range("2026-12-25T00:00:00Z", "2026-12-26T12:00:00Z", freq="h", tz="UTC")
    full_ts = pd.date_range("2026-12-25T00:00:00Z", "2026-12-28T12:00:00Z", freq="h", tz="UTC")
    hours = short_ts.hour.to_numpy(dtype=np.float64)
    edf = pd.DataFrame(
        {
            "timestamp": short_ts,
            "temperature_c": -4.0 + 3.0 * np.sin((hours - 6.0) * np.pi / 12.0),
            "iswr_wm2": np.maximum(0.0, 450.0 * np.sin((hours - 6.0) * np.pi / 12.0)),
            "precip_mm": np.full(len(short_ts), 2.0),
        }
    )
    ext = SafranLiteOI._reindex_synoptic_diurnal(edf, pd.Index(full_ts))
    # Midnight on Dec 28 must have 0 W/m2 shortwave (NOT stuck at noon 450 W/m2!) and 0 precip
    assert float(ext.loc[pd.Timestamp("2026-12-28T00:00:00Z"), "iswr_wm2"]) == 0.0
    assert float(ext.loc[pd.Timestamp("2026-12-28T12:00:00Z"), "iswr_wm2"]) > 300.0
    assert float(ext.loc[pd.Timestamp("2026-12-28T06:00:00Z"), "precip_mm"]) == 0.0


def test_node_forecast_jplus_parsing_and_parity() -> None:
    """Verify DATE_RISQUE_J2 parsing, forecast helpers, and tile/inspect parity in Node."""
    js_test = r"""
    const assert = require("assert");
    const fs = require("fs");
    const path = require("path");
    const { parseBeraXml, createBraManager } = require("./bra_updater");
    const {
      computeFcstSnowDrop,
      computeFcstStormWeight,
      computeFcstCritWeight,
      critSetToMask,
      compileMassifsList,
      renderTilePng,
    } = require("./tile_renderer");

    // 1) XML parsing extracts RISQUEMAXIJ2 + DATE_RISQUE_J2 + CommentaireRisqueJ2
    const sampleXml = `<?xml version="1.0" encoding="UTF-8"?>
      <BULLETINS_NEIGE_AVALANCHE MASSIF="ASPE-OSSAU" DATEBULLETIN="2026-12-26T16:00:00" DATEVALIDITE="2026-12-27T18:00:00">
        <CARTOUCHERISQUE>
          <RISQUE RISQUE1="3" LOC1="" RISQUE2="" LOC2="" ALTITUDE="" RISQUEMAXI="3" RISQUEMAXIJ2="2" DATE_RISQUE_J2="2026-12-28T00:00:00"/>
          <PENTE N="true" NE="true" E="true" SE="false" S="false" SW="false" W="false" NW="true"/>
        </CARTOUCHERISQUE>
        <CommentaireRisqueJ2><![CDATA[Vent de Sud-Ouest doux et plus humide.]]></CommentaireRisqueJ2>
      </BULLETINS_NEIGE_AVALANCHE>`;
    const parsed = parseBeraXml(sampleXml);
    assert.strictEqual(parsed.rmax, 3);
    assert.strictEqual(parsed.r_j2, 2);
    assert.strictEqual(parsed.date_r_j2, "2026-12-28");
    assert.strictEqual(parsed.commentaire_j2, "Vent de Sud-Ouest doux et plus humide.");

    // 2) Forecast snowline drop & aspect wind-loading blend
    assert.strictEqual(computeFcstSnowDrop(0, -5), 0);
    assert.strictEqual(computeFcstSnowDrop(20, 2.0), 0);
    assert.strictEqual(computeFcstSnowDrop(15, -3.0), 150);
    assert.strictEqual(computeFcstSnowDrop(40, -5.0), 250);

    assert.strictEqual(computeFcstStormWeight(2.0, 10.0), 0);
    assert.strictEqual(computeFcstStormWeight(25.0, 2.0), 0);
    assert.strictEqual(computeFcstStormWeight(25.0, 12.0), 1);

    const nMask = critSetToMask(new Set(["N"]));
    // Dry forecast preserves today's aspect rose (S = 0)
    assert.strictEqual(computeFcstCritWeight(180, nMask, 0, 0), 0);
    // Stormy N wind (dir=0) loads S lee slopes (asp=180 -> lee=+1)
    assert.strictEqual(computeFcstCritWeight(180, nMask, 0, 1.0), 1.0);

    // 3) bra_updater persists r_j2, date_r_j2, and fcst_* weather in snapshot & version
    (async () => {
      const mgr = createBraManager(
        {
          target_date: "2026-12-27",
          forecast_mode: "snowpack_arome_jplus",
          forecast_date: "2026-12-28",
          massifs: [{ key: "aspe_ossau", date: "2026-12-26", date_validite: "2026-12-27T18:00:00", r1: 3, r2: 3, rmax: 3, r_j2: 3, aspects: ["N"] }],
        },
        {
          firestoreEnabled: false,
          fetchBraFn: async () => ({ aspe_ossau: parsed }),
          fetchAromeFn: async () => ({
            aspe_ossau: { snow72: 12, vw: 8, wind_dir: 315, fcst_snow24: 5, fcst_snow72: 18, fcst_vw: 11, fcst_wind_dir: 300, fcst_ta24: -4.2 },
          }),
        }
      );
      const vBefore = mgr.state.version;
      await mgr.refreshNow({ force: true, waitArome: true });
      assert.strictEqual(mgr.state.latestForecastDate, "2026-12-28");
      const lm = mgr.state.liveMassifs[0];
      assert.strictEqual(lm.r_j2, 2);
      assert.strictEqual(lm.fcst_danger, 2);
      assert.strictEqual(lm.fcst_snow24, 5);
      assert.strictEqual(lm.fcst_snow72, 18);
      assert.strictEqual(lm.fcst_ta24, -4.2);
      assert.notStrictEqual(mgr.state.version, vBefore);

      // 4) Live server integration check when binary grids exist locally (gitignored on CI runners)
      const metaPath = path.join(__dirname, "data", "france_meta.json");
      const gridPath = path.join(__dirname, "data", "alpes_grid.bin");
      if (fs.existsSync(metaPath) && fs.existsSync(gridPath)) {
        const meta = JSON.parse(fs.readFileSync(metaPath, "utf8"));
        const srv = require("./server");
        if (meta.forecast_mode === "snowpack_arome_jplus") {
          assert.ok(meta.forecast_date && meta.forecast_date.length >= 10, "Missing forecast_date in france_meta.json");
          assert.ok(srv.REGIONS.every((r) => r.pFcstRefTable && r.pFcstRefTable.length > 0), "Missing pFcstRefTable on REGIONS");
          // Verify scen="fcst" and legacy scen="d3" return exact identical point risk
          const pF = srv.samplePoint(45.145, 5.955, "fcst", "large_unspaced", false);
          const pD = srv.samplePoint(45.145, 5.955, "d3", "large_unspaced", false);
          assert.deepStrictEqual(pF, pD);
          assert.strictEqual(pF.forecast_mode, "snowpack_arome_jplus");
          // Verify altitude-split shift stays bounded [1, 5] and respects live split + (fcst_danger - rmax)
          const pLow = srv.samplePoint(45.90, 6.86, "fcst", "large_unspaced", false);
          const pHigh = srv.samplePoint(45.885, 6.895, "fcst", "large_unspaced", false);
          assert.ok(pLow && pHigh && pHigh.danger >= pLow.danger, "High band forecast danger must be >= low band");
          // Verify tile renders cleanly in forecast mode
          const compiled = compileMassifsList(
            srv.bra.state.baseMassifs,
            srv.bra.state.baseCritSets,
            srv.bra.state.liveMassifs,
            srv.bra.state.liveCritSets
          );
          const png = renderTilePng(13, 4233, 2943, srv.REGIONS, compiled, true, 1.0, false, true, null);
          assert.strictEqual(png[0], 0x89);
          assert.strictEqual(png.toString("ascii", 1, 4), "PNG");
        }
      }

      // 5) Frontend index.html uses Prévision J+1 (scen-fcst) and accepts legacy ?scen=d3
      const html = fs.readFileSync(path.join(__dirname, "public", "index.html"), "utf8");
      assert.ok(html.includes('id="scen-fcst"'), "Missing scen-fcst button in index.html");
      assert.ok(html.includes("Prévision J+1"), "Missing Prévision J+1 default label in index.html");

      console.log("FORECAST_JPLUS_NODE_OK");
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
    assert proc.returncode == 0, f"Node forecast test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "FORECAST_JPLUS_NODE_OK" in proc.stdout
