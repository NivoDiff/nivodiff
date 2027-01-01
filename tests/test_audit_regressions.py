"""Non-regression test suite covering Python, v5 native-stability bundle, mesh invariance,
and Node.js / frontend webapp edge cases discovered during the full project audit.
"""

from __future__ import annotations

from pathlib import Path
import os
import subprocess
import textwrap

import numpy as np
import pytest
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

from nivodiff.data.bera import BeraRecord
from nivodiff.data.native_stability import extract_native_stability_matrix, parse_latest_pro_stability
from nivodiff.data.snowpack_io import SnowProfile, collate_profiles, make_archetype_profile
from nivodiff.eval.calibration import PlattCalibrator, localized_danger_index
from nivodiff.live.forecaster import load_hybrid_live_bundle
from nivodiff.models.fracture_net import DiffFractureSlabModel

REPO_ROOT = Path(__file__).resolve().parents[1]
WEBAPP_DIR = REPO_ROOT / "webapp"


def test_localized_danger_sublevel_at_floor_and_ceiling() -> None:
    """Sub-level (+/-) must reflect unclamped raw score at Danger 1 floor and Danger 5 ceiling."""
    # Calm Danger 1 slope (odds ~ 0.58x reference 0.060 -> p ~ 0.0356): d_local clamped to 1.0, sub_level must be '1-'
    p_calm = (0.58 * (0.060 / 0.940)) / (1.0 + 0.58 * (0.060 / 0.940))
    res_lo = localized_danger_index(bera_danger=1, p_b9_emp=p_calm)
    assert res_lo["local_danger"] == 1.0
    assert res_lo["local_danger_raw"] < 0.35
    assert res_lo["sub_level"] == "1-"

    # Elevated Danger 5 slope (odds ~ 1.8x reference 0.350): d_local clamped to 5.0, sub_level must be '5+'
    p_hi = (1.80 * (0.350 / 0.650)) / (1.0 + 1.80 * (0.350 / 0.650))
    res_hi = localized_danger_index(bera_danger=5, p_b9_emp=p_hi)
    assert res_hi["local_danger"] == 5.0
    assert res_hi["local_danger_raw"] > 5.70
    assert res_hi["sub_level"] == "5+"


def test_bera_danger_at_exact_threshold_and_french_loc_labels() -> None:
    """BeraRecord.danger_at must handle exact threshold z == alt and French 'dessus'/'dessous' labels."""
    rec_inv = BeraRecord(
        massif_id=8,
        massif_name="Belledonne",
        date_bulletin="2026-12-17T16:00:00",
        date_validite="2026-12-18T18:00:00",
        risque_maxi=3,
        risque_1=3,
        risque_2=2,
        altitude_limit=2000,
        loc_1=">2000",
        loc_2="<2000",
        risque_j2=None,
        sat_1=2,
        sat_2=None,
        aspects={"N": True, "E": False},
        limite_neige_nord=1400,
        limite_neige_sud=1700,
        texte_accidentel="",
        texte_naturel="",
        texte_stabilite="",
    )
    assert rec_inv.danger_at(2000.0, "N") == (3, True)
    assert rec_inv.danger_at(1999.0, "E") == (2, False)

    rec_fr = BeraRecord(
        massif_id=14,
        massif_name="Vercors",
        date_bulletin="2026-12-17T16:00:00",
        date_validite="2026-12-18T18:00:00",
        risque_maxi=3,
        risque_1=1,
        risque_2=3,
        altitude_limit=1800,
        loc_1="Au-dessous de 1800 m",
        loc_2="Au-dessus de 1800 m",
        risque_j2=None,
        sat_1=2,
        sat_2=None,
        aspects={"W": True},
        limite_neige_nord=1300,
        limite_neige_sud=1500,
        texte_accidentel="",
        texte_naturel="",
        texte_stabilite="",
    )
    assert rec_fr.danger_at(1750.0, "W") == (1, True)
    assert rec_fr.danger_at(1800.0, "W") == (3, True)


def test_native_stability_parser_preserves_nans_without_imputation(tmp_path: Path) -> None:
    """Missing or -999 stability fields in .pro must remain NaN (zero train/test leakage)."""
    pro_file = tmp_path / "TEST25001_live.pro"
    pro_file.write_text(
        textwrap.dedent(
            """\
            [STATION_PARAMETERS]
            StationName=TEST
            [DATA]
            0500,16.12.2026 06:00:00
            0530,8,-1,3,20.0,-999,50.0,2.00,40.0,-999
            0604,3,6.00,-999.00,6.00
            0606,3,-999.00,-999.00,-999.00
            0500,17.12.2026 06:00:00
            0530,8,-1,3,24.3,0.50,52.0,1.60,42.8,0.40
            0604,4,6.00,2.50,1.25,6.00
            0606,4,-999.00,0.35,0.20,-999.00
            """
        ),
        encoding="utf-8",
    )
    mat = extract_native_stability_matrix(
        [str(pro_file), str(pro_file), None],
        ["2026-12-16", "2026-12-17", "2026-12-17"],
        max_workers=2,
    )
    assert mat.shape == (3, 5)
    # Row 0 (2026-12-16): Sn38=2.0, SSI_min=6.0 finite; Sk38, Sdef, rc_min missing -> NaN
    assert np.isclose(mat[0, 0], -np.log(2.0), atol=1e-5)
    assert np.isnan(mat[0, 1]) and np.isnan(mat[0, 2]) and np.isnan(mat[0, 4])
    assert np.isclose(mat[0, 3], -np.log(6.0), atol=1e-5)

    # Row 1 (2026-12-17) & latest block must match and be all finite
    latest = parse_latest_pro_stability(pro_file)
    expected = np.array([-np.log(1.60), -np.log(0.40), -np.log(0.50), -np.log(1.25), -np.log(0.20)], dtype=np.float32)
    assert np.allclose(mat[1], expected, atol=1e-5)
    assert np.allclose(latest, expected, atol=1e-5)
    # Row 2 (None path) -> all NaN
    assert np.all(np.isnan(mat[2]))


def test_v5_hybrid_bundle_native_stability_and_bera5_compatibility(tmp_path: Path) -> None:
    """Verify v5 HybridLiveBundle handles 5-col native stability (with NaNs) and both 3-col and 5-col BERA inputs."""
    rng = np.random.default_rng(12)
    # 16 snow + 15 tw + 10 phys + 5 native = 46 features for B8+, + 5 BERA = 51 features for B9+
    X_hyb = rng.normal(size=(90, 46)).astype(np.float32)
    X_hyb[::7, -5:] = np.nan
    X_b5 = rng.integers(0, 4, size=(90, 5)).astype(np.float32)
    y = (X_hyb[:, 0] + 0.4 * X_b5[:, 0] > 0.5).astype(int)

    b8_gbdt = HistGradientBoostingClassifier(max_depth=2, max_iter=15, min_samples_leaf=10, random_state=1).fit(X_hyb, y)
    b9_gbdt = HistGradientBoostingClassifier(max_depth=2, max_iter=15, min_samples_leaf=10, random_state=1).fit(
        np.hstack([X_hyb, X_b5]), y
    )
    model = DiffFractureSlabModel(
        terrain_dim=15,
        n_quadrature=5,
        base_sigma=0.25,
        learnable_constitutive=True,
        learn_terrain_variability=True,
        use_wind_slab=True,
        use_overburden_sintering=True,
        hidden_dim=24,
        max_abs_log_delta=1.2,
    )
    ckpt = tmp_path / "bundle_v5.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "terrain_dim": 15,
            "scaler_mean": [0.0] * 15,
            "scaler_scale": [1.0] * 15,
            "b8_gbdt": b8_gbdt,
            "b9_gbdt": b9_gbdt,
            "uses_native_stability": True,
            "b8_calibrator": PlattCalibrator(1.0, -0.5).to_dict(),
            "b9_calibrator": PlattCalibrator(1.0, -0.3).to_dict(),
            "b8_weight_b4": 0.30,
            "b9_weight_b4": 0.0,
        },
        ckpt,
    )
    bundle = load_hybrid_live_bundle(ckpt)
    profs = [make_archetype_profile("persistent_slab"), make_archetype_profile("well_bonded_spring_dry")]

    # Both 5-column BERA5 + partial-NaN native stability AND legacy 3-column BERA (omitted native) must succeed
    out5 = bundle.predict_grid(
        profiles=profs,
        slopes=np.array([38.0, 32.0], dtype=np.float32),
        X_tw_raw=np.zeros((2, 15), dtype=np.float32),
        wind_drift_raw=np.array([12.0, 0.0], dtype=np.float32),
        lee=np.array([0.7, -0.4], dtype=np.float32),
        sx=np.array([10.0, -5.0], dtype=np.float32),
        snow72_raw=np.array([20.0, 0.0], dtype=np.float32),
        X_bera_raw=np.array([[3.0, 1.0, 3.0, 4.0, 1.0], [1.0, 0.0, 0.0, 2.0, 1.0]], dtype=np.float32),
        X_native_raw=np.array([[0.5, np.nan, 0.2, -0.4, 1.1], [np.nan, np.nan, np.nan, np.nan, np.nan]], dtype=np.float32),
    )
    out3 = bundle.predict_grid(
        profiles=profs,
        slopes=np.array([38.0, 32.0], dtype=np.float32),
        X_tw_raw=np.zeros((2, 15), dtype=np.float32),
        wind_drift_raw=np.array([12.0, 0.0], dtype=np.float32),
        lee=np.array([0.7, -0.4], dtype=np.float32),
        sx=np.array([10.0, -5.0], dtype=np.float32),
        snow72_raw=np.array([20.0, 0.0], dtype=np.float32),
        X_bera_raw=np.array([[3.0, 1.0, 3.0], [1.0, 0.0, 0.0]], dtype=np.float32),
    )
    for out in (out5, out3):
        for k in ("p_b4", "p_b8", "p_b8_emp", "p_b9", "p_b9_emp"):
            assert np.all(np.isfinite(out[k])) and np.all((out[k] > 0.0) & (out[k] < 1.0))


def test_weak_layer_subdivision_invariance_and_production_bundle() -> None:
    """Verify exact Boltzmann pooling invariance (vs Noisy-OR inflation), 8x mesh stability, and live v5 checkpoint."""
    from nivodiff.physics.thin_spots import ThinSpotIntegrator

    p_layer_1 = torch.tensor([[0.0, 0.42, 0.08]], dtype=torch.float32)
    h_1 = torch.tensor([[0.45, 0.06, 0.60]], dtype=torch.float32)
    m_1 = torch.tensor([[False, True, True]])

    p_layer_6 = torch.tensor([[0.0] + [0.42] * 6 + [0.08] * 3], dtype=torch.float32)
    h_6 = torch.tensor([[0.45] + [0.01] * 6 + [0.20] * 3], dtype=torch.float32)
    m_6 = torch.tensor([[False] + [True] * 9])

    beta = torch.tensor(4.0)
    pooled_1 = ThinSpotIntegrator._pool_layer_probs(p_layer_1, h_1, m_1, beta)
    pooled_6 = ThinSpotIntegrator._pool_layer_probs(p_layer_6, h_6, m_6, beta)
    assert torch.allclose(pooled_1, pooled_6, atol=1e-6)

    # Contrast: naive Noisy-OR inflates wildly from ~0.47 to >0.96 under 6x/3x subdivision
    noisy_or_1 = 1.0 - torch.prod(1.0 - p_layer_1[m_1])
    noisy_or_6 = 1.0 - torch.prod(1.0 - p_layer_6[m_6])
    assert float(noisy_or_6 - noisy_or_1) > 0.45

    # 8x uniform finite-element mesh refinement on full persistent-slab profile
    base_p = make_archetype_profile("persistent_slab")
    fine_8x = SnowProfile(
        thickness=np.repeat(base_p.thickness / 8.0, 8),
        density=np.repeat(base_p.density, 8),
        temperature=np.repeat(base_p.temperature, 8),
        grain_size=np.repeat(base_p.grain_size, 8),
        grain_type=np.repeat(base_p.grain_type, 8),
        lwc=np.repeat(base_p.lwc, 8),
    )
    model = DiffFractureSlabModel(terrain_dim=0, learnable_constitutive=False, n_quadrature=5)
    model.eval()
    with torch.no_grad():
        out = model(collate_profiles([base_p, fine_8x]), torch.tensor([38.0, 38.0]))
    assert abs(float(out.prob[0] - out.prob[1])) < 0.025

    # If the national v5 production checkpoint exists on disk, verify end-to-end calibrated inference
    prod_ckpt = REPO_ROOT / "data" / "processed" / "nivodiff_france_9y_calibrated.pt"
    if prod_ckpt.exists():
        bundle = load_hybrid_live_bundle(prod_ckpt)
        assert bundle.uses_native_stability is True
        assert bundle.b9_gbdt is not None
        grid_out = bundle.predict_grid(
            profiles=[base_p, make_archetype_profile("well_bonded_spring_dry")],
            slopes=np.array([38.0, 34.0], dtype=np.float32),
            X_tw_raw=np.zeros((2, 15), dtype=np.float32),
            wind_drift_raw=np.array([20.0, 0.0], dtype=np.float32),
            lee=np.array([0.9, -0.5], dtype=np.float32),
            sx=np.array([15.0, -5.0], dtype=np.float32),
            snow72_raw=np.array([35.0, 0.0], dtype=np.float32),
            X_bera_raw=np.array([[3.0, 1.0, 3.0, 3.0, 0.0], [1.0, 0.0, 0.0, 1.0, 0.0]], dtype=np.float32),
            X_native_raw=np.array([[0.8, 1.2, 0.9, -0.1, 1.6], [-0.8, -0.5, -0.7, -1.5, -0.2]], dtype=np.float32),
        )
        assert grid_out["p_b9_emp"][0] > grid_out["p_b9_emp"][1]


def test_webapp_node_server_and_frontend_non_regressions() -> None:
    """End-to-end Node.js verification of server.js, bra_updater.js, and public/index.html."""
    js_test = r"""
    const assert = require("assert");
    const fs = require("fs");
    const http = require("http");
    const path = require("path");
    const { createBraManager, dangerForElevation, snowlineForAspect, parseBeraXml } = require("./bra_updater");
    const hasGrids = fs.existsSync(path.join(__dirname, "data", "alpes_grid.bin"));
    const srv = hasGrids ? require("./server") : null;

    (async () => {
      if (srv) {
        // 1. Sub-level formatting at [1, 5] boundaries
        assert.strictEqual(srv.formatSubLevel(0.21), "1-");
        assert.strictEqual(srv.formatSubLevel(1.00), "1=");
        assert.strictEqual(srv.formatSubLevel(5.45), "5+");

        // 2. Circular bilinear aspect across 358° / 2° North seam (must stay near 0°/360°, NEVER ~180°)
        const fakeBuf = Buffer.from([0, 179, 0, 1, 0, 179, 0, 1]); // aspOff=1 -> 358° and 2°
        const aspSeam = srv.bilerpAspect(fakeBuf, 0, 2, 4, 6, 0, 0.25, 0.25, 0.25, 0.25, 1);
        assert(aspSeam < 3 || aspSeam > 357, `Expected ~0 deg at North seam, got ${aspSeam}`);

        // 3. Smooth aspect rose transition (no binary jump at 292.5°)
        const northSet = new Set(["N", "NE", "NW"]);
        const wCenter = srv.aspectCritWeight(0, northSet);
        const wEdge = srv.aspectCritWeight(292.5, northSet);
        const wSouth = srv.aspectCritWeight(180, northSet);
        assert.strictEqual(wCenter, 1);
        assert.strictEqual(wSouth, 0);
        assert(Math.abs(wEdge - 0.5) < 1e-6);
        assert(Math.abs(srv.continuousAspectFR(0.5) - Math.SQRT2) < 1e-6);

        // 4. Pic Saint-Michel non-regression: J+ forecast danger preserves any BERA altitude split delta (or BRA 3 in legacy D3),
        //    ~15° 60m mean slope, and finite outputs even if wind_dir is temporarily null!
        const ptLive = srv.samplePoint(45.09273, 5.61470, "live", "small_spaced", false);
        const ptD3 = srv.samplePoint(45.09273, 5.61470, "d3", "small_spaced", false);
        const ptFcst = srv.samplePoint(45.09273, 5.61470, "fcst", "small_spaced", false);
        assert(ptD3 && ptD3.massif === "Vercors");
        assert.strictEqual(ptD3.danger, ptFcst.danger);
        assert.strictEqual(ptD3.dLocal, ptFcst.dLocal);
        const vLiveM = srv.bra.state.liveMassifs.find((m) => m.key === "vercors");
        const vLiveRmax = Math.max(1, Math.min(5, Math.round(Number(vLiveM.rmax ?? vLiveM.r1 ?? 2))));
        const expFcstD = ptD3.forecast_mode === "snowpack_arome_jplus"
          ? Math.max(1, Math.min(5, ptLive.danger + (ptD3.fcst_danger - vLiveRmax)))
          : 3;
        assert.strictEqual(ptD3.danger, expFcstD);
        assert.strictEqual(ptD3.bera_alt, null);
        assert(ptD3.slope >= 12 && ptD3.slope <= 21, `Unexpected Pic St-Michel slope: ${ptD3.slope}`);
        assert(Number.isFinite(ptD3.rrNivo) && Number.isFinite(ptD3.dLocal));

        // Temporarily null out Vercors wind_dir to ensure no NaN propagation in forecast mode
        const vIdx = srv.bra.state.liveMassifs.findIndex((m) => m.key === "vercors");
        const savedLiveWd = srv.bra.state.liveMassifs[vIdx].wind_dir;
        const savedBaseWd = srv.bra.state.baseMassifs[vIdx].wind_dir;
        const savedLiveFwd = srv.bra.state.liveMassifs[vIdx].fcst_wind_dir;
        const savedBaseFwd = srv.bra.state.baseMassifs[vIdx].fcst_wind_dir;
        srv.bra.state.liveMassifs[vIdx].wind_dir = null;
        srv.bra.state.baseMassifs[vIdx].wind_dir = null;
        srv.bra.state.liveMassifs[vIdx].fcst_wind_dir = null;
        srv.bra.state.baseMassifs[vIdx].fcst_wind_dir = null;
        const ptNullWd = srv.samplePoint(45.09273, 5.61470, "fcst", "small_spaced", false);
        srv.bra.state.liveMassifs[vIdx].wind_dir = savedLiveWd;
        srv.bra.state.baseMassifs[vIdx].wind_dir = savedBaseWd;
        srv.bra.state.liveMassifs[vIdx].fcst_wind_dir = savedLiveFwd;
        srv.bra.state.baseMassifs[vIdx].fcst_wind_dir = savedBaseFwd;
        assert(Number.isFinite(ptNullWd.rrNivo) && Number.isFinite(ptNullWd.critWeight), "NaN when wind_dir is null!");
      }

      // 5. BRA cache version changes when wind_dir / vw / rmax change
      const mgr = createBraManager({
        target_date: "2026-12-17",
        massifs: [{ key: "vercors", date: "2026-12-17", r1: 2, r2: 2, rmax: 2, alt: 2000, aspects: ["N"], snow72: 10, wind_dir: 180, vw: 5.0 }],
      });
      // Verify elevation threshold parity
      assert.strictEqual(dangerForElevation({ alt: 2000, r1: 3, r2: 2, loc1: ">2000", loc2: "<2000" }, 2000), 3);
      assert(Math.abs(snowlineForAspect({ snowline_n: 1200, snowline_s: 1600 }, 90) - 1400) < 1e-6);

      if (srv) {
        // 6. HTTP API tests (/api/inspect, /api/route validation, /api/tile PNG)
        const listener = http.createServer(srv.app);
        await new Promise((res) => listener.listen(0, "127.0.0.1", res));
        const port = listener.address().port;
        const base = `http://127.0.0.1:${port}`;
        try {
          // Malformed /api/route waypoints must return 400, not 500
          const bad1 = await fetch(`${base}/api/route`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ points: [null, "bad"] }),
          });
          assert.strictEqual(bad1.status, 400);

          const bad2 = await fetch(`${base}/api/route`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ points: [[45.1, 5.9], [999, 5.9]] }),
          });
          assert.strictEqual(bad2.status, 400);

          // Valid route returns crux + waypointElevs
          const okRoute = await fetch(`${base}/api/route`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ points: [[45.145, 5.955], [45.152, 5.977]], scen: "d3" }),
          }).then((r) => r.json());
          assert(okRoute.crux && Array.isArray(okRoute.waypointElevs) && okRoute.waypointElevs.length === 2);
          assert(["safe", "runout", "caution", "danger", "critical"].includes(okRoute.maxLevel), `Bad maxLevel: ${okRoute.maxLevel}`);
          assert(okRoute.exposure && typeof okRoute.exposure.totalM === "number" && okRoute.exposure.totalM > 0);
          assert(Array.isArray(okRoute.passages) && okRoute.passages.length <= 5);
          assert.strictEqual(typeof okRoute.totalPassages, "number");
          assert(Array.isArray(okRoute.profile) && okRoute.profile.length >= 2 && okRoute.profile.length <= 180);

          // Tile endpoint returns valid PNG signature
          const tileBuf = Buffer.from(
            await (await fetch(`${base}/api/tile/14/8447/5887.png?layer=nivodiff&scen=d3&group=small_spaced`)).arrayBuffer()
          );
          assert.strictEqual(tileBuf[0], 0x89);
          assert.strictEqual(tileBuf.toString("ascii", 1, 4), "PNG");
          const defInspect = await (await fetch(`${base}/api/inspect?lat=45.09273&lon=5.61470&scen=d3`)).json();
          assert.strictEqual(defInspect.frGroup, 1, "Default /api/inspect group should be neutral FR x1 (large_unspaced)");
          const smallSpaced = await (await fetch(`${base}/api/inspect?lat=45.09273&lon=5.61470&scen=d3&group=small_spaced`)).json();
          assert.strictEqual(smallSpaced.frGroup, 3, "small_spaced must be official Munter FR x3");
          const smallUnspaced = await (await fetch(`${base}/api/inspect?lat=45.09273&lon=5.61470&scen=d3&group=small_unspaced`)).json();
          assert.strictEqual(smallUnspaced.frGroup, 2, "small_unspaced must be official Munter FR x2");
          const largeSpaced = await (await fetch(`${base}/api/inspect?lat=45.09273&lon=5.61470&scen=d3&group=large_spaced`)).json();
          assert.strictEqual(largeSpaced.frGroup, 2, "large_spaced must be official Munter FR x2");
          const legacyUnspaced = await (await fetch(`${base}/api/inspect?lat=45.09273&lon=5.61470&scen=d3&group=unspaced`)).json();
          assert.strictEqual(legacyUnspaced.frGroup, 1, "Legacy ?group=unspaced must map to neutral FR x1");
        } finally {
          listener.close();
        }
      }

      // 7. Frontend public/index.html checks (JS compilation, zero forbidden jargon, GPX elevation interpolation, OOB reset)
      const html = fs.readFileSync(path.join(__dirname, "public", "index.html"), "utf8");
      const scriptMatch = html.match(/<script>([\s\S]*?)<\/script>/);
      assert(scriptMatch, "Missing <script> block in index.html");
      new Function(scriptMatch[1]); // syntax check
      assert(!/yeti|\bb9\b|log₂|log2|log-lin|odds|cotes|min\. 1\/5/i.test(html), "Forbidden UI jargon found in index.html");
      assert(html.includes("function resetOutOfBoundsUI("), "Missing resetOutOfBoundsUI");
      assert(html.includes("function resolveExportElevation("), "Missing resolveExportElevation");
      assert(html.includes('id="route-summary-card"'), "Missing route-summary-card");

      // Test resolveExportElevation directly
      const fnMatch = scriptMatch[1].match(/function resolveExportElevation[\s\S]*?\n    \}/);
      assert(fnMatch, "Could not extract resolveExportElevation");
      const makeResolver = new Function("state", `${fnMatch[0]}; return resolveExportElevation;`);
      const resolver = makeResolver({ traceElevs: [1500, 1900, 2300] });
      // Preserves original GPX <ele> if present
      assert.strictEqual(resolver([45.1, 5.9, 1777.4], 0, 5), 1777);
      // Uses exact index when lengths match
      assert.strictEqual(resolver([45.1, 5.9], 1, 3), 1900);
      // Smoothly interpolates DEM traceElevs when rawTracePts > 180 downsampled points
      assert.strictEqual(resolver([45.1, 5.9], 1, 5), 1700);
      assert.strictEqual(resolver([45.1, 5.9], 4, 5), 2300);

      // Undo/redo & round-trip controls and helpers
      assert(html.includes('id="btn-undo-trace"') && html.includes('id="btn-redo-trace"') && html.includes('id="btn-roundtrip"'));
      const rtMatch = scriptMatch[1].match(/function buildRoundTripPoints[\s\S]*?\n    \}/);
      const clMatch = scriptMatch[1].match(/function isTraceClosedAtStart[\s\S]*?\n    \}/);
      assert(rtMatch && clMatch, "Could not extract round-trip helpers");
      const { buildRoundTripPoints, isTraceClosedAtStart } = new Function(`${rtMatch[0]}\n${clMatch[0]}\nreturn { buildRoundTripPoints, isTraceClosedAtStart };`)();
      const oneWay = [[45.1, 5.9], [45.15, 5.95], [45.2, 6.0]];
      assert.strictEqual(isTraceClosedAtStart(oneWay), false);
      const rt = buildRoundTripPoints(oneWay);
      assert.strictEqual(rt.length, 5);
      assert.deepStrictEqual(rt[0], rt[4]);
      assert.deepStrictEqual(rt[1], rt[3]);
      assert.strictEqual(isTraceClosedAtStart(rt), true);

      // Anonymous stats tracker (zero raw IP, bot filter, referer sanitization, daily rotation)
      const { createStatsTracker, isBot, sanitizeRefererKey, dailyVisitorHash } = require("./stats");
      assert.strictEqual(isBot("curl/8.5.0"), true);
      assert.strictEqual(isBot("GoogleHC/1.0"), true);
      assert.strictEqual(isBot(""), true);
      assert.strictEqual(isBot("Mozilla/5.0 (iPhone) Mobile/15E148"), false);
      assert.strictEqual(sanitizeRefererKey("https://skitour.fr/forums/1"), "ref_skitour_fr");
      assert.strictEqual(sanitizeRefererKey("https://www.camptocamp.org/outings"), "ref_camptocamp_org");
      assert.strictEqual(sanitizeRefererKey("https://nivodiff.cloud.run/"), null);
      assert.notStrictEqual(
        dailyVisitorHash("2026-12-18", "1.2.3.4", "UA"),
        dailyVisitorHash("2026-12-19", "1.2.3.4", "UA")
      );
      const st = createStatsTracker({ enabled: false });
      const d = new Date("2026-12-18T13:15:00Z");
      const reqMob = {
        headers: {
          "user-agent": "Mozilla/5.0 iPhone Mobile",
          "x-forwarded-for": "203.0.113.9",
          referer: "https://skitour.fr/forums/9",
        },
      };
      assert.strictEqual(st.record("page", reqMob, d), true);
      assert.strictEqual(st.record("open", reqMob, d), true);
      assert.strictEqual(st.record("inspect", reqMob, d), true);
      assert.strictEqual(st.record("route", reqMob, d), true);
      const payloadStr = JSON.stringify(st._buildCommitPayload("2026-12-18", st._pending.get("2026-12-18")));
      assert.ok(!payloadStr.includes("203.0.113.9"));
      assert.ok(payloadStr.includes("ref_skitour_fr") && payloadStr.includes("h_13") && payloadStr.includes("mobile"));

      // Official 4-option Werner Munter group selector with neutral FR x1 default (large_unspaced) + visible reminders
      assert.ok(html.includes('id="grp-large_unspaced" class="active"'), "large_unspaced (FR x1) should be active by default");
      assert.ok(html.includes('id="grp-small_unspaced"') && html.includes('id="grp-large_spaced"'), "All 4 Munter group options must be present");
      assert.ok(!html.includes('id="grp-small_spaced" class="active"'), "small_spaced must not be active by default");
      assert.ok(html.includes('VALID_GROUPS.includes(qGroupRaw) ? qGroupRaw : "large_unspaced"'), "state.group default should be large_unspaced");
      assert.ok(html.includes('id="val-rr-cond"') && html.includes('id="route-sum-cond"') && html.includes('id="munter-factors-card"'));

      // Missing/synthetic massif date must never spoof latestBulletinDate / latestValidDate, and staggered offices keep polling
      {
        const bu = require("./bra_updater");
        const mockMassifs = [
          ...Array.from({ length: 25 }, (_, i) => ({ key: `m${i}`, date: "2026-12-19", date_validite: "2026-12-20T18:00:00", accidentel: "ok" })),
          ...Array.from({ length: 10 }, (_, i) => ({ key: i === 0 ? "belledonne" : `lag${i}`, date: "2026-12-18", date_validite: "2026-12-19T18:00:00", accidentel: "ok" })),
          { key: "andorre", date: "", date_validite: "", accidentel: "" },
        ];
        assert.strictEqual(bu.computeRepresentativeBulletinDate(mockMassifs), "2026-12-19");
        assert.strictEqual(bu.computeRepresentativeValidDate(mockMassifs), "2026-12-20");
        const cov = bu.computeCoverageStats(mockMassifs, "2026-12-20");
        assert.strictEqual(cov.activeMassifCount, 35);
        assert.strictEqual(cov.upToDateCount, 25);
        assert.strictEqual(cov.allUpToDate, false);
        assert.ok(cov.laggingKeys.includes("belledonne"));
        // When 25/35 are at Dec 20 and 10/35 (incl. belledonne) lag at 16:25 Paris, needsRefresh MUST fire after 2 min (not sleep 4h!)
        const braMgr = bu.createBraManager({ target_date: "2026-12-20", massifs: mockMassifs });
        braMgr.state.lastCycleChecked = "2026-12-20";
        const t1625 = new Date("2026-12-19T15:25:00Z"); // 16:25 CET
        braMgr.state.lastCheckedMs = t1625.getTime() - 130 * 1000; // 2 min 10 s ago
        assert.strictEqual(braMgr.needsRefresh(t1625), true);
        assert.strictEqual(braMgr.getSyncSummary(t1625).upToDate, false);
        assert.strictEqual(braMgr.getSyncSummary(t1625).upToDateCount, 25);
        // Before 16:00 Paris (15:30 CET = 14:30 UTC): expected active BRA is valid today (Dec 19)
        assert.strictEqual(bu.getExpectedBraCycle(new Date("2026-12-19T14:30:00Z")).expectedValidDate, "2026-12-19");
        // After 16:00 Paris (16:05 CET = 15:05 UTC): expected active BRA is valid tomorrow (Dec 20)
        assert.strictEqual(bu.getExpectedBraCycle(new Date("2026-12-19T15:05:00Z")).expectedValidDate, "2026-12-20");
        assert.ok(html.includes("braSync.upToDate === false"), "UI should distinguish stale/partial BRA from complete BRA");
        assert.ok(html.includes("braSync.latestValidDate"), "UI header/button should display canonical validity date");
        assert.ok(html.includes("info.bera_valid_date"), "UI point card should display canonical validity date");
        assert.ok(!html.includes(': info.bera_date})'), "#sel-tag must NOT display raw issue date bera_date");
        assert.ok(!html.includes('id="btn-refresh-bra"'), "Manual BRA refresh button must be removed from UI");
        assert.ok(html.includes('fetch("/api/bra/status"'), "Open tabs should auto-poll /api/bra/status");
        assert.ok(html.includes("braSync.syncInProgress"), "UI should show syncing state with fast retry during cold-start BRA fetch");

        // Decoupled AROME + Firestore cache round-trip: slow AROME must NEVER delay BRA updates, and cold start hydrates immediately
        {
          const expCycle = bu.getExpectedBraCycle(new Date());
          const staleBase = {
            target_date: "2026-12-10",
            massifs: [{ key: "belledonne", name: "Belledonne", r1: 2, r2: 2, rmax: 2, alt: null, date: "2026-12-09", date_validite: "2026-12-10T18:00:00", aspects: ["N"], snow72: 5, vw: 2, wind_dir: 270 }],
          };
          let savedSnap = null;
          let aromeResolved = false;
          const mgr1 = bu.createBraManager(staleBase, {
            fetchBraFn: async () => ({
              belledonne: {
                r1: 2, r2: 3, rmax: 3, alt: 2000, loc1: "<2000", loc2: ">2000",
                date: expCycle.expectedBulletinDate,
                date_bulletin: `${expCycle.expectedBulletinDate}T16:00:00`,
                date_validite: `${expCycle.expectedValidDate}T18:00:00`,
                date_diffusion: `${expCycle.expectedBulletinDate}T16:02:00`,
                aspects: ["N", "NE"],
                accidentel: "Plaques à vent.",
              },
            }),
            fetchAromeFn: () => new Promise((resolve) => {
              const t = setTimeout(() => { aromeResolved = true; resolve({ belledonne: { snow72: 18, vw: 7, wind_dir: 240 } }); }, 1500);
              if (t.unref) t.unref();
            }),
            persistSaveFn: async (snap) => { savedSnap = snap; },
          });
          const t0 = Date.now();
          const sum1 = await mgr1.refreshNow({ force: true });
          const elapsedMs = Date.now() - t0;
          assert.ok(elapsedMs < 500, `BRA refresh must NOT wait for slow AROME (took ${elapsedMs}ms)`);
          assert.strictEqual(aromeResolved, false, "AROME should still be running asynchronously after BRA applied");
          assert.strictEqual(sum1.latestValidDate, expCycle.expectedValidDate);
          assert.strictEqual(sum1.upToDate, true);
          assert.ok(savedSnap && savedSnap.massifs.length === 1, "BRA snapshot must be persisted immediately");

          // Cold start manager hydrates directly from persisted snapshot without calling Météo-France,
          // preserves the persisted AROME lastMeteoMs (never Date.now()), and prevents concurrent
          // maybeTriggerBackgroundRefresh() calls from firing a redundant Météo-France fetch while hydrating.
          const oldMeteoMs = Date.now() - 40 * 60 * 1000;
          const agedSnap = {
            ...savedSnap,
            meteoUpdated: true,
            lastMeteoMs: oldMeteoMs,
          };
          let mfCalledOnColdStart = false;
          const mgrCold = bu.createBraManager(staleBase, {
            persistLoadFn: async () => {
              await new Promise((r) => setTimeout(r, 40));
              return agedSnap;
            },
            fetchBraFn: async () => { mfCalledOnColdStart = true; return {}; },
          });
          const hydPromise = mgrCold.hydrateFromFirestore();
          // Simulate an incoming /api/inspect arriving mid-hydration on cold start
          mgrCold.maybeTriggerBackgroundRefresh();
          const hydrated = await hydPromise;
          await new Promise((r) => setTimeout(r, 20));
          assert.strictEqual(hydrated, true);
          const coldSum = mgrCold.getSyncSummary();
          assert.strictEqual(coldSum.latestValidDate, expCycle.expectedValidDate);
          assert.strictEqual(coldSum.upToDate, true);
          assert.strictEqual(
            coldSum.lastMeteoIso,
            new Date(oldMeteoMs).toISOString(),
            `Hydration must preserve persisted lastMeteoMs (${new Date(oldMeteoMs).toISOString()}), got ${coldSum.lastMeteoIso}`
          );
          await mgrCold.refreshNow({ force: false });
          assert.strictEqual(mfCalledOnColdStart, false, "Hydrated up-to-date cold start must skip redundant Météo-France fetch");
        }

        // Live local risk modulation must stay centered on official BRA level across aspects (no systematic +0.8..+1.0 inflation)
        if (srv) {
          const { computePixelLiveRisk } = srv;
          const baseM = { aspects: ["N", "NE", "NW"], snow72: 10, vw: 2, wind_dir: 220 };
          const liveM = { aspects: ["N", "NE", "E", "SE", "S", "SW", "W", "NW"], snow72: 25, vw: 12, wind_dir: 160 };
          const pMed = 0.116;
          const leeRes = computePixelLiveRisk(pMed, pMed, 1.0, 3, 1.0, 340, 25, baseM, liveM);
          const windRes = computePixelLiveRisk(pMed, pMed, 0.0, 3, 1.0, 160, -15, baseM, liveM);
          // Zero-mean check across all 8 aspects at neutral Sx=0: geometric mean of mLocal must stay close to 1.0
          const logSum = [0, 45, 90, 135, 180, 225, 270, 315].reduce((acc, a) => {
            const cwB = [0, 45, 315].includes(a) ? 1 : 0;
            return acc + Math.log2(computePixelLiveRisk(pMed, pMed, cwB, 3, 1.0, a, 0, baseM, liveM).mLocal);
          }, 0);
          assert.ok(Math.abs(logSum / 8) < 0.02, `Live mLocal mean log2 bias too large: ${logSum / 8}`);
          assert.ok(leeRes.dLocal > windRes.dLocal - 0.05 && leeRes.dLocal < 3.6, `Expected realistic leeward dLocal in BRA 3, got ${leeRes.dLocal}`);
          assert.ok(windRes.dLocal < 3.2, `Windward scoured slope must not jump near BRA 4, got ${windRes.dLocal}`);
        }

        // 8. 3-case BRA XML structure tests: uniform temporal evolution, geographic S/N split, and -1 unrated guard
        const xmlEvol = `<BULLETINS_NEIGE_AVALANCHE ID="66" MASSIF="HAUTE-BIGORRE" DATEBULLETIN="2026-12-19T16:00:00" DATEVALIDITE="2026-12-20T18:00:00">
          <CARTOUCHERISQUE><RISQUE RISQUE1="2" EVOLURISQUE1="3" LOC1="" ALTITUDE="" RISQUE2="" EVOLURISQUE2="" LOC2="" RISQUEMAXI="3"/><PENTE N="true" NE="true" NW="true"/></CARTOUCHERISQUE>
        </BULLETINS_NEIGE_AVALANCHE>`;
        const pEvol = parseBeraXml(xmlEvol);
        assert.strictEqual(pEvol.alt, null, "Uniform temporal evolution must NOT fabricate alt=2000");
        assert.strictEqual(pEvol.r1, 3);
        assert.strictEqual(pEvol.r2, 3);
        assert.strictEqual(pEvol.r1_init, 2);
        assert.strictEqual(pEvol.evol1, 3);
        assert.strictEqual(dangerForElevation(pEvol, 1500), 3);
        assert.strictEqual(dangerForElevation(pEvol, 2600), 3);

        const xmlGeo = `<BULLETINS_NEIGE_AVALANCHE ID="11" MASSIF="HAUTE-MAURIENNE" DATEBULLETIN="2026-12-19T16:00:00" DATEVALIDITE="2026-12-20T18:00:00">
          <CARTOUCHERISQUE><RISQUE RISQUE1="3" EVOLURISQUE1="" LOC1="S" ALTITUDE="" RISQUE2="2" EVOLURISQUE2="" LOC2="N" RISQUEMAXI="3"/><PENTE N="true" E="true" W="true"/></CARTOUCHERISQUE>
        </BULLETINS_NEIGE_AVALANCHE>`;
        const pGeo = { ...parseBeraXml(xmlGeo), lat_mid: 45.28, lon_mid: 6.95 };
        assert.strictEqual(pGeo.alt, null);
        assert.strictEqual(pGeo.r1, 3);
        assert.strictEqual(pGeo.r2, 2);
        assert.strictEqual(dangerForElevation(pGeo, 1700, 45.20, 6.95), 3, "Southern Haute-Maurienne must be BRA 3 at all elevations");
        assert.strictEqual(dangerForElevation(pGeo, 2800, 45.35, 6.95), 2, "Northern Haute-Maurienne must be BRA 2 at all elevations");

        const xmlUnrated = `<BULLETINS_NEIGE_AVALANCHE ID="68" MASSIF="ANDORRE" DATEBULLETIN="2025-06-11T16:00:00" DATEVALIDITE="2025-06-12T18:00:00">
          <CARTOUCHERISQUE><RISQUE RISQUE1="-1" RISQUE2="-1" RISQUEMAXI="-1"/></CARTOUCHERISQUE>
        </BULLETINS_NEIGE_AVALANCHE>`;
        const pUnrated = parseBeraXml(xmlUnrated);
        assert.ok(pUnrated.r1 >= 1 && pUnrated.rmax >= 1, "Unrated -1 XML tags must never leak negative danger levels");

        // 9. Stats visitor batch cap (<= 500 per Firestore commit)
        const stCap = createStatsTracker({ enabled: false, projectId: "demo-project" });
        for (let i = 0; i < 620; i++) {
          stCap.record("open", { headers: { "user-agent": "Mozilla/5.0", "x-forwarded-for": `198.51.100.${i}` } }, d);
        }
        const bkt620 = stCap._pending.get("2026-12-18");
        assert.strictEqual(bkt620.hashes.size, 620);
        const commit620 = stCap._buildCommitPayload("2026-12-18", bkt620);
        const visTransform = commit620.writes[0].updateTransforms.find((t) => t.fieldPath === "visitorHashes");
        assert.strictEqual(visTransform.appendMissingElements.values.length, 500);

        // 10. UI Critique (Violet), race-free inspectReqId, geographic split formatter, and 360-pt GPX sampling
        assert.ok(html.includes('"Critique (Violet)"'), "Missing Critique (Violet) verdict badge in index.html");
        assert.ok(html.includes("let inspectReqId = 0;"), "Missing inspectReqId race guard in index.html");
        assert.ok(html.includes("function formatBraLocLabel("), "Missing formatBraLocLabel in index.html");
        assert.ok(html.includes("downsamplePoints(pts, 360)"), "Expected 360-point GPX sampling in index.html");

        // 11. J+ forecast centering across Haute-Ariège & Orlu (must center near massif forecast danger, never collapse)
        if (srv) {
          const ptHaD3 = srv.samplePoint(42.68, 1.72, "fcst", "large_spaced", false);
          const ptOrluD3 = srv.samplePoint(42.73, 1.86, "fcst", "large_spaced", false);
          for (const [lbl, pt] of [["Haute-Ariege", ptHaD3], ["Orlu", ptOrluD3]]) {
            assert.ok(pt && !pt.outOfBounds, `${lbl} test point should be inside BRA massif`);
            if (!pt.isSnowFree) {
              const delta = pt.dLocalRaw - pt.danger;
              assert.ok(delta >= -0.85 && delta <= 0.85, `${lbl} forecast delta out of centered range: ${delta} (dLocal=${pt.dLocal}, danger=${pt.danger})`);
            }
          }
        }
      }

      console.log("ALL_NODE_TESTS_OK");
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
    assert proc.returncode == 0, f"Node regression suite failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ALL_NODE_TESTS_OK" in proc.stdout


def test_deep_audit_physics_terrain_and_pro_regressions(tmp_path: Path) -> None:
    """Verify deep-audit fixes across WindSlabModule, ThinSpotIntegrator, Winstral Sx, bare-ground .pro, and BERA XML."""
    from nivodiff.data.bera import danger_at_from_row, parse_bera_xml
    from nivodiff.data.snowpack_io import parse_latest_snowpack_profile
    from nivodiff.data.terrain import compute_winstral_sx
    from nivodiff.physics.constitutive import ConstitutiveOutputs, SnowConstitutiveModel
    from nivodiff.physics.thin_spots import ThinSpotIntegrator
    from nivodiff.physics.wind_slab import DifferentiableWindSlab

    # 1. Dense melt-freeze crust / ice (720 kg/m^3, grain_type 6=MF) must NOT be clamped down to 550 kg/m^3 under zero wind
    crust_prof = SnowProfile(
        thickness=np.array([0.08, 0.25, 0.40], dtype=np.float32),
        density=np.array([720.0, 260.0, 310.0], dtype=np.float32),
        temperature=np.array([270.15, 269.15, 271.15], dtype=np.float32),
        grain_size=np.array([1.2e-3, 0.8e-3, 1.0e-3], dtype=np.float32),
        grain_type=np.array([6, 2, 3], dtype=np.int64),
        lwc=np.zeros(3, dtype=np.float32),
    )
    ws = DifferentiableWindSlab()
    out_b = ws(
        collate_profiles([crust_prof]),
        wind_drift_raw=torch.tensor([0.0]),
        lee_alignment=torch.tensor([0.0]),
        winstral_sx_deg=torch.tensor([0.0]),
        snow72_raw=torch.tensor([0.0]),
    )
    assert float(out_b.batch.density[0, 0].detach()) == 720.0

    # 2. ThinSpotIntegrator must work in float64 AND never pick invalid surface layer k=0 when valid weak layer exists
    batch32 = collate_profiles([make_archetype_profile("persistent_slab")])
    batch64 = batch32.__class__(
        thickness=batch32.thickness.double(),
        density=batch32.density.double(),
        temperature=batch32.temperature.double(),
        grain_size=batch32.grain_size.double(),
        grain_type=batch32.grain_type,
        lwc=batch32.lwc.double(),
        mask=batch32.mask,
    )
    prior = SnowConstitutiveModel(learnable=False).double()
    c64 = prior(batch64, slope_deg=torch.tensor([38.0], dtype=torch.float64))
    tsi = ThinSpotIntegrator(n_quadrature=5).double()
    trig64 = tsi(batch64, c64, slope_deg=torch.tensor([38.0], dtype=torch.float64))
    assert trig64.p_slab.dtype == torch.float64 and torch.isfinite(trig64.p_slab).all()
    assert int(trig64.dominant_layer_idx[0]) >= 1

    # Force zero trigger probability everywhere by extreme shear strength: dominant_layer_idx must still be >= 1
    c_huge = ConstitutiveOutputs(
        elastic_modulus=c64.elastic_modulus,
        shear_strength=c64.shear_strength * 1e6,
        wl_compliance=c64.wl_compliance * 1e-6,
        delta_log_E=c64.delta_log_E,
        delta_log_tau=c64.delta_log_tau,
        delta_log_cwl=c64.delta_log_cwl,
    )
    trig_zero = tsi(batch64, c_huge, slope_deg=torch.tensor([25.0], dtype=torch.float64))
    assert int(trig_zero.dominant_layer_idx[0]) >= 1

    # 3. compute_winstral_sx must be C0-continuous across all 45-deg sector boundaries
    horizons = [12.0, -5.0, 22.0, 4.0, -18.0, 15.0, 8.0, -2.0]
    for boundary in (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0):
        sx_lo = compute_winstral_sx(horizons, (boundary - 0.05) % 360.0)
        sx_hi = compute_winstral_sx(horizons, (boundary + 0.05) % 360.0)
        assert abs(sx_hi - sx_lo) < 0.05, f"Discontinuity at {boundary} deg: {sx_lo} vs {sx_hi}"

    # 4. parse_latest_snowpack_profile must return None when final .pro block melted out to bare ground (0501,1,0)
    pro_melt = tmp_path / "MELT21003_live.pro"
    pro_melt.write_text(
        textwrap.dedent(
            """\
            [STATION_PARAMETERS]
            StationName=MELT
            [DATA]
            0500,01.12.2026 06:00:00
            0501,2,0,25.0
            0502,1,240.0
            0503,1,-2.5
            0506,1,0.0
            0512,1,0.8
            0513,2,440,0
            0500,19.12.2026 06:00:00
            0501,1,0
            """
        ),
        encoding="utf-8",
    )
    assert parse_latest_snowpack_profile(pro_melt) is None
    prof_dec01 = parse_latest_snowpack_profile(pro_melt, max_date="2026-12-05")
    assert prof_dec01 is not None and prof_dec01.num_layers == 1

    # 5. Python parse_bera_xml & danger_at_from_row parity on -1 unrated and uniform evolution
    rec_evol = parse_bera_xml(
        """<BULLETINS_NEIGE_AVALANCHE ID="66" MASSIF="HAUTE-BIGORRE" DATEBULLETIN="2026-12-19T16:00:00" DATEVALIDITE="2026-12-20T18:00:00">
        <CARTOUCHERISQUE><RISQUE RISQUE1="2" EVOLURISQUE1="3" ALTITUDE="" RISQUE2="" RISQUEMAXI="3"/><PENTE N="true"/></CARTOUCHERISQUE>
        </BULLETINS_NEIGE_AVALANCHE>"""
    )
    assert rec_evol.altitude_limit is None
    assert rec_evol.evol_1 == 3
    assert rec_evol.danger_at(1650.0, "N") == (3, True)

    rec_unrated = parse_bera_xml(
        """<BULLETINS_NEIGE_AVALANCHE ID="68" MASSIF="ANDORRE" DATEBULLETIN="2025-06-11T16:00:00" DATEVALIDITE="2025-06-12T18:00:00">
        <CARTOUCHERISQUE><RISQUE RISQUE1="-1" RISQUE2="-1" RISQUEMAXI="-1"/></CARTOUCHERISQUE>
        </BULLETINS_NEIGE_AVALANCHE>"""
    )
    assert rec_unrated.risque_maxi is None and rec_unrated.risque_1 is None
    assert danger_at_from_row({"risque_maxi": -1, "risque_1": -1, "risque_2": -1, "altitude_limit": 2000}, 2200.0) == (None, False)


def test_webapp_tile_ui_loading_invariants() -> None:
    """Verify frontend prevents double-loading tiles at boot, avoids zoom storms, and prioritizes /api/inspect."""
    html = (REPO_ROOT / "webapp" / "public" / "index.html").read_text(encoding="utf-8")
    assert 'fetch("/api/meta", { priority: "high" })' in html
    assert "updateWhenZooming: false" in html
    assert "updateWhenIdle: true" in html
    assert "keepBuffer: 1" in html
    assert 'fetch(url, { priority: "high", signal: inspectController.signal })' in html
    assert 'priority: "high",' in html and "signal: traceController.signal" in html
    # Bottom of script must not trigger an unversioned v=init refreshRiskLayer() before /api/meta resolves
    tail = html.split("syncButtons();")[-1]
    assert "updateLegend();" in tail
    assert "refreshRiskLayer();" not in tail


@pytest.mark.skipif(
    not (REPO_ROOT / "webapp" / "data" / "alpes_grid.bin").exists(),
    reason="Requires local binary DEM/model grids in webapp/data/",
)
def test_tile_indexed4_lru_cache_and_inspect_preemption() -> None:
    """Verify 4-bit indexed PNG format, LRU cache hit/invalidation, and /api/inspect preemption under tile burst."""
    script = textwrap.dedent(
        """\
        const assert = require("assert");
        const http = require("http");
        const { execFile } = require("child_process");
        const { PNG } = require("pngjs");
        const srv = require("./server.js");

        const ALLOWED = new Set([
          "0,0,0,0",
          "249,115,22,160",
          "239,68,68,185",
          "147,51,234,205",
          "56,189,248,125",
          "56,189,248,160",
          "56,189,248,185",
        ]);

        const server = http.createServer(srv.app);
        server.listen(0, "127.0.0.1", async () => {
          try {
            const port = server.address().port;
            const agent = new http.Agent({ keepAlive: false, maxSockets: 64 });
            const get = (u) => new Promise((resolve, reject) => {
              const t0 = performance.now();
              http.get(`http://127.0.0.1:${port}${u}`, { agent }, (r) => {
                const ch = [];
                r.on("data", (d) => ch.push(d));
                r.on("end", () => resolve({
                  ms: performance.now() - t0,
                  status: r.statusCode,
                  buf: Buffer.concat(ch),
                }));
              }).on("error", reject);
            });

            // 1. Valid 4-bit indexed PNG with exact 7-color palette & compact size (<20 KB)
            srv.clearTileCache();
            const tileUrl = "/api/tile/14/8464/5896.png?scen=live&group=large_unspaced&tracked=0&runout=1";
            const r1 = await get(tileUrl);
            assert.strictEqual(r1.status, 200);
            assert.strictEqual(r1.buf.toString("ascii", 1, 4), "PNG");
            assert.strictEqual(r1.buf[24], 4, "Expected 4-bit indexed PNG depth");
            assert.strictEqual(r1.buf[25], 3, "Expected PNG indexed color type 3 (PLTE)");
            assert(r1.buf.length < 20 * 1024, `Expected <20 KB indexed PNG, got ${r1.buf.length}`);
            const decoded = PNG.sync.read(r1.buf);
            assert.strictEqual(decoded.width, 256);
            assert.strictEqual(decoded.height, 256);
            let colored = 0;
            for (let i = 0; i < decoded.data.length; i += 4) {
              const key = `${decoded.data[i]},${decoded.data[i+1]},${decoded.data[i+2]},${decoded.data[i+3]}`;
              assert(ALLOWED.has(key), `Unexpected pixel RGBA ${key}`);
              if (decoded.data[i+3] > 0) colored++;
            }
            assert(colored > 1000, "Expected non-trivial steep alpine terrain in test tile");

            // 2. LRU cache hit & automatic invalidation on bra.state.version change
            assert.strictEqual(srv.getTileCacheStats().entries, 1);
            const rHit = await get(tileUrl);
            assert.strictEqual(Buffer.compare(r1.buf, rHit.buf), 0);
            const oldVer = srv.bra.state.version;
            srv.bra.state.version = oldVer + "-test-bump";
            await get(tileUrl);
            assert.strictEqual(srv.getTileCacheStats().entries, 1);
            srv.bra.state.version = oldVer;
            srv.clearTileCache();

            // 3. Separate-process client: /api/inspect must preempt a 24-tile concurrent uncached burst
            const clientCode = `
              const http = require("http");
              const agent = new http.Agent({ keepAlive: false, maxSockets: 64 });
              const get = (u) => new Promise((res, rej) => {
                const t0 = performance.now();
                http.get("http://127.0.0.1:${port}" + u, { agent }, (r) => {
                  r.resume();
                  r.on("end", () => res({ ms: performance.now() - t0, status: r.statusCode }));
                }).on("error", rej);
              });
              (async () => {
                const t0 = performance.now();
                const reqs = [];
                for (let dx = 0; dx < 6; dx++) {
                  for (let dy = 0; dy < 4; dy++) {
                    reqs.push(get("/api/tile/14/" + (8462 + dx) + "/" + (5894 + dy) + ".png?scen=live&group=large_unspaced&tracked=0&runout=1"));
                  }
                }
                await new Promise((r) => setTimeout(r, 30));
                const insp = await get("/api/inspect?lat=45.15438&lon=6.14383&scen=live&group=large_unspaced&tracked=0");
                const inspDoneAt = performance.now() - t0;
                await Promise.all(reqs);
                const burstWall = performance.now() - t0;
                console.log(JSON.stringify({ inspMs: insp.ms, inspStatus: insp.status, inspDoneAt, burstWall }));
              })().catch((e) => { console.error(e); process.exit(1); });
            `;
            const clientOut = await new Promise((resolve, reject) => {
              execFile(process.execPath, ["-e", clientCode], { timeout: 20000 }, (err, stdout, stderr) => {
                if (err) reject(new Error(stderr || err.message));
                else resolve(stdout.trim());
              });
            });
            const stats = JSON.parse(clientOut);
            assert.strictEqual(stats.inspStatus, 200);
            assert(stats.inspMs < 250, `/api/inspect starved behind tile burst: ${stats.inspMs.toFixed(1)} ms`);
            assert(
              stats.inspDoneAt < stats.burstWall - 50,
              `/api/inspect (${stats.inspDoneAt.toFixed(0)} ms) did not finish ahead of tile burst (${stats.burstWall.toFixed(0)} ms)`
            );
            console.log(`OK indexed4=${(r1.buf.length/1024).toFixed(1)}KB inspect=${stats.inspMs.toFixed(1)}ms burst=${stats.burstWall.toFixed(0)}ms`);
            server.close(() => process.exit(0));
          } catch (err) {
            console.error(err);
            server.close(() => process.exit(1));
          }
        });
        """
    )
    proc = subprocess.run(
        ["node", "-e", script],
        cwd=str(REPO_ROOT / "webapp"),
        env={**os.environ, "NIVODIFF_DISABLE_IGN_DEM": "1"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"Node preemption test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "OK indexed4=" in proc.stdout


def test_place_search_and_alphabetical_massifs() -> None:
    """Verify alphabetical massif sorting in index.html and /api/search local massif matching."""
    html = (REPO_ROOT / "webapp" / "public" / "index.html").read_text(encoding="utf-8")
    assert 'localeCompare(String(b.name || ""), "fr"' in html
    assert 'id="place-search-input"' in html
    assert "/api/search?q=" in html

    script = textwrap.dedent(
        """\
        const assert = require("assert");
        const http = require("http");
        const srv = require("./server.js");
        const server = http.createServer(srv.app);
        server.listen(0, "127.0.0.1", async () => {
          try {
            const p = server.address().port;
            const rShort = await (await fetch(`http://127.0.0.1:${p}/api/search?q=a`)).json();
            assert.deepStrictEqual(rShort.results, []);
            const rMas = await (await fetch(`http://127.0.0.1:${p}/api/search?q=devoluy`)).json();
            assert(rMas.results.length >= 1, "Expected accent-insensitive massif match for devoluy");
            assert.strictEqual(rMas.results[0].massifKey, "devoluy");
            assert.strictEqual(rMas.results[0].kind, "massif");
            console.log("SEARCH_TEST_OK");
            server.close(() => process.exit(0));
          } catch (err) {
            console.error(err);
            server.close(() => process.exit(1));
          }
        });
        """
    )
    proc = subprocess.run(
        ["node", "-e", script],
        cwd=str(REPO_ROOT / "webapp"),
        env={**os.environ, "NIVODIFF_SKIP_GRIDS": "1", "NIVODIFF_DISABLE_IGN_SEARCH": "1", "BRA_CACHE_DISABLED": "1"},
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, f"Search test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "SEARCH_TEST_OK" in proc.stdout


def test_snowpack_370_safety_patch_and_ci_wiring() -> None:
    """Verify the reproducible SNOWPACK 3.7.0 safety backport patch and CI wiring."""
    patch_path = REPO_ROOT / "patches" / "snowpack-3.7.0-safety.patch"
    build_script = REPO_ROOT / "scripts" / "build_patched_snowpack_370.sh"
    workflow_path = REPO_ROOT / ".github" / "workflows" / "daily-update.yml"

    assert patch_path.is_file(), "Missing patches/snowpack-3.7.0-safety.patch"
    assert build_script.is_file() and os.access(build_script, os.X_OK), "build_patched_snowpack_370.sh must be executable"

    patch_txt = patch_path.read_text(encoding="utf-8")
    touched = set()
    for line in patch_txt.splitlines():
        if line.startswith("diff --git "):
            parts = line.split()
            if len(parts) >= 4:
                touched.add(parts[2].removeprefix("a/"))

    # Safety-only scope: prevents crashes/leaks/OOB with 100% bit-exact 3.7.0 physics parity
    assert touched == {
        "snowpack/DataClasses.cc",
        "snowpack/StabilityAlgorithms.cc",
        "snowpack/snowpackCore/Solver.cc",
        "snowpack/snowpackCore/VapourTransport.cc",
    }, f"Unexpected files in 3.7.0 safety patch: {sorted(touched)}"
    assert "delete Seaice;" in patch_txt
    assert "lwc_sum_soil = source.lwc_sum_soil;" in patch_txt
    assert "return false;" in patch_txt
    assert "Snowpack::min_ice_content" in patch_txt
    assert "Xdata.getNumberOfNodes()" in patch_txt

    wf_txt = workflow_path.read_text(encoding="utf-8")
    assert "patches/snowpack-3.7.0-safety.patch" in wf_txt
    assert "scripts/build_patched_snowpack_370.sh" in wf_txt
