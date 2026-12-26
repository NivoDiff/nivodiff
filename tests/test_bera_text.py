"""Unit & parity tests for French BERA full-text extraction and pure-NumPy TF-IDF scoring."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from nivodiff.data.bera_text import (
    BERA_TEXT_SCALAR_COLS,
    BERA_TOP6_TEXT_COLS,
    BeraTfidfScorer,
    build_bera_enriched_table,
    build_bera_text_doc,
    extract_text_altitude_m,
    get_bera_stop_words,
    parse_bera_text_signals,
)


def test_parse_bera_text_signals_distinguishes_reactive_vs_calm_bulletins() -> None:
    reactive = parse_bera_text_signals(
        texte_accidentel="Plaques à vent très sensibles, un seul skieur peut facilement déclencher au-dessus de 2000/2200 m.",
        texte_naturel="Nombreux départs spontanés possibles dans la neige fraîche.",
        texte_stabilite=(
            "Déclenchements provoqués : nombreuses plaques friables dans la neige fraîche sur "
            "sous-couche fragile persistante (faces planes enfouies) dès 2100 m, cassure épaisse de taille 3.\n"
            "Départs spontanés : avalanches spontanées moyennes probables."
        ),
        sat_1=2,
        sat_2=3,
        crit_frac=0.75,
    )
    calm = parse_bera_text_signals(
        texte_accidentel="Rares plaques dures en haute altitude, forte surcharge nécessaire.",
        texte_naturel="Peu d'activité naturelle attendue.",
        texte_stabilite=(
            "Déclenchements provoqués : manteau neigeux bien stabilisé, déclenchements difficiles "
            "au-delà de 2600 m.\n"
            "Départs spontanés : rares coulées de neige humide."
        ),
        sat_1=4,
        sat_2=None,
        crit_frac=0.25,
    )

    assert reactive["bera_sat_pwl"] == 1.0
    assert reactive["bera_sat_wind_slab"] == 1.0
    assert reactive["bera_sat_new_snow"] == 1.0
    assert reactive["bera_trigger_net"] > 2.0
    assert reactive["bera_natural_active"] > 0.0
    assert reactive["bera_size_large"] >= 1.0
    assert reactive["bera_text_alt_m"] == 2100.0

    assert calm["bera_sat_wet"] == 1.0
    assert calm["bera_trigger_net"] < -1.0
    assert calm["bera_natural_active"] < 0.0
    assert calm["bera_text_alt_m"] == 2600.0
    assert reactive["bera_trigger_net"] > calm["bera_trigger_net"]


def test_extract_text_altitude_m_handles_french_variants() -> None:
    assert extract_text_altitude_m("au-dessus de 2000/2300m environ") == 2150.0
    assert extract_text_altitude_m("plutot au-dela de 2200 m en nord") == 2200.0
    assert extract_text_altitude_m("des 1800 m dans la neige recente") == 1800.0
    assert math.isnan(extract_text_altitude_m("aucune altitude mentionnee"))


def test_bera_stop_words_strip_confounders_and_massif_names() -> None:
    sw = set(get_bera_stop_words())
    for confounder in ("samedi", "dimanche", "janvier", "fevrier", "belledonne", "vanoise", "queyras", "typique"):
        assert confounder in sw
    for physics_tok in ("plaques", "friables", "fraiche", "recente", "rares", "stable", "poudreux", "ventee"):
        assert physics_tok not in sw


def test_bera_tfidf_scorer_exact_parity_with_sklearn_and_roundtrip() -> None:
    docs = [
        build_bera_text_doc("nouvelles plaques friables neige recente samedi", "instabilite aspect poudreux belledonne"),
        build_bera_text_doc("neige fraiche ventee en formation", "cassures plaques faciles declencher"),
        build_bera_text_doc("rares plaques dures dimanche", "manteau stable regel nocturne vanoise"),
        build_bera_text_doc("peu de risque neige humide", "rares avalanches forte surcharge plusieurs skieurs"),
        build_bera_text_doc("plaques recentes vent fort", "instabilite couche fragile"),
        build_bera_text_doc("rares plaques anciennes", "manteau bien consolide stable"),
    ] * 8
    y = np.array([1, 1, 0, 0, 1, 0] * 8)
    stop = list(get_bera_stop_words())
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=200,
        sublinear_tf=True,
        stop_words=stop,
        token_pattern=r"(?u)\b[a-z]{3,}\b",
    )
    M = vec.fit_transform(docs)
    lr = LogisticRegression(C=0.5, max_iter=200).fit(M, y)

    scorer = BeraTfidfScorer.from_dict(BeraTfidfScorer.from_sklearn(vec, lr, stop).to_dict())
    # Must exclude weekend & massif confounders from vocabulary
    assert "samedi" not in scorer.vocab
    assert "dimanche" not in scorer.vocab
    assert "belledonne" not in scorer.vocab

    sk_scores = lr.decision_function(M[:6])
    np_scores = np.array([scorer.score_doc(d) for d in docs[:6]])
    assert np.max(np.abs(sk_scores - np_scores)) < 1e-5
    # Empty text degrades cleanly to 0.0
    assert scorer.score_bulletin("", "") == 0.0


def test_build_bera_enriched_table_causal_trends_are_gap_safe() -> None:
    df = pd.DataFrame(
        [
            {"massif": "belledonne", "valid_date": "2025-01-10", "risque_maxi": 2, "texte_accidentel": "rares plaques"},
            {"massif": "belledonne", "valid_date": "2025-01-11", "risque_maxi": 3, "texte_accidentel": "plaques vent"},
            {"massif": "belledonne", "valid_date": "2025-01-12", "risque_maxi": 4, "texte_accidentel": "neige fraiche"},
            # 10-day gap must reset causal trend to 0
            {"massif": "belledonne", "valid_date": "2025-01-22", "risque_maxi": 2, "texte_accidentel": "stable"},
        ]
    )
    enr = build_bera_enriched_table(df)
    assert enr["bera_trend_1d"].tolist() == [0.0, 1.0, 1.0, 0.0]
    assert enr["bera_max_3d"].tolist() == [2.0, 3.0, 4.0, 2.0]
    assert abs(float(enr["bera_trend_3d"].iloc[2]) - 1.5) < 1e-5
    assert len(BERA_TOP6_TEXT_COLS) == 6
    assert all(c in BERA_TEXT_SCALAR_COLS for c in BERA_TOP6_TEXT_COLS)


def test_hybrid_live_bundle_bera_text_roundtrip_and_fallback(tmp_path) -> None:
    import torch
    from sklearn.ensemble import HistGradientBoostingClassifier

    from nivodiff.data.bera_text import BERA_TEXT7_COLS, build_live_bera_text7_for_pixels
    from nivodiff.data.snowpack_io import make_archetype_profile
    from nivodiff.live.forecaster import load_hybrid_live_bundle
    from nivodiff.models.fracture_net import DiffFractureSlabModel

    rng = np.random.default_rng(7)
    n_fit = 80
    X_fit_b8 = rng.normal(size=(n_fit, 59)).astype(np.float32)
    X_fit_b9 = rng.normal(size=(n_fit, 71)).astype(np.float32)
    y_fit = (rng.random(n_fit) > 0.7).astype(int)

    b8 = HistGradientBoostingClassifier(max_depth=2, max_iter=5, min_samples_leaf=5, random_state=0).fit(X_fit_b8, y_fit)
    b9 = HistGradientBoostingClassifier(max_depth=2, max_iter=5, min_samples_leaf=5, random_state=1).fit(X_fit_b9, y_fit)
    b4 = DiffFractureSlabModel(terrain_dim=15, n_quadrature=5, hidden_dim=24, learn_terrain_variability=False)

    scorer = BeraTfidfScorer(
        vocab={"plaques": 0, "rares": 1},
        idf=np.array([1.5, 1.8]),
        coef=np.array([0.8, -0.9]),
        intercept=-0.2,
        stop_words=get_bera_stop_words(),
    )
    ckpt_path = tmp_path / "test_bera_text_bundle.pt"
    torch.save(
        {
            "model_state": b4.state_dict(),
            "terrain_dim": 15,
            "n_quadrature": 5,
            "learn_terrain_variability": False,
            "scaler_mean": [0.0] * 15,
            "scaler_scale": [1.0] * 15,
            "b8_gbdt": b8,
            "b9_gbdt": b9,
            "uses_native_stability": True,
            "uses_surface_kinematics": True,
            "uses_weac3": True,
            "uses_nivose_ri": True,
            "uses_bera_text": True,
            "bera_text_cols": list(BERA_TEXT7_COLS),
            "bera_tfidf_scorer": scorer.to_dict(),
            "b8_weight_b4": 0.0,
            "b9_weight_b4": 0.0,
        },
        ckpt_path,
    )

    bundle = load_hybrid_live_bundle(ckpt_path)
    assert bundle.uses_bera_text is True
    assert bundle.bera_text_cols == BERA_TEXT7_COLS
    assert bundle.bera_tfidf_scorer is not None
    assert bundle.bera_tfidf_scorer.score_bulletin("plaques", "") > bundle.bera_tfidf_scorer.score_bulletin("rares", "")

    prof = make_archetype_profile("persistent_slab")
    sig = parse_bera_text_signals("plaques sensibles au-dessus de 2000 m", "", "", 2, None, 0.5)
    tf_sc = bundle.bera_tfidf_scorer.score_bulletin("plaques", "")
    X_btxt = build_live_bera_text7_for_pixels(sig, tf_sc, np.array([2400.0, 1800.0], dtype=np.float32))
    assert X_btxt.shape == (2, 7)
    assert X_btxt[0, 5] > 0.0 and X_btxt[1, 5] < 0.0

    # Full 7-feature call
    out_full = bundle.predict_grid(
        profiles=[prof, prof],
        slopes=np.array([35.0, 38.0], dtype=np.float32),
        X_tw_raw=np.zeros((2, 15), dtype=np.float32),
        wind_drift_raw=np.array([10.0, 10.0], dtype=np.float32),
        lee=np.array([0.5, -0.5], dtype=np.float32),
        sx=np.array([5.0, -5.0], dtype=np.float32),
        snow72_raw=np.array([20.0, 20.0], dtype=np.float32),
        X_bera_raw=np.array([[3.0, 1.0, 3.0, 3.0, 0.0], [2.0, 0.0, 0.0, 2.0, 0.0]], dtype=np.float32),
        X_bera_text_raw=X_btxt,
    )
    assert out_full["p_b9_emp"].shape == (2,)
    assert np.all(np.isfinite(out_full["p_b9_emp"]))

    # Legacy 5-column caller fallback (no X_bera_text_raw) must not crash
    out_fb = bundle.predict_grid(
        profiles=[prof],
        slopes=np.array([35.0], dtype=np.float32),
        X_tw_raw=np.zeros((1, 15), dtype=np.float32),
        wind_drift_raw=np.array([10.0], dtype=np.float32),
        lee=np.array([0.5], dtype=np.float32),
        sx=np.array([5.0], dtype=np.float32),
        snow72_raw=np.array([20.0], dtype=np.float32),
        X_bera_raw=np.array([[3.0, 1.0, 3.0, 3.0, 0.0]], dtype=np.float32),
    )
    assert out_fb["p_b9_emp"].shape == (1,)
    assert np.all(np.isfinite(out_fb["p_b9_emp"]))


def test_node_firestore_bera_history_and_trends_parity() -> None:
    """Verify Node bra_updater rolling 14-day Firestore history, pruning, and exact Python trend parity."""
    from pathlib import Path
    import subprocess

    repo_root = Path(__file__).resolve().parents[1]
    js = r"""
const assert = require("assert");
const { createBraManager, computeBeraTrendForMassif, mergeDangerHistory } = require("./webapp/bra_updater");

const hist = { "2025-01-10": 2, "2025-01-11": 3, "2025-01-12": 4 };
const tr = computeBeraTrendForMassif(hist, "2025-01-12", 4);
assert.strictEqual(tr.bera_trend_1d, 1);
assert.strictEqual(tr.bera_trend_3d, 1.5);
assert.strictEqual(tr.bera_max_3d, 4);
assert.ok(Math.abs(tr.bera_days_ge3_7d - 2 / 3) < 1e-3);

const trGap = computeBeraTrendForMassif(hist, "2025-01-22", 2);
assert.strictEqual(trGap.bera_trend_1d, 0);
assert.strictEqual(trGap.bera_trend_3d, 0);
assert.strictEqual(trGap.bera_max_3d, 2);

const h2 = {};
mergeDangerHistory(h2, { belledonne: { "2026-12-01": 2, "2026-12-20": 3, "2026-12-27": 2 } }, 14);
assert.strictEqual(h2.belledonne["2026-12-01"], undefined);
assert.strictEqual(h2.belledonne["2026-12-20"], 3);
assert.strictEqual(h2.belledonne["2026-12-27"], 2);

let savedSnap = null;
const baseMeta = {
  target_date: "2026-12-27",
  massifs: [{
    key: "belledonne", name: "Belledonne", r1: 2, r2: 2, rmax: 2,
    date: "2026-12-26", date_validite: "2026-12-27T18:00:00",
    aspects: ["N"], snow72: 5, vw: 4, wind_dir: 270,
  }],
};
(async () => {
  const m1 = createBraManager(baseMeta, {
    firestoreEnabled: true,
    projectId: "test",
    persistLoadFn: async () => null,
    persistSaveFn: async (s) => { savedSnap = s; },
    backfillFetchFn: async () => ({ belledonne: { "2026-12-25": 3, "2026-12-26": 3 } }),
  });
  const bf = await m1.backfillHistoryIfNeeded({ force: true });
  assert.strictEqual(bf.backfilled, true);
  assert.strictEqual(bf.daysStored, 3);
  assert.strictEqual(savedSnap.dangerHistory.belledonne["2026-12-25"], 3);

  // Cold-start transient load failure must NOT clobber persisted history on refreshNow(), and must retry cleanly
  let loadCalls = 0;
  let clobbered = false;
  const m3 = createBraManager(baseMeta, {
    firestoreEnabled: true,
    projectId: "test",
    persistLoadFn: async () => {
      loadCalls++;
      if (loadCalls <= 2) throw new Error("transient cold-start timeout");
      return savedSnap;
    },
    persistSaveFn: async (s) => {
      if (Object.keys(s.dangerHistory.belledonne).length < 3) clobbered = true;
      savedSnap = s;
    },
    fetchBraFn: async () => ({
      belledonne: {
        r1: 2, r2: 2, rmax: 2, date: "2026-12-26", date_validite: "2026-12-27T18:00:00", aspects: ["N"],
      },
    }),
    fetchAromeFn: async () => ({}),
  });
  await m3.hydrateFromFirestore();
  assert.strictEqual(m3.state.hydratedFromCache, false);
  await m3.refreshNow({ force: true });
  assert.strictEqual(clobbered, false, "Cold-start write must never clobber unhydrated history");
  assert.strictEqual(Object.keys(savedSnap.dangerHistory.belledonne).length, 3);
  // Next hydration attempt succeeds and recovers all 3 days
  await m3.hydrateFromFirestore();
  assert.strictEqual(m3.state.hydratedFromCache, true);
  assert.strictEqual(m3.getHistorySnapshot().daysStored, 3);

  const m2 = createBraManager(baseMeta, {
    firestoreEnabled: true,
    projectId: "test",
    persistLoadFn: async () => savedSnap,
  });
  await m2.hydrateFromFirestore();
  const snap2 = m2.getHistorySnapshot();
  assert.strictEqual(snap2.daysStored, 3);
  assert.strictEqual(snap2.trends.belledonne.bera_trend_1d, -1);
  assert.strictEqual(snap2.trends.belledonne.bera_max_3d, 3);
  console.log("OK");
  process.exit(0);
})().catch((e) => { console.error(e); process.exit(1); });
"""
    proc = subprocess.run(["node", "-e", js], cwd=str(repo_root), capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, f"Node test failed:\n{proc.stdout}\n{proc.stderr}"
    assert "OK" in proc.stdout


