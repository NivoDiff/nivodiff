"""Automated LaTeX / BibTeX structural audit and JSON <-> manuscript metric consistency checks.

- Structural checks (citations, BibTeX hygiene, zero forbidden internal codenames or devbox
  paths) run on every commit, including clean GitHub CI checkouts.
- Quantitative cross-checks verify that Tables 1-5, the abstract, calibration paragraphs, and
  the 8-winter S2M comparison in ``paper/nivodiff_nhess.tex`` match the authoritative JSON
  reports in ``data/processed/`` whenever those reports are present locally.
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import re

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TEX_PATH = REPO_ROOT / "paper" / "nivodiff_nhess.tex"
BIB_PATH = REPO_ROOT / "paper" / "references.bib"
PROC_DIR = REPO_ROOT / "data" / "processed"


def _extract_table_block(tex: str, label: str) -> str:
    m = re.search(rf"\\label\{{{re.escape(label)}\}}([\s\S]*?)\\end\{{table\}}", tex)
    assert m, f"Could not find table with \\label{{{label}}}"
    return m.group(1)


def _rounded_strs(val: float, decimals: int, suffix: str = "") -> tuple[str, ...]:
    q = Decimal("1" if decimals == 0 else "0." + "0" * (decimals - 1) + "1")
    half_up = str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP)) + suffix
    banker = f"{val:.{decimals}f}{suffix}"
    return (half_up,) if half_up == banker else (half_up, banker)


def _in_text_rounded(text: str, val: float, decimals: int, suffix: str = "") -> bool:
    return any(s in text for s in _rounded_strs(val, decimals, suffix))


def test_manuscript_latex_bibtex_and_hygiene() -> None:
    """Verify BibTeX completeness, zero unused entries, and zero legacy jargon or leaked paths."""
    tex = TEX_PATH.read_text(encoding="utf-8")
    bib = BIB_PATH.read_text(encoding="utf-8")

    # 1. Every \cite* key in LaTeX must exist in references.bib, and no dead BibTeX entries
    cited = set()
    for grp in re.findall(r"\\cite(?:p|t|alt|alp|author|year)?\*?(?:\[[^\]]*\])*\{([^}]+)\}", tex):
        for k in grp.split(","):
            k = k.strip()
            if k:
                cited.add(k)
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))

    missing_bib = sorted(cited - bib_keys)
    unused_bib = sorted(bib_keys - cited)
    assert not missing_bib, f"Citations missing from references.bib: {missing_bib}"
    assert not unused_bib, f"Unused entries in references.bib: {unused_bib}"

    # 2. Zero forbidden legacy model codenames, internal version labels, or local devbox paths
    forbidden = [
        r"\bYETI\b",
        r"\bB8\+?\b",
        r"\bB9\+?\b",
        r"\bBERA5\b",
        r"\bv[345][a-f]?\b",
        r"/home/antigravity",
        r"skillful-advantage",
        r"nivodiff-france\.cloud\.run",
    ]
    for pat in forbidden:
        assert not re.search(pat, tex, flags=re.IGNORECASE), f"Forbidden pattern {pat!r} found in {TEX_PATH.name}"

    # 3. Canonical public URLs present
    assert "https://nivodiff.cloud.run" in tex
    assert "https://github.com/NivoDiff/nivodiff" in tex


def test_manuscript_numbers_match_authoritative_json_reports() -> None:
    """Cross-verify all key metrics in paper/nivodiff_nhess.tex against data/processed/*.json."""
    final_path = PROC_DIR / "final_paper_metrics.json"
    mepra_path = PROC_DIR / "mepra_comparison_france.json"
    cal_path = PROC_DIR / "empirical_calibration_france_v5e_report.json"

    missing = [p.name for p in (final_path, mepra_path, cal_path) if not p.exists()]
    if missing:
        pytest.skip(f"Processed benchmark JSONs absent on clean checkout ({missing}).")

    tex = TEX_PATH.read_text(encoding="utf-8")
    final = json.loads(final_path.read_text(encoding="utf-8"))
    mepra = json.loads(mepra_path.read_text(encoding="utf-8"))
    cal = json.loads(cal_path.read_text(encoding="utf-8"))

    # --- Table 1: Dataset sample & positive counts ---
    t1 = _extract_table_block(tex, "tab:dataset")
    ds = final["dataset"]
    assert f"{ds['n_task_a']:,}".replace(",", "{,}") in t1
    assert f"{ds['pos_task_a']:,}".replace(",", "{,}") in t1
    assert f"{ds['n_task_b']:,}".replace(",", "{,}") in t1
    assert str(ds["pos_task_b"]) in t1
    assert f"{final['skitour']['n_indep']:,}".replace(",", "{,}") in t1
    assert str(final["skitour"]["n_pos"]) in t1
    if "n_snowpack_profiles" in ds:
        assert f"{ds['n_snowpack_profiles']:,}".replace(",", "{,}") in t1

    # --- Table 2: National Benchmark (Exp 1a, 1b, 2a, 2b) ---
    t2 = _extract_table_block(tex, "tab:national")
    for proto_key in ("exp1a", "exp1b", "exp2a", "exp2b"):
        p = final["protocols"][proto_key]
        for model_key in ("BERA", "BERA_DEM", "NivoDiff_0pct", "NivoDiff_BERA"):
            m = p[model_key]
            assert _in_text_rounded(t2, m["auroc"], 3), f"{proto_key}.{model_key} AUROC {m['auroc']} missing in tab:national"
            assert _in_text_rounded(t2, 100.0 * m["fom80"], 1, "\\%"), f"{proto_key}.{model_key} FoM@80 missing in tab:national"
            assert _in_text_rounded(t2, m["d23_auroc"], 3), f"{proto_key}.{model_key} D2-3 {m['d23_auroc']} missing in tab:national"

    # --- Table 3: Classical 1D MEPRA / SNOWPACK comparison ---
    t3 = _extract_table_block(tex, "tab:mepra")
    mepra_checks = [
        ("MEPRA_Racc_4lvl", "task_a", True),
        ("MEPRA_Racc_4lvl", "task_b", True),
        ("MEPRA_Sacc_40_pski", "task_a", True),
        ("MEPRA_Sacc_40_pski", "task_b", True),
        ("SNOWPACK_Sk38", "task_a", False),
        ("SNOWPACK_SSI_min", "task_a", False),
        ("SNOWPACK_Sk38", "task_b", False),
        ("SNOWPACK_SSI_min", "task_b", False),
        ("SNOWPACK_rc_min", "task_a", True),
        ("SNOWPACK_rc_min", "task_b", True),
    ]
    for metric_key, task, check_fom in mepra_checks:
        rec = mepra[task][metric_key]
        assert _in_text_rounded(t3, rec["auroc"], 3), f"mepra.{task}.{metric_key} AUROC {rec['auroc']} missing in tab:mepra"
        if check_fom:
            assert _in_text_rounded(t3, 100.0 * rec["fom80"], 1, "\\%"), f"mepra.{task}.{metric_key} FoM@80 missing in tab:mepra"

    b1_loso = mepra["apples_to_apples_b1_loso"]
    for task in ("task_a", "task_b"):
        for k in ("B1_exact", "B1_plus_MEPRA_Sacc40", "B1_plus_all_5_classical", "all_5_classical_only_0pct_BERA"):
            rec = b1_loso[task][k]
            assert _in_text_rounded(t3, rec["auroc"], 3), f"mepra.b1_loso.{task}.{k} AUROC {rec['auroc']} missing in tab:mepra"
            assert _in_text_rounded(t3, 100.0 * rec["fom80"], 1, "\\%"), f"mepra.b1_loso.{task}.{k} FoM@80 missing in tab:mepra"

    # --- Calibration section (nested 7-region spatial Platt on deployed model) ---
    cal_bra = cal["calibration_nested_2a_bra"]
    cal_0 = cal["calibration_nested_2a_0pct"]
    assert _in_text_rounded(tex, 100.0 * cal_bra["ece"], 2, "\\%"), "Calibrated +BERA ECE mismatch in tex"
    assert _in_text_rounded(tex, cal_bra["brier"], 4), "Calibrated +BERA Brier mismatch in tex"
    assert _in_text_rounded(tex, 100.0 * cal_0["ece"], 2, "\\%"), "Calibrated 0% BERA ECE mismatch in tex"
    assert _in_text_rounded(tex, cal_0["brier"], 4), "Calibrated 0% BERA Brier mismatch in tex"
    for b in cal_bra["bins"]:
        assert _in_text_rounded(tex, 100.0 * b["pred_mean"], 1, "\\%"), f"Calibration bin {b['bin']} pred_mean missing in tex"
        assert _in_text_rounded(tex, 100.0 * b["obs_rate"], 1, "\\%"), f"Calibration bin {b['bin']} obs_rate missing in tex"

    # --- Table 5: Skitour.fr external validation & deployed multi-source Bayes-factor ensemble ---
    t5 = _extract_table_block(tex, "tab:skitour")
    for panel in ("zero_shot", "disjoint_loso"):
        for model_key in ("BERA", "NivoDiff_0pct", "NivoDiff_BERA"):
            m = final["skitour"][panel][model_key]
            assert _in_text_rounded(t5, m["auroc"], 3), f"skitour.{panel}.{model_key} AUROC {m['auroc']} missing in tab:skitour"
            assert _in_text_rounded(t5, 100.0 * m["fom80"], 1, "\\%"), f"skitour.{panel}.{model_key} FoM@80 missing in tab:skitour"
            assert _in_text_rounded(t5, m["d23_auroc"], 3), f"skitour.{panel}.{model_key} D2-3 {m['d23_auroc']} missing in tab:skitour"

    for proto in ("exp1b", "exp2a", "exp2b"):
        assert _in_text_rounded(t5, cal["c2c_metrics"][f"{proto}_bra_auc"], 3), f"C2C {proto} AUROC missing in tab:skitour"
        assert _in_text_rounded(t5, 100.0 * cal["c2c_metrics"][f"{proto}_bra_fom80"], 1, "\\%"), f"C2C {proto} FoM@80 missing in tab:skitour"
        assert _in_text_rounded(t5, cal["skitour_metrics"][f"{proto}_bra_auc"], 3), f"ST {proto} AUROC missing in tab:skitour"
        assert _in_text_rounded(t5, 100.0 * cal["skitour_metrics"][f"{proto}_bra_fom80"], 1, "\\%"), f"ST {proto} FoM@80 missing in tab:skitour"

    # --- Table 4: Official 8-winter 100%-France AERIS S2M Crocus-MEPRA & open forcing comparison ---
    s2m_path = PROC_DIR / "s2m_benchmark_report.json"
    if s2m_path.exists():
        s2m = json.loads(s2m_path.read_text(encoding="utf-8"))
        t_s2m = _extract_table_block(tex, "tab:s2m")
        mep = s2m["mepra_official"]
        for metric_key in ("MEPRA_ACC_LEV_aspect", "MEPRA_NAT_LEV_aspect", "Crocus_SD_3DY", "BERA_site"):
            assert _in_text_rounded(t_s2m, mep["c2c_task_b"][metric_key]["auroc"], 3), f"S2M C2C B {metric_key} missing in tab:s2m"
            assert _in_text_rounded(t_s2m, mep["skitour_task_b"][metric_key]["auroc"], 3), f"S2M ST B {metric_key} missing in tab:s2m"
        for proto_k in ("exp1b_loso_8y", "exp2a_spatial_8y", "exp2b_range_8y"):
            blk = s2m["ablation_2x2"][proto_k]
            for cfg_k in ("NASA_SNOWPACK_v3_BERA", "SAFRAN_SNOWPACK_v3_BERA", "SAFRAN_SNOWPACK_plus_CrocusMEPRA_BERA", "Transfer_SAFRAN_to_NASA_BERA"):
                assert _in_text_rounded(t_s2m, blk[cfg_k]["auroc"], 3), f"S2M ablation {proto_k}.{cfg_k} missing in tab:s2m"
            if "s2m_8y_safran_lite" in final:
                sl = final["s2m_8y_safran_lite"][proto_k]
                assert _in_text_rounded(t_s2m, sl["0pct_auroc"], 3), f"S2M 8y SAFRAN-lite 0% {proto_k} missing in tab:s2m"
                assert _in_text_rounded(t_s2m, sl["bra_auroc"], 3), f"S2M 8y SAFRAN-lite +BERA {proto_k} missing in tab:s2m"
