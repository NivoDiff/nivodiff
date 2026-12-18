"""Generate 4 publication-grade (300 DPI PNG + vector PDF) figures for the All-France
(36 BRA massifs x 9 winters) NivoDiff NHESS/CRST manuscript.

Figures produced in paper/figures/:
  - fig1_pareto_apr_fom.{png,pdf}:    Benchmark AUROC (95% CI) & FoM@APR80/60 Pareto comparison
  - fig2_cv_folds_loso_lomo.{png,pdf}: Per-winter (9-winter LOSO) and per-region/cluster (Spatial CV) AUROC vs BERA
  - fig3_calibration_reliability.{png,pdf}: Nested spatial OOF reliability diagram & ECE/Brier improvement
  - fig4_learned_physics_and_ablation.{png,pdf}: Learned grain-type shear shifts & component ablations
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
FIG_DIR = ROOT / "paper" / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#cbd5e1",
    "figure.dpi": 300,
    "savefig.bbox": "tight",
})

COL_BERA = "#64748b"
COL_SLABS = "#94a3b8"
COL_ANAL = "#cbd5e1"
COL_B4 = "#0284c7"
COL_GBDT = "#f59e0b"
COL_B8 = "#059669"
COL_B9 = "#dc2626"


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}", dpi=300)
    plt.close(fig)
    print(f"Saved {FIG_DIR / stem}.{{png,pdf}}", flush=True)


def make_fig1(exp1b: Dict[str, Any], exp2: Dict[str, Any], n_massifs: int, v5: Dict[str, Any] | None = None) -> None:
    m1_all = dict(exp1b["metrics"])
    m2_all = dict(exp2["metrics"])
    models = [
        ("B1_BERA_only", "B1: BERA only", COL_BERA),
        ("B2_SLABS_BERA_DEM", "B2: SLABS-like\n(BERA+DEM)", COL_SLABS),
        ("B3_Analytical_v4", "B3: Analytical\nPhysics (θ=0)", COL_ANAL),
        ("B4_NivoDiff_v4", "B4: NivoDiff\nPhysics (0% BERA)", COL_B4),
        ("B5_GBDT_Snowpack_Sx", "B5: GBDT\n(Snowpack+Sx)", COL_GBDT),
        ("B8_NivoDiff_Hybrid", "NivoDiff v1\n(0% BERA)", COL_B8),
        ("B9_BERA_plus_Hybrid", "NivoDiff v1\n(with BERA)", COL_B9),
    ]
    sel_keys = [
        ("B1_BERA_only", "BERA\n(B1)", COL_BERA),
        ("B2_SLABS_BERA_DEM", "SLABS\n(B2)", COL_SLABS),
        ("B4_NivoDiff_v4", "Physics\n(B4)", COL_B4),
        ("B8_NivoDiff_Hybrid", "v1\n(0% BERA)", COL_B8),
        ("B9_BERA_plus_Hybrid", "NivoDiff\nv1", COL_B9),
    ]
    if v5 is not None:
        m1_all["B8_v5"] = v5["exp1b"]["metrics"]["B8g_v5_native_0pctBERA"]
        m2_all["B8_v5"] = v5["exp2a"]["metrics"]["B8g_v5_native_0pctBERA"]
        m1_all["B9_v5"] = v5["exp1b"]["metrics"]["B9_v5_native_BERA5"]
        m2_all["B9_v5"] = v5["exp2a"]["metrics"]["B9_v5_native_BERA5"]
        models.append(("B8_v5", "NivoDiff v2\n(0% BERA)", "#0d9488"))
        models.append(("B9_v5", "NivoDiff v2\n(Deployed)", "#7c3aed"))
        sel_keys.append(("B9_v5", "NivoDiff\nv2", "#7c3aed"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), gridspec_kw={"width_ratios": [1.15, 1.05]})
    y_pos = np.arange(len(models))
    h = 0.34
    max_hi = 0.69
    for idx, (key, label, col) in enumerate(models):
        m1 = m1_all[key]
        m2 = m2_all[key]
        max_hi = max(max_hi, m1["auroc_ci_hi"], m2["auroc"])
        ax1.barh(idx + h / 2, m1["auroc"], height=h, color=col, alpha=0.92, edgecolor="#1e293b", linewidth=0.5)
        ax1.errorbar(
            m1["auroc"], idx + h / 2,
            xerr=[[max(0.0, m1["auroc"] - m1["auroc_ci_lo"])], [max(0.0, m1["auroc_ci_hi"] - m1["auroc"])]],
            fmt="none", ecolor="#0f172a", elinewidth=1.0, capsize=2.5,
        )
        ax1.barh(idx - h / 2, m2["auroc"], height=h, color=col, alpha=0.48, hatch="///", edgecolor="#1e293b", linewidth=0.5)
        ax1.text(m1["auroc_ci_hi"] + 0.004, idx + h / 2, f"{m1['auroc']:.3f}", va="center", fontsize=8, fontweight="bold")
        ax1.text(m2["auroc"] + 0.004, idx - h / 2, f"{m2['auroc']:.3f}", va="center", fontsize=7.5, color="#334155")

    ax1.axvline(m1_all["B1_BERA_only"]["auroc"], color=COL_BERA, linestyle=":", linewidth=1.2)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([m[1] for m in models], fontsize=8.3)
    ax1.set_xlim(0.49, min(0.80, max_hi + 0.045))
    ax1.set_ylim(-0.65, len(models) - 0.1)
    ax1.set_xlabel("Out-of-Sample AUROC (95% Stratified Bootstrap CI)")
    ax1.set_title(f"(a) National Discrimination (Task B, n = {exp1b['n']:,}, {n_massifs} Massifs)", pad=22)
    ax1.legend(
        handles=[
            Patch(facecolor="#475569", edgecolor="#1e293b", alpha=0.9, label="9-Winter LOSO (Temporal CV)"),
            Patch(facecolor="#475569", edgecolor="#1e293b", alpha=0.45, hatch="///", label="All-France Spatial Cluster CV"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, 1.075), ncol=2, fontsize=7.8,
    )

    x = np.arange(len(sel_keys)) * 1.38
    w = 0.34
    fom80_loso = [100 * m1_all[k]["fom_at_apr_80"] for k, _, _ in sel_keys]
    fom80_sp = [100 * m2_all[k]["fom_at_apr_80"] for k, _, _ in sel_keys]
    fom60_loso = [100 * m1_all[k]["fom_at_apr_60"] for k, _, _ in sel_keys]

    b1 = ax2.bar(x - w, fom80_loso, width=w, color="#0284c7", edgecolor="#0f172a", linewidth=0.5, label="FoM @ 80% APR (LOSO)")
    b2 = ax2.bar(x, fom80_sp, width=w, color="#059669", edgecolor="#0f172a", linewidth=0.5, label="FoM @ 80% APR (Spatial CV)")
    b3 = ax2.bar(x + w, fom60_loso, width=w, color="#f59e0b", alpha=0.85, edgecolor="#0f172a", linewidth=0.5, label="FoM @ 60% APR (LOSO)")

    ymax = max(max(fom80_loso), max(fom80_sp), max(fom60_loso)) + 20
    for bars, txt_col in ((b1, "#0369a1"), (b2, "#047857"), (b3, "#b45309")):
        for bar in bars:
            val = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.1,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=6.8,
                fontweight="bold",
                color=txt_col,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl, _ in sel_keys], fontsize=8.5)
    ax2.set_ylim(0, max(78, ymax))
    ax2.set_ylabel("Freedom of Movement — FoM (%)")
    ax2.set_title("(b) Backcountry Terrain Freedom at Fixed Prevention (APR)", pad=22)
    ax2.legend(loc="upper left", fontsize=7.8)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig1_pareto_apr_fom")


def make_fig2(exp1b: Dict[str, Any], exp2_sp: Dict[str, Any]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.5), gridspec_kw={"width_ratios": [1.22, 1.18]})

    seasons = sorted(exp1b["per_fold"].keys())
    x1 = np.arange(len(seasons))
    w = 0.25
    b1_s = [exp1b["per_fold"][s]["B1"] for s in seasons]
    b8_s = [exp1b["per_fold"][s]["B8"] for s in seasons]
    b9_s = [exp1b["per_fold"][s]["B9"] for s in seasons]
    wins_s = sum(1 for a, b in zip(b9_s, b1_s) if a > b)

    ax1.bar(x1 - w, b1_s, width=w, color=COL_BERA, edgecolor="#1e293b", linewidth=0.5, label="B1: BERA only")
    ax1.bar(x1, b8_s, width=w, color=COL_B8, edgecolor="#1e293b", linewidth=0.5, label="NivoDiff v1 (0% BERA)")
    ax1.bar(x1 + w, b9_s, width=w, color=COL_B9, edgecolor="#1e293b", linewidth=0.5, label="NivoDiff v1")
    ax1.axhline(0.50, color="#94a3b8", linestyle="--", linewidth=0.9)

    ax1.set_xticks(x1)
    ax1.set_xticklabels([f"'{s[2:4]}–'{s[7:9]}" for s in seasons], fontsize=7.8)
    ax1.set_ylim(0.45, max(0.80, max(b9_s + b8_s) + 0.06))
    ax1.set_ylabel("Held-Out Season AUROC")
    ax1.set_title(f"(a) 9-Winter LOSO CV Across France — {wins_s}/{len(seasons)} Winters Won")
    ax1.legend(loc="upper left", fontsize=7.8)

    # Panel B: Geographic Cluster Spatial CV (all 36 French massifs grouped into 7 contiguous regions)
    clusters = list(exp2_sp["per_fold"].keys())
    short_lbls = {
        "N-Alps: Chablais/Aravis/MB": "Chablais/\nAravis/MB",
        "N-Alps: Prealps & Belledonne": "Prealps &\nBelledonne",
        "N-Alps: Vanoise/Maurienne": "Vanoise &\nMaurienne",
        "Dauphine: Oisans/Pelvoux": "Oisans &\nPelvoux",
        "S-Alps: Queyras/Ubaye/Mercantour": "S-Alps\n(Queyras..)",
        "Pyrenees W/C: Ossau/Bigorre/Luchon": "Pyrenees\nW & C",
        "Pyrenees E, Andorra & Corsica": "Pyr. E,\nAnd./Corse",
    }
    x2 = np.arange(len(clusters))
    b1_c = [exp2_sp["per_fold"][c]["B1"] for c in clusters]
    b8_c = [exp2_sp["per_fold"][c]["B8"] for c in clusters]
    b9_c = [exp2_sp["per_fold"][c]["B9"] for c in clusters]
    wins_c = sum(1 for a, b in zip(b9_c, b1_c) if a > b)

    ax2.bar(x2 - w, b1_c, width=w, color=COL_BERA, edgecolor="#1e293b", linewidth=0.5, label="B1: BERA only")
    ax2.bar(x2, b8_c, width=w, color=COL_B8, edgecolor="#1e293b", linewidth=0.5, label="NivoDiff v1 (0% BERA)")
    ax2.bar(x2 + w, b9_c, width=w, color=COL_B9, edgecolor="#1e293b", linewidth=0.5, label="NivoDiff v1")
    ax2.axhline(0.50, color="#94a3b8", linestyle="--", linewidth=0.9)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([short_lbls.get(c, c) for c in clusters], fontsize=7.4)
    ax2.set_ylim(0.45, max(0.80, max(b9_c + b8_c) + 0.06))
    ax2.set_ylabel("Held-Out Region AUROC")
    ax2.set_title(f"(b) National Spatial Transfer (7 Regions) — {wins_c}/{len(clusters)} Regions Won")

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig2_cv_folds_loso_lomo")


def make_fig3(calib: Dict[str, Any]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.3), gridspec_kw={"width_ratios": [1.3, 1.0]})

    ece_raw = 100 * calib["b9_raw_oof"]["ece"]
    ece_b1 = 100 * calib["b1_calibrated_nested_oof"]["ece"]
    ece_b9 = 100 * calib["b9_calibrated_nested_oof"]["ece"]
    ece_b8 = 100 * calib["b8_calibrated_nested_oof"]["ece"]

    max_x = max(0.28, max(b["pred_mean"] for b in calib["b9_raw_oof"]["bins"]) + 0.04)
    max_y = max(0.26, max(b["obs_rate"] for b in calib["b9_calibrated_nested_oof"]["bins"]) + 0.05)
    ax1.plot([0, max_x], [0, max_x], linestyle="--", color="#334155", linewidth=1.1, label="Perfect calibration (y = x)")

    curves = [
        ("b9_raw_oof", f"NivoDiff v2 Raw (ECE {ece_raw:.2f}%)", "#94a3b8", "s", ":"),
        ("b1_calibrated_nested_oof", f"B1 BERA Cal. (ECE {ece_b1:.2f}%)", COL_BERA, "^", "-."),
        ("b9_calibrated_nested_oof", f"NivoDiff v2 Cal. (ECE {ece_b9:.2f}%)", COL_B9, "o", "-"),
        ("b8_calibrated_nested_oof", f"NivoDiff v2 (0% BERA) ({ece_b8:.2f}%)", COL_B8, "D", "-"),
    ]
    for key, label, col, mk, ls in curves:
        bins = calib[key]["bins"]
        ax1.plot([b["pred_mean"] for b in bins], [b["obs_rate"] for b in bins], marker=mk, linestyle=ls, color=col, linewidth=2.0, markersize=6.0, label=label)

    n_per_bin = calib["n_eval"] // 5
    ax1.set_xlim(0.0, max_x)
    ax1.set_ylim(0.0, max_y)
    ax1.set_xlabel(f"Mean Predicted Instability Probability (5 Quintiles, n ≈ {n_per_bin:,}/bin)")
    ax1.set_ylabel("Observed Out-of-Fold Instability Rate")
    ax1.set_title("(a) Nested All-France Spatial OOF Reliability Diagram")
    ax1.legend(loc="lower right", fontsize=7.6)

    labels = ["v2 Raw\n(Uncal.)", "B1 BERA\n(Cal.)", "NivoDiff v2\n(Cal.)", "NivoDiff v2\n(0% BERA)"]
    keys = ["b9_raw_oof", "b1_calibrated_nested_oof", "b9_calibrated_nested_oof", "b8_calibrated_nested_oof"]
    eces = [100 * calib[k]["ece"] for k in keys]
    briers = [calib[k]["brier"] for k in keys]
    colors = ["#94a3b8", COL_BERA, COL_B9, COL_B8]

    x = np.arange(len(labels))
    bars = ax2.bar(x, eces, width=0.52, color=colors, edgecolor="#0f172a", linewidth=0.6)
    for bar, ece, br in zip(bars, eces, briers):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, ece + max(eces) * 0.025,
            f"ECE {ece:.2f}%\n(Brier {br:.4f})", ha="center", va="bottom", fontsize=7.5, fontweight="bold",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylim(0, max(eces) * 1.28)
    ax2.set_ylabel("Expected Calibration Error — ECE (%)")
    ax2.set_title("(b) Calibration Error (ECE & Brier Score)")

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig3_calibration_reliability")


def make_fig4(exp1a: Dict[str, Any], exp1b: Dict[str, Any], exp2: Dict[str, Any], ablations: Dict[str, Any]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4), gridspec_kw={"width_ratios": [1.0, 1.25]})

    grains = ["FC", "MF", "DF", "DH", "PP", "RG"]
    grain_names = ["Faceted\n(FC)", "Melt-Form\n(MF)", "Decomp.\n(DF)", "Depth Hoar\n(DH)", "Precip.\n(PP)", "Rounded\n(RG)"]
    x = np.arange(len(grains))
    w = 0.25

    v1a = [100 * (np.exp(exp1a["learned_physics"].get(f"delta_log_tau_{g}", 0.0)) - 1.0) for g in grains]
    v1b = [100 * (np.exp(exp1b["learned_physics"].get(f"delta_log_tau_{g}", 0.0)) - 1.0) for g in grains]
    v2 = [100 * (np.exp(exp2["learned_physics"].get(f"delta_log_tau_{g}", 0.0)) - 1.0) for g in grains]

    ax1.bar(x - w, v1a, width=w, color="#0284c7", edgecolor="#1e293b", linewidth=0.5, label="Exp 1a (LOSO Task A)")
    ax1.bar(x, v1b, width=w, color="#059669", edgecolor="#1e293b", linewidth=0.5, label="Exp 1b (LOSO Task B)")
    ax1.bar(x + w, v2, width=w, color="#dc2626", edgecolor="#1e293b", linewidth=0.5, label="Exp 2 (Spatial Task B)")
    ax1.axhline(0.0, color="#0f172a", linewidth=0.9)

    ymin = min(min(v1a), min(v1b), min(v2), -15) - 5
    ymax = max(max(v1a), max(v1b), max(v2), 5) + 4
    ax1.set_xticks(x)
    ax1.set_xticklabels(grain_names, fontsize=8.2)
    ax1.set_ylim(ymin, ymax)
    ax1.set_ylabel("Learned Shear Strength Shift vs. Lab Prior (%)")
    ax1.set_title("(a) End-to-End Learned Constitutive Shear Shifts")
    ax1.legend(loc="lower right", fontsize=7.8)

    rows = ablations["ablations"]
    y_pos = np.arange(len(rows))
    aurocs = [r["auroc"] for r in rows]
    deltas = [r["delta_vs_full"] for r in rows]
    bar_cols = [COL_B4 if i == 0 else ("#94a3b8" if "Untrained" in r["name"] else "#f59e0b") for i, r in enumerate(rows)]

    ax2.barh(y_pos, aurocs, height=0.58, color=bar_cols, edgecolor="#0f172a", linewidth=0.55)
    ax2.axvline(aurocs[0], color=COL_B4, linestyle=":", linewidth=1.2)
    b1_ref = exp2["metrics"]["B1_BERA_only"]["auroc"]
    ax2.axvline(b1_ref, color=COL_BERA, linestyle="--", linewidth=1.1, label=f"BERA Baseline ({b1_ref:.3f})")

    for i, (auc, d) in enumerate(zip(aurocs, deltas)):
        txt = f"{auc:.4f}" if i == 0 else f"{auc:.4f} ({d:+.4f})"
        ax2.text(auc + 0.0025, i, txt, va="center", fontsize=8, fontweight="bold" if i == 0 else "normal")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([r["name"].replace("Full NivoDiff v4 (B4)", "Full NivoDiff Physics (B4)") for r in rows], fontsize=8.3)
    ax2.invert_yaxis()
    ax2.set_xlim(min(0.50, min(aurocs) - 0.02), max(aurocs) + 0.055)
    ax2.set_xlabel("All-France Spatial CV Out-of-Sample AUROC (Task B)")
    ax2.set_title("(b) Differentiable Physics Component Ablation")
    ax2.legend(loc="lower right", fontsize=8)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig4_learned_physics_and_ablation")


def main() -> None:
    fr_path = PROC / "france_benchmark_9y_results.json"
    v5_path = PROC / "france_9y_v5_eval.json"
    v5 = json.loads(v5_path.read_text(encoding="utf-8")) if v5_path.exists() else None
    if fr_path.exists():
        res = json.loads(fr_path.read_text(encoding="utf-8"))
        n_m = res["dataset"]["n_massifs_task_b"]
        make_fig1(res["exp1b"], res["exp2_spatial"], n_massifs=n_m, v5=v5)
        make_fig2(res["exp1b"], res["exp2_spatial"])
        make_fig3(res["calibration"])
        make_fig4(res["exp1a"], res["exp1b"], res["exp2_spatial"], res["ablations"])
    else:
        exp1a = json.loads((PROC / "study_9y_exp1a_v4.json").read_text(encoding="utf-8"))
        exp1b = json.loads((PROC / "study_9y_exp1b_v4.json").read_text(encoding="utf-8"))
        exp2 = json.loads((PROC / "study_9y_exp2_v4.json").read_text(encoding="utf-8"))
        calib = json.loads((PROC / "empirical_calibration_report.json").read_text(encoding="utf-8"))
        ablations = json.loads((PROC / "paper_ablations_v4.json").read_text(encoding="utf-8"))
        make_fig1(exp1b, exp2, n_massifs=6)
        make_fig2(exp1b, exp2)
        make_fig3(calib)
        make_fig4(exp1a, exp1b, exp2, ablations)
    print("All 4 publication figures generated cleanly!")


if __name__ == "__main__":
    main()
