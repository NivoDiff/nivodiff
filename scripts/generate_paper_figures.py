"""Generate 4 publication-grade (300 DPI PNG + vector PDF) figures for the final
All-France (36 BRA massifs x 9 winters) NivoDiff manuscript.

Reads ``data/processed/final_paper_metrics.json`` (+ ``france_benchmark_9y_results.json``
and ``mepra_comparison_france.json`` for physics-core shifts and classical 1D references).

Figures produced in ``paper/figures/``:
  - ``fig1_pareto_apr_fom.{png,pdf}``:          AUROC (95% CI) & Freedom of Movement (FoM@APR80/60)
  - ``fig2_cv_folds_loso_lomo.{png,pdf}``:      Per-winter (9-winter LOSO) & per-region (7-region Spatial CV)
  - ``fig3_calibration_reliability.{png,pdf}``: Nested spatial OOF reliability diagram & ECE/Brier
  - ``fig4_learned_physics_and_ablation.{png,pdf}``: Learned grain-type shear shifts & component ablations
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
    "legend.framealpha": 0.94,
    "legend.edgecolor": "#cbd5e1",
    "figure.dpi": 300,
    "savefig.bbox": "tight",
})

COL_BERA = "#64748b"
COL_SLABS = "#94a3b8"
COL_PHYS = "#0284c7"
COL_ZERO = "#059669"
COL_FULL = "#dc2626"
COL_WARN = "#f59e0b"


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}", dpi=300)
    plt.close(fig)
    print(f"Saved {FIG_DIR / stem}.{{png,pdf}}", flush=True)


def make_fig1(fm: Dict[str, Any], fr: Dict[str, Any]) -> None:
    p1b = fm["protocols"]["exp1b"]
    p2a = fm["protocols"]["exp2a"]
    n_m = fm["dataset"]["n_massifs"]
    b4_1b = fr["exp1b"]["metrics"]["B4_NivoDiff_v4"]
    b4_2a_auc = fm.get("physics_core_spatial_auroc", 0.6148)

    rows = [
        ("Structured BERA\n(elev. + aspects)", p1b["BERA"]["auroc"], p1b["BERA"]["ci_lo"], p1b["BERA"]["ci_hi"], p2a["BERA"]["auroc"], COL_BERA),
        ("BERA + DEM\n(SLABS-like)", p1b["BERA_DEM"]["auroc"], p1b["BERA_DEM"]["ci_lo"], p1b["BERA_DEM"]["ci_hi"], p2a["BERA_DEM"]["auroc"], COL_SLABS),
        ("NivoDiff-Physics\n(0% BERA)", b4_1b["auroc"], b4_1b["auroc_ci_lo"], b4_1b["auroc_ci_hi"], b4_2a_auc, COL_PHYS),
        ("NivoDiff\n(0% BERA)", p1b["NivoDiff_0pct"]["auroc"], p1b["NivoDiff_0pct"]["ci_lo"], p1b["NivoDiff_0pct"]["ci_hi"], p2a["NivoDiff_0pct"]["auroc"], COL_ZERO),
        ("NivoDiff\n(+BERA)", p1b["NivoDiff_BERA"]["auroc"], p1b["NivoDiff_BERA"]["ci_lo"], p1b["NivoDiff_BERA"]["ci_hi"], p2a["NivoDiff_BERA"]["auroc"], COL_FULL),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), gridspec_kw={"width_ratios": [1.15, 1.05]})
    y_pos = np.arange(len(rows))
    h = 0.34
    for idx, (label, a1, lo1, hi1, a2, col) in enumerate(rows):
        ax1.barh(idx + h / 2, a1, height=h, color=col, alpha=0.92, edgecolor="#1e293b", linewidth=0.55)
        ax1.errorbar(
            a1, idx + h / 2,
            xerr=[[max(0.0, a1 - lo1)], [max(0.0, hi1 - a1)]],
            fmt="none", ecolor="#0f172a", elinewidth=1.05, capsize=2.6,
        )
        ax1.barh(idx - h / 2, a2, height=h, color=col, alpha=0.45, hatch="///", edgecolor="#1e293b", linewidth=0.55)
        ax1.text(hi1 + 0.004, idx + h / 2, f"{a1:.3f}", va="center", fontsize=8.3, fontweight="bold")
        ax1.text(a2 + 0.004, idx - h / 2, f"{a2:.3f}", va="center", fontsize=7.8, color="#334155")

    ax1.axvline(p1b["BERA"]["auroc"], color=COL_BERA, linestyle=":", linewidth=1.2)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([r[0] for r in rows], fontsize=8.6)
    ax1.set_xlim(0.50, 0.755)
    ax1.set_ylim(-0.6, len(rows) - 0.15)
    ax1.set_xlabel("Out-of-Sample AUROC (95% Stratified Bootstrap CI)")
    ax1.set_title(f"(a) National Discrimination (Task B, n = {p1b['n']:,}, {n_m} Massifs)", pad=22)
    ax1.legend(
        handles=[
            Patch(facecolor="#475569", edgecolor="#1e293b", alpha=0.9, label="9-Winter LOSO (Temporal CV)"),
            Patch(facecolor="#475569", edgecolor="#1e293b", alpha=0.45, hatch="///", label="7-Region Spatial CV"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2, fontsize=8.0,
    )

    # Panel B: Freedom of Movement at fixed 80% and 60% APR
    fom_items = [
        ("Structured\nBERA", 100 * p1b["BERA"]["fom80"], 100 * p2a["BERA"]["fom80"], 100 * p1b["BERA"]["fom60"]),
        ("BERA +\nDEM", 100 * p1b["BERA_DEM"]["fom80"], 100 * p2a["BERA_DEM"]["fom80"], 100 * p1b["BERA_DEM"]["fom60"]),
        ("NivoDiff\n(0% BERA)", 100 * p1b["NivoDiff_0pct"]["fom80"], 100 * p2a["NivoDiff_0pct"]["fom80"], 100 * p1b["NivoDiff_0pct"]["fom60"]),
        ("NivoDiff\n(+BERA)", 100 * p1b["NivoDiff_BERA"]["fom80"], 100 * p2a["NivoDiff_BERA"]["fom80"], 100 * p1b["NivoDiff_BERA"]["fom60"]),
    ]
    x = np.arange(len(fom_items)) * 1.25
    w = 0.30
    b1 = ax2.bar(x - w, [r[1] for r in fom_items], width=w, color=COL_PHYS, edgecolor="#0f172a", linewidth=0.55, label="FoM @ 80% APR (LOSO)")
    b2 = ax2.bar(x, [r[2] for r in fom_items], width=w, color=COL_ZERO, edgecolor="#0f172a", linewidth=0.55, label="FoM @ 80% APR (Spatial CV)")
    b3 = ax2.bar(x + w, [r[3] for r in fom_items], width=w, color=COL_WARN, alpha=0.88, edgecolor="#0f172a", linewidth=0.55, label="FoM @ 60% APR (LOSO)")
    for bars, tc in ((b1, "#0369a1"), (b2, "#047857"), (b3, "#b45309")):
        for bar in bars:
            v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=tc)

    ax2.set_xticks(x)
    ax2.set_xticklabels([r[0] for r in fom_items], fontsize=8.6)
    ax2.set_ylim(0, 82)
    ax2.set_ylabel("Freedom of Movement — FoM (%)")
    ax2.set_title("(b) Terrain Freedom at Fixed Prevention (APR)", pad=22)
    ax2.legend(loc="upper left", fontsize=8.0)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig1_pareto_apr_fom")


def make_fig2(fm: Dict[str, Any]) -> None:
    p1b = fm["protocols"]["exp1b"]
    p2a = fm["protocols"]["exp2a"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.3), gridspec_kw={"width_ratios": [1.2, 1.15]})

    seasons = sorted(p1b["per_fold"].keys())
    x1 = np.arange(len(seasons))
    w = 0.26
    b1_s = [p1b["per_fold"][s]["BERA"] for s in seasons]
    b0_s = [p1b["per_fold"][s]["NivoDiff_0pct"] for s in seasons]
    bb_s = [p1b["per_fold"][s]["NivoDiff_BERA"] for s in seasons]
    wins_s = p1b["wins_bera"]

    ax1.bar(x1 - w, b1_s, width=w, color=COL_BERA, edgecolor="#1e293b", linewidth=0.5, label="Structured BERA")
    ax1.bar(x1, b0_s, width=w, color=COL_ZERO, edgecolor="#1e293b", linewidth=0.5, label="NivoDiff (0% BERA)")
    ax1.bar(x1 + w, bb_s, width=w, color=COL_FULL, edgecolor="#1e293b", linewidth=0.5, label="NivoDiff (+BERA)")
    ax1.axhline(0.50, color="#94a3b8", linestyle="--", linewidth=0.9)
    ax1.set_xticks(x1)
    ax1.set_xticklabels([f"'{s[2:4]}–'{s[7:9]}" for s in seasons], fontsize=8.0)
    ax1.set_ylim(0.45, max(0.80, max(bb_s + b0_s) + 0.06))
    ax1.set_ylabel("Held-Out Winter AUROC")
    ax1.set_title(f"(a) 9-Winter LOSO Across France — {wins_s}/{len(seasons)} Winters Won")
    ax1.legend(loc="upper left", fontsize=8.0)

    clusters = list(p2a["per_fold"].keys())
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
    b1_c = [p2a["per_fold"][c]["BERA"] for c in clusters]
    b0_c = [p2a["per_fold"][c]["NivoDiff_0pct"] for c in clusters]
    bb_c = [p2a["per_fold"][c]["NivoDiff_BERA"] for c in clusters]
    wins_c = p2a["wins_bera"]

    ax2.bar(x2 - w, b1_c, width=w, color=COL_BERA, edgecolor="#1e293b", linewidth=0.5)
    ax2.bar(x2, b0_c, width=w, color=COL_ZERO, edgecolor="#1e293b", linewidth=0.5)
    ax2.bar(x2 + w, bb_c, width=w, color=COL_FULL, edgecolor="#1e293b", linewidth=0.5)
    ax2.axhline(0.50, color="#94a3b8", linestyle="--", linewidth=0.9)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([short_lbls.get(c, c) for c in clusters], fontsize=7.6)
    ax2.set_ylim(0.45, max(0.80, max(bb_c + b0_c) + 0.06))
    ax2.set_ylabel("Held-Out Region AUROC")
    ax2.set_title(f"(b) 7-Region Spatial Transfer — {wins_c}/{len(clusters)} Regions Won")

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig2_cv_folds_loso_lomo")


def make_fig3(fm: Dict[str, Any]) -> None:
    calib = fm["calibration"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2), gridspec_kw={"width_ratios": [1.3, 1.0]})

    ece_raw = 100 * calib["raw_nivodiff"]["ece"]
    ece_b1 = 100 * calib["cal_bera"]["ece"]
    ece_0 = 100 * calib["cal_nivodiff_0pct"]["ece"]
    ece_b = 100 * calib["cal_nivodiff_bera"]["ece"]

    max_x = max(0.28, max(b["pred_mean"] for b in calib["raw_nivodiff"]["bins"]) + 0.03)
    max_y = max(0.26, max(b["obs_rate"] for b in calib["cal_nivodiff_bera"]["bins"]) + 0.04)
    ax1.plot([0, max_x], [0, max_x], linestyle="--", color="#334155", linewidth=1.1, label="Perfect calibration (y = x)")

    curves = [
        ("raw_nivodiff", f"NivoDiff Raw (ECE {ece_raw:.2f}%)", "#94a3b8", "s", ":"),
        ("cal_bera", f"Structured BERA Cal. (ECE {ece_b1:.2f}%)", COL_BERA, "^", "-."),
        ("cal_nivodiff_0pct", f"NivoDiff (0% BERA) Cal. (ECE {ece_0:.2f}%)", COL_ZERO, "D", "-"),
        ("cal_nivodiff_bera", f"NivoDiff (+BERA) Cal. (ECE {ece_b:.2f}%)", COL_FULL, "o", "-"),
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
    ax1.legend(loc="lower right", fontsize=7.8)

    labels = ["NivoDiff\nRaw", "Structured\nBERA (Cal.)", "NivoDiff\n0% BERA", "NivoDiff\n+BERA"]
    keys = ["raw_nivodiff", "cal_bera", "cal_nivodiff_0pct", "cal_nivodiff_bera"]
    eces = [100 * calib[k]["ece"] for k in keys]
    briers = [calib[k]["brier"] for k in keys]
    colors = ["#94a3b8", COL_BERA, COL_ZERO, COL_FULL]

    x = np.arange(len(labels))
    bars = ax2.bar(x, eces, width=0.52, color=colors, edgecolor="#0f172a", linewidth=0.6)
    for bar, ece, br in zip(bars, eces, briers):
        ax2.text(
            bar.get_x() + bar.get_width() / 2, ece + max(eces) * 0.03,
            f"ECE {ece:.2f}%\n(Brier {br:.4f})", ha="center", va="bottom", fontsize=7.6, fontweight="bold",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylim(0, max(eces) * 1.32)
    ax2.set_ylabel("Expected Calibration Error — ECE (%)")
    ax2.set_title("(b) Calibration Error (ECE & Brier Score)")

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig3_calibration_reliability")


def make_fig4(fm: Dict[str, Any], fr: Dict[str, Any]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3), gridspec_kw={"width_ratios": [1.0, 1.3]})

    # Panel A: Learned constitutive shear shifts from differentiable physics core
    grains = ["FC", "MF", "DF", "DH", "PP", "RG"]
    grain_names = ["Faceted\n(FC)", "Melt-Form\n(MF)", "Decomp.\n(DF)", "Depth Hoar\n(DH)", "Precip.\n(PP)", "Rounded\n(RG)"]
    x = np.arange(len(grains))
    w = 0.26
    v1a = [100 * (np.exp(fr["exp1a"]["learned_physics"].get(f"delta_log_tau_{g}", 0.0)) - 1.0) for g in grains]
    v1b = [100 * (np.exp(fr["exp1b"]["learned_physics"].get(f"delta_log_tau_{g}", 0.0)) - 1.0) for g in grains]
    v2 = [100 * (np.exp(fr["exp2_spatial"]["learned_physics"].get(f"delta_log_tau_{g}", 0.0)) - 1.0) for g in grains]

    ax1.bar(x - w, v1a, width=w, color=COL_PHYS, edgecolor="#1e293b", linewidth=0.5, label="Exp 1a (LOSO Task A)")
    ax1.bar(x, v1b, width=w, color=COL_ZERO, edgecolor="#1e293b", linewidth=0.5, label="Exp 1b (LOSO Task B)")
    ax1.bar(x + w, v2, width=w, color=COL_FULL, edgecolor="#1e293b", linewidth=0.5, label="Exp 2a (Spatial Task B)")
    ax1.axhline(0.0, color="#0f172a", linewidth=0.9)
    ymin = min(min(v1a), min(v1b), min(v2), -15) - 5
    ymax = max(max(v1a), max(v1b), max(v2), 5) + 4
    ax1.set_xticks(x)
    ax1.set_xticklabels(grain_names, fontsize=8.2)
    ax1.set_ylim(ymin, ymax)
    ax1.set_ylabel("Learned Shear Strength Shift vs. Lab Prior (%)")
    ax1.set_title("(a) End-to-End Learned Constitutive Shear Shifts")
    ax1.legend(loc="lower right", fontsize=7.8)

    # Panel B: Full-system component ablations on Exp 1b (LOSO) and Exp 2a (Spatial CV)
    rows = fm["ablations"]
    y_pos = np.arange(len(rows))
    h = 0.36
    a1b = [r["exp1b_auroc"] for r in rows]
    a2a = [r["exp2a_auroc"] for r in rows]
    cols = [COL_FULL if i == 0 else (COL_ZERO if "0% BERA" in r["name"] else COL_WARN) for i, r in enumerate(rows)]

    ax2.barh(y_pos - h / 2, a1b, height=h, color=cols, alpha=0.92, edgecolor="#0f172a", linewidth=0.5)
    ax2.barh(y_pos + h / 2, a2a, height=h, color=cols, alpha=0.45, hatch="///", edgecolor="#0f172a", linewidth=0.5)
    ax2.axvline(a1b[0], color=COL_FULL, linestyle=":", linewidth=1.1)
    for i, r in enumerate(rows):
        t1 = f"{r['exp1b_auroc']:.3f}" if i == 0 else f"{r['exp1b_auroc']:.3f} ({r['exp1b_delta']:+.3f})"
        ax2.text(r["exp1b_auroc"] + 0.0012, i - h / 2, t1, va="center", fontsize=7.3, fontweight="bold" if i == 0 else "normal")
        t2 = f"{r['exp2a_auroc']:.3f}" if i == 0 else f"{r['exp2a_auroc']:.3f} ({r['exp2a_delta']:+.3f})"
        ax2.text(r["exp2a_auroc"] + 0.0012, i + h / 2, t2, va="center", fontsize=7.0, color="#334155")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([r["name"] for r in rows], fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlim(0.658, 0.706)
    ax2.set_xlabel("Out-of-Sample AUROC (Task B, n = 6,931)")
    ax2.set_title("(b) Component Ablations (LOSO & Spatial CV)", pad=22)
    ax2.legend(
        handles=[
            Patch(facecolor="#475569", edgecolor="#1e293b", alpha=0.9, label="Exp 1b (9-Winter LOSO)"),
            Patch(facecolor="#475569", edgecolor="#1e293b", alpha=0.45, hatch="///", label="Exp 2a (7-Region Spatial)"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2, fontsize=7.6,
    )

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig4_learned_physics_and_ablation")


def main() -> None:
    fm = json.loads((PROC / "final_paper_metrics.json").read_text(encoding="utf-8"))
    fr = json.loads((PROC / "france_benchmark_9y_results.json").read_text(encoding="utf-8"))
    make_fig1(fm, fr)
    make_fig2(fm)
    make_fig3(fm)
    make_fig4(fm, fr)
    print("All 4 final publication figures generated cleanly!")


if __name__ == "__main__":
    main()
