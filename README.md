<p align="center">
  <img src="assets/nivodiff_banner.jpg" alt="NivoDiff — Modélisation physique du risque d'avalanche · Massifs français" width="100%" />
</p>

# NivoDiff

**National-scale differentiable dry-slab fracture mechanics & exposure-calibrated avalanche forecasting** across **all 36 official Météo-France BRA massifs** (Northern Alps, Southern Alps, Pyrenees & Andorra, and Corsica).

- **Live interactive map**: https://nivodiff.cloud.run
- **Working preprint (11 pages)**: [`paper/nivodiff_nhess.pdf`](paper/nivodiff_nhess.pdf) (NivoDiff & Gemini Neon 4 High)

## Overview

NivoDiff couples an end-to-end differentiable dry-slab fracture-mechanics core (PyTorch) with SLF SNOWPACK 3.7.0 stratigraphy, directional Winstral terrain shelter ($S_x$), surface snow kinematics, and exposure-controlled French backcountry ski observations (Camptocamp, 9 winters 2016–2025, 17,001 outings, 15,429 BERA XML bulletins, 605,184 daily snowpack profiles):

1. **Wind- & Storm-Slab Redistribution** (`nivodiff.physics.wind_slab`): Smooth lee-slope densification and windward scouring driven by 72 h wind drift, snowfall, and directional Winstral $S_x$.
2. **Literature-Anchored Constitutive Laws** (`nivodiff.physics.constitutive`): Bounded, $L_2$-regularized residual MLPs refining laboratory snow-mechanics priors ($E_0$, $\tau_{p,0}$, and the empirical weak-layer compliance $F_{\mathrm{wl}}$ of Richter et al., 2019).
3. **Layered Slab Bridging, Ski Penetration & Anticrack Propagation** (`nivodiff.physics.slab_mechanics`, `nivodiff.physics.anticrack`): Laminated-beam skier initiation ($S_{\mathrm{sk}}$), Schweizer et al. (2006) ski penetration $P_k = 34.6 / \bar{\rho}_{30}$, closed-form anticrack critical crack length ($a_c$), and Timoshenko/WEAC mixed-mode & tensile-arrest features (Rosendahl & Weißgraeber, 2020; Sigrist, 2006).
4. **Thin-Spot Quadrature & Mesh-Invariant Pooling** (`nivodiff.physics.thin_spots`, `nivodiff.models.fracture_net`): 5-point Gauss–Hermite quadrature over log-normal slab-thickness variability, plus thickness-weighted Boltzmann smooth-max pooling invariant to finite-element layer subdivision.
5. **Hybrid Fusion & Calibration** (`nivodiff.data.native_stability`, `nivodiff.models.hybrid`): Unites analytical/WEAC diagnostics, 5 native SLF SNOWPACK stability indices (`NaN`-preserving), Mayer et al. (2022) top-40 cm peak viscous deformation rate (`0523`), and optional structured BERA fields (altitude-split rating + critical aspect rose) inside a slope-exposure-weighted regularized GBDT calibrated via nested spatial Platt scaling.

## Headline National Results (36 Massifs, 2016–2025)

**NivoDiff** outperforms structured BERA inputs (altitude-specific danger rating + critical aspect rose; excluding human forecaster prose) across every national Camptocamp protocol and on strictly independent `skitour.fr` outings ($p < 0.001$ everywhere, **27/28 held-out CV folds won**):

| Protocol | $N$ | Structured BERA | NivoDiff (0% BERA) | **NivoDiff (+BERA)** | FoM@80% APR (BERA → NivoDiff) |
|---|---:|---:|---:|---:|---:|
| Exp 1a: 9-winter LOSO (Task A, all dry signs) | 8,801 | 0.579 | 0.629 | **0.644** | 25.5% → **36.7%** |
| Exp 1b: 9-winter LOSO (Task B, triggers/whumpfs) | 6,931 | 0.607 | 0.660 | **0.671** | 23.0% → **41.1%** *(41.6% at 0%)* |
| Exp 2a: 7-region spatial CV (Task B) | 6,931 | 0.598 | 0.665 | **0.674** | 25.1% → **43.3%** |
| Exp 2b: Cross-range zero-shot LORO (Task B) | 6,928 | 0.604 | 0.651 | **0.659** | 17.8% → **37.7%** *(38.8% at 0%)* |
| External `skitour.fr` zero-shot (Task B, indep.) | 14,638 | 0.620 | 0.681 | **0.685** | 21.2%\* → **45.5%** *(44.9% at 0%)* |

*\*Disjoint-LOSO linear BERA FoM@80 (`21.2%`); zero-shot integer ties jump past 80% APR (`6.5%`).*

Nested spatial Platt scaling achieves **$\mathrm{ECE} = 0.31\%$** (Brier = 0.0956, strictly monotonic **4.6×** observed quintile risk contrast) for **NivoDiff (+BERA)** and **$\mathrm{ECE} = 0.52\%$** (Brier = 0.0961) for **NivoDiff (0% BERA)** (vs. 2.13% for calibrated BERA).

## Repository Layout

- `src/nivodiff/`: Python package (data ingestion, differentiable physics, hybrid models, calibration, live grid generation).
- `scripts/`: Reproducible 9-winter national pipeline, SNOWPACK batch runner, training/evaluation (`train_v3_france.py`, `compute_final_paper_stats.py`), MEPRA/SNOWPACK 1D baseline, figure generator, full-resolution ~143 m + ~60 m webapp grid builders, and anonymous traffic reader (`show_stats.py`).
- `webapp/`: Node.js Express tile server and Leaflet frontend across all 36 massifs (full ~143 m NivoDiff grids with continuous virtual-station blending + ~60 m slope/aspect companion grids, ridge-blocked 24-ray overhead runout cones, daily auto 16:00 BERA XML sync, live NASA POWER + Open-Meteo SNOWPACK profiles, interactive GPX 1.1 route summary/SVG profile/undo-redo/round-trip, continuous Werner Munter reduction with neutral `FR ×1` default, and privacy-first Firestore daily stats).
- `.github/workflows/daily-update.yml`: Optional daily automated SNOWPACK + grid refresh & Cloud Run deployment (runs at 16:30 UTC once repository variable `ENABLE_DAILY_DEPLOY=true` and `GCP_CREDENTIALS_JSON` / `GCP_PROJECT_ID` secrets are configured).
- `paper/`: Concise 11-page LaTeX manuscript (`nivodiff_nhess.tex` / `nivodiff_nhess.pdf`), BibTeX references, and publication figures.
- `assets/`: Project banner and icon assets (`nivodiff_banner.jpg`, `nivodiff_icon.png`).
- `tests/`: 59-test Python, differentiable physics, checkpoint, runout, Skitour parser, Node.js API, and frontend non-regression suite (`pytest`).

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```

> **Note on data artifacts**: Raw DEM tiles, SNOWPACK `.pro`/`.npz` archives, trained checkpoints (`data/`), and compiled binary map grids (`webapp/data/*.bin`, ~100.7 MB total including ~60 m companion slope/aspect grids) are excluded from Git via `.gitignore` and can be regenerated with the scripts in `scripts/`.

## Safety Disclaimer

NivoDiff is an **experimental, open-source research and decision-support tool** focused on dry-slab avalanche mechanics. It is **not** an official avalanche forecast and **does not replace** the daily [Météo-France BRA/BERA](https://meteofrance.com/meteo-montagne) bulletin, local field observations, avalanche safety training, rescue equipment (transceiver, shovel, probe), or conservative terrain judgment. This software is provided **"AS IS"**, without warranty of any kind. You are solely responsible for your decisions in the backcountry.

## Data Attributions

No third-party raw datasets are redistributed in this repository. NivoDiff builds on the following open sources:

- **Avalanche bulletins (BERA/BRA) & AROME weather**: Météo-France — *Licence Ouverte / Open Licence 2.0* (via `data.gouv.fr` / Open-Meteo).
- **Elevation model**: Copernicus DEM GLO-30 (© DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under Copernicus by the European Union and ESA).
- **Forest canopy**: ESA WorldCover 2021 (© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data, CC-BY 4.0).
- **Historical & live meteorological forcing**: NASA Langley Research Center (LaRC) POWER Project (MERRA-2 / CERES) and Open-Meteo.
- **Snowpack model**: SLF SNOWPACK 3.7.0 (WSL Institute for Snow and Avalanche Research SLF, LGPL-3.0, invoked externally).
- **Massif polygons**: EAWS / Météo-France official micro-region polygons.
- **Basemaps**: © OpenStreetMap contributors, SRTM | Map style: © OpenTopoMap (CC-BY-SA).
- **Backcountry outing observations**: Camptocamp.org contributors (CC-BY-NC-ND for outings; topoguide metadata CC-BY-SA) and Skitour.fr (independent validation, CC-BY-NC-ND 4.0). No raw outing records are redistributed; only aggregated model weights are published.

## License

- **Source code**: Copyright © 2026 **NivoDiff**. Licensed under the **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)** — see [`LICENSE`](LICENSE). Any modified version distributed **or made available over a network** (web app, API, SaaS) must also disclose its corresponding source code under the same license.
- **Manuscript, figures, and visual assets** (`paper/`, `assets/`): Licensed under **Creative Commons Attribution 4.0 International (`CC-BY-4.0`)**, unless otherwise noted.
