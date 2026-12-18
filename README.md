<p align="center">
  <img src="assets/nivodiff_banner.jpg" alt="NivoDiff — Modélisation physique du risque d'avalanche · Massifs français" width="100%" />
</p>

# NivoDiff

**National-scale differentiable dry-slab fracture mechanics & exposure-calibrated avalanche forecasting** across **all 36 official Météo-France BRA massifs** (Northern Alps, Southern Alps, Pyrenees & Andorra, and Corsica).

- **Live interactive map**: https://nivodiff.cloud.run
- **Working preprint**: [`paper/nivodiff_nhess.pdf`](paper/nivodiff_nhess.pdf) (NivoDiff & Gemini Neon 4 High)

## Overview

NivoDiff embeds a compact (3,547 trainable parameters), end-to-end differentiable dry-slab fracture-mechanics layer directly inside PyTorch, paired with SLF SNOWPACK 3.7.0 stratigraphy, directional Winstral terrain shelter ($S_x$), and exposure-controlled French backcountry ski observations (Camptocamp, 9 winters 2016–2025, 17,001 outings, 15,429 BERA XML bulletins, 605,184 daily snowpack profiles):

1. **Wind- & Storm-Slab Redistribution** (`nivodiff.physics.wind_slab`): Smooth lee-slope densification driven by 72 h wind drift, snowfall, and directional Winstral $S_x$.
2. **Layered Slab Bridging & Initiation** (`nivodiff.physics.slab_mechanics`): Multi-layered laminated-beam stiffness and skier-induced stress transfer ($S_{\mathrm{sk}}$).
3. **Anticrack Propagation** (`nivodiff.physics.anticrack`): Closed-form critical crack length ($a_c$, Heierli et al., 2008; Gaume et al., 2017; Rosendahl & Weißgraeber, 2020).
4. **Stochastic Thin-Spot Integration & Mesh-Invariant Pooling** (`nivodiff.physics.thin_spots`, `nivodiff.models.fracture_net`): 5-point Gauss–Hermite quadrature over log-normal slab-thickness variability, plus thickness-weighted Boltzmann smooth-max pooling invariant to finite-element layer subdivision.
5. **Physics-Regularized Constitutive Calibration** (`nivodiff.physics.constitutive`): Bounded, $L_2$-regularized residual MLPs refining laboratory snow-mechanics priors ($E_0$, $\tau_{p,0}$, weak-layer compliance).
6. **NivoDiff v1, v2 & v3 Hybrid Ensembles** (`nivodiff.data.native_stability`, `nivodiff.models.hybrid`): **NivoDiff v1** blends the differentiable physics core with a hybrid GBDT (and optional BERA bulletin). **NivoDiff v2** adds the 5 native SLF SNOWPACK 3.7.0 stability indices (`NaN`-preserving: $S_{n38}, S_{k38}, S_{\mathrm{def}}, \mathrm{SSI}_{\min}, r_{c,\min}$) and extended 5-feature BERA inputs. **NivoDiff v3** (deployed) fixes the weak-layer compliance scaling to the exact Richter et al. (2019) $F_{\mathrm{wl}}$ formula, adds Schweizer et al. (2006) ski penetration $P_k = 34.6 / \bar{\rho}_{30}$, a learnable slab-cohesion gate, Mayer et al. (2022) surface viscous deformation rate (`0523`, top 40 cm), three closed-form Timoshenko/WEAC mixed-mode & tensile-arrest features, and slope-exposure negative weighting inside a stronger-regularized GBDT (`l2=15, min_samples_leaf=80`) with nested spatial Platt calibration.

## Headline National Results (36 Massifs, 2016–2025)

**NivoDiff v3** improves over both operational BERA (`B1`) and **NivoDiff v2** across every national Camptocamp protocol ($p < 0.001$), with **v3 at 0% BERA** matching or surpassing **v2 with BERA** in spatial generalization:

| Protocol | $N$ | B1 (BERA) | NivoDiff v2 | v3 (0% BERA) | **NivoDiff v3** | FoM@APR80 (B1 → v2 → v3) |
|---|---:|---:|---:|---:|---:|---:|
| Exp 1a: 9-winter LOSO (Task A, dry signs) | 8,801 | 0.579 | 0.640 | 0.629 | **0.644** | 25.5% → 36.7% → **—** |
| Exp 1b: 9-winter LOSO (Task B, skier triggers/whumpfs) | 6,931 | 0.607 | 0.661 | 0.660 | **0.671** | 23.0% → 38.2% → **41.1%** |
| Exp 2a: 7-region spatial CV (Task B) | 6,931 | 0.598 | 0.659 | 0.665 | **0.674** | 25.1% → 40.5% → **—** |
| Exp 2b: Cross-range zero-shot (Task B) | 6,928 | 0.604 | 0.649 | 0.651 | **0.659** | 17.8% → 37.2% → **—** |
| External Skitour.fr zero-shot (Task B, indep.) | 14,638 | 0.620 | 0.683 | 0.681 | **0.685** | — → 43.9% → **45.5%** |

Nested spatial Platt scaling achieves **$\mathrm{ECE} = 0.31\%$** (Brier = 0.0957, $2.1\times$ lower ECE than v2's $0.65\%$) for **NivoDiff v3** and **$\mathrm{ECE} = 0.52\%$** (Brier = 0.0961) for **NivoDiff v3 (0% BERA)** (vs. 2.13% for calibrated BERA).

## Repository Layout

- `src/nivodiff/`: Python package (data ingestion, differentiable physics, v1/v2/v3 hybrid models, evaluation, live grid generation).
- `scripts/`: Reproducible 9-winter national collection, SNOWPACK batch runner, benchmark/ablation/calibration pipeline, `train_v3_france.py`, MEPRA/SNOWPACK stability baseline, figure generator, and ~143 m + ~60 m webapp grid builders.
- `webapp/`: Lightweight Node.js Express tile server and Leaflet frontend across all 36 massifs (~60 m true mean-slope & circular-mean-aspect companion grids, ridge-blocked 24-ray overhead runout cones, daily auto 16:00 BERA XML sync, AROME 72 h wind/snowfall, interactive GPX 1.1 route summary/SVG profile/undo-redo/round-trip, continuous log-linear Werner Munter reduction).
- `paper/`: LaTeX manuscript (`nivodiff_nhess.tex` / `nivodiff_nhess.pdf`), BibTeX references, and publication figures.
- `assets/`: Project banner and icon assets (`nivodiff_banner.jpg`, `nivodiff_icon.png`).
- `tests/`: 59-test Python, differentiable physics, v2/v3 checkpoint, runout, Skitour parser, Node.js API, and frontend non-regression suite (`pytest`).

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
```

> **Note on data artifacts**: Raw DEM tiles, SNOWPACK `.pro`/`.npz` archives, trained checkpoints (`data/`), and compiled binary map grids (`webapp/data/*.bin`, ~100.7 MB total including ~60 m companion slope/aspect grids) are excluded from Git via `.gitignore` and can be regenerated with the scripts in `scripts/`.

## Safety Disclaimer

NivoDiff is an **experimental, open-source research and decision-support tool** focused on dry-slab avalanche mechanics. It is **not** an official avalanche forecast and **does not replace** the daily [Météo-France BRA/BERA](https://meteofrance.com/meteo-montagne/alpes-du-nord/risques-avalanche) bulletin, local field observations, avalanche safety training, rescue equipment (transceiver, shovel, probe), or conservative terrain judgment. This software is provided **"AS IS"**, without warranty of any kind. You are solely responsible for your decisions in the backcountry.

## Data Attributions

No third-party raw datasets are redistributed in this repository. NivoDiff builds on the following open sources:

- **Avalanche bulletins (BERA/BRA) & AROME weather**: Météo-France — *Licence Ouverte / Open Licence 2.0* (via `data.gouv.fr` / Open-Meteo).
- **Elevation model**: Copernicus DEM GLO-30 (© DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under Copernicus by the European Union and ESA).
- **Forest canopy**: ESA WorldCover 2021 (© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data, CC-BY 4.0).
- **Historical meteorological forcing**: NASA Langley Research Center (LaRC) POWER Project (MERRA-2 / CERES).
- **Snowpack model**: SLF SNOWPACK 3.7.0 (WSL Institute for Snow and Avalanche Research SLF, LGPL-3.0, invoked externally).
- **Massif polygons**: EAWS / Météo-France official micro-region polygons.
- **Basemaps**: © OpenStreetMap contributors, SRTM | Map style: © OpenTopoMap (CC-BY-SA).
- **Backcountry outing observations**: Camptocamp.org contributors.

## License

- **Source code**: Copyright © 2026 **NivoDiff**. Licensed under the **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)** — see [`LICENSE`](LICENSE). Any modified version distributed **or made available over a network** (web app, API, SaaS) must also disclose its corresponding source code under the same license.
- **Manuscript, figures, and visual assets** (`paper/`, `assets/`): Licensed under **Creative Commons Attribution 4.0 International (`CC-BY-4.0`)**, unless otherwise noted.
