<p align="center">
  <img src="assets/nivodiff_banner.jpg" alt="NivoDiff — Modélisation physique du risque d'avalanche · Massifs français" width="100%" />
</p>

# NivoDiff

**National-scale differentiable dry-slab fracture mechanics & exposure-calibrated avalanche forecasting** across **all 36 official Météo-France BRA massifs** (Northern Alps, Southern Alps, Pyrenees & Andorra, and Corsica).

- **Live interactive map**: https://nivodiff.cloud.run
- **Working preprint**: [`paper/nivodiff_nhess.pdf`](paper/nivodiff_nhess.pdf) (NivoDiff & Gemini Neon 4 High)

## Overview

NivoDiff couples an open causal atmospheric assimilation pipeline (**Open-Meteo ERA5-Seamless / Météo-France AROME** recalibrated via optimal interpolation on **27 high-elevation Météo-France Nivôse stations**, 0% NASA POWER), an end-to-end differentiable dry-slab fracture-mechanics core (PyTorch), adaptive 3-band **SLF SNOWPACK 3.7.0** stratigraphy (`2,100 / 2,500 / 3,000 m`, compiled with zero-regression anti-crash & memory-safety backports), directional Winstral terrain shelter ($S_x$), 72 h fracture-mechanics dynamics, and exposure-controlled French backcountry ski observations across **9 winters (2016–2025: 21,569 deduplicated dry-snow Task B outings combining Camptocamp + Skitour, 15,429 BERA XML bulletins, 886,709 daily 3-band SNOWPACK profiles, plus 48 Météo-France AERIS S2M SAFRAN–Crocus–MEPRA NetCDF archives)**:

1. **Open Causal Assimilation (ERA5/AROME + 27 Nivôses)** (`nivodiff.data.safran_lite`): Radiative-corrected, anti-rime optimal interpolation (`SafranLiteOI`) of hourly Météo-France Nivôse snow depth, temperature, humidity, and wind with 8 strictly-causal ($\le 06{:}00$ UTC) range-invariant loading, settlement, and slope-projected wind-slab indicators.
2. **Literature-Anchored Constitutive Laws & Wind-Slab Redistribution** (`nivodiff.physics.constitutive`, `nivodiff.physics.wind_slab`): Bounded, $L_2$-regularized residual MLPs refining laboratory snow-mechanics priors ($E_0$, $\tau_{p,0}$, and Richter et al., 2019 weak-layer compliance $F_{\mathrm{wl}}$), coupled with smooth lee-slope densification driven by 72 h wind drift, snowfall, and directional Winstral $S_x$.
3. **Layered Slab Bridging, Ski Penetration & Anticrack Propagation** (`nivodiff.physics.slab_mechanics`, `nivodiff.physics.anticrack`): Laminated-beam skier initiation ($S_{\mathrm{sk}}$), Schweizer et al. (2006) ski penetration $P_k = 34.6 / \bar{\rho}_{30}$, closed-form anticrack critical crack length ($a_c$), and Timoshenko/WEAC mixed-mode & tensile-arrest diagnostics (Rosendahl & Weißgraeber, 2020; Sigrist, 2006).
4. **Thin-Spot Quadrature & Mesh-Invariant Pooling** (`nivodiff.physics.thin_spots`, `nivodiff.models.fracture_net`): 5-point Gauss–Hermite quadrature over log-normal slab-thickness variability, plus thickness-weighted Boltzmann smooth-max pooling invariant to finite-element layer subdivision.
5. **Hybrid Multi-Source Fusion & Calibration** (`nivodiff.data.native_stability`, `nivodiff.data.snowpack_dynamics`, `nivodiff.data.bera_text`, `nivodiff.models.hybrid`): Unites analytical/WEAC diagnostics, 5 native SLF SNOWPACK stability indices (`NaN`-preserving), 72 h causal stability trends (`sp_d_sn38_3d`, `sp_d_rc_3d`), Mayer et al. (2022) top-40 cm peak viscous deformation rate (`0523`), 8 causal Nivôse indicators (61 features at 0% BERA), plus optional structured BERA fields, confounder-free BERA text/TF-IDF features, and rolling Firestore BERA danger trends (77 features with `+BERA`) inside a slope-exposure-weighted two-head Bayes-factor ensemble (70% Camptocamp + 30% Skitour prior-centered log-odds) calibrated via strictly nested 7-region spatial Platt scaling.

## Headline National Results (36 Massifs, 2016–2025)

Evaluated across all 36 official Météo-France massifs (`n = 21,569` deduplicated dry-snow outings combining Camptocamp and Skitour), the deployed 3-band **NivoDiff** ensemble (`61` features at 0% BERA, `77` features with `+BERA`) outperforms the official Structured BERA bulletin across every temporal, spatial, and cross-range benchmark ($p < 0.001$ everywhere):

| Protocol (2016–2025 dry-snow outings) | Outings ($N$) | Structured BERA (**AUROC**) | **NivoDiff 0% BERA (AUROC)** | **NivoDiff +BERA (AUROC)** | **FoM@80% APR** (BERA → NivoDiff) |
|---|---:|---:|---:|---:|---:|
| Exp 1b: 9-winter LOSO (Camptocamp) | 6,931 | 0.607 | **0.673** | **0.679** | 23.0% → **42.2%** |
| Exp 2a: 7-region spatial CV (Camptocamp) | 6,931 | 0.598 | **0.685** | **0.690** | 25.1% → **45.6%** |
| Exp 2b: Cross-range zero-shot LORO (Camptocamp) | 6,931 | 0.604 | **0.671** | **0.676** | 17.8% → **43.9%** *(44.5% at 0%)* |
| `skitour.fr` dedup. 9-winter LOSO | 14,638 | 0.619 | **0.687** | **0.694** | 21.2%\* → **45.4%** |
| `skitour.fr` dedup. 7-region spatial CV | 14,638 | 0.620 | **0.696** | **0.700** | 21.2%\* → **46.0%** |
| `skitour.fr` dedup. cross-range LORO | 14,638 | 0.620 | **0.685** | **0.691** | 21.2%\* → **44.4%** |

*\*Disjoint-LOSO linear BERA FoM@80 (`21.2%`); raw integer BERA ties jump past 80% APR (`6.5%`).*

> **How to read this table (in plain language)**
> - **AUROC (*Area Under the ROC Curve*, from `0.50` = random coin flip to `1.00` = perfect)**: Pick one random ski outing where snow instability was observed (avalanche, *whumpf*, or shooting cracks) and one random stable dry-snow outing. **AUROC is the probability that the model assigns a higher risk score to the unstable outing.** Moving from `~0.60–0.62` (BERA alone) to `~0.68–0.70` (NivoDiff) roughly **doubles predictive skill above chance** (`+0.10` → `+0.20`).
> - **FoM@80% APR (*Freedom of Movement at 80% Avalanche Prevention Rate*)**: A practical ski-touring metric answering: *"If I set my go/no-go threshold strict enough to **avoid 80% of all unstable outings**, what share of the safe outings can I still ski?"* With BERA alone, avoiding 80% of instabilities forces canceling ~75–80% of safe trips (leaving only **~21–25%** freedom of movement); with NivoDiff, **~42–46%** of safe outings remain open — roughly **twice as much terrain skied for the exact same safety target**.
> - **Validation protocols**:
>   - **LOSO** (*Leave-One-Season-Out*): trained on 8 winters, tested blind on the 9th unseen winter.
>   - **7-region spatial CV**: tested on unseen mountain regions.
>   - **Cross-range LORO** (*Leave-One-Range-Out*): zero-shot test on a completely unseen mountain range (e.g., trained on the Alps, tested blind on the Pyrenees & Corsica).

- **Probability calibration**: Strictly nested 7-region spatial Platt scaling achieves **$\mathrm{ECE} = 0.50\%$** (predicted risk probabilities match real-world instability rates within half a percentage point; `Brier = 0.0951`, `BSS = +4.40%`, vs. `2.13%` ECE for calibrated Structured BERA). The top 20% highest-risk outings record **6.3× more instabilities** than the safest 20% (`22.1%` vs. `3.5%`).
- **Direct 8-winter 100%-France AERIS S2M (`v2024.1`) benchmark**: Official Météo-France MEPRA (`ACC_LEV = 0.548` C2C / `0.578` Skitour; `NAT_LEV = 0.603 / 0.568` AUROC) trails NivoDiff (`0.686` LOSO / `0.693` spatial / `0.664` cross-range on the same 8 winters) by 8–14 AUROC points, while our open ERA5/AROME + 27-Nivôse pipeline surpasses proprietary `SAFRAN + SNOWPACK + Crocus–MEPRA` (`0.680 / 0.684 / 0.652`) with zero train/live forcing domain shift.

## Repository Layout

- `src/nivodiff/`: Python package (SAFRAN-lite Nivôse OI `safran_lite.py`, AERIS S2M `s2m.py`, differentiable physics, 2D Voellmy–Salm runout `voellmy_runout.py`, SNOWPACK 72 h dynamics `snowpack_dynamics.py`, BERA text & trends `bera_text.py`, hybrid two-head Bayes-factor models, calibration, live grid generation).
- `patches/` & `scripts/build_patched_snowpack_370.sh`: Reproducible SLF SNOWPACK 3.7.0 build applying [`patches/snowpack-3.7.0-safety.patch`](patches/snowpack-3.7.0-safety.patch) (zero-regression anti-crash, memory-safety, solver, and OOB backports with 100% bit-exact 3.7.0 physics parity).
- `scripts/`: Reproducible 9-winter national pipeline, SNOWPACK batch runner, training/evaluation (`train_v5e_france.py`, `eval_v5_era5_nivose.py`, `eval_s2m_benchmark.py`, `compute_final_paper_stats.py`), full-resolution ~143 m + ~30 m sparse `NDHR` + Voellmy–Salm runout grid builders (`build_webapp_france_grids.py`, `build_hr_topo.py`), compact live grid patch exporter (`export_live_grid_patch.py`), and anonymous traffic reader (`show_stats.py`).
- `webapp/`: Node.js Express tile server and Leaflet frontend across all 36 massifs (full ~143 m NivoDiff grids + on-demand server-cached **~8 m IGN RGE ALTI** slope, aspect & multi-scale local topography — curvature, TPI, 8 m $S_x$, terrain traps — with seamless ~30 m Copernicus fallback and clamped 4×4 Catmull-Rom bicubic smoothing, 2D Voellmy–Salm 60 m physical runout with forest braking, IGN Plan IGN v2 / Ortho / 5 m mountain slopes toggle, alphabetical massif selector & IGN mountain place search bar, daily auto 16:00 BERA XML sync & Firestore trend history, live 2 h AROME + twice-daily SNOWPACK hot-reload, interactive GPX 1.1 route analysis with mobile docked profile, compact `?tr=` link sharing & A4 PDF briefing export, 4 SLF/Munter group options with neutral `FR ×1` default, continuous performance monitor, and privacy-first Firestore stats).
- `.github/workflows/daily-update.yml`: Twice-daily (`05:30` and `17:30` Paris) automated patched SNOWPACK 3.7.0 rebuild, 36-massif grid refresh, compact ~7.6 MB patch publication to the rolling `live-grids` GitHub Release, and zero-downtime Cloud Run hot-reload (`POST /api/grids/refresh`).
- `paper/`: LaTeX manuscript (`nivodiff_nhess.tex` / `nivodiff_nhess.pdf`), BibTeX references, and publication figures.
- `assets/`: Project banner and icon assets (`nivodiff_banner.jpg`, `nivodiff_icon.png`).
- `tests/`: 120-test Python, differentiable physics, SAFRAN-lite Nivôse OI, S2M/MEPRA, BERA text/trends, SNOWPACK dynamics, Voellmy–Salm runout, IGN 8 m topography, SNOWPACK 3.7.0 safety-patch & CI wiring, paper consistency, 36-massif grid invariants, Node.js API, PDF export, and frontend non-regression suite (`pytest`).

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
PYTHONPATH=. pytest -q
```

To build the safety-patched SLF SNOWPACK 3.7.0 binary locally (Ubuntu 24.04):

```bash
bash scripts/build_patched_snowpack_370.sh tools/snowpack
```

> **Note on data artifacts**: Raw DEM tiles, SNOWPACK `.pro`/`.npz` archives, S2M NetCDF files, and compiled binary map grids (`webapp/data/*.bin`) are excluded from Git via `.gitignore` and can be regenerated with the scripts in `scripts/`. The deployed calibrated 3-band checkpoint (`models/nivodiff_france_9y_v5e_3band_calibrated.pt`) is tracked directly for reproducible CI grid refreshes.

## Safety Disclaimer

NivoDiff is an **experimental, open-source research and decision-support tool** focused on dry-slab avalanche mechanics. It is **not** an official avalanche forecast and **does not replace** the daily [Météo-France BRA/BERA](https://meteofrance.com/meteo-montagne) bulletin, local field observations, avalanche safety training, rescue equipment (transceiver, shovel, probe), or conservative terrain judgment. This software is provided **"AS IS"**, without warranty of any kind. You are solely responsible for your decisions in the backcountry.

## Data Attributions

No third-party raw datasets are redistributed in this repository. NivoDiff builds on the following open sources:

- **Avalanche bulletins (BERA/BRA), Nivôse AWS & AROME weather**: Météo-France — *Licence Ouverte / Open Licence 2.0* (via `api.meteofrance.com`, `data.gouv.fr`, and Open-Meteo).
- **S2M Reanalysis (SAFRAN–Crocus–MEPRA `v2024.1`)**: Météo-France / CNRS — CNRM via AERIS/SEDOO (CC-BY 4.0).
- **Elevation models**: © IGN — Géoplateforme RGE ALTI (~8 m / 5 m, Licence Ouverte v2) and Copernicus DEM GLO-30 (© DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under Copernicus by the European Union and ESA).
- **Forest canopy**: ESA WorldCover 2021 (© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data, CC-BY 4.0).
- **Historical & live meteorological forcing**: Open-Meteo (ERA5-Seamless / Météo-France AROME) and NASA Langley Research Center (LaRC) POWER Project (baseline benchmark only).
- **Snowpack model**: SLF SNOWPACK 3.7.0 (WSL Institute for Snow and Avalanche Research SLF, LGPL-3.0, compiled externally with [`patches/snowpack-3.7.0-safety.patch`](patches/snowpack-3.7.0-safety.patch)).
- **Massif polygons**: EAWS / Météo-France official micro-region polygons.
- **Basemaps & mountain search**: © IGN — Géoplateforme (`Plan IGN v2`, `Ortho`, `Pentes montagne`, geocoding API, Licence Ouverte v2) and © OpenStreetMap contributors / OpenTopoMap (CC-BY-SA).
- **Backcountry outing observations**: Camptocamp.org contributors (CC-BY-NC-ND for outings; topoguide metadata CC-BY-SA) and Skitour.fr (with API permission, CC-BY-NC-ND 4.0). No raw outing records are redistributed; only aggregated model weights are published.

## License

- **Source code**: Copyright © 2026 **NivoDiff**. Licensed under the **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)** — see [`LICENSE`](LICENSE). Any modified version distributed **or made available over a network** (web app, API, SaaS) must also disclose its corresponding source code under the same license.
- **Manuscript, figures, and visual assets** (`paper/`, `assets/`): Licensed under **Creative Commons Attribution 4.0 International (`CC-BY-4.0`)**, unless otherwise noted.
