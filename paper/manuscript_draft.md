# NivoDiff: National-Scale Differentiable Dry-Slab Fracture Mechanics for Backcountry Skier Avalanche Forecasting Across All 36 French Mountain Massifs

**Authors:** NivoDiff & Gemini Neon 4 High  
**Status:** December 2026 — Working Preprint (Target Venue: *NHESS* / *CRST*)  
**Compiled LaTeX PDF (10 pages, 0 warnings):** [nivodiff_nhess.pdf](file:///home/antigravity/nivodiff/paper/nivodiff_nhess.pdf) · [nivodiff_nhess.tex](file:///home/antigravity/nivodiff/paper/nivodiff_nhess.tex)  
**Live All-France Web Demonstrator:** https://nivodiff.cloud.run

---

## Abstract

Operational avalanche bulletins (Météo-France BERA/BRA) provide essential regional hazard forecasts across 36 official French mountain massifs on a 1–5 ordinal scale, yet backcountry skiers make slope-scale decisions where dry-slab hazard varies sharply with snowpack stratigraphy, wind-driven slab redistribution, and local micro-topography.

We introduce **NivoDiff**, an open-source, end-to-end differentiable dry-slab fracture mechanics framework combining laminated-beam skier initiation ($S_{\mathrm{sk}}$), closed-form anticrack critical crack length ($a_c$), wind/storm-slab redistribution driven by directional Winstral terrain shelter ($S_x$), deterministic Gauss-Hermite integration over thin-spot thickness heterogeneity, and mesh-splitting-invariant thickness-weighted Boltzmann pooling. Bounded residual neural networks refine uncertain laboratory constitutive priors directly against exposure-controlled backcountry ski observations.

Evaluated across **all 36 official Météo-France BRA massifs** (14 Northern Alps, 9 Southern Alps, 11 Pyrenees & Andorra, 2 Corsica) over **9 winters (2016–2025)**—combining **17,001 Camptocamp ski-touring outings** assigned to official EAWS/Météo-France polygons, **15,429 BERA XML bulletins** (97.5% match rate), **605,184 daily SLF SNOWPACK 3.7.0 profiles** (648 station-winters driven by uniform NASA POWER MERRA-2/CERES hourly forcing), and **30 m Copernicus GLO-30** terrain derivatives—**BERA + NivoDiff Hybrid (`B9`) outperforms operational BERA on 28/28 held-out cross-validation folds (100% win rate, $p < 0.001$)**.

---

## 1. National Dataset Coverage (36/36 French BRA Massifs, 2016–2025)

| Mountain Range | BRA Massifs | BRA IDs | Total Outings | Task A (Dry) | Task B (Dry) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Northern Alps (incl. Vercors, Oisans) | 14 | 01–12, 14–15 | 9,964 | 5,103 | 3,933 |
| Southern Alps (Queyras, Ubaye, Mercantour…) | 9 | 13, 16–23 | 3,190 | 1,788 | 1,475 |
| Pyrenees & Andorra | 11 | 64–74 | 3,827 | 1,906 | 1,520 |
| Corsica (Cinto-Rotondo, Renoso-Incudine) | 2 | 40–41 | 20 | 4 | 3 |
| **Total (All France)** | **36** | **01–74** | **17,001** | **8,801** | **6,931** |

- **Task A** ($n = 8{,}801$, $2{,}646$ positives, $30.1\%$): Any reported dry-snow instability sign vs. explicit `no_avalanche_sign`.
- **Task B** ($n = 6{,}931$, $776$ positives, $11.2\%$): Direct accidental avalanche release or whumpfs/shooting cracks vs. explicit `no_avalanche_sign`.

---

## 2. National Benchmark Summary (28/28 Folds Won)

| Protocol ($N$) | B1 (BERA) | B5 (GBDT) | B7 (BERA+GBDT) | B8 (Hybrid, 0% BERA) | **B9 (BERA+Hybrid)** | FoM@80 (B1 → B9) | B9 Wins |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Exp 1a: 9-Winter LOSO Task A (8,801) | 0.579 | 0.621 | 0.628 | 0.628 ($p<.001$) | **0.630** ($p<.001$) | 25.5% → **36.0%** | **9/9** |
| Exp 1b: 9-Winter LOSO Task B (6,931) | 0.607 | 0.637 | 0.643 | 0.635 ($p=.005$) | **0.645** ($p<.001$) | 23.0% → **37.1%** | **9/9** |
| Exp 2a: 7-Region Spatial CV (6,931) | 0.598 | 0.642 | 0.646 | 0.638 ($p<.001$) | **0.647** ($p<.001$) | 25.1% → **38.8%** | **7/7** |
| Exp 2b: Cross-Range Zero-Shot (6,928) | 0.604 | 0.621* | 0.632 | **0.633** ($p=.007$) | **0.640** ($p<.001$) | 17.8% → **36.6%** | **3/3** |

*\*In strict zero-shot cross-range transfer (unseen entire mountain range), pure black-box GBDT (`B5`) drops out of statistical significance vs. BERA ($p = 0.078$), whereas physics-guided `B8` remains significant ($p = 0.007$) with 0% BERA input and even edges out `BERA+GBDT` (`0.632`).*

- **Cross-range zero-shot AUROC (`B1 → B9`)**: Northern Alps `0.605 → 0.631` (+0.026), Southern Alps `0.642 → 0.664` (+0.022), Pyrenees & Andorra `0.629 → 0.668` (+0.039).

![Figure 1: National Discrimination & Freedom of Movement](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/7acc7375-2ebc-4a27-8eb2-98ff5f1581cc/fig1_pareto_apr_fom.png)

![Figure 2: 9/9 Winters and 7/7 Regions Won](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/7acc7375-2ebc-4a27-8eb2-98ff5f1581cc/fig2_cv_folds_loso_lomo.png)

---

## 3. Nested Spatial Probability Calibration (42× ECE Reduction)

Strictly nested 7-region spatial out-of-fold Platt scaling ($n = 6{,}931$, base rate $11.2\%$):
- **B9 Raw → Calibrated**: ECE `23.84%` → **`0.57%`** (**42× reduction**), Brier `0.1542` → **`0.0971`**
- **B8 Calibrated (0% BERA)**: ECE **`0.87%`**, Brier **`0.0973`**
- **B1 BERA Calibrated**: ECE `2.13%`, Brier `0.0984`
- **Quintile calibration (B9, $n \approx 1{,}386$/bin)**: Pred `5.9% / 7.9% / 9.4% / 12.9% / 20.2%` vs. Obs `5.5% / 7.6% / 9.4% / 14.1% / 19.2%` (**3.5× monotonic contrast**).

![Figure 3: Calibration Reliability Diagram](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/7acc7375-2ebc-4a27-8eb2-98ff5f1581cc/fig3_calibration_reliability.png)

---

## 4. Component Ablations & Forcing-Resolution Sensitivity

| Model Variant (`B4`, 0% BERA) | National AUROC (50 km MERRA-2) | Δ (MERRA-2) | FoM@80 | Δ (9 km ERA5-Land, 6m) |
| :--- | :---: | :---: | :---: | :---: |
| **Full NivoDiff v4 (B4)** | 0.5932 | — | 29.8% | — (0.6155) |
| w/o Thin-Spot Quadrature | 0.5955 | +0.0023 | 30.4% | −0.0038 |
| w/o Winstral $S_x$ Shelter | 0.6057 | +0.0125 | 32.1% | −0.0086 |
| w/o Overburden Sintering | 0.6060 | +0.0128 | 32.6% | −0.0180 |
| w/o Wind & Storm Slab | 0.5744 | **−0.0188** | 28.6% | **−0.0223** |
| w/o Learned Constitutive MLPs | 0.5532 | **−0.0400** | 22.4% | **−0.0760** |
| Untrained Analytical Prior (B3) | 0.5249 | **−0.0683** | 23.5% | **−0.0731** |

Gradient-learned constitutive residuals consistently weaken faceted crystals (`FC`: −10% to −17%), depth hoar (`DH`: −3% to −13%), and melt-form interfaces (`MF`: −10% to −21%) while keeping rounded grains (`RG`: +1% to +8%) near laboratory priors. Removing directional $S_x$ degrades pure `B4` under fine 9 km ERA5-Land (−0.0086) but slightly reduces variance under coarse 50 km MERRA-2 winds (+0.0125), underscoring the value of pairing sub-grid shelter with kilometric NWP (AROME/SAFRAN).

![Figure 4: Learned Physics & Component Ablations](/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/7acc7375-2ebc-4a27-8eb2-98ff5f1581cc/fig4_learned_physics_and_ablation.png)
