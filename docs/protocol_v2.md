# Research protocol, version 2 (frozen before any run)

Study: Machine-learning versus classical interpolation of digital terrain models from sparse survey points, at two data resolutions.
Author: Sundoss AlMahadeen. Target journal: Computers & Geosciences (fallback, submitted only after a decision: Mathematical Geosciences).
Status: approved by the author on 18 December 2026 and frozen. Nothing below has been run on the new data. Any later change is logged as a numbered amendment with its reason.

## 1. Research questions and hypotheses

RQ1 (primary, unchanged from version 1). For DTM generation from sparse survey points without auxiliary covariates, do tree-ensemble and other machine-learning interpolators reach lower vertical error than well-configured classical interpolators?
- H1-0: the median ratio RMSE_ML / RMSE_ref equals 1 for the best ML method.
- H1-1: it differs from 1 (two-sided).

RQ2 (new). Does the answer to RQ1 depend on data resolution (coarse 3 arc-second DEM vs 1 m lidar DTM at survey-realistic spacing) and on terrain type?
- Tested as the interaction method x resolution and method x terrain class in the mixed model of Section 7.

RQ3 (secondary). Which parts of the RFSI feature set carry its accuracy once direction is encoded?

## 2. Data

### 2.1 Fine resolution (main)
Public lidar bare-earth DTMs at 1 m or finer:
- USGS 3DEP 1 m DEM (public domain), four terrain classes: flat (agricultural plain), rolling (glacial or loess hills), mountainous (dissected relief), urban (built area, bare-earth product).
- swissALTI3D (swisstopo, open data, 0.5 m, resampled to 1 m by block mean): alpine.
- AHN (Netherlands, open data, 0.5 m DTM, resampled to 1 m by block mean): very flat lowland.

Tile selection rule, fixed before any interpolation run: for each of the 6 regions, take one source tile whose bare-earth DTM has no voids in the chosen windows and whose terrain matches the class by mean slope and relief (thresholds recorded with the tile list). From each region cut 4 non-overlapping 500 m x 500 m windows (250 000 nodes): 1 development window (tuning only) and 3 test windows. Tile IDs, acquisition project, vintage, horizontal and vertical datum, and stated vertical accuracy are recorded in data/tiles.csv with SHA-256 of every downloaded file. Windows with any void cell are replaced by the next window in a fixed raster order.

### 2.2 Coarse resolution (kept from version 1)
The Jacksboro 3 arc-second surface (matplotlib sample data, SHA-256 d493f50a...) with its 12 tiles (3 development, 9 test), described with its undocumented provenance stated plainly.

## 3. Sampling designs (both resolutions)
Points are drawn at continuous coordinates, not at grid nodes; the height at a sample point is bilinearly interpolated from the reference DTM. Validation nodes are grid nodes that are at least one grid spacing from every sample point.
- random: uniform over the window.
- grid: square lattice, random origin, orientation drawn uniformly from 0-90 degrees; exactly n points after clipping (spacing solved for n).
- profile: 6 parallel lines, orientation drawn uniformly from 0-180 degrees, points equally spaced along lines with small along-line jitter; exactly n points, no off-line fill.
- feature-weighted: probability proportional to 1 + |profile curvature| (computed from the reference DTM smoothed at 5 m for fine data, at one cell for coarse data), mimicking detail survey that concentrates on breaks of slope. Its use of the reference surface is stated as a limitation.

Densities:
- fine: n in {100, 400, 1600} per 500 m window (mean spacing about 50, 25 and 12.5 m).
- coarse: n in {50, 100, 200, 400} per tile, as in version 1.
Seeds: 3 per combination (fine), 5 (coarse).

Runs: fine 6 regions x 3 test windows x 4 designs x 3 densities x 3 seeds = 648; coarse 9 x 4 x 4 x 5 = 720.

## 4. Methods (all fitted only on the sample points of the run)
Classical: NN; IDW; TIN (linear on Delaunay); natural neighbour; TPS (thin-plate RBF, smoothing tuned); regularized spline with tension (Mitasova and Mitas, 1993); ordinary kriging and universal kriging (linear drift inside the kriging system), each with variogram family chosen from {spherical, exponential, Gaussian, Matern} and geometric anisotropy, fitted by weighted least squares.
Machine learning: Gaussian-process regression (Matern kernel with ARD and noise term, hyperparameters by marginal likelihood); random forest on coordinates (RF-XY); RFSI on local features; LightGBM on the same features; RFSI with residual kriging (RFSI-RK) using out-of-bag residuals (fixes the in-bag residual error of version 1).
RFSI features: coordinates; heights, distances, and dx, dy offsets of the k nearest points; IDW estimate; local plane value, residual SD and gradient.

## 5. Tuning (development windows/tiles only)
Each method family gets the same budget: 20 configurations drawn by random search from pre-declared ranges (Appendix A of this file), evaluated by mean RMSE_z over the development runs. Boundary rule: if a selected value lies on the edge of its range, the range is extended once in that direction and the search repeated; this is logged. Under noise (Section 6), smoothing and nugget parameters are re-tuned at each noise level.

Reference method: the classical method with the lowest development RMSE_z, fixed before any test run.

## 6. Observation error
Added to sample heights only; validation heights stay noise-free.
- fine: Gaussian sigma in {0, 0.02, 0.05, 0.10} m (GNSS-RTK to rough detail survey), plus a blunder scenario (1% of points offset by 1 m).
- coarse: sigma in {0, 2, 5, 10, 20} m, as in version 1.
Run at the middle density, random and feature-weighted designs, 3 seeds.

## 7. Outcomes and statistics
Primary outcome: RMSE_z over interior validation nodes (inside the convex hull of the sample, excluding a one-spacing buffer). Secondary: RMSE_z over all nodes, MAE, P95 of absolute error, mean error, fit and predict time.

Primary analysis: linear mixed model of log RMSE_z with fixed effects method, design, density, resolution (and their pre-declared two-way interactions with method), and random intercepts for window nested in region. Effects are reported as ratios to the reference method with 95% CIs. A cluster bootstrap that resamples windows (2 000 resamples) gives a model-free check of the same ratios.
Secondary: paired Wilcoxon signed-rank on window-level means (not run-level), Holm-corrected; matched-pairs rank-biserial correlation as effect size; win rate.
RQ2: test of the method x resolution and method x terrain-class interactions in the mixed model (likelihood-ratio test).
RQ3: RFSI ablation at the middle density on fine data: drop-one-group and add-one-group from the original RFSI set (coordinates + heights + distances), 3 seeds.
No run-level p-values appear in the abstract.

## 8. Failure criteria and reporting
Any method that fails to give finite predictions at all validation nodes in a run is recorded as failed for that run and reported; no run is dropped silently. All results are reported whatever their direction.

## 9. Compute
Planned on a Hugging Face sandbox (CPU, 8 vCPU) with downloads from the official 3DEP, swisstopo and PDOK services. Estimate before the first run, confirmed with the author.

## Appendix A. Search ranges (to be completed and frozen at approval)
IDW: power 1-4, k 4-32. TPS: smoothing 0-10 x data variance (log). RST: tension 1-100, smoothing 0-1. Kriging: family, range, nugget ratio 0-0.5, anisotropy angle 0-180, ratio 1-4. GP: initial length scales from data extent. RF: n_estimators 200-1000, max_features 0.2-1.0, min_samples_leaf 1-10, k 4-32. LightGBM: learning rate 0.005-0.1 (log), num_leaves 8-64, n_estimators 200-2000 with early stopping on an inner split, min_child_samples 5-50, k 4-32.

## Amendments

A1 (18 December 2026, before any interpolation run). The window rule of Section 2.1 was applied unchanged, but two source blocks gave fewer than four qualifying windows: the 3 x 3 km swissALTI3D block (3 windows) and single AHN sheets (0-3 windows, because AHN marks water and ditches as voids). The blocks were enlarged with adjacent tiles in a fixed order and the same rule re-applied: swissALTI3D 4 x 4 km (E 2644-2647, N 1162-1165, 2025 release); AHN sheets 20GN1, 20GN2, 20GZ1, 20GZ2. Class slope ranges used (mean slope, degrees): flat 0-2, rolling 2-8, mountainous >=15, urban any, alpine >=20, lowland 0-1. Result: 24 windows (6 regions x 4; 6 development, 18 test), listed with source URLs, coordinates and SHA-256 in data/fine/tiles.json.

A2 (20 December 2026, after the first complete set of test results). An implementation error was found in the thin-plate spline: its smoothing parameter was multiplied by the variance of the sample heights, so the same nominal value meant very different smoothing on flat and steep windows, and any non-zero value over-smoothed steep terrain. The smoothing is now added to the kernel diagonal on unit-scaled coordinates, independent of the heights, with search range 0 or 1e-8 to 1 (log scale). Because this changes a method after test results were seen, the following are reported as post-hoc and labelled as such: (i) the thin-plate spline re-tuned with the corrected smoothing; (ii) a thin-plate spline with smoothing chosen per sample by generalised cross-validation (TPS-GCV), which needs no development data; (iii) RFSI and LightGBM trained to predict the residual from the local IDW estimate (RFSI-res, LGBM-res), tuned with the same 20-configuration budget. All four are run on every test run and noise level of the original design, with the same samples and validation nodes; all other methods keep their original results. The reference method is re-selected by the rule of Section 5. The statistical analysis is corrected so that the mixed model has random intercepts for regions and for windows within regions, and the interaction tests are additionally made at window level.

A3 (20 December 2026, after the A2 results). Two additions test whether the comparison depends on how the classical baselines were set up. (i) Kriging with every covariance parameter estimated for the run itself: ordinary kriging by maximum likelihood (OK-ML) and universal kriging with linear drift by restricted maximum likelihood (UK-REML). Range, nugget share, anisotropy angle and anisotropy ratio (1 to 8) are estimated per run; the variogram family (exponential or Matern 3/2) is chosen per run by the likelihood; the sill is profiled out. Estimation uses at most 800 points (a random subset when the sample is larger); prediction uses every sample point and treats the nugget as measurement error. Neither method has a tuned hyperparameter. (ii) Density-specific tuning: every configuration already evaluated in the development search (both rounds; for TPS, RFSI-res and LGBM-res the A2 search) is scored separately at each sample density, the configuration with the lowest development mean RMSE at that density is kept, and every tuned method is rerun on the test runs with the hyperparameters chosen for that density. No new configuration is drawn, so the search budget is unchanged. Both are post-hoc and reported as sensitivity analyses; the primary analysis and the reference method are unchanged.

A4 (20 December 2026, after the A3 results). Two further post-hoc analyses test whether the deficit of the tree learners depends on how they were configured. (i) Per-sample tuning: for each test sample, RFSI-res and LGBM-res choose among the six configurations with the lowest development RMSE in their A2 search by four-fold spatial cross-validation on the sample itself (folds are k-means blocks of the sample coordinates), and the chosen configuration is refitted on all points (RFSI-res-CV, LGBM-res-CV). (ii) Learners that correct a thin-plate spline: RFSI and LightGBM predict the residual from a TPS-GCV surface, cross-fitted on the sample with five folds so that the training residuals are out-of-fold (RFSI-tps, LGBM-tps), and a forest receives the TPS-GCV prediction as an extra feature with height as target (RFSI-stack). These use the hyperparameters selected for RFSI-res and LGBM-res. All are run on every test run of the main design with the same samples and validation nodes; the reference methods are unchanged.
