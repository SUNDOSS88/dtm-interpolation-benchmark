# DTM interpolation benchmark: machine-learning and classical interpolators on lidar terrain

Code, terrain windows and results for the article

> AlMahadeen, S. Do machine-learning interpolators improve digital terrain models built from sparse survey points? An open benchmark on lidar terrain in six landscapes. Submitted to *Computers & Geosciences*.

Sixteen interpolators (nearest neighbour, IDW, TIN, natural neighbour, thin-plate spline with tuned and GCV smoothing, regularised spline with tension, ordinary and universal kriging, Gaussian process, coordinate random forest, RFSI, LightGBM, RFSI with residual kriging, and residual-target RFSI and LightGBM) are compared on 500 m x 500 m windows cut from public 1 m lidar DTMs in six landscapes, and on a coarse 3 arc-second surface. Sensitivity analyses add kriging with per-run maximum-likelihood and REML covariance estimation and density-specific tuning.

## Contents

| Path | Content |
|---|---|
| `src/v2/` | interpolators, sampling designs, surfaces, tuning search spaces, run scoring |
| `src/data.py` | loader for the coarse surface (`jacksboro_fault_dem.npz`, shipped with matplotlib) |
| `scripts/data_prep/` | download and window extraction from USGS 3DEP, swissALTI3D and AHN |
| `scripts/run_v2.py` | main experiment: tuning, test runs, observation error, ablation |
| `scripts/run_v2_a2.py`, `scripts/run_v2_a3.py` | protocol amendments A2 and A3 |
| `scripts/stats_v2.py`, `scripts/figures_v2.py` | statistics, figures and LaTeX tables |
| `scripts/build_latex.py` | builds the manuscript PDF from `manuscript/latex/` |
| `config/experiment_v2.yaml` | designs, densities, seeds, noise levels |
| `docs/protocol_v2.md` | study protocol with its three amendments |
| `data/fine/` | the 24 extracted terrain windows and `tiles.json` (source URL, coordinates, SHA-256 of every window) |
| `results/v2/` | tuning logs, selected hyperparameters and run-level results (one row per method and run) |
| `results/v2/stats/` | window-level ratios, bootstrap intervals, tests |
| `results/figures_v2/` | figures as PDF, SVG, TIFF and PNG |
| `manuscript/latex/` | manuscript source, bibliography and generated tables |
| `tests/` | unit tests |

## Install

Python 3.12.

```bash
pip install -r requirements_v2.txt
pytest -q tests/test_v2.py
```

## Reproduce

The terrain windows are included, so no download is needed. To rebuild them from the source products, run the scripts in `scripts/data_prep/`.

```bash
# experiments (each stage resumes where it stopped)
python scripts/run_v2.py    --scale fine   --stage all --workers 8
python scripts/run_v2.py    --scale coarse --stage all --workers 8
python scripts/run_v2_a2.py --scale fine   --stage all --workers 8
python scripts/run_v2_a2.py --scale coarse --stage all --workers 8
python scripts/run_v2_a3.py --scale fine   --stage all --workers 8
python scripts/run_v2_a3.py --scale coarse --stage all --workers 8

# statistics, figures, tables, manuscript
python scripts/stats_v2.py
python scripts/figures_v2.py
python scripts/build_latex.py
```

`--smoke` runs a reduced version of any stage. On an 8-vCPU machine the full set of runs takes several hours; the fine-scale Gaussian process at 1600 points dominates.

## Data sources and licences

The code is released under the MIT licence (`LICENSE`). The terrain windows are excerpts of USGS 3DEP 1 m DEMs (public domain), swissALTI3D (Federal Office of Topography swisstopo, open data) and AHN (Actueel Hoogtebestand Nederland, open data), and remain under the terms of those sources.

## Citation

See `CITATION.cff`.
