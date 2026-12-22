# Data and code for "Reassessing the Ozone Paradox in South Korea"

Processed data and Python scripts for the main figures and tables of

> Lee, K.-H., Shin, S.-K. *Reassessing the Ozone Paradox in South Korea: Observational
> Evidence Consistent with Weakened NO Titration and Meteorological Confounding of
> Aerosol–UV Effects.* Submitted to Journal of Environmental Sciences.

The study compares two explanations for the rise in surface O₃ in South Korea while
particulate pollution declined: weaker titration of O₃ by NO, and an aerosol–UV pathway.
It uses monthly AirKorea, MODIS, OMI and ERA5 data for 2001–2025.

## Quick start

Python 3.12 or later is required (by XGBoost 3.4.1).

```bash
pip install -r requirements.txt
python run_all.py                  # everything, about 25 minutes
python run_all.py TABLE5           # Table 5 only
python run_all.py FIG02 FIG03      # Figs. 2 and 3
```

`TABLE_S4` takes most of the time; all other scripts together need about 8 minutes. Results
are written to `RESULTS/FIGS` (PNG, 600 dpi) and `RESULTS/TABS` (CSV). Each script can also be
run on its own, for example `python PY/TABLE5_TREND_PARTITION.py`.

## Contents

```
PY/          analysis scripts, named after the figure or table they produce
  common.py    shared paths, settings and methods
  stations.py  station monthly data and fixed-station subsets
DATA/        processed input data (see DATA/README.md for sources and variables)
RESULTS/     figures and tables produced by the scripts
run_all.py   runs the scripts in order
```

| Result | Script | Output |
|---|---|---|
| Fig. 1 | `FIG01_STUDY_AREA.py` | `Fig1.png` |
| Fig. 2 | `FIG02_PROVINCE_TRENDS.py`, then `FIG02_O3_TRENDS.py` | `sido_o3_trend_ci.csv`, `Fig2.png` |
| Fig. 3 | `FIG03_RELATIVE_CHANGE.py` | `Fig3.png` |
| Fig. 4 | `FIG04_O3_STL.py` | `Fig4.png` |
| Fig. 5 | `FIG05_ANOMALY_SCATTER.py` | `Fig5.png` |
| Fig. 6 | `FIG06_O3_OX_TRENDS.py` | `Fig6.png` |
| Fig. 7 | `FIG07_NO2_GROUPS.py` | `Fig7.png` |
| Fig. 8 | `FIG08_MEDIATION.py` | `Fig8.png`, `Fig8_mediation_values.csv` |
| Fig. 9 | `FIG09_XGBOOST_SHAP.py` | `Fig9.png` ¹ |
| Table 2 | `TABLE2_TRENDS.py` | `Table2.csv` |
| Table 3 | `TABLE3_CORRELATIONS.py` | `Table3_*.csv` |
| Table 4 | `TABLE4_NO2_GROUPS.py` | `Table4_regional_stratification.csv` |
| Table 5 | `TABLE5_TREND_PARTITION.py` | `Table5a_trend_partition.csv`, `Table5b_meteorological_normalization.csv` |
| Table 6; Table 7, items 2, 6, 10, 11 | `TABLE6_MEDIATION.py` | `Table6_mediation.csv`, `Table7_mediation_checks.csv` |
| Table 7, items 12, 13; data of Fig. S1 | `TABLE7_FIXED_STATIONS.py` | `Table7_fixed_station_*.csv`, `FigS1_*.csv` |
| Table S4 | `TABLE_S4_NO2_CLASSIFICATIONS.py` | `TableS4_*.csv` |
| Table S9 (a, c); models of Fig. 9 | `TABLE_S9_UV_PREDICTION.py` | `TableS9_*.csv` ¹ |
| Text S1, Table S10 | `TABLE_S10_REGIMES.py` | `TableS10_*.csv` |

`PREP_STATION_MONTHLY.py` builds the station monthly files from the AirKorea hourly records.
Its output is included, so it is not needed to reproduce the results.

¹ Fig. 9 and Table S9a use the archived run in `DATA/XAI` (pooled R² of 0.427 without and 0.429
with AOD). `TABLE_S9_UV_PREDICTION.py` trains the same models again. Subsampling in XGBoost
depends on its version and the platform, so the scores of a new run differ slightly: XGBoost
3.4.1 on Linux gives 0.432 and 0.437, the run used for the uncertainty analysis in Table S9c.

## Scope of this version

Version 1.0.0 covers Figs. 1–9, Tables 2–6, items 2, 6 and 10–13 of Table 7, Tables S4, S9 (a, c)
and S10, and the data of Fig. S1. Scripts for the other supplementary items (Tables S2, S3,
S5–S8, S9 (b, d), S11 and S13, Fig. S2 and the plot of Fig. S1) and for the remaining items of
Table 7 will be added in later versions.

## Methods in brief

- **Breakpoint.** April 2015 (Pettitt test on PM₁₀) separates the "pre" and "post" periods.
- **Trends.** Sen's slopes of monthly anomalies, with p-values from the Yue–Wang modified
  Mann–Kendall test.
- **Uncertainty of trends.** 95% confidence intervals from a 12-month moving-block bootstrap.
  For STL long-term components, the remainder is resampled and the decomposition repeated.
- **Trend partition (Table 5a).** ΔO₃ = ΔOx − ΔNO₂, where Ox = O₃ + NO₂.
- **Meteorological normalization (Table 5b).** O₃ and Ox anomalies after removal of their
  linear regression on eight ERA5 variables.
- **Mediation (Table 6, Fig. 8).** AOD → UV → Ox, without and with ERA5 covariates; 10,000
  bootstrap resamples.

All random seeds are fixed at the top of the scripts. Mixing ratios are reported in ppb and
trends per year.

## License and citation

Code: MIT License (`LICENSE`). The data in `DATA/` are derived from public sources and remain
subject to the terms of their providers (`DATA/README.md`). Please cite the article and this
repository (`CITATION.cff`).
