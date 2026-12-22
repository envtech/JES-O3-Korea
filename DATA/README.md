# Data description

All files are monthly unless noted. Mixing ratios of gases are in ppm; the scripts convert
them to ppb.

## AIRKOREA – surface observations

Source: AirKorea, Korea Environment Corporation (https://www.airkorea.or.kr).

| File | Content |
|---|---|
| `{year}_month_mean.csv` | Province means, 2001–2025. `SIDO` (province, Korean name), `MONTH`, `SO2`, `CO`, `O3`, `NO2` (ppm), `PM10`, `PM25` (µg m⁻³; PM2.5 from 2015) |
| `national_monthly_stats_{species}.csv` | Mean and standard deviation across provinces, and number of provinces |
| `national_o3_ox_timeseries.csv` | National O₃ and Ox (ppm). Ox = O₃ + NO₂ was computed for each province before averaging |

Sejong has data from January 2016 (120 months); the other 16 provinces have 300 months.
English province names are listed in `PY/common.py`.

## AIRKOREA_STATION_MONTHLY – station monthly means

`{year}_station_month.csv`, 2001–2025, 699 station codes. Used for Fig. 7 and Tables 4, 7 and S4.

| Column | Content |
|---|---|
| `측정소코드` | AirKorea station code |
| `MONTH`, `SIDO` | Month and province (Korean name) |
| `O3`, `NO2` (ppm), `PM10` (µg m⁻³) | Monthly mean of the valid hourly values |
| `n_O3`, `n_NO2`, `n_PM10` | Number of valid hourly records |
| `hours` | Hours in the month |
| `NET` | Network type, where the hourly files give it (from 2019) |

These means include the hour-24 records. The yearly province files above do not, so the two
sets differ slightly. The post-breakpoint O₃ slope of the low-NO₂ group is sensitive to such
differences: +0.42 ppb yr⁻¹ from the station files (Table 4) and +0.36 ppb yr⁻¹ from the
yearly province files.

Values are supplied as used in the article, without removal of outliers. Known cases:

- station 735141, March 2005: O₃ of 1.75 ppm from five valid hours;
- station 422154, April 2004: NO₂ of 1.12 ppm (also present in the province and national series);
- 141 station-months in 2020–2025 at four stations: more valid records than hours in the month.

## MODIS – aerosol optical depth

`aod_box_avg_timeseries.csv`: area-mean 550-nm AOD (`AOD`, dimensionless) from the Terra
MODIS monthly 1° product MOD08_M3, NASA LAADS DAAC.

## OMI – erythemal UV

`g4.areaAvgTimeSeries.OMUVBd_003_ErythemalDoseRate...csv`: **daily** area-mean erythemal dose
rate at local noon (mW m⁻²) from OMUVBd v003, downloaded from NASA Giovanni. Months with less
than 40% valid days are treated as missing.

## ERA5 – meteorology

Source: ERA5 monthly averaged data on single levels, Copernicus Climate Data Store.

`ERA5_Korea_monthly_2004_2025.csv` (October 2004–December 2025):

| Column | Variable |
|---|---|
| `T2m_C`, `Td2m_C` | 2-m temperature and dew point (°C) |
| `RH_pct` | Relative humidity (%) from monthly `T2m_C` and `Td2m_C` (Bolton, 1980) |
| `U10_ms`, `V10_ms`, `WS10_ms` | 10-m wind components and the magnitude of the monthly mean wind vector (m s⁻¹) |
| `BLH_m` | Boundary-layer height (m) |
| `TCC_fraction` | Total cloud cover (0–1) |
| `SSRD_Wm2` | Surface solar radiation downwards (W m⁻²) |
| `TP_mm_day`, `TP_mm_month` | Precipitation |
| `MSLP_hPa` | Mean sea-level pressure (hPa) |

`merged_monthly_analysis.csv` joins the AirKorea, MODIS, OMI and ERA5 series for October
2004–December 2025. Columns ending in `_anom` are anomalies from the 2005–2022 climatology.

Contains modified Copernicus Climate Change Service information. Neither the European
Commission nor ECMWF is responsible for any use of this information.

## Averaging domain

The study domain is **125–130°E, 33–38.5°N** (`DOMAIN_LON` and `DOMAIN_LAT` in `PY/common.py`).
The supplied series average the following cells and points of that domain:

| Series | Resolution | Latitudes averaged |
|---|---|---|
| MODIS AOD, OMI UV | 1° cells | Cells lying entirely within the domain: centres 33.5–37.5°N, covering 33–38°N |
| ERA5 | 0.25° points | 33.0–38.0°N; the points at 38.25 and 38.5°N are not included |

## XAI – archived machine-learning output

Output of the model run used for Fig. 9 and Table S9a. `RMSE_skill` is 1 minus the ratio of the
mean squared errors of the model and of the training-period mean.

| File | Content |
|---|---|
| `UV_model_performance.csv` | Scores of the XGBoost models of UV for five expanding-window folds and pooled |
| `UV_MetPlusAOD_oof_shap_importance.csv` | Mean absolute and mean signed out-of-fold SHAP values |

## MAP

| File | Content |
|---|---|
| `airkorea_stations_geocoded.csv` | 532 stations with province (`SIDO`), name, address, operator, start year and coordinates. Coordinates are mostly district-level (229 distinct positions) |
| `SGG_korea_simplified.gpkg` | District boundaries simplified to about 150 m for plotting (EPSG:4326) |
