"""
Table 5 - O3 trend partition and meteorologically normalized trends
===================================================================
(a) Trend partition, 2001-2025
    From Ox = O3 + NO2, the long-term O3 trend is written as
        dO3 = dOx - dNO2,
    where d denotes Sen's slope of the STL long-term component (robust,
    12-month period). dOx represents the change in total oxidant (production,
    transport, deposition and background) and -dNO2 the repartitioning between
    O3 and NO2 associated with NO titration. Robust STL is nonlinear, so the
    two terms do not add up exactly to dO3.
    95% CIs: the STL remainder is resampled in 12-month blocks and the
    decomposition is repeated (1000 resamples).

(b) Meteorological normalization, October 2004-2025
    Monthly O3 and Ox anomalies are regressed on the anomalies of eight ERA5
    variables over the whole period. The normalized series is the anomaly minus
    the fitted meteorological part. Slopes are Sen's slopes of the original and
    the normalized series.
    95% CIs: 12-month moving-block bootstrap of the residuals about the Sen fit
    (5000 resamples).
    Anomalies in merged_monthly_analysis.csv use a 2005-2022 climatology.

Input : DATA/AIRKOREA/national_o3_ox_timeseries.csv
        DATA/ERA5/merged_monthly_analysis.csv
Output: RESULTS/TABS/Table5a_trend_partition.csv
        RESULTS/TABS/Table5b_meteorological_normalization.csv
"""
import numpy as np
import pandas as pd

import common as c

SEED = 20261218
N_BOOT_STL = 1000
N_BOOT_SEN = 5000
ERA5_VARIABLES = ["T2m_C", "RH_pct", "WS10_ms", "BLH_m", "TCC_fraction", "SSRD_Wm2",
                  "TP_mm_month", "MSLP_hPa"]


def published_stream():
    """Random generator in the state used for the published Table 5.

    The published intervals of Tables 2 and 5 were drawn from one generator,
    Table 2 first. The Table 2 draws are repeated here so that this script gives
    the published intervals on its own. A fresh generator changes the limits by
    about 0.01 ppb/yr."""
    rng = np.random.default_rng(SEED)
    n_post = 129                                    # April 2015-December 2025
    for n_pre in (171, 171, 126, 171, 171, 171):    # PM10, AOD, UV, O3, NO2, Ox
        for n in (n_pre, n_post):
            c.block_index(n, N_BOOT_SEN, rng)
    return rng


def trend_partition(rng):
    national = c.load_o3_ox()
    series = {"dO3": (national["O3"], 1), "dOx": (national["Ox"], 1),
              "-dNO2": (national["Ox"] - national["O3"], -1)}
    rows = []
    for term, (s, sign) in series.items():
        _, slopes = c.stl_slopes(s, rng, N_BOOT_STL)
        for period, values in slopes.items():
            b, (low, high) = sign * values[0], sorted(sign * x for x in values[1:])
            rows.append(dict(term=term, period=period, slope=b, ci_low=low, ci_high=high))
    return pd.DataFrame(rows)


def meteorological_normalization(rng):
    df = pd.read_csv(c.MERGED_CSV, parse_dates=["date"], encoding="utf-8-sig").set_index("date")
    met = df[[f"{v}_anom" for v in ERA5_VARIABLES]].values
    X = np.column_stack([np.ones(len(df)), met])
    rows = []
    for v in ("O3", "Ox"):
        y = df[f"{v}_anom"].values * 1000.0                         # ppm -> ppb
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        r2 = 1 - np.sum((y - X @ beta) ** 2) / np.sum((y - y.mean()) ** 2)
        for kind, values in (("original", y), ("normalized", y - met @ beta[1:])):
            for period, m in (("pre", df.index < c.BREAKPOINT),
                              ("post", df.index >= c.BREAKPOINT)):
                b, boot = c.bootstrap_sen(c.decimal_year(df.index[m]), values[m], rng, N_BOOT_SEN)
                low, high = c.ci95(boot)
                rows.append(dict(variable=v, series=kind, period=period, n=int(m.sum()),
                                 slope=b, ci_low=low, ci_high=high,
                                 R2_ERA5_regression=r2))
    return pd.DataFrame(rows)


def main():
    rng = published_stream()
    part = trend_partition(rng)
    norm = meteorological_normalization(rng)
    for title, table, name in (
            ("(a) Trend partition (ppb/yr)", part, "Table5a_trend_partition.csv"),
            ("(b) Meteorological normalization (ppb/yr)", norm,
             "Table5b_meteorological_normalization.csv")):
        print(f"\n{title}")
        print(table.to_string(index=False, float_format="%+.4f"))
        c.save_table(table.assign(unit="ppb yr-1"), name)


if __name__ == "__main__":
    main()
