"""
Provincial O3 trends with 95% confidence intervals (input of Fig. 2a)
=====================================================================
Method
  1. Monthly O3 of each province minus its calendar-month climatology.
  2. Sen's slope and p-value from the Yue-Wang modified Mann-Kendall test.
  3. 95% CI from a 12-month moving-block bootstrap of the residuals about the
     Sen fit (5000 resamples).

Input : DATA/AIRKOREA/{year}_month_mean.csv
Output: RESULTS/TABS/sido_o3_trend_ci.csv  (run before FIG02_O3_TRENDS.py)
Run time: about 2-3 minutes.
"""
import numpy as np
import pandas as pd
import pymannkendall as mk

import common as c

SEED = 20261218


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    # Provinces are processed in the sorted order of their Korean names; this
    # order fixes the random stream and therefore the published intervals.
    for sido, g in c.load_provinces().groupby("SIDO"):
        s = g.set_index("MONTH")["O3"].sort_index() * 1000.0        # ppm -> ppb
        a = c.anomaly(s).dropna()
        test = mk.yue_wang_modification_test(a.values)
        _, boot = c.bootstrap_sen(c.decimal_year(a.index), a.values, rng)
        low, high = c.ci95(boot)
        rows.append(dict(province=c.PROVINCES[sido], SIDO=sido, slope_ppb_yr=test.slope * 12,
                         ci_low_ppb_yr=low, ci_high_ppb_yr=high, p_value=test.p,
                         n_months=len(a)))
        print(f"  {c.PROVINCES[sido]:10s} {test.slope * 12:+.3f} [{low:+.3f}, {high:+.3f}] "
              f"ppb/yr  p = {test.p:.2g}  n = {len(a)}")
    c.save_table(pd.DataFrame(rows).sort_values("slope_ppb_yr", ascending=False),
                 "sido_o3_trend_ci.csv")


if __name__ == "__main__":
    main()
