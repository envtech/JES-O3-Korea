"""
Table 2 - Long-term trends before and after April 2015
======================================================
Sen's slopes of monthly anomalies (own-record climatology) with
  * p-values from the Yue-Wang modified Mann-Kendall test,
  * 95% CIs from a 12-month moving-block bootstrap of the residuals about the
    Sen fit (5000 resamples),
  * the post-minus-pre difference with its 95% CI and two-sided bootstrap
    p-value (smallest reportable value 1/5000).
Records: 2001-2025, except UV (October 2004-2025).
NO2 is derived as Ox - O3, which equals the national mean NO2.

Input : national PM10, O3 and Ox (AirKorea), AOD (MODIS), UV (OMI, Giovanni)
Output: RESULTS/TABS/Table2.csv
"""
import numpy as np
import pandas as pd
import pymannkendall as mk

import common as c

SEED_SLOPE = 20261218
SEED_DIFFERENCE = 20261214
N_BOOT = 5000


def table2_series():
    """Variables in table order. The order also fixes the random stream."""
    ox = c.load_o3_ox()
    period = slice(c.AIRKOREA_START, c.END)
    return {
        "PM10": ("ug m-3 yr-1", c.load_series(c.PM10_CSV).loc[period]),
        "AOD": ("yr-1", c.load_series(c.AOD_CSV, "AOD").loc[period]),
        "UV": ("mW m-2 yr-1", c.load_uv().loc[c.UV_START:c.END]),
        "O3": ("ppb yr-1", ox["O3"]),
        "NO2": ("ppb yr-1", ox["Ox"] - ox["O3"]),
        "Ox": ("ppb yr-1", ox["Ox"]),
    }


def main():
    rng_slope = np.random.default_rng(SEED_SLOPE)
    rng_diff = np.random.default_rng(SEED_DIFFERENCE)
    rows = []
    for name, (unit, series) in table2_series().items():
        a = c.anomaly(series.dropna())
        row, slope, boot = dict(variable=name, unit=unit), {}, {}
        for period, part in (("pre", a[a.index < c.BREAKPOINT]),
                             ("post", a[a.index >= c.BREAKPOINT])):
            t, y = c.decimal_year(part.index), part.values
            slope[period], b = c.bootstrap_sen(t, y, rng_slope, N_BOOT)
            low, high = c.ci95(b)
            row.update({f"{period}_slope": slope[period], f"{period}_ci_low": low,
                        f"{period}_ci_high": high,
                        f"{period}_p": mk.yue_wang_modification_test(y).p,
                        f"{period}_n": len(y)})
            _, boot[period] = c.bootstrap_sen(t, y, rng_diff, N_BOOT)
        diff = boot["post"] - boot["pre"]
        observed = slope["post"] - slope["pre"]
        p = np.mean(np.abs(diff - diff.mean()) >= abs(observed))
        low, high = c.ci95(diff)
        row.update(difference=observed, difference_ci_low=low, difference_ci_high=high,
                   difference_p=max(p, 1 / N_BOOT))
        rows.append(row)
    table = pd.DataFrame(rows)
    print(table.set_index("variable").drop(columns="unit").T.to_string(float_format="%.4g"))
    c.save_table(table, "Table2.csv")


if __name__ == "__main__":
    main()
