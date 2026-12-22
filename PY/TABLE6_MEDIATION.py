"""
Table 6 - Mediation of the AOD-Ox association by UV
===================================================
Mediation models: UV = i1 + a*AOD + covariates,
                  Ox = i2 + b*UV + c'*AOD + covariates; indirect effect = a*b.
  M0 unadjusted | M1 T2m, RH, WS10, BLH | M2 M1 + total cloud cover
95% intervals: percentile bootstrap of months (10000 resamples).
Anomalies: October 2004-December 2025, climatology 2005-2025.

The script also computes the mediation checks of Table 7:
  item 2   detrending within the period
  item 6   exclusion of 2020-2021
  item 10  12-month moving-block bootstrap (M0 and M1)
  item 11  surface solar radiation in place of UV

Input : AOD (MODIS), UV (OMI, Giovanni), Ox (AirKorea), ERA5 monthly series
Output: RESULTS/TABS/Table6_mediation.csv, RESULTS/TABS/Table7_mediation_checks.csv
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import signal

import common as c

N_BOOT = 10000
SEED = 42
M1 = ["T2m_C", "RH_pct", "WS10_ms", "BLH_m"]
M2 = M1 + ["TCC_fraction"]


def coefficients(x, m, y, z):
    one = np.ones(len(x))
    a = np.linalg.lstsq(np.column_stack([x, z, one]), m, rcond=None)[0][0]
    b = np.linalg.lstsq(np.column_stack([m, x, z, one]), y, rcond=None)[0][0]
    return a, b


def mediation(d, covariates=(), mediator="UV", block=None):
    """Indirect effect of AOD on Ox. `block` selects a moving-block bootstrap."""
    x, m, y = d["AOD"].values, d[mediator].values, d["Ox"].values
    z = d[list(covariates)].values
    n = len(d)
    a, b = coefficients(x, m, y, z)
    p_a = sm.OLS(m, sm.add_constant(np.column_stack([x, z]))).fit().pvalues[1]
    p_b = sm.OLS(y, sm.add_constant(np.column_stack([m, x, z]))).fit().pvalues[1]

    rng = np.random.default_rng(SEED)
    boot = np.empty(N_BOOT)
    for k in range(N_BOOT):
        i = rng.integers(0, n, n) if block is None else c.block_index(n, 1, rng, block)[0]
        boot[k] = np.prod(coefficients(x[i], m[i], y[i], z[i]))
    low, high = c.ci95(boot)
    return dict(n=n, a=a, a_p=p_a, b=b, b_p=p_b, indirect=a * b, ci_low=low, ci_high=high,
                ci_excludes_zero=not low <= 0 <= high)


def load_anomalies():
    df = pd.concat([c.load_series(c.AOD_CSV, "AOD"), c.load_uv().rename("UV"),
                    c.load_o3_ox()["Ox"], c.load_era5()[M2 + ["SSRD_Wm2"]]],
                   axis=1, sort=True).loc[c.UV_START:c.END]
    anom = df.apply(c.anomaly, start="2005-01-01", end="2025-12-31")
    return anom[anom.index < c.BREAKPOINT].dropna(), anom[anom.index >= c.BREAKPOINT].dropna()


def main():
    pre, post = load_anomalies()
    detrended = post.apply(lambda s: pd.Series(signal.detrend(s.values), index=s.index))
    no_covid = post[~post.index.year.isin([2020, 2021])]

    table6 = pd.DataFrame([
        dict(period="pre", model="M0", **mediation(pre)),
        dict(period="post", model="M0", **mediation(post)),
        dict(period="post", model="M1", **mediation(post, M1)),
        dict(period="post", model="M2", **mediation(post, M2)),
    ])
    checks = pd.DataFrame([
        dict(item=2, check="Detrended within period, M0", **mediation(detrended)),
        dict(item=6, check="Excluding 2020-2021, M0", **mediation(no_covid)),
        dict(item=10, check="12-month moving-block bootstrap, M0", **mediation(post, block=12)),
        dict(item=10, check="12-month moving-block bootstrap, M1",
             **mediation(post, M1, block=12)),
        dict(item=11, check="AOD-SSRD-Ox pathway, M0", **mediation(post, mediator="SSRD_Wm2")),
    ])
    print("Indirect effects in ppb Ox per unit AOD")
    for table, name in ((table6, "Table6_mediation.csv"), (checks, "Table7_mediation_checks.csv")):
        print(table.to_string(index=False, float_format="%.4f"))
        c.save_table(table, name)


if __name__ == "__main__":
    main()
