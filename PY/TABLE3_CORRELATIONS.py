"""
Table 3 - Anomaly correlations and regression before and after April 2015
=========================================================================
1. Pearson correlations of the six pairs among PM10, AOD, UV and O3. P-values
   are adjusted for the false discovery rate (Benjamini-Hochberg) over all
   12 tests (six pairs x two periods).
2. Multiple regression O3 = b0 + b1*UV + b2*AOD with variance inflation factors.
Common period: October 2004-December 2025.

Input : national PM10 and O3 (AirKorea), AOD (MODIS), UV (OMI, Giovanni)
Output: RESULTS/TABS/Table3_correlations.csv, RESULTS/TABS/Table3_regression.csv
"""
from itertools import combinations

import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

import common as c


def period_anomalies():
    """Monthly anomalies of the common period, split at the breakpoint."""
    df = pd.DataFrame({
        "PM10": c.load_series(c.PM10_CSV),
        "AOD": c.load_series(c.AOD_CSV, "AOD"),
        "UV": c.load_uv(),
        "O3": c.load_series(c.O3_CSV, scale=1000),
    }).loc[c.UV_START:c.END]
    anom = df.apply(c.anomaly)
    return {"pre": anom[anom.index < c.BREAKPOINT].dropna(),
            "post": anom[anom.index >= c.BREAKPOINT].dropna()}


def correlations(periods):
    rows = []
    for period, d in periods.items():
        for a, b in combinations(d.columns, 2):
            r = stats.pearsonr(d[a], d[b])
            rows.append(dict(pair=f"{a}-{b}", period=period, r=r.statistic,
                             p_raw=r.pvalue, n=len(d)))
    out = pd.DataFrame(rows)
    out["p_fdr"] = multipletests(out["p_raw"], method="fdr_bh")[1]
    return out


def regressions(periods):
    rows = []
    for period, d in periods.items():
        fit = sm.OLS(d["O3"], sm.add_constant(d[["UV", "AOD"]])).fit()
        # With two predictors both variance inflation factors are 1 / (1 - r^2)
        vif = 1 / (1 - d["UV"].corr(d["AOD"]) ** 2)
        rows.append(dict(period=period, n=len(d), R2=fit.rsquared,
                         beta_UV_ppb_per_mWm2=fit.params["UV"], p_UV=fit.pvalues["UV"],
                         beta_AOD_ppb_per_unit=fit.params["AOD"], p_AOD=fit.pvalues["AOD"],
                         VIF=vif))
    return pd.DataFrame(rows)


def main():
    periods = period_anomalies()
    corr, reg = correlations(periods), regressions(periods)
    print(corr.pivot(index="pair", columns="period", values=["r", "p_fdr"])
          .to_string(float_format="%.4f"))
    print(reg.to_string(index=False, float_format="%.4f"))
    c.save_table(corr, "Table3_correlations.csv")
    c.save_table(reg, "Table3_regression.csv")


if __name__ == "__main__":
    main()
