"""
Table S4 - Sensitivity of the NO2 stratification to the classification
======================================================================
Provinces are split into high-NO2 and low-NO2 groups in seven ways:
  C0  long-term mean NO2, 2001-2025 (Table 4)
  C1  mean before April 2015
  C2  mean from April 2015
  C3  mean of 2014
  C4  annual mean, reclassified every year
  C5  long-term mean, upper versus lower tercile
  C6  decline of mean NO2 across the breakpoint
C0-C4 and C6 split at the median (high: at or above). For each, the
post-breakpoint Sen's slopes of the STL long-term components are compared. 95%
CIs of the high-minus-low difference: province bootstrap (1000 resamples) in
which provinces are drawn with replacement and classified again.

NO2 is also used as a continuous variable: slopes of single provinces are
regressed on NO2 indicators (5000 resamples of provinces).

Both parts are run for the full network and for fixed-station Subset B.

Input : DATA/AIRKOREA_STATION_MONTHLY/{year}_station_month.csv
Output: RESULTS/TABS/TableS4_{classifications,continuous,membership,province_slopes}.csv
Run time: about 17 minutes.
"""
import numpy as np
import pandas as pd

import common as c
import stations as st

N_BOOT = 1000
N_BOOT_REGRESSION = 5000
SEED = 20261214
YEAR = st.MONTHS.year


def post_slope(series):
    trend = c.stl(series.interpolate(limit_direction="both")).trend
    post = trend[trend.index >= c.BREAKPOINT]
    return c.sen(c.decimal_year(post.index), post.values)


def period_mean(no2, start, end, min_months=24):
    window = no2.loc[start:end]
    return window.mean().where(window.count() >= min_months)


def fixed_split(score, tercile=False):
    """Classification that does not change with time. Returns a function that
    maps province names (repeats allowed) to high and low masks (month x name)."""
    def rule(names):
        v = score.reindex(names).values
        if tercile:
            lower, upper = np.nanquantile(v, [1 / 3, 2 / 3])
            high, low = v >= upper, v <= lower
        else:
            high, low = v >= np.nanmedian(v), v < np.nanmedian(v)
        shape = (len(st.MONTHS), len(names))
        return np.broadcast_to(high, shape), np.broadcast_to(low, shape)
    return rule


def yearly_split(annual):
    """Classification repeated every year with that year's median."""
    def rule(names):
        v = annual.reindex(columns=names)
        median = v.median(axis=1)
        high, low = v.ge(median, axis=0), v.lt(median, axis=0)
        return high.loc[YEAR].values, low.loc[YEAR].values
    return rule


def classifications(no2):
    long_term = no2.mean().where(no2.count() >= 24)
    pre = period_mean(no2, "2001-01", "2015-03")
    post = period_mean(no2, "2015-04", "2025-12")
    scores = pd.DataFrame({"NO2_longterm": long_term, "NO2_pre": pre, "NO2_post": post,
                           "NO2_2014": period_mean(no2, "2014-01", "2014-12", 9),
                           "NO2_decline": pre - post})
    rules = {
        "C0 long-term mean": fixed_split(scores["NO2_longterm"]),
        "C1 pre-breakpoint mean": fixed_split(scores["NO2_pre"]),
        "C2 post-breakpoint mean": fixed_split(scores["NO2_post"]),
        "C3 year 2014": fixed_split(scores["NO2_2014"]),
        "C4 annual reclassification": yearly_split(no2.groupby(no2.index.year).mean()),
        "C5 long-term terciles": fixed_split(scores["NO2_longterm"], tercile=True),
        "C6 NO2 decline": fixed_split(scores["NO2_decline"]),
    }
    return rules, scores


def group_slopes(tab, rule, names):
    """Post-breakpoint slopes {variable: (high, low)}."""
    masks = rule(names)
    out = {}
    for v in ("O3", "Ox"):
        x = tab[v][list(names)].copy()
        x.columns = range(len(names))
        out[v] = tuple(post_slope(x.where(m).mean(axis=1)) for m in masks)
    return out


def compare_rules(tab, provinces, rules, rng):
    rows, members = [], {}
    for name, rule in rules.items():
        observed = group_slopes(tab, rule, provinces)
        high, low = rule(provinces)
        if name.startswith("C4"):               # number of years in the high group
            members[name] = pd.DataFrame(high).groupby(YEAR).first().sum().values
        else:
            members[name] = np.where(high[-1], "High", np.where(low[-1], "Low", "-"))
        boot = {"O3": [], "Ox": []}
        for _ in range(N_BOOT):
            sample = group_slopes(tab, rule, rng.choice(provinces, len(provinces)))
            for v in boot:
                boot[v].append(sample[v][0] - sample[v][1])
        for v, (h, l) in observed.items():
            lower, upper = np.nanquantile(boot[v], [0.025, 0.975])
            rows.append(dict(classification=name, variable=v, n_high=int(high[-1].sum()),
                             n_low=int(low[-1].sum()), high_post_slope=h, low_post_slope=l,
                             difference=h - l, ci_low=lower, ci_high=upper))
        print(f"  {name}: O3 difference {rows[-2]['difference']:+.3f} "
              f"[{rows[-2]['ci_low']:+.3f}, {rows[-2]['ci_high']:+.3f}] ppb/yr", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(members)


def regress(slopes, rng):
    rows = []
    for x in ("NO2_pre", "NO2_longterm", "NO2_decline"):
        for y in ("O3_post_slope", "Ox_post_slope"):
            d = slopes[[x, y]].dropna().values
            boot = []
            for _ in range(N_BOOT_REGRESSION):
                s = d[rng.integers(0, len(d), len(d))]
                if np.ptp(s[:, 0]) > 0:
                    boot.append(np.polyfit(s[:, 0], s[:, 1], 1)[0])
            lower, upper = c.ci95(boot)
            rows.append(dict(x=x, y=y, n_provinces=len(d), slope=np.polyfit(*d.T, 1)[0],
                             ci_low=lower, ci_high=upper,
                             spearman_rho=slopes[x].corr(slopes[y], method="spearman")))
    return pd.DataFrame(rows)


def main():
    df = st.load()
    rng = np.random.default_rng(SEED)
    results = {k: [] for k in ("classifications", "continuous", "membership", "province_slopes")}
    for network, d in (("Full network", df), ("Subset B", st.mask_invalid(df, st.SUBSET_B))):
        print(network)
        tab = st.province_tables(d)
        provinces = [p for p in tab["O3"] if tab["O3"][p].count() >= 24]
        rules, scores = classifications(tab["NO2"])
        table, members = compare_rules(tab, provinces, rules, rng)
        slopes = pd.DataFrame({f"{v}_post_slope": {p: post_slope(tab[v][p]) for p in provinces}
                               for v in ("O3", "Ox")}).join(scores)
        names = [c.PROVINCES[p] for p in provinces]
        members.insert(0, "province", names)
        continuous = regress(slopes, rng)
        slopes.insert(0, "province", names)
        for key, t in zip(results, (table, continuous, members, slopes)):
            t.insert(0, "network", network)
            results[key].append(t)
    for key, tables in results.items():
        c.save_table(pd.concat(tables), f"TableS4_{key}.csv")


if __name__ == "__main__":
    main()
