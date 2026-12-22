"""
Table 4 - O3 and Ox trends of high-NO2 and low-NO2 provinces
============================================================
Provinces are split at the median of their long-term mean NO2 (high: at or
above the median). Trends are Sen's slopes of the STL long-term component of
each group mean. The 95% CI of the high-minus-low difference comes from a
province bootstrap (1000 resamples): provinces are drawn with replacement and
the grouping, averaging and decomposition are repeated.

Input : DATA/AIRKOREA_STATION_MONTHLY/{year}_station_month.csv if present, otherwise
        DATA/AIRKOREA/{year}_month_mean.csv (see DATA/README.md)
Output: RESULTS/TABS/Table4_regional_stratification.csv
Run time: about 1-2 minutes.
"""
import numpy as np
import pandas as pd

import common as c

N_BOOT = 1000
SEED = 20261214


def slopes(table, provinces):
    trend = c.group_trend(table, provinces)
    t, pre = c.decimal_year(trend.index), trend.index < c.BREAKPOINT
    return c.sen(t[pre], trend.values[pre]), c.sen(t[~pre], trend.values[~pre])


def main():
    tab, source = c.province_tables()
    mean_no2 = tab["NO2"].mean()
    provinces = list(mean_no2.index)
    print(f"Data source: {source}")

    def grouped(names):
        names = np.asarray(names)
        high, low = c.split_by_no2(mean_no2[names].values)
        return names[high], names[low]

    groups = dict(zip(("High-NO2", "Low-NO2"), grouped(provinces)))
    rows, post = [], {}
    for group, members in groups.items():
        row = dict(group=group, n_provinces=len(members))
        for v in ("O3", "Ox"):
            row[f"{v}_pre"], row[f"{v}_post"] = slopes(tab[v], members)
            post[group, v] = row[f"{v}_post"]
        row["provinces"] = "; ".join(c.PROVINCES[p] for p in members)
        rows.append(row)

    rng = np.random.default_rng(SEED)
    boot = {"O3": [], "Ox": []}
    for _ in range(N_BOOT):
        high, low = grouped(rng.choice(provinces, size=len(provinces), replace=True))
        for v in boot:
            # A resample can leave one group empty when many values tie
            boot[v].append(slopes(tab[v], high)[1] - slopes(tab[v], low)[1]
                           if len(high) and len(low) else np.nan)
    row = dict(group="Difference (high - low)", n_provinces=len(provinces))
    for v in boot:
        row[f"{v}_post"] = post["High-NO2", v] - post["Low-NO2", v]
        row[f"{v}_post_ci_low"], row[f"{v}_post_ci_high"] = np.nanquantile(boot[v], [0.025, 0.975])
    rows.append(row)

    table = pd.DataFrame(rows).assign(unit="ppb yr-1", data_source=source)
    print(table.drop(columns=["provinces", "unit", "data_source"])
          .to_string(index=False, float_format="%+.3f"))
    c.save_table(table, "Table4_regional_stratification.csv")


if __name__ == "__main__":
    main()
