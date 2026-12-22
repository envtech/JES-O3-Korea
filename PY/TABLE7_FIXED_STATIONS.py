"""
Table 7 (items 12 and 13) and data of Fig. S1 - fixed-station subsets
=====================================================================
Tests whether the growth of the AirKorea network created the main results.
  Full, no filter  every station-month (as in the main analysis)
  Full, 75%        station-months with at least 75% valid hours
  Subset A         stations with at least nine valid months in every year of
                   2001-2025
  Subset B         the same for 2014-2025; excludes every station opened after
                   the breakpoint
For each set: Sen's slopes of the STL long-term components and of the monthly
anomalies (2005-2022 climatology), the Pettitt breakpoint of PM10, and the
post-breakpoint slopes of the high-NO2 (at or above the median) and low-NO2
provinces.

Input : DATA/AIRKOREA_STATION_MONTHLY/{year}_station_month.csv
Output: RESULTS/TABS/Table7_fixed_station_{trends,breakpoint,no2_groups}.csv,
        RESULTS/TABS/FigS1_{station_counts,national_series}.csv
"""
import pandas as pd
import pyhomogeneity as hg
import pymannkendall as mk

import common as c
import stations as st


def sen_per_year(s):
    s = s.dropna()
    return mk.yue_wang_modification_test(s.values).slope * 12 if len(s) >= 24 else float("nan")


def long_term(s):
    return c.stl(s.interpolate(limit_direction="both")).trend


def national_mean(tab):
    return pd.DataFrame({v: t.mean(axis=1) for v, t in tab.items()})


def trends(national):
    rows = []
    for v in ("O3", "Ox", "NO2"):
        for method, s in (("STL long-term component", long_term(national[v])),
                          ("Monthly anomaly", c.anomaly(national[v], "2005-01", "2022-12"))):
            rows.append(dict(variable=v, method=method,
                             pre_slope=sen_per_year(s[s.index < c.BREAKPOINT]),
                             post_slope=sen_per_year(s[s.index >= c.BREAKPOINT])))
    return rows


def pm10_breakpoint(pm10):
    s = pm10.dropna()
    r = hg.pettitt_test(c.anomaly(s).reset_index(drop=True).values)
    first = s.index[r.cp]                       # first month of the second period
    return dict(breakpoint=f"{first:%Y-%m}", p=r.p, pre_mean=s[s.index < first].mean(),
                post_mean=s[s.index >= first].mean(), n=len(s))


def no2_groups(tab):
    mean_no2 = tab["NO2"].mean().dropna()
    rows = []
    for group, member in zip(("High-NO2", "Low-NO2"), c.split_by_no2(mean_no2)):
        names = mean_no2.index[member]
        row = dict(group=group, n_provinces=len(names))
        for v in ("O3", "Ox"):
            trend = c.group_trend(tab[v], names)
            row[f"{v}_post"] = sen_per_year(trend[trend.index >= c.BREAKPOINT])
        rows.append(row)
    return rows


def main():
    df = st.load()
    subsets = {"Full, no filter": df, "Full, 75%": st.mask_invalid(df),
               "Subset A": st.mask_invalid(df, st.SUBSET_A),
               "Subset B": st.mask_invalid(df, st.SUBSET_B)}

    year = df["MONTH"].dt.year
    counts = {"All stations": df.groupby(year)[st.CODE].nunique()}
    for name, years in (("Subset A", st.SUBSET_A), ("Subset B", st.SUBSET_B)):
        members = df[st.CODE].isin(st.fixed_stations(df, "ok_gas", years))
        counts[name] = df[members].groupby(year)[st.CODE].nunique()
    counts = pd.DataFrame(counts).rename_axis("year").reset_index()

    trend_rows, break_rows, group_rows, series = [], [], [], []
    for name, d in subsets.items():
        tab = st.province_tables(d)
        national = national_mean(tab)
        trend_rows += [dict(subset=name, **r) for r in trends(national)]
        break_rows.append(dict(subset=name, **pm10_breakpoint(national["PM10"])))
        group_rows += [dict(subset=name, **r) for r in no2_groups(tab)]
        series.append(national.rename_axis("MONTH").reset_index().assign(subset=name))

    for table, name in ((trend_rows, "Table7_fixed_station_trends.csv"),
                        (break_rows, "Table7_fixed_station_breakpoint.csv"),
                        (group_rows, "Table7_fixed_station_no2_groups.csv")):
        table = pd.DataFrame(table)
        print("\n" + table.to_string(index=False, float_format="%.3f"))
        c.save_table(table, name)
    c.save_table(counts, "FigS1_station_counts.csv")
    c.save_table(pd.concat(series), "FigS1_national_series.csv")


if __name__ == "__main__":
    main()
