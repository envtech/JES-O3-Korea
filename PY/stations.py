"""
stations.py - station monthly means and fixed-station subsets
=============================================================
Shared by Fig. 7 and Tables 4, 7 and S4.

Input: DATA/AIRKOREA_STATION_MONTHLY/{year}_station_month.csv, written by
PREP_STATION_MONTHLY.py. One row per station and month:
  측정소코드 (station code), MONTH, SIDO (province), O3 and NO2 (ppm),
  PM10 (ug m-3), n_O3, n_NO2, n_PM10 (valid hours), hours (hours in the month)
"""
import pandas as pd

import common as c

STATION_DIR = c.DATA / "AIRKOREA_STATION_MONTHLY"
CODE = "측정소코드"
MONTHS = pd.date_range("2001-01-01", "2025-12-01", freq="MS")

MIN_VALID_HOURS = 0.75        # share of valid hours required in a station-month
MIN_VALID_MONTHS = 9          # valid months required in every year of a subset
SUBSET_A = range(2001, 2026)  # stations operating throughout the study period
SUBSET_B = range(2014, 2026)  # excludes every station opened after the breakpoint


def files():
    return sorted(STATION_DIR.glob("*_station_month.csv"))


def available():
    return bool(files())


def load():
    if not available():
        raise SystemExit(f"No *_station_month.csv in {STATION_DIR}.\n"
                         "Run PREP_STATION_MONTHLY.py first (see DATA/README.md).")
    df = pd.concat([pd.read_csv(f, encoding="utf-8-sig", dtype={CODE: str}) for f in files()],
                   ignore_index=True)
    df["MONTH"] = pd.to_datetime(df["MONTH"])
    ok = {v: df[f"n_{v}"] / df["hours"] >= MIN_VALID_HOURS for v in ("O3", "NO2", "PM10")}
    df["ok_gas"] = ok["O3"] & ok["NO2"]
    df["ok_PM10"] = ok["PM10"]
    return df


def fixed_stations(df, flag, years):
    """Codes of stations with enough valid months in every one of `years`."""
    valid = df[df[flag]]
    count = (valid.groupby([CODE, valid["MONTH"].dt.year]).size().unstack(fill_value=0)
             .reindex(columns=list(years), fill_value=0))
    return set(count.index[(count >= MIN_VALID_MONTHS).all(axis=1)])


def mask_invalid(df, years=None):
    """Keep station-months that meet the 75% criterion. With `years`, keep only
    the stations that are fixed over those years."""
    out = df.copy()
    for flag, columns in (("ok_gas", ["O3", "NO2"]), ("ok_PM10", ["PM10"])):
        keep = df[flag]
        if years is not None:
            keep = keep & df[CODE].isin(fixed_stations(df, flag, years))
        out.loc[~keep, columns] = float("nan")
    return out


def pivot_provinces(province_month):
    """Wide tables of O3, NO2 and Ox (ppb) from province-month means in ppm.
    Ox is formed for each province and month."""
    df = province_month.copy()
    df[["O3", "NO2"]] *= 1000.0
    df["Ox"] = df["O3"] + df["NO2"]
    values = [v for v in ("O3", "NO2", "Ox", "PM10") if v in df]
    return {v: df.pivot(index="MONTH", columns="SIDO", values=v).reindex(MONTHS)
            for v in values}


def province_tables(df):
    """Unweighted mean over the stations of each province and month."""
    return pivot_provinces(df.groupby(["MONTH", "SIDO"])[["O3", "NO2", "PM10"]]
                           .mean().reset_index())
