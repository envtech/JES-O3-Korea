"""
Preprocessing - station monthly means from the AirKorea hourly records
======================================================================
The hourly records are not part of this repository. Download the confirmed
data from AirKorea and keep the original file names in one folder per year:
  {year}/{year}년0{q}분기.csv   2001-2013 (quarterly)
  {year}/{year}년 {q}분기.csv   2014-2018 (quarterly)
  {year}/{year}년 {m}월.csv     2019-     (monthly)

Hours are labelled 01-24. Hour 24 is counted as the last hour of its day, so
all 24 hours enter the monthly mean. Negative values (missing-data codes) are
removed.

Usage : python PY/PREP_STATION_MONTHLY.py path/to/hourly_records
Output: DATA/AIRKOREA_STATION_MONTHLY/{year}_station_month.csv
        Existing files are kept; delete a file to rebuild it.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from stations import CODE, STATION_DIR

YEARS = range(2001, 2026)
SPECIES = ["O3", "NO2", "PM10"]
REGION, NETWORK, TIME = "지역", "망", "측정일시"
ENCODINGS = ("utf-8-sig", "cp949")


def raw_files(folder, year):
    if year <= 2013:
        names = [f"{year}년0{q}분기.csv" for q in range(1, 5)]
    elif year <= 2018:
        names = [f"{year}년 {q}분기.csv" for q in range(1, 5)]
    else:
        names = [f"{year}년 {m}월.csv" for m in range(1, 13)]
    return [folder / str(year) / n for n in names]


def read_hourly(path):
    columns = {REGION, NETWORK, CODE, TIME, *SPECIES}
    for encoding in ENCODINGS:
        try:
            return pd.read_csv(path, encoding=encoding, dtype={CODE: str, TIME: str},
                               usecols=lambda name: name in columns)
        except UnicodeDecodeError:
            continue
    raise OSError(f"Unknown text encoding: {path}")


def most_common(x):
    mode = x.mode()
    return mode.iat[0] if len(mode) else np.nan


def station_month(df):
    date = pd.to_datetime(df[TIME].str.strip().str[:8], format="%Y%m%d", errors="coerce")
    df = df[date.notna()].copy()
    df["MONTH"] = date[date.notna()].dt.strftime("%Y-%m")
    df["SIDO"] = df[REGION].astype(str).str[:2]
    for v in SPECIES:
        x = pd.to_numeric(df[v], errors="coerce")
        df[v] = x.where(x >= 0)
    groups = df.groupby([CODE, "MONTH"])
    out = groups.agg(SIDO=("SIDO", most_common),
                     **{v: (v, "mean") for v in SPECIES},
                     **{f"n_{v}": (v, "count") for v in SPECIES})
    if NETWORK in df:
        out["NET"] = groups[NETWORK].agg(most_common)
    out = out.reset_index()
    out["hours"] = pd.PeriodIndex(out["MONTH"], freq="M").days_in_month * 24
    return out


def main():
    if len(sys.argv) != 2 or not Path(sys.argv[1]).is_dir():
        raise SystemExit(__doc__)
    STATION_DIR.mkdir(parents=True, exist_ok=True)
    for year in YEARS:
        target = STATION_DIR / f"{year}_station_month.csv"
        if target.exists():
            print(f"{year}: kept existing file")
            continue
        paths = raw_files(Path(sys.argv[1]), year)
        missing = [p.name for p in paths if not p.exists()]
        if missing:                       # never write an incomplete year
            print(f"{year}: SKIPPED, missing {', '.join(missing)}")
            continue
        out = station_month(pd.concat([read_hourly(p) for p in paths], ignore_index=True))
        out.to_csv(target, index=False, encoding="utf-8-sig")
        print(f"{year}: {out[CODE].nunique()} stations")


if __name__ == "__main__":
    main()
