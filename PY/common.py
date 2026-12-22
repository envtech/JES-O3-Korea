"""
common.py - shared paths, settings, data loaders and statistics
================================================================
Imported by every figure (FIG*) and table (TABLE*) script, so that a setting or a
method is defined only once.

Conventions
  * Mixing ratios are stored in ppm in DATA/ and converted to ppb here.
  * "Anomaly" is the monthly value minus the calendar-month climatology.
  * Trends are Sen's slopes per year. "Pre" and "post" are the periods before
    and from the April 2015 PM10 breakpoint.
"""
import re
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "DATA"
AIRKOREA_DIR = DATA / "AIRKOREA"
FIG_DIR = ROOT / "RESULTS" / "FIGS"
TAB_DIR = ROOT / "RESULTS" / "TABS"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

PM10_CSV = AIRKOREA_DIR / "national_monthly_stats_PM10.csv"
O3_CSV = AIRKOREA_DIR / "national_monthly_stats_O3.csv"
OX_CSV = AIRKOREA_DIR / "national_o3_ox_timeseries.csv"
AOD_CSV = DATA / "MODIS" / "aod_box_avg_timeseries.csv"
UV_CSV = DATA / "OMI" / ("g4.areaAvgTimeSeries.OMUVBd_003_ErythemalDoseRate."
                         "20041001-20251231.125E_33N_130E_38N.csv")
ERA5_CSV = DATA / "ERA5" / "ERA5_Korea_monthly_2004_2025.csv"
MERGED_CSV = DATA / "ERA5" / "merged_monthly_analysis.csv"

# ---------------------------------------------------------------- settings
# Study domain of the satellite and ERA5 averages (degrees E, degrees N).
# DATA/README.md lists the grid cells and points that enter each series.
DOMAIN_LON = (125, 130)
DOMAIN_LAT = (33, 38.5)
BREAKPOINT = pd.Timestamp("2015-04-01")   # Pettitt breakpoint of PM10
AIRKOREA_START = "2001-01-01"             # AirKorea and MODIS records
UV_START = "2004-10-01"                   # OMI record; common period with ERA5
END = "2025-12-31"
BLOCK = 12                                # moving-block length (months)

# ---------------------------------------------------------------- provinces
# Korean names are the keys used in the AirKorea files. The order fixes the
# colour and marker of each province in Figs. 1 and 2.
PROVINCES = {
    "서울": "Seoul", "부산": "Busan", "대구": "Daegu", "인천": "Incheon",
    "광주": "Gwangju", "대전": "Daejeon", "울산": "Ulsan", "세종": "Sejong",
    "경기": "Gyeonggi", "강원": "Gangwon", "충북": "Chungbuk", "충남": "Chungnam",
    "전북": "Jeonbuk", "전남": "Jeonnam", "경북": "Gyeongbuk", "경남": "Gyeongnam",
    "제주": "Jeju",
}
_tab10 = plt.get_cmap("tab10")
PROVINCE_COLOR = {p: _tab10(i % 10) for i, p in enumerate(PROVINCES)}
PROVINCE_MARKER = {p: ("o" if i < 10 else "^") for i, p in enumerate(PROVINCES)}

# ---------------------------------------------------------------- plotting
C_O3, C_OX, C_UV = "#D55E00", "#1F4E9E", "#7B3294"
C_BREAK = "#6B6B6B"


def set_style(**extra):
    """Journal style: 183 mm (7.2 in) wide figures, smallest text 7 pt."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9,
        "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 8, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "pdf.fonttype": 42, "hatch.linewidth": 0.6,
    })
    plt.rcParams.update(extra)


def save_figure(fig, name):
    """Save a 600-dpi PNG and show it when a display is available."""
    path = FIG_DIR / name
    fig.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    print(f"[Saved] {path.relative_to(ROOT)}")
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def save_table(df, name):
    path = TAB_DIR / name
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"[Saved] {path.relative_to(ROOT)}")


def panel_letter(ax, letter, x, y=1.02, ha="left"):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=10,
            fontweight="bold", ha=ha, va="bottom")


def year_axis(ax, major=4):
    """Labelled ticks every `major` years and yearly minor ticks."""
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.YearLocator(major, month=1, day=1))
    ax.xaxis.set_minor_locator(mdates.YearLocator(1, month=1, day=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlim(pd.Timestamp("2000-07-01"), pd.Timestamp("2026-06-01"))


def mark_breakpoint(ax, label=True):
    ax.axvline(BREAKPOINT, color=C_BREAK, linestyle=":", linewidth=1)
    if label:
        ax.text(BREAKPOINT, 1.0, "Apr 2015", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=7, color=C_BREAK)


def signed(x, digits=2):
    """Signed number with a true minus sign."""
    return f"{x:+.{digits}f}".replace("-", "\u2212")


# ---------------------------------------------------------------- loaders
def load_series(path, column="mean", scale=1.0):
    """Monthly series from a CSV with a MONTH column."""
    df = pd.read_csv(path, parse_dates=["MONTH"]).sort_values("MONTH")
    return df.set_index("MONTH")[column].astype(float) * scale


def load_o3_ox():
    """National O3 and Ox (ppb). Ox = O3 + NO2 was computed for each province
    and month before the national average was taken."""
    df = pd.read_csv(OX_CSV, parse_dates=["MONTH"]).set_index("MONTH").sort_index()
    return df[["O3", "Ox"]] * 1000.0


def load_uv(path=UV_CSV, min_valid_frac=0.40):
    """Monthly erythemal UV (mW m-2) from the daily Giovanni area average.
    Months with fewer than `min_valid_frac` valid days are set to missing."""
    with open(path, encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
    fill, header = None, None
    for i, line in enumerate(lines):
        if "fill value" in line.lower():
            m = re.search(r"(-?\d+\.?\d*(?:[eE][+-]?\d+)?)\s*$", line.strip())
            fill = float(m.group(1)) if m else None
        if re.match(r"\d{4}-\d{2}-\d{2}", line):
            header = i - 1
            break
    if header is None:
        raise ValueError(f"No dated rows found in {path}")
    df = pd.read_csv(path, skiprows=header)
    s = pd.Series(df.iloc[:, 1].astype(float).values, index=pd.to_datetime(df.iloc[:, 0]))
    if fill is not None:
        s = s.where(~np.isclose(s, fill, rtol=1e-3))
    s = s.where(s > -1e10).sort_index()
    monthly = s.resample("MS").mean()
    valid = s.resample("MS").count() / monthly.index.days_in_month
    monthly = monthly.where(valid >= min_valid_frac)
    monthly.index.name = "MONTH"
    return monthly


def load_era5():
    df = pd.read_csv(ERA5_CSV, encoding="utf-8-sig")
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m")
    return df.set_index("date").sort_index()


def load_provinces():
    """Province-month means for all years (long format; O3 and NO2 in ppm)."""
    files = sorted(AIRKOREA_DIR.glob("[12]*_month_mean.csv"))
    if not files:
        raise FileNotFoundError(f"No *_month_mean.csv in {AIRKOREA_DIR}")
    df = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in files], ignore_index=True)
    df["MONTH"] = pd.to_datetime(df["MONTH"], format="%Y-%m")
    return df


# ---------------------------------------------------------------- statistics
def anomaly(s, start=None, end=None):
    """Subtract the calendar-month climatology of `start`-`end`
    (default: the whole series)."""
    ref = s.loc[start:end]
    clim = ref.groupby(ref.index.month).mean()
    return s - clim.reindex(s.index.month).values


def decimal_year(index):
    return (index.year + (index.month - 1) / 12).values.astype(float)


def sen(t, y):
    """Sen's slope: median of all pairwise slopes."""
    i, j = np.triu_indices(len(t), 1)
    return np.median((y[j] - y[i]) / (t[j] - t[i]))


def sen_batch(t, Y, chunk=250):
    """Sen's slope of every row of Y."""
    i, j = np.triu_indices(len(t), 1)
    dt = t[j] - t[i]
    return np.concatenate([np.median((Y[k:k + chunk, j] - Y[k:k + chunk, i]) / dt, axis=1)
                           for k in range(0, len(Y), chunk)])


def block_index(n, n_boot, rng, block=BLOCK):
    """Row indices of `n_boot` moving-block resamples of a series of length n."""
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, (n_boot, n_blocks))
    return (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]


def bootstrap_sen(t, y, rng, n_boot=5000):
    """Sen's slope and its bootstrap distribution. Residuals about the Sen fit
    are resampled in 12-month blocks to preserve serial dependence."""
    slope = sen(t, y)
    fit = np.median(y - slope * t) + slope * t
    return slope, sen_batch(t, fit + (y - fit)[block_index(len(t), n_boot, rng)])


def ci95(x):
    return np.quantile(x, [0.025, 0.975])


def stl(s):
    """Robust STL decomposition with a 12-month period."""
    return STL(s, period=12, robust=True).fit()


def stl_slopes(s, rng, n_boot=1000):
    """Pre/post Sen's slopes of the STL long-term component with 95% CIs.
    The STL remainder is resampled in 12-month blocks and the decomposition is
    repeated for every resample. Returns (trend, {period: (slope, low, high)})."""
    fit = stl(s)
    t = decimal_year(s.index)
    masks = {"pre": s.index < BREAKPOINT, "post": s.index >= BREAKPOINT}
    base, rem = (fit.trend + fit.seasonal).values, fit.resid.values
    boot = {p: [] for p in masks}
    for idx in block_index(len(s), n_boot, rng):
        trend = stl(pd.Series(base + rem[idx], index=s.index)).trend.values
        for p, m in masks.items():
            boot[p].append(sen(t[m], trend[m]))
    return fit.trend, {p: (sen(t[m], fit.trend.values[m]), *ci95(boot[p]))
                       for p, m in masks.items()}


# ---------------------------------------------------------------- NO2 groups
# Shared by Fig. 7 and Table 4.
def province_tables():
    """Wide province tables (index: month, columns: province) of O3, NO2 and Ox
    in ppb, and the name of the data source.

    The published Table 4 and Fig. 7 use province means of the station monthly
    means. Without the station files the yearly province files are used, and the
    group slopes differ from the published ones (low-NO2 O3: +0.36 instead of
    +0.42 ppb/yr)."""
    import stations
    if stations.available():
        return stations.province_tables(stations.load()), "station monthly means"
    print("NOTE: no station files in DATA/AIRKOREA_STATION_MONTHLY; using the yearly "
          "province files.\n      The published Table 4 values are not reproduced "
          "(see DATA/README.md).")
    df = load_provinces()[["SIDO", "MONTH", "O3", "NO2"]]
    return stations.pivot_provinces(df), "yearly province files"


def split_by_no2(mean_no2):
    """High-NO2 group: long-term mean NO2 at or above the median."""
    high = mean_no2 >= np.median(mean_no2)
    return high, ~high


def group_trend(table, provinces):
    """STL long-term component of the mean over `provinces`."""
    s = table[list(provinces)].mean(axis=1).interpolate(limit_direction="both")
    return stl(s).trend
