"""
Fig. 2 - O3 trends by province and nationwide monthly O3
========================================================
(a) Sen's slope of each province with its 95% confidence interval
(b) Nationwide monthly mean +/- 1 SD across provinces and 12-month moving average

Input : RESULTS/TABS/sido_o3_trend_ci.csv (from FIG02_PROVINCE_TRENDS.py)
        DATA/AIRKOREA/national_monthly_stats_O3.csv
Output: RESULTS/FIGS/Fig2.png
"""
import colorsys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb

import common as c

TREND_CSV = c.TAB_DIR / "sido_o3_trend_ci.csv"
c.set_style()


def luminance(color):
    rgb = [v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4 for v in to_rgb(color)]
    return np.dot([0.2126, 0.7152, 0.0722], rgb)


def text_shade(color):
    """Darken a colour until its contrast with white is at least 4.5:1."""
    h, l, s = colorsys.rgb_to_hls(*to_rgb(color))
    while 1.05 / (luminance(colorsys.hls_to_rgb(h, l, s)) + 0.05) < 4.5:
        l -= 0.02
    return colorsys.hls_to_rgb(h, l, s)


def main():
    if not TREND_CSV.exists():
        raise SystemExit("Run FIG02_PROVINCE_TRENDS.py first: sido_o3_trend_ci.csv is missing.")
    trend = pd.read_csv(TREND_CSV, encoding="utf-8-sig").sort_values("slope_ppb_yr")
    # An asterisk marks a shorter record (Sejong, 120 months)
    short = trend["n_months"] < trend["n_months"].max()
    names = trend["province"] + np.where(short, "*", "")
    print("All provinces p < 0.001:", bool((trend["p_value"] < 0.001).all()))

    o3 = pd.read_csv(c.O3_CSV, parse_dates=["MONTH"]).sort_values("MONTH")
    o3[["mean", "std"]] *= 1000.0                                   # ppm -> ppb

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 3.4),
                                     gridspec_kw=dict(width_ratios=[1, 2.1], wspace=0.32))

    # (a) provincial trends, with the colours and symbols of Fig. 1
    y = np.arange(len(trend))
    slope, low, high = (trend[k].values for k in
                        ("slope_ppb_yr", "ci_low_ppb_yr", "ci_high_ppb_yr"))
    ax_a.barh(y, slope, color=[c.PROVINCE_COLOR[s] for s in trend["SIDO"]], height=0.7)
    ax_a.errorbar(slope, y, xerr=[slope - low, high - slope], fmt="none", ecolor="black",
                  elinewidth=0.6, capsize=1.5, capthick=0.6)
    for yi, value, x in zip(y, slope, high):
        ax_a.text(x + 0.015, yi, f"{value:.2f}", va="center", fontsize=7)
    ax_a.set_yticks(y, names)
    for label, s in zip(ax_a.get_yticklabels(), trend["SIDO"]):
        label.set_color(text_shade(c.PROVINCE_COLOR[s]))
    ax_a.tick_params(axis="y", length=0, pad=9)
    for yi, s in zip(y, trend["SIDO"]):
        ax_a.plot(-0.045, yi, marker=c.PROVINCE_MARKER[s], color=c.PROVINCE_COLOR[s],
                  ms=3.6, mec="white", mew=0.2, clip_on=False,
                  transform=ax_a.get_yaxis_transform())
    ax_a.set_xlim(0, max(0.95, high.max() + 0.17))
    ax_a.set_ylim(-0.7, len(trend) - 0.3)
    ax_a.set_xlabel("O$_3$ trend (ppb yr$^{-1}$)")
    c.panel_letter(ax_a, "a", -0.48)

    # (b) nationwide mean
    ax_b.plot(o3["MONTH"], o3["mean"], color=c.C_O3, linewidth=0.9,
              label="Nationwide monthly mean")
    ax_b.fill_between(o3["MONTH"], o3["mean"] - o3["std"], o3["mean"] + o3["std"],
                      color=c.C_O3, alpha=0.18, linewidth=0, label="±1 SD across provinces")
    ax_b.plot(o3["MONTH"], o3["mean"].rolling(12, center=True).mean(), color="black",
              linewidth=1.4, linestyle="--", label="12-month moving average")
    c.mark_breakpoint(ax_b)
    c.year_axis(ax_b)
    ax_b.set_ylabel("O$_3$ (ppb)")
    ax_b.set_ylim(0, 62)
    ax_b.legend(loc="upper left", handlelength=1.6, borderaxespad=0.2)
    c.panel_letter(ax_b, "b", -0.12)
    c.save_figure(fig, "Fig2.png")


if __name__ == "__main__":
    main()
