"""
Fig. 4 - STL decomposition of nationwide monthly O3
===================================================
(a) monthly mean, (b) short-term, (c) seasonal, (d) interannual and
(e) long-term components. The interannual component is the 15-month moving
average of the STL remainder and the short-term component is the rest, so the
four components add up to the monthly mean.

Slopes in (e) are Sen's slopes of the long-term component. Their 95% CIs come
from resampling the STL remainder in 12-month blocks and repeating the
decomposition (1000 resamples). No p-value is given, because a trend test on a
smoothed component overstates significance.

Input : DATA/AIRKOREA/national_monthly_stats_O3.csv
Output: RESULTS/FIGS/Fig4.png
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as c

INTERANNUAL_WINDOW = 15      # months
SEED = 20261218
c.set_style()


def main():
    y = c.load_series(c.O3_CSV, scale=1000)
    fit = c.stl(y)
    interannual = fit.resid.rolling(INTERANNUAL_WINDOW, center=True, min_periods=1).mean()
    short_term = fit.resid - interannual

    print("Bootstrapping the long-term slopes ...")
    trend, slopes = c.stl_slopes(y, np.random.default_rng(SEED))
    for period, (b, low, high) in slopes.items():
        print(f"  {period:4s} {b:+.3f} [{low:+.3f}, {high:+.3f}] ppb/yr")

    panels = [
        (y, "Monthly mean", "black", 0.9, False),
        (short_term, "Short-term (high-frequency residual)", "#7F7F7F", 0.9, True),
        (fit.seasonal, "Seasonal", "#1F4E9E", 1.1, True),
        (interannual, f"Interannual ({INTERANNUAL_WINDOW}-month low-pass of residual)",
         "#2E7D32", 1.3, True),
        (trend, "Long-term trend (LOESS)", c.C_O3, 1.8, False),
    ]
    fig, axes = plt.subplots(5, 1, figsize=(7.2, 7.4), sharex=True)
    for ax, letter, (s, label, color, width, zero) in zip(axes, "abcde", panels):
        ax.plot(s, color=color, linewidth=width)
        if zero:
            ax.axhline(0, color="black", linewidth=0.6)
        c.mark_breakpoint(ax, label=letter == "a")
        ax.text(0.005, 1.0, label, transform=ax.transAxes, ha="left", va="bottom", fontsize=8)
        c.panel_letter(ax, letter, -0.075, 1.0)
        c.year_axis(ax)
        ax.margins(y=0.08)

    ax = axes[-1]
    pad = 0.15 * np.ptp(trend)
    ax.set_ylim(trend.min() - pad, trend.max() + pad)
    for period, x, ypos, ha in (("pre", c.BREAKPOINT - pd.Timedelta(days=120), 0.92, "right"),
                                ("post", pd.Timestamp("2019-07-01"), 0.42, "left")):
        b, low, high = map(c.signed, slopes[period])
        ax.text(x, ypos, f"{period.capitalize()} {b} ppb yr$^{{-1}}$\n[{low}, {high}]",
                transform=ax.get_xaxis_transform(), ha=ha, va="top", fontsize=7)
    fig.supylabel("O$_3$ (ppb)", fontsize=9, x=0.03)
    fig.subplots_adjust(hspace=0.42)
    c.save_figure(fig, "Fig4.png")


if __name__ == "__main__":
    main()
