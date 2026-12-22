"""
Fig. 3 - PM10, AOD, erythemal UV and O3 relative to their pre-breakpoint means
==============================================================================
Each series is shown as the change (%) from its mean before April 2015.
Pre/post trends are Sen's slopes of the monthly anomalies divided by the same
mean; p-values are from the Yue-Wang modified Mann-Kendall test.

Input : national PM10 and O3 (AirKorea), AOD (MODIS), UV (OMI, Giovanni)
Output: RESULTS/FIGS/Fig3.png
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymannkendall as mk

import common as c

c.set_style()


def fmt_rate(x):
    return c.signed(x, 2 if abs(x) < 0.05 else 1)


def fmt_p(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.2f}"


def plot_panel(ax, s, name, label, color, letter):
    baseline = s[s.index < c.BREAKPOINT].mean()
    pct = (s / baseline - 1) * 100
    smooth = pct.rolling(12, center=True).mean()
    ax.plot(pct, color=color, alpha=0.25, linewidth=0.7)
    ax.plot(smooth[smooth.index < c.BREAKPOINT], color=color, alpha=0.55, linewidth=1.6)
    ax.plot(smooth[smooth.index >= c.BREAKPOINT], color=color, linewidth=1.6)
    ax.axhline(0, color="black", linewidth=0.6)
    c.mark_breakpoint(ax, label=letter == "a")

    anom = c.anomaly(s).dropna()
    gap = pd.Timedelta(days=120)
    for period, part, x, ha in (
            ("Pre", anom[anom.index < c.BREAKPOINT], c.BREAKPOINT - gap, "right"),
            ("Post", anom[anom.index >= c.BREAKPOINT], c.BREAKPOINT + gap, "left")):
        r = mk.yue_wang_modification_test(part.values)
        rate = r.slope * 12 / baseline * 100
        ax.text(x, 0.97, f"{period} {fmt_rate(rate)} % yr$^{{-1}}$ ({fmt_p(r.p)})",
                transform=ax.get_xaxis_transform(), ha=ha, va="top", fontsize=7)
        print(f"  {name:4s} {period:4s} {rate:+.2f} %/yr ({fmt_p(r.p)}), n = {len(part)}")

    ax.text(0.005, 0.97, label, transform=ax.transAxes, ha="left", va="top",
            fontsize=9, color=color)
    c.panel_letter(ax, letter, -0.075, 1.07)
    c.year_axis(ax)
    low, high = np.nanmin(pct), np.nanmax(pct)
    ax.set_ylim(low - 0.05 * (high - low), high + 0.28 * (high - low))


def main():
    period = slice(c.AIRKOREA_START, c.END)
    panels = [
        ("PM10", c.load_series(c.PM10_CSV).loc[period], "PM$_{10}$", "#1F4E9E"),
        ("AOD", c.load_series(c.AOD_CSV, "AOD").loc[period], "AOD", "#1F4E9E"),
        ("UV", c.load_uv().loc[c.UV_START:c.END], "Erythemal UV", c.C_UV),
        ("O3", c.load_series(c.O3_CSV, scale=1000).loc[period], "O$_3$", c.C_O3),
    ]
    fig, axes = plt.subplots(4, 1, figsize=(7.2, 7.0), sharex=True)
    for ax, letter, (name, s, label, color) in zip(axes, "abcd", panels):
        plot_panel(ax, s, name, label, color, letter)
    fig.supylabel("Change from pre-breakpoint mean (%)", fontsize=9, x=0.02)
    fig.subplots_adjust(hspace=0.34)
    c.save_figure(fig, "Fig3.png")


if __name__ == "__main__":
    main()
