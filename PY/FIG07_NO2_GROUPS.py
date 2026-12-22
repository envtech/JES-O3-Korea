"""
Fig. 7 - Stratification of provinces by observed NO2 level
==========================================================
(a) Long-term mean NO2 of each province; the high-NO2 group is at or above the
    median. The grouping is observational and is not a diagnosis of the
    photochemical regime.
(b, c) STL long-term components of O3 and Ox for the two groups

Input : DATA/AIRKOREA_STATION_MONTHLY/{year}_station_month.csv if present, otherwise
        DATA/AIRKOREA/{year}_month_mean.csv (see DATA/README.md)
Output: RESULTS/FIGS/Fig7.png. The matching numbers are in Table 4.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

import common as c

C_HIGH, C_LOW = "#4D4D4D", "#BDBDBD"
c.set_style()


def main():
    tab, source = c.province_tables()
    mean_no2 = tab["NO2"].mean().sort_values(ascending=False)
    high, low = c.split_by_no2(mean_no2)
    groups = {"High": mean_no2.index[high], "Low": mean_no2.index[low]}
    median = np.median(mean_no2)
    print(f"Data source: {source}; median NO2 = {median:.2f} ppb")

    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.85, 1], hspace=0.55, wspace=0.16)
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1], sharey=ax_b)

    # (a) long-term mean NO2
    x = np.arange(len(mean_no2))
    ax_a.bar(x[high], mean_no2[high], width=0.7, facecolor=C_HIGH, edgecolor=C_HIGH,
             linewidth=0.6)
    ax_a.bar(x[low], mean_no2[low], width=0.7, facecolor=C_LOW, edgecolor=C_HIGH,
             hatch="////", linewidth=0.6)
    ax_a.axhline(median, color="black", linestyle="--", linewidth=0.8)
    ax_a.text(len(x) - 0.6, median, f"Median {median:.1f} ppb", ha="right", va="bottom",
              fontsize=7)
    ax_a.set_xticks(x, [c.PROVINCES[p] for p in mean_no2.index], rotation=45, ha="right")
    ax_a.set_xlim(-0.6, len(x) - 0.4)
    ax_a.set_ylabel("Mean NO$_2$ (ppb)")
    ax_a.legend(handles=[
        Patch(facecolor=C_HIGH, edgecolor=C_HIGH, label=f"High-NO$_2$ (n = {high.sum()})"),
        Patch(facecolor=C_LOW, edgecolor=C_HIGH, hatch="////",
              label=f"Low-NO$_2$ (n = {low.sum()})")], loc="upper right", handlelength=1.4)
    c.panel_letter(ax_a, "a", -0.075, 1.04)

    # (b, c) group trends
    for ax, letter, (group, members) in zip((ax_b, ax_c), "bc", groups.items()):
        post = {}
        for v, color, name in (("Ox", c.C_OX, "O$_\\mathrm{x}$"), ("O3", c.C_O3, "O$_3$")):
            trend = c.group_trend(tab[v], members)
            after = trend[trend.index >= c.BREAKPOINT]
            post[v] = c.sen(c.decimal_year(after.index), after.values)
            ax.plot(trend, color=color, linewidth=1.8, label=name)
            print(f"  {group}-NO2 {v}: post {post[v]:+.3f} ppb/yr")
        c.mark_breakpoint(ax, label=False)
        c.year_axis(ax, major=8)
        ax.text(0.03, 1.04, f"{group}-NO$_2$ provinces (n = {len(members)})",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=9)
        ax.text(0.98, 0.98, "Post-breakpoint trend (ppb yr$^{-1}$)\n"
                f"O$_3$ {c.signed(post['O3'])}   O$_\\mathrm{{x}}$ {c.signed(post['Ox'])}",
                transform=ax.transAxes, ha="right", va="top", fontsize=7, zorder=5,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
        c.panel_letter(ax, letter, -0.17 if letter == "b" else -0.10, 1.04)
    ax_b.set_ylabel("STL trend (ppb)")
    ax_b.set_ylim(15, 62)
    plt.setp(ax_c.get_yticklabels(), visible=False)
    ax_b.legend(loc="center left", bbox_to_anchor=(0.0, 0.5), handlelength=1.6)
    c.save_figure(fig, "Fig7.png")


if __name__ == "__main__":
    main()
