"""
Fig. 6 - Nationwide O3 and Ox (= O3 + NO2)
==========================================
(a) Monthly values and STL long-term components
(b) Sen's slopes of the long-term components before and after April 2015 with
    95% CIs (12-month block bootstrap of the STL remainder, 1000 resamples)

Input : DATA/AIRKOREA/national_o3_ox_timeseries.csv
Output: RESULTS/FIGS/Fig6.png
"""
import matplotlib.pyplot as plt
import numpy as np

import common as c

SEED = 20261218
STYLE = {"O3": (c.C_O3, "O$_3$"), "Ox": (c.C_OX, "O$_\\mathrm{x}$")}
BAR_X = {"O3": (0, 1), "Ox": (2.6, 3.6)}
c.set_style()


def main():
    national = c.load_o3_ox()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 3.0),
                                     gridspec_kw=dict(width_ratios=[2.3, 1], wspace=0.32))
    for v in ("Ox", "O3"):
        color, name = STYLE[v]
        print(f"Bootstrapping the {v} slopes ...")
        trend, slopes = c.stl_slopes(national[v], np.random.default_rng(SEED))

        ax_a.plot(national[v], color=color, alpha=0.25, linewidth=0.7)
        ax_a.plot(trend, color=color, linewidth=1.8, label=f"{name} STL trend")

        for (period, (b, low, high)), x in zip(slopes.items(), BAR_X[v]):
            print(f"  {v} {period:4s} {b:+.3f} [{low:+.3f}, {high:+.3f}] ppb/yr")
            pre = period == "pre"
            ax_b.bar(x, b, width=0.8, facecolor="white" if pre else color, edgecolor=color,
                     hatch="////" if pre else None, linewidth=0.8)
            ax_b.errorbar(x, b, yerr=[[b - low], [high - b]], fmt="none", ecolor="black",
                          elinewidth=0.7, capsize=2, capthick=0.7)
            ax_b.text(x, high + 0.04 if b >= 0 else low - 0.04, c.signed(b), ha="center",
                      va="bottom" if b >= 0 else "top", fontsize=7)
        ax_b.text(np.mean(BAR_X[v]), -0.10, name, transform=ax_b.get_xaxis_transform(),
                  ha="center", va="top", fontsize=9, color=color)

    c.mark_breakpoint(ax_a)
    c.year_axis(ax_a)
    ax_a.set_ylabel("Mixing ratio (ppb)")
    ax_a.set_ylim(0, 82)
    ax_a.legend(loc="upper left", ncol=2, handlelength=1.6, borderaxespad=0.2)
    c.panel_letter(ax_a, "a", -0.09)

    ax_b.axhline(0, color="black", linewidth=0.6)
    ax_b.set_xticks([0, 1, 2.6, 3.6], ["Pre", "Post", "Pre", "Post"])
    ax_b.tick_params(axis="x", length=0)
    ax_b.set_ylabel("STL trend (ppb yr$^{-1}$)")
    ax_b.set_ylim(-0.55, 0.85)
    ax_b.set_xlim(-0.6, 4.2)
    c.panel_letter(ax_b, "b", -0.42)
    c.save_figure(fig, "Fig6.png")


if __name__ == "__main__":
    main()
