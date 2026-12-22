"""
Fig. 5 - Anomaly relationships along the AOD-UV-O3 pathway
==========================================================
Rows: before and after April 2015. Columns: AOD-UV, UV-O3 and AOD-O3.
Correlations and FDR-adjusted p-values are the same as in Table 3.

Input : national PM10 and O3 (AirKorea), AOD (MODIS), UV (OMI, Giovanni)
Output: RESULTS/FIGS/Fig5.png
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import common as c
from TABLE3_CORRELATIONS import correlations, period_anomalies

PAIRS = [("AOD", "UV"), ("UV", "O3"), ("AOD", "O3")]
AXIS = {"AOD": "AOD anomaly", "UV": "Erythemal UV anomaly (mW m$^{-2}$)",
        "O3": "O$_3$ anomaly (ppb)"}
NAME = {"AOD": "AOD", "UV": "UV", "O3": "O$_3$"}
STYLE = {"pre": dict(facecolor="none", edgecolor="#7F7F7F", linewidth=0.6),
         "post": dict(facecolor="#1F4E9E", edgecolor="none", alpha=0.75)}
c.set_style(**{"axes.labelsize": 8})


def main():
    periods = period_anomalies()
    corr = correlations(periods).set_index(["pair", "period"])

    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6))
    for j, (xc, yc) in enumerate(PAIRS):
        # Panels of one column share their axis ranges, so slopes are comparable
        both = pd.concat(periods.values())
        xpad, ypad = 0.06 * np.ptp(both[xc]), 0.06 * np.ptp(both[yc])
        for i, (period, d) in enumerate(periods.items()):
            ax = axes[i, j]
            ax.set_box_aspect(1)
            ax.scatter(d[xc], d[yc], s=10, **STYLE[period])
            fit = stats.linregress(d[xc], d[yc])
            xx = np.array([d[xc].min(), d[xc].max()])
            ax.plot(xx, fit.slope * xx + fit.intercept, color="black", linewidth=1.2)
            ax.axhline(0, color="#B0B0B0", linewidth=0.5, zorder=0)
            ax.axvline(0, color="#B0B0B0", linewidth=0.5, zorder=0)

            r, p = corr.loc[(f"{xc}-{yc}", period), ["r", "p_fdr"]]
            p_text = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
            right = xc == "AOD"               # keeps the text clear of the points
            ax.text(0.97 if right else 0.03, 0.97, f"r = {r:+.2f}\n{p_text}",
                    transform=ax.transAxes, ha="right" if right else "left",
                    va="top", fontsize=7)
            ax.set_xlim(both[xc].min() - xpad, both[xc].max() + xpad)
            ax.set_ylim(both[yc].min() - ypad, both[yc].max() + 3 * ypad)
            ax.set_ylabel(AXIS[yc].replace(" (", "\n(") if yc == "UV" else AXIS[yc])
            if i == 1:
                ax.set_xlabel(AXIS[xc])
            else:
                ax.tick_params(labelbottom=False)
                ax.set_title(f"{NAME[xc]} \u2192 {NAME[yc]}", fontsize=9)
            c.panel_letter(ax, "abcdef"[3 * i + j], -0.30, 1.04)
    for i, (label, d) in enumerate(zip(("Before", "After"), periods.values())):
        axes[i, 0].text(-0.52, 0.5, f"{label} April 2015 (n = {len(d)})", rotation=90,
                        transform=axes[i, 0].transAxes, ha="center", va="center", fontsize=9)
    fig.subplots_adjust(wspace=0.55, hspace=0.18)
    c.save_figure(fig, "Fig5.png")


if __name__ == "__main__":
    main()
