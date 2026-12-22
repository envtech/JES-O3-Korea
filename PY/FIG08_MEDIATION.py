"""
Fig. 8 - Indirect effect of AOD on Ox through UV after April 2015
=================================================================
Mediation models: UV = i1 + a*AOD + covariates,
                  Ox = i2 + b*UV + c'*AOD + covariates; indirect effect = a*b.
  M0 unadjusted | M1 T2m, RH, WS10, BLH | M2 M1 + total cloud cover
(a) original anomalies, (b) anomalies detrended within the period.
95% intervals: percentile bootstrap of months (10000 resamples).
Climatology for the anomalies: 2005-2025.

Input : DATA/ERA5/merged_monthly_analysis.csv
Output: RESULTS/FIGS/Fig8.png, RESULTS/TABS/Fig8_mediation_values.csv
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import signal

import common as c

N_BOOT = 10000
SEED = 42
MET = ["T2m_C", "RH_pct", "WS10_ms", "BLH_m", "TCC_fraction"]
MODELS = [("M0", [], "Unadjusted"),
          ("M1", MET[:4], "T2m + RH +\nWS10 + BLH"),
          ("M2", MET, "M1 +\ncloud cover")]
c.set_style(**{"xtick.labelsize": 8})


def post_anomalies():
    df = pd.read_csv(c.MERGED_CSV, parse_dates=["date"], encoding="utf-8-sig").set_index("date")
    df = df[["AOD", "UV", "Ox"] + MET].loc[c.UV_START:c.END]
    df["Ox"] *= 1000.0                                              # ppm -> ppb
    anom = df.apply(c.anomaly, start="2005-01", end="2025-12")
    return anom[anom.index >= c.BREAKPOINT].dropna()


def indirect_effect(d, cov):
    """d: array with columns AOD, UV, Ox, covariates."""
    x, m, y, z = d[:, 0], d[:, 1], d[:, 2], d[:, 3:3 + len(cov)]
    one = np.ones(len(d))
    a = np.linalg.lstsq(np.column_stack([one, x, z]), m, rcond=None)[0][1]
    b = np.linalg.lstsq(np.column_stack([one, m, x, z]), y, rcond=None)[0][1]
    return a, b, a * b


def run_models(d, rng):
    values, n = d.values, len(d)
    resamples = rng.integers(0, n, (N_BOOT, n))
    rows = []
    for model, cov, label in MODELS:            # MODELS use the first columns of MET
        a, b, ab = indirect_effect(values, cov)
        low, high = c.ci95([indirect_effect(values[i], cov)[2] for i in resamples])
        rows.append(dict(model=model, covariates=label.replace("\n", " "), n=n, a=a, b=b,
                         indirect=ab, ci_low=low, ci_high=high,
                         ci_excludes_zero=bool(low > 0 or high < 0)))
    return pd.DataFrame(rows)


def main():
    post = post_anomalies()
    detrended = post.apply(lambda s: pd.Series(signal.detrend(s.values), index=s.index))
    rng = np.random.default_rng(SEED)
    panels = {"Original anomalies": run_models(post, rng),
              "Within-period detrended": run_models(detrended, rng)}
    table = pd.concat([p.assign(panel=k) for k, p in panels.items()])
    print(table.drop(columns="covariates").to_string(index=False, float_format="%.4f"))
    c.save_table(table, "Fig8_mediation_values.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
    for k, (ax, (title, p)) in enumerate(zip(axes, panels.items())):
        for x, r in enumerate(p.itertuples()):
            ax.errorbar(x, r.indirect, yerr=[[r.indirect - r.ci_low], [r.ci_high - r.indirect]],
                        fmt="none", ecolor=c.C_OX, elinewidth=1.2, capsize=3, capthick=1.2,
                        zorder=2)
            ax.plot(x, r.indirect, "o", ms=6, mew=1.2, mec=c.C_OX,
                    mfc=c.C_OX if r.ci_excludes_zero else "white", zorder=3)
            # Labels near zero are raised above the zero line
            y_text = r.indirect if abs(r.indirect) > 1 else r.indirect + 0.45
            ax.text(x + 0.12, y_text, c.signed(r.indirect), ha="left", va="center", fontsize=7)
        ax.axhline(0, color="#6B6B6B", linestyle="--", linewidth=0.8, zorder=1)
        ax.set_xticks(range(len(p)), [m[2] for m in MODELS])
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.5, len(p) - 0.3)
        ax.text(0.0, 1.03, title, transform=ax.transAxes, ha="left", va="bottom", fontsize=9)
        c.panel_letter(ax, "ab"[k], -0.16 if k == 0 else -0.06, 1.03, ha="right")
    axes[0].set_ylabel("Indirect effect a \u00d7 b\n(ppb O$_\\mathrm{x}$ per unit AOD)")
    axes[1].legend(handles=[
        Line2D([], [], marker="o", ls="none", mec=c.C_OX, mfc=face, ms=6,
               label=f"95% CI {word} 0") for face, word in ((c.C_OX, "excludes"),
                                                            ("white", "includes"))],
        loc="lower right", handletextpad=0.3)
    fig.subplots_adjust(wspace=0.12)
    c.save_figure(fig, "Fig8.png")


if __name__ == "__main__":
    main()
