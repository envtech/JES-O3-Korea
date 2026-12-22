"""
Fig. 9 - Time-aware prediction of UV with XGBoost and SHAP importance
=====================================================================
(a) Out-of-sample R2 of each expanding-window fold: meteorology only versus
    meteorology + AOD
(b) Mean absolute out-of-fold SHAP value of the meteorology + AOD model

The figure is drawn from the archived model run used in the article.
TABLE_S9_UV_PREDICTION.py trains the same models again.

Input : DATA/XAI/UV_model_performance.csv
        DATA/XAI/UV_MetPlusAOD_oof_shap_importance.csv
Output: RESULTS/FIGS/Fig9.png
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import common as c

FOLDS = [f"Fold_{i}" for i in range(1, 6)]
MODELS = [("UV_MetOnly", "Meteorology only", "o", "#4D4D4D"),
          ("UV_MetPlusAOD", "Meteorology + AOD", "s", "#1F4E9E")]
LABELS = {"TCC_fraction_anom": "TCC", "TP_mm_month_anom": "Precipitation",
          "T2m_C_anom": "T2m", "RH_pct_anom": "RH", "AOD_anom": "AOD",
          "BLH_m_anom": "BLH", "WS10_ms_anom": "WS10", "MSLP_hPa_anom": "MSLP"}
c.set_style(**{"xtick.labelsize": 8, "ytick.labelsize": 8})


def main():
    xai = c.DATA / "XAI"
    r2 = (pd.read_csv(xai / "UV_model_performance.csv", encoding="utf-8-sig")
          .pivot(index="fold", columns="model", values="R2"))
    shap = pd.read_csv(xai / "UV_MetPlusAOD_oof_shap_importance.csv", encoding="utf-8-sig")
    if r2.loc[FOLDS].isna().any().any() or set(shap["feature"]) != set(LABELS):
        raise ValueError("Archived output must hold five folds and eight features.")
    shap = shap.sort_values("mean_abs_OOF_SHAP", ascending=False)

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.2, 3.0),
                                     gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.45))
    x = np.arange(len(FOLDS))
    for model, name, marker, color in MODELS:
        pooled = r2.loc["POOLED_OOF", model]
        ax_a.plot(x, r2.loc[FOLDS, model], marker=marker, color=color, lw=1.4, ms=5,
                  label=f"{name} (pooled R$^2$ = {pooled:.3f})")
        print(f"  {name}: pooled R2 = {pooled:.3f}")
    ax_a.axhline(0, color="#6B6B6B", ls="--", lw=0.8)
    ax_a.set_xticks(x, [f"F{i + 1}" for i in x])
    ax_a.set_xlabel("Expanding-window validation fold")
    ax_a.set_ylabel("Out-of-sample R$^2$ (UV)")
    ax_a.set_ylim(-0.03, 0.72)
    ax_a.legend(loc="upper left", handlelength=1.6, borderaxespad=0.1)
    c.panel_letter(ax_a, "a", -0.17, 1.03)

    y, value = np.arange(len(shap)), shap["mean_abs_OOF_SHAP"]
    ax_b.barh(y, value, height=0.7,
              color=["#1F4E9E" if f == "AOD_anom" else "#BDBDBD" for f in shap["feature"]])
    for yi, v in zip(y, value):
        ax_b.text(v + 0.03, yi, f"{v:.2f}", va="center", fontsize=7)
    ax_b.set_yticks(y, shap["feature"].map(LABELS))
    ax_b.invert_yaxis()
    ax_b.tick_params(axis="y", length=0)
    ax_b.set_xlim(0, value.max() * 1.18)
    ax_b.set_xlabel("Mean |out-of-fold SHAP| (mW m$^{-2}$)")
    c.panel_letter(ax_b, "b", -0.30, 1.03)
    c.save_figure(fig, "Fig9.png")


if __name__ == "__main__":
    main()
