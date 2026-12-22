"""
Table S9 (a, c) and models of Fig. 9 - time-aware prediction of UV
==================================================================
Two nested XGBoost models predict the monthly UV anomaly:
  MetOnly     seven ERA5 anomalies
  MetPlusAOD  the same seven anomalies and the AOD anomaly
Validation uses five expanding windows, so that a model is always tested on
months after its training period. SHAP values are computed only for held-out
months; they describe predictive attribution, not causal effects.

Uncertainty of the gain in R2 from adding AOD:
  * moving-block bootstrap of the paired out-of-fold predictions (10000
    resamples; blocks of 1, 3, 6 and 12 months)
  * Diebold-Mariano test on squared errors with Newey-West variance
  * t-interval of the five fold-level gains of the archived run

The archived run in DATA/XAI (Fig. 9 and Table S9a) gave pooled R2 values of
0.427 and 0.429. Row and column subsampling depends on the XGBoost version and
the platform, so a new run is close but not identical. XGBoost 3.4.1 on Linux
gives 0.432 and 0.437, the run used for Table S9c.

Input : DATA/ERA5/merged_monthly_analysis.csv, DATA/XAI/UV_model_performance.csv
Output: RESULTS/TABS/TableS9_{performance,predictions,shap_importance,
        r2_gain_uncertainty}.csv
"""
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import stats

import common as c

MET = ["T2m_C_anom", "RH_pct_anom", "WS10_ms_anom", "BLH_m_anom", "TCC_fraction_anom",
       "TP_mm_month_anom", "MSLP_hPa_anom"]
MODELS = {"UV_MetOnly": MET, "UV_MetPlusAOD": MET + ["AOD_anom"]}
TARGET = "UV_anom"

# One fixed configuration of shallow, regularized trees for all models and folds
PARAMETERS = dict(n_estimators=250, learning_rate=0.02, max_depth=2, min_child_weight=2,
                  subsample=0.85, colsample_bytree=0.85, reg_alpha=0.10, reg_lambda=5.0,
                  objective="reg:squarederror", random_state=42)

# First and last year of each test period; training uses all earlier months
FOLDS = {"Fold_1": (2012, 2014), "Fold_2": (2015, 2017), "Fold_3": (2018, 2020),
         "Fold_4": (2021, 2023), "Fold_5": (2024, 2025)}

N_BOOT = 10000
SEED_BOOT = 25


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def scores(d):
    """`baseline` is the mean of the training period."""
    error, baseline = d["observed"] - d["predicted"], d["observed"] - d["baseline"]
    return dict(n_test=len(d), R2=r2(d["observed"], d["predicted"]),
                RMSE=np.sqrt(np.mean(error ** 2)), MAE=error.abs().mean(),
                Baseline_RMSE=np.sqrt(np.mean(baseline ** 2)),
                MSE_skill=1 - np.mean(error ** 2) / np.mean(baseline ** 2))


def out_of_fold(df, features):
    """Predictions and SHAP values for the held-out months of every fold."""
    predictions, shap = [], []
    for fold, (first, last) in FOLDS.items():
        train = df[df.index.year < first]
        test = df[(df.index.year >= first) & (df.index.year <= last)]
        model = xgb.XGBRegressor(**PARAMETERS).fit(train[features], train[TARGET])
        predictions.append(pd.DataFrame(dict(
            fold=fold, observed=test[TARGET], predicted=model.predict(test[features]),
            baseline=train[TARGET].mean())))
        # TreeSHAP values; the last column is the model's expected value
        values = model.get_booster().predict(
            xgb.DMatrix(test[features]), pred_contribs=True)[:, :-1]
        shap.append(pd.DataFrame(values, index=test.index, columns=features))
    return pd.concat(predictions), pd.concat(shap)


def diebold_mariano(d, lag):
    """Two-sided p-value for a zero mean of the loss differences d."""
    n, e = len(d), d - d.mean()
    autocov = [np.mean(e[k:] * e[:n - k]) for k in range(lag + 1)]
    variance = autocov[0] + 2 * sum((1 - k / (lag + 1)) * autocov[k] for k in range(1, lag + 1))
    return 2 * stats.norm.sf(abs(d.mean() / np.sqrt(variance / n)))


def gain_uncertainty(y, met, aod):
    gain = r2(y, aod) - r2(y, met)
    rng = np.random.default_rng(SEED_BOOT)
    rows = []
    for block in (1, 3, 6, 12):
        boot = np.empty(N_BOOT)
        for k in range(N_BOOT):
            i = c.block_index(len(y), 1, rng, block)[0]
            boot[k] = r2(y[i], aod[i]) - r2(y[i], met[i])
        low, high = c.ci95(boot)
        rows.append(dict(method="Block bootstrap", setting=f"{block}-month blocks",
                         gain=gain, ci_low=low, ci_high=high))
    loss = (y - aod) ** 2 - (y - met) ** 2
    for lag in (0, 3, 12):
        rows.append(dict(method="Diebold-Mariano", setting=f"lag {lag}",
                         p_value=diebold_mariano(loss, lag)))
    archived = (pd.read_csv(c.DATA / "XAI" / "UV_model_performance.csv", encoding="utf-8-sig")
                .pivot(index="fold", columns="model", values="R2").loc[list(FOLDS)])
    g = archived["UV_MetPlusAOD"] - archived["UV_MetOnly"]
    half = stats.t.ppf(0.975, len(g) - 1) * g.std() / np.sqrt(len(g))
    rows.append(dict(method="t-interval of fold gains", setting="archived run", gain=g.mean(),
                     ci_low=g.mean() - half, ci_high=g.mean() + half))
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(c.MERGED_CSV, parse_dates=["date"], encoding="utf-8-sig")
    df = df.set_index("date").sort_index().dropna(subset=[TARGET, "AOD_anom"] + MET)
    print(f"XGBoost {xgb.__version__}")

    performance, predictions, importance = [], {}, []
    for name, features in MODELS.items():
        predictions[name], shap = out_of_fold(df, features)
        for fold, d in predictions[name].groupby("fold"):
            performance.append(dict(model=name, fold=fold, **scores(d)))
        performance.append(dict(model=name, fold="POOLED_OOF", **scores(predictions[name])))
        importance.append(pd.DataFrame(dict(
            model=name, feature=features, mean_abs_OOF_SHAP=shap.abs().mean().values,
            mean_signed_OOF_SHAP=shap.mean().values))
            .sort_values("mean_abs_OOF_SHAP", ascending=False))
    performance = pd.DataFrame(performance).assign(xgboost_version=xgb.__version__)
    importance = pd.concat(importance)
    met, aod = predictions.values()
    gain = gain_uncertainty(met["observed"].values, met["predicted"].values,
                            aod["predicted"].values)

    print(performance.pivot(index="fold", columns="model", values="R2").round(3).to_string())
    print(importance.to_string(index=False, float_format="%.3f"))
    print(gain.to_string(index=False, float_format="%.3f"))
    c.save_table(performance, "TableS9_performance.csv")
    c.save_table(pd.concat([p.reset_index().assign(model=m) for m, p in predictions.items()]),
                 "TableS9_predictions.csv")
    c.save_table(importance, "TableS9_shap_importance.csv")
    c.save_table(gain, "TableS9_r2_gain_uncertainty.csv")


if __name__ == "__main__":
    main()
