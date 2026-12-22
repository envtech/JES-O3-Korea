"""
Text S1 and Table S10 - reliability of meteorological regimes
=============================================================
Exploratory classification of the standardized monthly anomalies of seven ERA5
variables (October 2004-December 2025). The number of K-means clusters is
chosen from 2-6 by the silhouette score. Checks of the classification:
  1. K-means on unstructured Gaussian data with the same covariance (200 sets)
  2. Gaussian mixture model: Bayesian information criterion (BIC)
  3. agreement of K-means with the mixture model and Ward clustering (ARI)
  4. stability of K-means under resampling of months (200 resamples)
  5. comparison of the three leading principal components before and after
     April 2015, which needs no classification
For each classification: Kruskal-Wallis test of the O3 anomaly among groups and
chi-square test of the group frequency before versus after April 2015.

Input : DATA/ERA5/merged_monthly_analysis.csv
Output: RESULTS/TABS/TableS10_{classifications,checks}.csv
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

import common as c

FEATURES = ["T2m_C_anom", "RH_pct_anom", "WS10_ms_anom", "BLH_m_anom", "TCC_fraction_anom",
            "TP_mm_month_anom", "MSLP_hPa_anom"]
SEED_MODEL = 42
SEED_CHECKS = 27
N_CHECKS = 200


def main():
    df = pd.read_csv(c.MERGED_CSV, parse_dates=["date"], encoding="utf-8-sig")
    df = df.sort_values("date").dropna(subset=FEATURES + ["O3_anom"])
    x = StandardScaler().fit_transform(df[FEATURES])
    o3, post = df["O3_anom"].values, (df["date"] >= c.BREAKPOINT).values
    n = len(x)

    # Number of clusters
    silhouette = {}
    for k in range(2, 7):
        labels = KMeans(k, random_state=SEED_MODEL, n_init=50).fit_predict(x)
        silhouette[k] = silhouette_score(x, labels)
    k = max(silhouette, key=silhouette.get)
    checks = [(f"K-means silhouette, K = {i}", s) for i, s in silhouette.items()]

    # Alternative classifications with the same number of groups
    classifications = {
        "K-means": KMeans(k, random_state=SEED_MODEL, n_init=50).fit_predict(x),
        "Gaussian mixture": GaussianMixture(k, random_state=SEED_MODEL, n_init=10).fit_predict(x),
        "Ward": AgglomerativeClustering(k, linkage="ward").fit_predict(x),
    }
    reference = classifications["K-means"]
    rows = []
    for method, labels in classifications.items():
        groups = [o3[labels == g] for g in np.unique(labels)]
        rows.append(dict(
            method=method, n_groups=k, silhouette=silhouette_score(x, labels),
            ARI_with_kmeans=adjusted_rand_score(reference, labels),
            O3_kruskal_wallis_p=stats.kruskal(*groups).pvalue,
            frequency_chi_square_p=stats.chi2_contingency(pd.crosstab(labels, post))[1]))

    # Unstructured data and resampling
    rng = np.random.default_rng(SEED_CHECKS)
    covariance = np.cov(x.T)
    null = []
    for _ in range(N_CHECKS):
        z = rng.multivariate_normal(np.zeros(x.shape[1]), covariance, n)
        null.append(silhouette_score(z, KMeans(2, random_state=0, n_init=10).fit_predict(z)))
    stability = []
    for _ in range(N_CHECKS):
        model = KMeans(2, random_state=0, n_init=10).fit(x[rng.integers(0, n, n)])
        stability.append(adjusted_rand_score(reference, model.predict(x)))
    checks += [("Silhouette of unstructured data, median", np.median(null)),
               ("Share of unstructured sets with silhouette >= observed",
                np.mean(np.array(null) >= silhouette[k])),
               ("ARI under resampling of months, median", np.median(stability))]
    checks += [(f"Gaussian mixture BIC, {i} component(s)",
                GaussianMixture(i, random_state=SEED_MODEL, n_init=10).fit(x).bic(x))
               for i in range(1, 7)]

    # Classification-free comparison
    pca = PCA(3).fit(x)
    pc = pca.transform(x)
    checks.append(("Variance explained by PC1-PC3", pca.explained_variance_ratio_.sum()))
    checks += [(f"Kolmogorov-Smirnov p, PC{i + 1} before vs after",
                stats.ks_2samp(pc[~post, i], pc[post, i]).pvalue) for i in range(3)]

    for table, name in ((pd.DataFrame(rows), "TableS10_classifications.csv"),
                        (pd.DataFrame(checks, columns=["check", "value"]), "TableS10_checks.csv")):
        print(table.to_string(index=False, float_format="%.3f"))
        c.save_table(table, name)


if __name__ == "__main__":
    main()
