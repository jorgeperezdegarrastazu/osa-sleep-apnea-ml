"""
OSA case study - data preparation and exploratory data analysis.

Starts from the raw Quiron Malaga database, prepares the data following the steps
seen in class, and then runs the EDA for the two supervised problems:
  - regression:     predict the Apnea-Hypopnea Index (AHI) from clinical variables
  - classification: healthy (AHI <= 10) vs severe (AHI >= 30) in male patients

Everything it prints is stored in results_eda.json, and the figures go to figures/.
Run:  python3 01_prepare_and_eda.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "OSA", "DATA", "Info_BDApnea_QuironMalaga.xlsx")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

SEED = 0                                        # every random component uses this
FEATURES = ["Weight", "Height", "Age", "Cervical", "BMI"]
R = {}  # everything I want to quote in the reports


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 1. DATA PREPARATION
# ---------------------------------------------------------------------------
def prepare():
    raw = pd.read_excel(RAW)
    R["raw_rows"], R["raw_cols"] = int(raw.shape[0]), int(raw.shape[1])

    # the columns we can realistically use: simple clinical variables + the target
    cols = {"Patient": "Patient", "Gender": "Gender", "IAH": "IAH", "Peso": "Weight",
            "Talla": "Height", "Edad": "Age", "PerCervical": "Cervical"}
    df = raw[list(cols)].rename(columns=cols)

    # -1 is used as "not measured" in this database, so it is really a missing value
    df = df.replace(-1, np.nan)
    R["missing_after_minus1"] = {c: int(df[c].isna().sum()) for c in df.columns}

    # some columns are read as text because of stray non-numeric entries
    for c in ["IAH", "Weight", "Height", "Age", "Cervical"]:
        bad = pd.to_numeric(df[c], errors="coerce").isna() & df[c].notna()
        if bad.any():
            R.setdefault("non_numeric", {})[c] = [str(v) for v in df.loc[bad, c].unique()[:5]]
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["IAH"] + ["Weight", "Height", "Age", "Cervical"])
    df["Gender"] = df["Gender"].str.strip().str.lower()
    df = df[df["Gender"].isin(["hombre", "mujer"])]
    df["BMI"] = df["Weight"] / (df["Height"] / 100.0) ** 2

    R["clean_rows"] = int(df.shape[0])
    R["gender_counts"] = {k: int(v) for k, v in df["Gender"].value_counts().items()}
    R["describe"] = json.loads(df[["IAH"] + FEATURES].describe().round(2).to_json())
    df.to_excel(os.path.join(HERE, "OSA_DB_prepared.xlsx"), index=False)

    # classification subset: male patients with extreme AHI values
    males = df[df["Gender"] == "hombre"].copy()
    males["OSA"] = np.where(males["IAH"] <= 10, "Healthy",
                            np.where(males["IAH"] >= 30, "Severe", "Mild"))
    extreme = males[males["OSA"] != "Mild"].copy()
    R["males"] = int(len(males))
    R["extreme_rows"] = int(len(extreme))
    R["extreme_balance"] = {k: int(v) for k, v in extreme["OSA"].value_counts().items()}
    extreme.to_excel(os.path.join(HERE, "OSA_extreme_male_prepared.xlsx"), index=False)
    return df, extreme


# ---------------------------------------------------------------------------
# 2. EDA FOR REGRESSION (target: AHI)
# ---------------------------------------------------------------------------
def eda_regression(df):
    # distribution of the target: it is clearly skewed, which matters for linear models
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].hist(df["IAH"], bins=40, color="#2B4C7E")
    ax[0].set_xlabel("AHI")
    ax[0].set_ylabel("patients")
    ax[0].set_title("Distribution of the AHI")
    stats.probplot(df["IAH"], dist="norm", plot=ax[1])
    ax[1].set_title("Q-Q plot of the AHI")
    save(fig, "reg_target.png")
    R["ahi_skew"] = round(float(stats.skew(df["IAH"])), 2)
    R["ahi_shapiro_p"] = float(stats.shapiro(df["IAH"].sample(500, random_state=SEED))[1])

    # correlation of each feature with the target
    corr = {}
    for f in FEATURES:
        pr, pp = stats.pearsonr(df[f], df["IAH"])
        sr, sp = stats.spearmanr(df[f], df["IAH"])
        corr[f] = {"pearson": round(float(pr), 3), "p_pearson": float(pp),
                   "spearman": round(float(sr), 3)}
    R["corr_with_ahi"] = corr

    fig, axes = plt.subplots(1, 5, figsize=(16, 3.2))
    for a, f in zip(axes, FEATURES):
        a.scatter(df[f], df["IAH"], s=6, alpha=0.35, color="#2B4C7E")
        a.set_xlabel(f)
        a.set_title(f"r = {corr[f]['pearson']}", fontsize=10)
    axes[0].set_ylabel("AHI")
    save(fig, "reg_scatter.png")

    # correlation between features (multicollinearity)
    cm = df[FEATURES + ["IAH"]].corr()
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    im = ax.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cm)), cm.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(cm)), cm.columns)
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, f"{cm.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Correlation matrix")
    save(fig, "reg_corr.png")
    R["corr_weight_bmi"] = round(float(cm.loc["Weight", "BMI"]), 2)
    R["corr_weight_cervical"] = round(float(cm.loc["Weight", "Cervical"]), 2)

    # men and women are different populations: check it before mixing them
    gender = {}
    for f in FEATURES + ["IAH"]:
        a = df.loc[df["Gender"] == "hombre", f]
        b = df.loc[df["Gender"] == "mujer", f]
        t, p = stats.ttest_ind(a, b, equal_var=False)
        gender[f] = {"men_mean": round(float(a.mean()), 1), "women_mean": round(float(b.mean()), 1),
                     "p": float(p)}
    R["gender_tests"] = gender

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    data = [df.loc[df["Gender"] == "hombre", "IAH"], df.loc[df["Gender"] == "mujer", "IAH"]]
    ax.boxplot(data, tick_labels=["men", "women"])
    ax.set_ylabel("AHI")
    ax.set_title("AHI by gender")
    save(fig, "reg_gender.png")


# ---------------------------------------------------------------------------
# 3. EDA FOR CLASSIFICATION (healthy vs severe, male patients)
# ---------------------------------------------------------------------------
def eda_classification(ex):
    y = (ex["OSA"] == "Severe").astype(int)

    # per-class distribution of every feature + statistical test + effect size
    tests = {}
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.4))
    for a, f in zip(axes, FEATURES):
        h = ex.loc[y == 0, f]
        s = ex.loc[y == 1, f]
        t, p = stats.ttest_ind(h, s, equal_var=False)
        u, pu = stats.mannwhitneyu(h, s)
        pooled = np.sqrt(((len(h) - 1) * h.var() + (len(s) - 1) * s.var()) / (len(h) + len(s) - 2))
        d = (s.mean() - h.mean()) / pooled
        tests[f] = {"healthy_mean": round(float(h.mean()), 1), "severe_mean": round(float(s.mean()), 1),
                    "p_ttest": float(p), "p_mannwhitney": float(pu), "cohen_d": round(float(d), 2),
                    "shapiro_p_healthy": float(stats.shapiro(h)[1])}
        a.boxplot([h, s], tick_labels=["Healthy", "Severe"])
        a.set_title(f"{f}  (d = {tests[f]['cohen_d']})", fontsize=10)
    save(fig, "clf_boxplots.png")
    R["clf_tests"] = tests

    # how the probability of being severe changes along each feature
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))
    for a, f in zip(axes, ["Cervical", "BMI", "Age"]):
        bins = pd.qcut(ex[f], 5, duplicates="drop")
        prob = y.groupby(bins, observed=True).mean()
        a.bar(range(len(prob)), prob.values, color="#1F6F66")
        a.set_xticks(range(len(prob)), [f"{iv.left:.0f}-{iv.right:.0f}" for iv in prob.index],
                     rotation=30, fontsize=8)
        a.set_ylim(0, 1)
        a.set_title(f"P(Severe) along {f}", fontsize=10)
    save(fig, "clf_conditional.png")

    # can two features separate the classes? and what does PCA show?
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    Xs = StandardScaler().fit_transform(ex[FEATURES])
    pca = PCA().fit(Xs)
    Z = pca.transform(Xs)
    R["pca_var"] = [round(float(v), 3) for v in pca.explained_variance_ratio_]
    R["pca_loadings_pc1"] = {f: round(float(v), 2) for f, v in zip(FEATURES, pca.components_[0])}

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for lab, m, c in [(0, "o", "#2B7A78"), (1, "^", "#A8402B")]:
        ax[0].scatter(ex.loc[y == lab, "Cervical"], ex.loc[y == lab, "BMI"], s=18, alpha=0.6,
                      marker=m, color=c, label="Severe" if lab else "Healthy")
        ax[1].scatter(Z[y == lab, 0], Z[y == lab, 1], s=18, alpha=0.6, marker=m, color=c,
                      label="Severe" if lab else "Healthy")
    ax[0].set_xlabel("Cervical perimeter")
    ax[0].set_ylabel("BMI")
    ax[0].set_title("The two most relevant features")
    ax[0].legend(fontsize=8)
    ax[1].set_xlabel("PC1")
    ax[1].set_ylabel("PC2")
    ax[1].set_title("PCA projection")
    ax[1].legend(fontsize=8)
    ax[2].plot(range(1, 6), np.cumsum(pca.explained_variance_ratio_), "o-", color="#2B4C7E")
    ax[2].set_xlabel("components")
    ax[2].set_ylabel("cumulative variance")
    ax[2].set_ylim(0, 1.02)
    ax[2].set_title("Explained variance")
    save(fig, "clf_pca.png")

    # mutual information: a non-linear look at feature relevance
    from sklearn.feature_selection import mutual_info_classif
    mi = mutual_info_classif(ex[FEATURES], y, random_state=SEED)
    R["mutual_info"] = {f: round(float(v), 3) for f, v in zip(FEATURES, mi)}


# ---------------------------------------------------------------------------
# 4. UNSUPERVISED LOOK AT THE WHOLE DATASET
# ---------------------------------------------------------------------------
def unsupervised(df):
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    X = df[FEATURES]
    Xs = StandardScaler().fit_transform(X)
    inertia, sil = [], []
    ks = range(2, 8)
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xs)
        inertia.append(km.inertia_)
        sil.append(silhouette_score(Xs, km.labels_))
    R["kmeans_silhouette"] = {int(k): round(float(s), 3) for k, s in zip(ks, sil)}

    k_best = 3
    km = KMeans(n_clusters=k_best, n_init=10, random_state=SEED).fit(Xs)
    Z = PCA(n_components=2).fit_transform(Xs)
    prof = df.groupby(km.labels_)[FEATURES + ["IAH"]].mean().round(1)
    R["cluster_profiles"] = json.loads(prof.to_json())
    R["cluster_sizes"] = {int(k): int(v) for k, v in pd.Series(km.labels_).value_counts().items()}

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
    ax[0].plot(list(ks), inertia, "o-", color="#2B4C7E")
    ax[0].set_xlabel("k")
    ax[0].set_ylabel("inertia")
    ax[0].set_title("Elbow")
    ax[1].plot(list(ks), sil, "s-", color="#A8402B")
    ax[1].set_xlabel("k")
    ax[1].set_ylabel("silhouette")
    ax[1].set_title("Silhouette")
    sc = ax[2].scatter(Z[:, 0], Z[:, 1], c=km.labels_, cmap="viridis", s=10, alpha=0.7)
    ax[2].set_xlabel("PC1")
    ax[2].set_ylabel("PC2")
    ax[2].set_title(f"k-means with k = {k_best} (PCA plane)")
    save(fig, "unsup_kmeans.png")

    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.boxplot([df.loc[km.labels_ == c, "IAH"] for c in range(k_best)],
               tick_labels=[f"cluster {c}" for c in range(k_best)])
    ax.set_ylabel("AHI")
    ax.set_title("AHI per cluster (not used to build them)")
    save(fig, "unsup_clusters_ahi.png")


if __name__ == "__main__":
    df, extreme = prepare()
    eda_regression(df)
    eda_classification(extreme)
    unsupervised(df)
    with open(os.path.join(HERE, "results_eda.json"), "w") as f:
        json.dump(R, f, indent=2)
    print(json.dumps({k: R[k] for k in ["raw_rows", "clean_rows", "gender_counts", "males",
                                        "extreme_rows", "extreme_balance"]}, indent=2))
    print("figures ->", FIG)
