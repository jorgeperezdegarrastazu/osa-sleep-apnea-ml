"""
OSA case study - model development and evaluation.

Two supervised problems, both evaluated with nested (double loop) cross-validation,
as in the example notebook of the course:
  - classification: healthy vs severe OSA in male patients
  - regression:     predict the AHI from the clinical variables

The inner loop tunes the hyperparameters, the outer loop estimates the performance
on data the tuning never saw. Results go to results_models.json and figures/.
Run:  python3 02_models.py
"""
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (GradientBoostingClassifier, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
FEATURES = ["Weight", "Height", "Age", "Cervical", "BMI"]
SEED = 0                                        # same seed as the EDA script
R = {}


def pipe(model):
    """Scaling inside the pipeline, so it is fitted only on the training part of each fold."""
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


# ---------------------------------------------------------------------------
# CLASSIFICATION
# ---------------------------------------------------------------------------
CLASSIFIERS = {
    "Baseline (most frequent)": (pipe(DummyClassifier(strategy="most_frequent")), {}),
    "Logistic regression": (pipe(LogisticRegression(max_iter=2000)),
                            {"model__C": [0.01, 0.1, 1, 10]}),
    "LDA": (pipe(LinearDiscriminantAnalysis()), {}),
    "k-NN": (pipe(KNeighborsClassifier()), {"model__n_neighbors": [5, 11, 21, 31]}),
    "SVM (RBF)": (pipe(SVC(probability=True, random_state=SEED)),
                  {"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.1]}),
    "Decision tree": (pipe(DecisionTreeClassifier(random_state=SEED)),
                      {"model__max_depth": [2, 3, 5, None], "model__min_samples_leaf": [1, 5, 10]}),
    "Random forest": (pipe(RandomForestClassifier(random_state=SEED, n_estimators=300)),
                      {"model__max_depth": [3, 5, None], "model__min_samples_leaf": [1, 3]}),
    "Gradient boosting": (pipe(GradientBoostingClassifier(random_state=SEED)),
                          {"model__max_depth": [2, 3], "model__n_estimators": [100, 300]}),
}


def classification():
    df = pd.read_excel(os.path.join(HERE, "OSA_extreme_male_prepared.xlsx"))
    X = df[FEATURES].values
    y = (df["OSA"] == "Severe").astype(int).values
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    results, curves = {}, {}
    for name, (model, grid) in CLASSIFIERS.items():
        folds, oof_prob, oof_pred = [], np.zeros(len(y)), np.zeros(len(y), dtype=int)
        chosen = []
        for tr, te in outer.split(X, y):
            if grid:
                inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
                search = GridSearchCV(model, grid, scoring="roc_auc", cv=inner, n_jobs=-1)
                search.fit(X[tr], y[tr])
                best = search.best_estimator_
                chosen.append({k.replace("model__", ""): v for k, v in search.best_params_.items()})
            else:
                best = model.fit(X[tr], y[tr])
            prob = best.predict_proba(X[te])[:, 1]
            pred = (prob >= 0.5).astype(int)
            oof_prob[te], oof_pred[te] = prob, pred
            tn, fp, fn, tp = confusion_matrix(y[te], pred, labels=[0, 1]).ravel()
            folds.append({
                "accuracy": (tp + tn) / len(te),
                "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
                "specificity": tn / (tn + fp) if tn + fp else np.nan,
                "precision": tp / (tp + fp) if tp + fp else np.nan,
                "f1": f1_score(y[te], pred, zero_division=0),
                "auc": roc_auc_score(y[te], prob) if len(set(y[te])) > 1 else np.nan,
            })
        m = pd.DataFrame(folds)
        results[name] = {k: [round(float(m[k].mean()), 3), round(float(m[k].std()), 3)] for k in m}
        results[name]["best_params"] = chosen
        cm = confusion_matrix(y, oof_pred, labels=[0, 1])
        results[name]["confusion_oof"] = cm.tolist()
        curves[name] = roc_curve(y, oof_prob)[:2]
        print(f"  {name:26s} AUC {results[name]['auc'][0]:.3f} ± {results[name]['auc'][1]:.3f}"
              f"   acc {results[name]['accuracy'][0]:.3f}   sens {results[name]['sensitivity'][0]:.3f}")

    R["classification"] = results

    # ROC curves of the out-of-fold predictions
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    for name in ["Logistic regression", "LDA", "SVM (RBF)", "Random forest", "Gradient boosting"]:
        fpr, tpr = curves[name]
        ax.plot(fpr, tpr, lw=1.6, label=f"{name} (AUC {results[name]['auc'][0]:.2f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("True positive rate (sensitivity)")
    ax.set_title("ROC curves, out-of-fold predictions")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "clf_roc.png"), dpi=150)
    plt.close(fig)

    # confusion matrix of the best model by AUC (excluding the baseline)
    best_name = max((n for n in results if "Baseline" not in n),
                    key=lambda n: results[n]["auc"][0])
    R["best_classifier"] = best_name
    cm = np.array(results[best_name]["confusion_oof"])
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14)
    ax.set_xticks([0, 1], ["Pred. Healthy", "Pred. Severe"])
    ax.set_yticks([0, 1], ["Healthy", "Severe"])
    ax.set_title(f"{best_name}")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "clf_confusion.png"), dpi=150)
    plt.close(fig)

    # which variables does the model rely on?
    lr = pipe(LogisticRegression(max_iter=2000, C=1)).fit(X, y)
    rf = pipe(RandomForestClassifier(random_state=SEED, n_estimators=300)).fit(X, y)
    R["logreg_coefficients"] = {f: round(float(c), 2)
                                for f, c in zip(FEATURES, lr.named_steps["model"].coef_[0])}
    R["rf_importances"] = {f: round(float(v), 3)
                           for f, v in zip(FEATURES, rf.named_steps["model"].feature_importances_)}


# ---------------------------------------------------------------------------
# REGRESSION
# ---------------------------------------------------------------------------
REGRESSORS = {
    "Baseline (mean)": (pipe(DummyRegressor(strategy="mean")), {}),
    "Linear regression": (pipe(LinearRegression()), {}),
    "Ridge": (pipe(Ridge()), {"model__alpha": [0.1, 1, 10, 100]}),
    "Lasso": (pipe(Lasso(max_iter=5000)), {"model__alpha": [0.01, 0.1, 1, 10]}),
    "k-NN": (pipe(KNeighborsRegressor()), {"model__n_neighbors": [5, 11, 21, 31]}),
    "Decision tree": (pipe(DecisionTreeRegressor(random_state=SEED)),
                      {"model__max_depth": [2, 3, 5, None], "model__min_samples_leaf": [5, 10, 20]}),
    "Random forest": (pipe(RandomForestRegressor(random_state=SEED, n_estimators=300)),
                      {"model__max_depth": [5, None], "model__min_samples_leaf": [1, 5]}),
}


def regression():
    df = pd.read_excel(os.path.join(HERE, "OSA_DB_prepared.xlsx"))
    df = df[df["Gender"] == "hombre"]          # same population as the classification problem
    X, y = df[FEATURES].values, df["IAH"].values
    outer = KFold(n_splits=5, shuffle=True, random_state=SEED)
    R["regression_n"] = int(len(y))

    results, oof_best = {}, None
    for name, (model, grid) in REGRESSORS.items():
        folds, oof = [], np.zeros(len(y))
        for tr, te in outer.split(X):
            if grid:
                search = GridSearchCV(model, grid, scoring="neg_mean_absolute_error",
                                      cv=KFold(5, shuffle=True, random_state=SEED), n_jobs=-1)
                search.fit(X[tr], y[tr])
                best = search.best_estimator_
            else:
                best = model.fit(X[tr], y[tr])
            pred = best.predict(X[te])
            oof[te] = pred
            folds.append({"mae": mean_absolute_error(y[te], pred),
                          "rmse": float(np.sqrt(mean_squared_error(y[te], pred))),
                          "r2": r2_score(y[te], pred)})
        m = pd.DataFrame(folds)
        results[name] = {k: [round(float(m[k].mean()), 3), round(float(m[k].std()), 3)] for k in m}
        if name == "Linear regression":
            oof_best = oof.copy()
        print(f"  {name:22s} MAE {results[name]['mae'][0]:.2f}   RMSE {results[name]['rmse'][0]:.2f}"
              f"   R2 {results[name]['r2'][0]:.3f}")
    R["regression"] = results
    R["ahi_std"] = round(float(np.std(y)), 2)

    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
    ax[0].scatter(y, oof_best, s=10, alpha=0.4, color="#2B4C7E")
    lims = [0, max(y.max(), oof_best.max())]
    ax[0].plot(lims, lims, "k--", lw=1)
    ax[0].set_xlabel("True AHI")
    ax[0].set_ylabel("Predicted AHI")
    ax[0].set_title("Linear regression, out-of-fold predictions")
    ax[1].scatter(oof_best, y - oof_best, s=10, alpha=0.4, color="#A8402B")
    ax[1].axhline(0, color="k", lw=1)
    ax[1].set_xlabel("Predicted AHI")
    ax[1].set_ylabel("Residual")
    ax[1].set_title("Residuals")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "reg_predictions.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    print("CLASSIFICATION (healthy vs severe, male patients)")
    classification()
    print("\nREGRESSION (AHI, male patients)")
    regression()
    with open(os.path.join(HERE, "results_models.json"), "w") as f:
        json.dump(R, f, indent=2)
    print("\nbest classifier:", R["best_classifier"])
