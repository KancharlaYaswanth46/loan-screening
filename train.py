"""Compare models that predict loan approval, then audit the best for bias.

The model and its decision threshold are chosen with cross-validation on the
training split. The test split is only used for the final scores and the audit.
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix,
                             roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_predict, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from loans import (CATEGORICAL, FEATURES, FIGURES, MODEL_PATH, NUMERIC, REPORTS,
                   load_data)

SEED = 42
# (attribute, group compared, reference group)
COMPARISONS = [("race", "Black or African American", "White"),
               ("race", "Asian", "White"),
               ("sex", "Female", "Male")]


def build(model):
    return Pipeline([("prep", ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])),
        ("model", model)])


CANDIDATES = {
    "Logistic Regression": (LogisticRegression(max_iter=2000),
                            {"model__C": [0.01, 0.1, 1]}),
    "Random Forest": (RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1),
                      {"model__min_samples_leaf": [3, 10], "model__max_features": [0.3, 0.6]}),
    "XGBoost": (XGBClassifier(n_estimators=250, learning_rate=0.05, subsample=0.8,
                              colsample_bytree=0.8, eval_metric="logloss",
                              random_state=SEED, n_jobs=1),
                {"model__max_depth": [2, 3, 4], "model__min_child_weight": [1, 10]}),
}


def best_threshold(y, prob):
    """Threshold with the best balanced accuracy (denials and approvals count equally)."""
    grid = np.arange(0.30, 0.96, 0.01)
    return float(max(grid, key=lambda t: balanced_accuracy_score(y, prob >= t)))


def scores(y, prob, threshold):
    pred = (prob >= threshold).astype(int)
    (tn, fp), (fn, tp) = confusion_matrix(y, pred)
    return {"roc_auc": float(roc_auc_score(y, prob)),
            "accuracy": float((tp + tn) / len(y)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "approved_found": float(tp / (tp + fn)),
            "denied_found": float(tn / (tn + fp)),
            "confusion": [[int(tn), int(fp)], [int(fn), int(tp)]]}


def audit(data, pred, seed=SEED):
    """Compare groups. Equal-opportunity gap = difference in the share of truly
    approved applicants that the model also approves; 95% interval by bootstrap."""
    y, pred, rng = data["approved"].to_numpy(), np.asarray(pred), np.random.default_rng(seed)
    out = []
    for attr, group, ref in COMPARISONS:
        g, r = (np.flatnonzero(data[attr] == v) for v in (group, ref))
        rate = lambda i: pred[i].mean()
        tpr = lambda i: pred[i][y[i] == 1].mean()
        boot = []
        for _ in range(1000):
            a, b = rng.choice(g, len(g)), rng.choice(r, len(r))
            boot.append(tpr(a) - tpr(b))
        out.append({"group": group, "reference": ref, "n_group": len(g), "n_reference": len(r),
                    "actual_rate_group": float(y[g].mean()), "actual_rate_reference": float(y[r].mean()),
                    "model_rate_group": float(rate(g)), "model_rate_reference": float(rate(r)),
                    "impact_ratio": float(rate(g) / rate(r)),
                    "opportunity_gap": float(tpr(g) - tpr(r)),
                    "gap_low": float(np.percentile(boot, 2.5)),
                    "gap_high": float(np.percentile(boot, 97.5))})
    return out


def reweighing(data, attr="race"):
    """Kamiran & Calders weights: make group and outcome independent in training."""
    group, y = data[attr], data["approved"]
    p_group, p_y = group.map(group.value_counts(normalize=True)), y.map(y.value_counts(normalize=True))
    joint = data.groupby([attr, "approved"])["approved"].transform("size") / len(data)
    return (p_group * p_y / joint).to_numpy()


def main():
    df, steps = load_data()
    train, test = train_test_split(df, test_size=0.2, stratify=df["approved"], random_state=SEED)
    y_train, y_test = train["approved"], test["approved"]
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    results, fitted = {}, {}
    for name, (model, grid) in CANDIDATES.items():
        search = GridSearchCV(build(model), grid, cv=cv, scoring="roc_auc", n_jobs=4)
        search.fit(train[FEATURES], y_train)
        oof = cross_val_predict(search.best_estimator_, train[FEATURES], y_train, cv=cv,
                                method="predict_proba", n_jobs=4)[:, 1]
        threshold = best_threshold(y_train, oof)
        fitted[name] = search.best_estimator_
        prob = search.predict_proba(test[FEATURES])[:, 1]
        results[name] = {
            "params": {k.removeprefix("model__"): v for k, v in search.best_params_.items()},
            "threshold": threshold, "cv_auc": float(search.best_score_),
            "cv_auc_std": float(search.cv_results_["std_test_score"][search.best_index_]),
            "cv_balanced_accuracy": float(balanced_accuracy_score(y_train, oof >= threshold)),
            "test": scores(y_test, prob, threshold)}
    best = max(results, key=lambda n: results[n]["cv_auc"])
    pipe, threshold = fitted[best], results[best]["threshold"]
    prob = pipe.predict_proba(test[FEATURES])[:, 1]

    # Mitigation: same model and settings, retrained with reweighed examples.
    weights = reweighing(train)
    fair = build(CANDIDATES[best][0]).set_params(
        **{f"model__{k}": v for k, v in results[best]["params"].items()})
    oof = np.zeros(len(train))
    for a, b in cv.split(train, y_train):
        fold = train.iloc[a]
        fair.fit(fold[FEATURES], y_train.iloc[a], model__sample_weight=reweighing(fold))
        oof[b] = fair.predict_proba(train.iloc[b][FEATURES])[:, 1]
    fair_threshold = best_threshold(y_train, oof)
    fair.fit(train[FEATURES], y_train, model__sample_weight=weights)
    fair_prob = fair.predict_proba(test[FEATURES])[:, 1]

    MODEL_PATH.parent.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    joblib.dump({"name": best, "pipeline": pipe, "threshold": threshold}, MODEL_PATH, compress=3)
    report = {
        "steps": steps, "approval_rate": float(df["approved"].mean()),
        "n_train": len(train), "n_test": len(test), "selected": best, "models": results,
        "fairness": {
            "original": {"scores": scores(y_test, prob, threshold),
                         "audit": audit(test, prob >= threshold)},
            "reweighed": {"threshold": fair_threshold,
                          "scores": scores(y_test, fair_prob, fair_threshold),
                          "audit": audit(test, fair_prob >= fair_threshold)}}}
    (REPORTS / "metrics.json").write_text(json.dumps(report, indent=2))

    # What the model relies on: drop in test AUC when one feature is shuffled.
    from sklearn.inspection import permutation_importance
    imp = permutation_importance(pipe, test[FEATURES], y_test, scoring="roc_auc",
                                 n_repeats=5, random_state=SEED, n_jobs=4)
    order = pd.Series(imp.importances_mean, FEATURES).sort_values()
    order[::-1].rename("auc_drop").to_csv(REPORTS / "importance.csv", index_label="feature")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh([c.replace("_", " ") for c in order.index], order.values, color="#2a78d6")
    ax.set_xlabel("Drop in ROC AUC when the feature is shuffled")
    fig.tight_layout(); fig.savefig(FIGURES / "importance.png", dpi=130)

    print(steps, "approval rate", round(df["approved"].mean(), 3))
    for n, m in results.items():
        t = m["test"]
        print(f"{n:<20} cvAUC {m['cv_auc']:.3f}±{m['cv_auc_std']:.3f} thr {m['threshold']:.2f} "
              f"test AUC {t['roc_auc']:.3f} acc {t['accuracy']:.3f} bal {t['balanced_accuracy']:.3f} "
              f"denied found {t['denied_found']:.3f} approved found {t['approved_found']:.3f} {m['params']}")
    print("Selected:", best)
    for n, f in report["fairness"].items():
        s = f["scores"]
        print(n, f"AUC {s['roc_auc']:.3f} bal {s['balanced_accuracy']:.3f}")
        for a in f["audit"]:
            print(f"  {a['group']} vs {a['reference']} (n={a['n_group']}/{a['n_reference']}): actual "
                  f"{a['actual_rate_group']:.3f}/{a['actual_rate_reference']:.3f} model "
                  f"{a['model_rate_group']:.3f}/{a['model_rate_reference']:.3f} ratio {a['impact_ratio']:.2f} "
                  f"gap {a['opportunity_gap']:+.3f} [{a['gap_low']:+.3f},{a['gap_high']:+.3f}]")


if __name__ == "__main__":
    main()
