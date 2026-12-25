"""Compare models, tune them, choose one, and test it once.

Run: python -m titanic.train
"""
import json
import os
import platform
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import loguniform
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (GroupKFold, RandomizedSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_validate)

from . import data
from .features import build

# scikit-learn 1.10 renames C to alpha; C still works in every pinned version.
warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)
os.environ.setdefault("PYTHONWARNINGS", "ignore::FutureWarning")  # worker processes

ROOT = Path(__file__).resolve().parent.parent
SCORES = ["accuracy", "f1", "roc_auc"]


class WomenSurvive(DummyClassifier):
    """The one-rule baseline: predict 'survived' for women only."""

    def fit(self, x, y):
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, x):
        return (x["Sex"] == "female").astype(int).to_numpy()

    def predict_proba(self, x):
        p = self.predict(x).astype(float)
        return np.column_stack([1 - p, p])


def candidates():
    """Model and the settings to try for it."""
    seed = data.SEED
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=5000),
            {"model__C": loguniform(1e-2, 1e2), "model__class_weight": [None, "balanced"]}),
        "Random Forest": (
            RandomForestClassifier(n_estimators=300, random_state=seed),
            {"model__max_depth": [3, 4, 5, 6, 8, None], "model__min_samples_leaf": [1, 2, 4, 8],
             "model__max_features": ["sqrt", 0.3, 0.5]}),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=seed),
            {"model__n_estimators": [50, 100, 200, 300], "model__learning_rate": loguniform(0.01, 0.2),
             "model__max_depth": [1, 2, 3, 4], "model__subsample": [0.6, 0.8, 1.0],
             "model__min_samples_leaf": [1, 5, 10]}),
    }


def evaluate(model, x, y, cv, **options):
    result = cross_validate(model, x, y, cv=cv, scoring=SCORES, **options)
    out = {}
    for score in SCORES:
        out[score] = float(result[f"test_{score}"].mean())
        out[score + "_sd"] = float(result[f"test_{score}"].std(ddof=1))
    return out


def bootstrap(y, predicted, rounds=5000):
    """95% interval for accuracy: how much luck is in one small test set."""
    rng = np.random.default_rng(data.SEED)
    right = (np.asarray(y) == predicted).astype(float)
    means = right[rng.integers(0, len(right), (rounds, len(right)))].mean(axis=1)
    return [float(v) for v in np.percentile(means, [2.5, 97.5])]


def main(n_iter=25, repeats=5):
    df = data.load()
    x_train, x_test, y_train, y_test = data.split(df)
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=data.SEED)
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=data.SEED)

    rows, tuned = [], {}
    for name, model in [("Majority class", DummyClassifier()), ("Rule: women survive", WomenSurvive())]:
        rows.append({"model": name, "stage": "baseline", **evaluate(model, x_train, y_train, outer)})
    for name, (model, grid) in candidates().items():
        rows.append({"model": name, "stage": "default",
                     **evaluate(build(model), x_train, y_train, outer, n_jobs=-1)})
        search = RandomizedSearchCV(build(model), grid, n_iter=n_iter, cv=inner, scoring="roc_auc",
                                    random_state=data.SEED, n_jobs=-1)
        # Nested CV: tuning happens again inside every outer fold, so this
        # score is not too optimistic.
        nested = StratifiedKFold(n_splits=5, shuffle=True, random_state=data.SEED + 1)
        rows.append({"model": name, "stage": "tuned", **evaluate(search, x_train, y_train, nested)})
        tuned[name] = search.fit(x_train, y_train)
        print(name, "done", flush=True)
    table = pd.DataFrame(rows)

    # Choose by nested ROC AUC. If a simpler model is within one standard
    # error of the best, take the simpler one (they are listed simple first).
    nested = table[table.stage == "tuned"].reset_index(drop=True)
    best = nested.loc[nested.roc_auc.idxmax()]
    limit = best.roc_auc - best.roc_auc_sd / np.sqrt(5)
    chosen = nested[nested.roc_auc >= limit].iloc[0]["model"]
    final = tuned[chosen].best_estimator_

    # Families share tickets. Keeping a ticket inside one fold shows whether
    # the score depends on having relatives in both parts.
    grouped = evaluate(final, x_train, y_train,
                       list(GroupKFold(n_splits=5).split(x_train, y_train, x_train["Ticket"])))

    # The test set is used here for the first and only time.
    predicted, chance = final.predict(x_test), final.predict_proba(x_test)[:, 1]
    test = {
        "accuracy": accuracy_score(y_test, predicted), "accuracy_95": bootstrap(y_test, predicted),
        "precision": precision_score(y_test, predicted), "recall": recall_score(y_test, predicted),
        "f1": f1_score(y_test, predicted), "roc_auc": roc_auc_score(y_test, chance),
        "confusion_matrix": confusion_matrix(y_test, predicted).tolist(),
        "baseline_women_accuracy": accuracy_score(y_test, WomenSurvive().fit(None, None).predict(x_test)),
    }
    importance = permutation_importance(final, x_test, y_test, scoring="roc_auc", n_repeats=50,
                                        random_state=data.SEED)
    importance = pd.DataFrame({"column": x_test.columns, "auc_drop": importance.importances_mean,
                               "sd": importance.importances_std}).sort_values("auc_drop", ascending=False)

    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    table.round(4).to_csv(results / "model_comparison.csv", index=False)
    importance.round(4).to_csv(results / "permutation_importance.csv", index=False)
    x_test.assign(Survived=y_test, chance=chance.round(4), predicted=predicted)[
        ["PassengerId", "Survived", "predicted", "chance"]].to_csv(
        results / "test_predictions.csv", index=False)
    (results / "metrics.json").write_text(json.dumps({
        "train_rows": len(x_train), "test_rows": len(x_test), "chosen_model": chosen,
        "best_settings": {k: {kk.replace("model__", ""): vv for kk, vv in s.best_params_.items()}
                          for k, s in tuned.items()},
        "grouped_by_ticket_cv": grouped, "test": test,
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "pandas": pd.__version__},
    }, indent=2) + "\n")
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(final, ROOT / "models" / "titanic.joblib")
    print(table.round(3).to_string(index=False))
    print("chosen:", chosen)
    print(json.dumps(test, indent=2))
    print(importance.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
