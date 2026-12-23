"""Tune the three models with grid searches and evaluate once on a held-out test set.

Split: 60% train, 20% validation, 20% test, stratified, seed 42.
  - grid searches use 3-fold cross-validation on the training set only
  - the decision threshold of each model and of the ensemble is chosen on the validation set
  - the test set is scored once, at the end, with those thresholds

Usage:
    python tune_and_evaluate.py [path/to/creditcard.csv]

Writes results/tuned_results.json and results/tuned_results.png.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEED = 42
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/creditcard.csv")
OUT = Path("results")
N_JOBS = 8

GRIDS = {
    "Random Forest": (
        RandomForestClassifier(n_estimators=150, random_state=SEED, n_jobs=1),
        {
            "max_depth": [8, 12, None],
            "min_samples_leaf": [1, 3],
            "class_weight": ["balanced", "balanced_subsample"],
        },
    ),
    "XGBoost": (
        XGBClassifier(n_estimators=300, subsample=0.8, tree_method="hist",
                      eval_metric="aucpr", random_state=SEED, n_jobs=1),
        {
            "max_depth": [3, 5, 7],
            "learning_rate": [0.05, 0.1],
            "scale_pos_weight": [1, 10],
        },
    ),
    "Neural Network": (
        MLPClassifier(early_stopping=True, n_iter_no_change=10, max_iter=200,
                      random_state=SEED),
        {
            "hidden_layer_sizes": [(64, 32), (128, 64, 32)],
            "alpha": [1e-4, 1e-3],
        },
    ),
}


def best_threshold(y_true, proba):
    """Threshold with the highest F1 on the given (validation) data."""
    grid = np.arange(0.05, 0.96, 0.01)
    scores = [f1_score(y_true, proba >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def score(y_true, proba, threshold):
    pred = proba >= threshold
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "threshold": round(threshold, 2),
        "f1": round(f1_score(y_true, pred), 4),
        "precision": round(precision_score(y_true, pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, pred), 4),
        "average_precision": round(average_precision_score(y_true, proba), 4),
        "frauds_caught": int(tp),
        "frauds_missed": int(fn),
        "false_alarms": int(fp),
    }


def main():
    start = time.time()
    df = pd.read_csv(DATA)
    y = df["Class"].astype(int).to_numpy()
    X = df.drop(columns=["Class"])
    features = list(X.columns)

    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=0.25, random_state=SEED, stratify=y_rest)

    scaler = StandardScaler().fit(X_train)
    X_train, X_val, X_test = (scaler.transform(part) for part in (X_train, X_val, X_test))

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    results = {
        "data": {
            "file": DATA.name, "rows": int(len(df)), "features": features,
            "frauds": int(y.sum()), "fraud_rate": round(float(y.mean()), 5),
            "train": int(len(y_train)), "validation": int(len(y_val)), "test": int(len(y_test)),
            "test_frauds": int(y_test.sum()),
        },
        "method": "grid search with 3-fold CV on train (scoring: average precision); "
                  "threshold chosen on validation; test scored once",
        "models": {},
    }
    val_proba, test_proba = {}, {}

    for name, (estimator, grid) in GRIDS.items():
        t0 = time.time()
        search = GridSearchCV(estimator, grid, scoring="average_precision", cv=cv,
                              n_jobs=N_JOBS, refit=True)
        search.fit(X_train, y_train)
        val_proba[name] = search.predict_proba(X_val)[:, 1]
        test_proba[name] = search.predict_proba(X_test)[:, 1]
        threshold = best_threshold(y_val, val_proba[name])
        results["models"][name] = {
            "combinations_tried": len(search.cv_results_["params"]),
            "best_params": {k: (list(v) if isinstance(v, tuple) else v)
                            for k, v in search.best_params_.items()},
            "cv_average_precision": round(float(search.best_score_), 4),
            "validation": score(y_val, val_proba[name], threshold),
            "test": score(y_test, test_proba[name], threshold),
            "seconds": round(time.time() - t0),
        }
        print(name, results["models"][name]["best_params"], results["models"][name]["test"], flush=True)

    # Soft-voting ensemble: mean of the three tuned models' probabilities.
    ens_val = np.mean([val_proba[n] for n in GRIDS], axis=0)
    ens_test = np.mean([test_proba[n] for n in GRIDS], axis=0)
    threshold = best_threshold(y_val, ens_val)
    results["models"]["Ensemble (soft voting)"] = {
        "validation": score(y_val, ens_val, threshold),
        "test": score(y_test, ens_test, threshold),
    }
    print("Ensemble", results["models"]["Ensemble (soft voting)"]["test"], flush=True)
    results["seconds_total"] = round(time.time() - start)

    OUT.mkdir(exist_ok=True)
    (OUT / "tuned_results.json").write_text(json.dumps(results, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    names = list(results["models"])
    f1s = [results["models"][n]["test"]["f1"] for n in names]
    bars = axes[0].bar(names, f1s, color=["#4c72b0", "#55a868", "#c44e52", "#8172b2"])
    for bar, value in zip(bars, f1s):
        axes[0].text(bar.get_x() + bar.get_width() / 2, value + 0.005, f"{value:.3f}", ha="center")
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("F1 on the test set")
    axes[0].set_title("Test F1 (threshold chosen on validation)")
    axes[0].tick_params(axis="x", rotation=15)
    for name, proba in list(test_proba.items()) + [("Ensemble (soft voting)", ens_test)]:
        precision, recall, _ = precision_recall_curve(y_test, proba)
        axes[1].plot(recall, precision, label=f"{name} (AP {average_precision_score(y_test, proba):.3f})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-recall on the test set")
    axes[1].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "tuned_results.png", dpi=150)
    print("done in", results["seconds_total"], "s", flush=True)


if __name__ == "__main__":
    main()
