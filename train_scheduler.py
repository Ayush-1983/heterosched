"""
Trains the Learning Policy Model (FF-180 Section 5.3).

Uses 5-fold GroupKFold across distinct `(kind, size, data_on_gpu, is_sink)`
configurations so repeated trials never leak across train/test splits, then
fits the production DecisionTreeClassifier for hot-path inference.

Run: python3 train_scheduler.py
"""

import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier, export_text

FEATURES = [
    "task_size",
    "est_flops",
    "est_memory_bytes",
    "pcie_bytes",
    "compute_intensity",
    "offload_intensity",
    "dependency_depth",
    "data_on_gpu",
    "is_sink",
]
DATA_PATH = "data/profile_dataset.csv"
MODEL_PATH = "models/scheduler_model.joblib"


def measure_numpy_latency_us(clf, x_row: np.ndarray, n_trials: int = 1000) -> float:
    clf.predict_proba(x_row)
    t0 = time.perf_counter()
    for _ in range(n_trials):
        clf.predict_proba(x_row)
    return ((time.perf_counter() - t0) / n_trials) * 1e6


def main():
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES].to_numpy(dtype=np.float64)
    y = df["best_device"].to_numpy()

    groups = (
        df["kind"].astype(str)
        + "_"
        + df["size"].astype(str)
        + "_"
        + df["data_on_gpu"].astype(str)
        + "_"
        + df["is_sink"].astype(str)
    ).to_numpy()

    gkf = GroupKFold(n_splits=5)
    oof_preds = np.empty_like(y)
    for train_idx, test_idx in gkf.split(X, y, groups=groups):
        fold_clf = DecisionTreeClassifier(max_depth=7, min_samples_leaf=2, random_state=42)
        fold_clf.fit(X[train_idx], y[train_idx])
        oof_preds[test_idx] = fold_clf.predict(X[test_idx])

    acc = accuracy_score(y, oof_preds)
    print(f"[train_scheduler] 5-Fold Leak-Free GroupKFold Accuracy: {acc:.4f}\n")
    print(classification_report(y, oof_preds))

    clf = DecisionTreeClassifier(max_depth=7, min_samples_leaf=2, random_state=42)
    clf.fit(X, y)

    latency_us = measure_numpy_latency_us(clf, X[:1])
    print("[train_scheduler] Feature Importances:")
    for fname, imp in sorted(zip(FEATURES, clf.feature_importances_), key=lambda p: -p[1]):
        print(f"  {fname:<20} {imp:.4f}")

    print("\n[train_scheduler] Learned Decision Rules (top 4 levels):")
    print(export_text(clf, feature_names=FEATURES, max_depth=4))

    os.makedirs("models", exist_ok=True)
    joblib.dump(
        {
            "model": clf,
            "features": FEATURES,
            "holdout_accuracy": float(acc),
            "inference_latency_us": float(latency_us),
        },
        MODEL_PATH,
    )
    print(
        f"[train_scheduler] Saved model -> {MODEL_PATH} "
        f"(single-decision Python latency: {latency_us:.2f} us)"
    )


if __name__ == "__main__":
    main()
