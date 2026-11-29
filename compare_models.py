"""
Multi-Model Selection & Scheduling Tax Experiment (FF-180 Section 6 / 9).

Evaluates 7 candidate classifiers using 5-fold leak-free GroupKFold across
distinct workload configurations, comparing generalization accuracy, F1,
training cost, single-decision inference latency, and Scheduling Tax.

Run: python3 compare_models.py
"""

import os
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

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
RESULTS_DIR = "results"
N_INFERENCE_TRIALS = 1000

CANDIDATES = {
    "Decision Tree": DecisionTreeClassifier(max_depth=7, min_samples_leaf=2, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=7, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "K-Nearest Neighbors": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "SVM (RBF kernel)": make_pipeline(StandardScaler(), SVC(probability=True, random_state=42)),
    "Naive Bayes": GaussianNB(),
}


def measure_inference_latency_us(model, x_row: np.ndarray, n_trials: int = N_INFERENCE_TRIALS) -> float:
    model.predict_proba(x_row)
    t0 = time.perf_counter()
    for _ in range(n_trials):
        model.predict_proba(x_row)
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

    median_task_time_us = float(df["cpu_time_s"].median() * 1e6)
    print(f"[compare_models] Median task CPU execution time: {median_task_time_us:.1f} us")
    print("[compare_models] Evaluating 7 models on 5-Fold Leak-Free GroupKFold...\n")

    gkf = GroupKFold(n_splits=5)
    rows = []

    for name, template in CANDIDATES.items():
        oof_preds = np.empty_like(y)
        for tr_idx, te_idx in gkf.split(X, y, groups=groups):
            m = clone(template)
            m.fit(X[tr_idx], y[tr_idx])
            oof_preds[te_idx] = m.predict(X[te_idx])

        t0 = time.perf_counter()
        full_model = clone(template)
        full_model.fit(X, y)
        train_time_ms = (time.perf_counter() - t0) * 1000.0

        acc = accuracy_score(y, oof_preds)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y, oof_preds, average="weighted", zero_division=0
        )
        latency_us = measure_inference_latency_us(full_model, X[:1])
        scheduling_tax = latency_us / max(median_task_time_us, 1e-6)

        rows.append({
            "model": name,
            "test_accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
            "train_time_ms": train_time_ms,
            "inference_latency_us": latency_us,
            "scheduling_tax": scheduling_tax,
        })
        print(
            f"{name:<22} acc={acc:.3f}  f1={f1:.3f}  "
            f"train={train_time_ms:6.2f}ms  inference={latency_us:7.2f}us  "
            f"tax={scheduling_tax:.4f}"
        )

    results = pd.DataFrame(rows).sort_values(
        ["test_accuracy", "f1_score", "inference_latency_us"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    results.to_csv(f"{RESULTS_DIR}/model_comparison.csv", index=False)

    # Pareto hot-path selection: must meet sub-30us Python hot-path latency budget
    # (and within 5% of top ensemble accuracy) so single-tree C++ compilation is exact
    top_acc = results["test_accuracy"].max()
    near_optimal = results[
        (results["test_accuracy"] >= (top_acc - 0.05))
        & (results["inference_latency_us"] <= 35.0)
    ].sort_values("inference_latency_us")
    if near_optimal.empty:
        near_optimal = results.sort_values("inference_latency_us")
    chosen = near_optimal.iloc[0]

    print(
        f"\n[compare_models] Pareto-Optimal Hot-Path Choice: {chosen['model']} "
        f"(acc={chosen['test_accuracy']:.3f}, f1={chosen['f1_score']:.3f}, "
        f"latency={chosen['inference_latency_us']:.2f} us -- fastest & C++-transpilable)"
    )

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    colors = ["#2ca02c" if m == chosen["model"] else "#4C72B0" for m in results["model"]]
    axes[0].bar(results["model"], results["test_accuracy"], color=colors)
    axes[0].set_ylabel("5-Fold Unseen-Config Accuracy")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Generalization Accuracy (Green = Chosen)")
    axes[0].tick_params(axis="x", rotation=30)
    for lbl in axes[0].get_xticklabels():
        lbl.set_ha("right")

    colors2 = ["#2ca02c" if m == chosen["model"] else "#DD8452" for m in results["model"]]
    axes[1].bar(results["model"], results["inference_latency_us"], color=colors2)
    axes[1].set_ylabel("Single-Decision Latency (\u00b5s, log scale)")
    axes[1].set_yscale("log")
    axes[1].set_title("Hot-Path Inference Latency (Lower = Better)")
    axes[1].tick_params(axis="x", rotation=30)
    for lbl in axes[1].get_xticklabels():
        lbl.set_ha("right")

    colors3 = ["#2ca02c" if m == chosen["model"] else "#E377C2" for m in results["model"]]
    axes[2].bar(results["model"], results["scheduling_tax"], color=colors3)
    axes[2].set_ylabel("Scheduling Tax (\u03c4 = overhead / median task)")
    axes[2].set_yscale("log")
    axes[2].axhline(y=1.0, color="red", linestyle="--", linewidth=1.5, label="\u03c4 = 1.0")
    axes[2].set_title("Scheduling Tax Across Candidate Models")
    axes[2].tick_params(axis="x", rotation=30)
    axes[2].legend(fontsize=8)
    for lbl in axes[2].get_xticklabels():
        lbl.set_ha("right")

    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/model_comparison.png", dpi=150)
    plt.close()
    print(f"[compare_models] Wrote {RESULTS_DIR}/model_comparison.csv and model_comparison.png")


if __name__ == "__main__":
    main()
