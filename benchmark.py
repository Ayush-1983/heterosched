"""
Benchmarking & Comprehensive FF-180 Evaluation Harness (Section 6 & Section 13).

Evaluates the proposed AI-driven scheduler against ALL classical scheduling
baselines specified in FF-180 Stage 6 & Section 13:
  1. Proposed (C++17 + Queue-EFT)  -- AI Tree + Tax Bypass + Roofline + EFT
  2. Roofline-Heuristic            -- Locality-Aware Offload Roofline fallback
  3. Work-Stealing (Classical)     -- Blumofe-Leiserson Cilk-style victim stealing
  4. Dynamic Scheduling            -- OpenMP schedule(dynamic,1) earliest-free lane
  5. Guided Scheduling             -- OpenMP schedule(guided) decaying chunk size
  6. Static Scheduling             -- Fixed threshold static partition
  7. Always-GPU                    -- Accelerator-only baseline
  8. Always-CPU                    -- Host-only baseline

Measures ALL 8 FF-180 Section 13 Performance Parameters:
  1. Execution Time (concurrent wall-clock makespan, ms)
  2. Throughput (tasks/sec & effective GFLOP/s)
  3. CPU Utilization (%)
  4. GPU Utilization (%)
  5. Tail Latency (P95 & P99 task completion latency, ms)
  6. Scheduling Overhead (total ms & per-task us)
  7. Task Distribution (CPU % vs GPU % placement split)
  8. Resource Utilization Efficiency (% active capacity across all units)

Run: python3 benchmark.py
"""

import itertools
import math
import os
import random
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from async_runtime import AsyncHeterogeneousRuntime, plot_gantt_timeline
from device_backend import GPU_MODE, run_on_cpu, run_on_gpu, warmup_devices
from fallback_heuristic import heuristic_choice, roofline_choice
from scheduler_engine import SchedulingEngine
from workloads import estimate_features, generate_mixed_stream

N_TASKS = 80
SEED = 7
CPU_WORKERS = 3
RESULTS_DIR = "results"


def premeasure_task_costs(tasks: list[dict]) -> dict[int, dict]:
    costs = {}
    for t in tasks:
        tid = t["task_id"]
        kind, size = t["kind"], t["size"]
        is_sink = bool(t.get("is_sink", 1))

        c0 = sum(run_on_cpu(kind, size, data_on_gpu=False) for _ in range(3)) / 3.0
        g0 = sum(
            run_on_gpu(kind, size, data_on_gpu=False, return_to_host=is_sink)
            for _ in range(3)
        ) / 3.0
        if t.get("parents"):
            c1 = sum(run_on_cpu(kind, size, data_on_gpu=True) for _ in range(3)) / 3.0
            g1 = sum(
                run_on_gpu(kind, size, data_on_gpu=True, return_to_host=is_sink)
                for _ in range(3)
            ) / 3.0
        else:
            c1, g1 = c0, g0
        costs[tid] = {("CPU", 0): c0, ("GPU", 0): g0, ("CPU", 1): c1, ("GPU", 1): g1}
    return costs


def compute_global_dag_oracle(tasks: list[dict], costs: dict[int, dict]) -> tuple[dict[int, str], float]:
    oracle_choices: dict[int, str] = {}
    oracle_total_s = 0.0

    idx = 0
    while idx < len(tasks):
        t = tasks[idx]
        if t["dag_id"] == 0:
            tid = t["task_id"]
            c_t, g_t = costs[tid][("CPU", 0)], costs[tid][("GPU", 0)]
            oracle_choices[tid] = "GPU" if g_t < c_t else "CPU"
            oracle_total_s += min(c_t, g_t)
            idx += 1
        else:
            dag_id = t["dag_id"]
            dag_nodes = []
            while idx < len(tasks) and tasks[idx]["dag_id"] == dag_id:
                dag_nodes.append(tasks[idx])
                idx += 1

            best_cost = float("inf")
            best_assign = {}
            for combo in itertools.product(["CPU", "GPU"], repeat=len(dag_nodes)):
                placement = {node["task_id"]: dev for node, dev in zip(dag_nodes, combo)}
                cost_sum = 0.0
                for node in dag_nodes:
                    ntid = node["task_id"]
                    parents = node.get("parents", [])
                    on_gpu = 1 if (parents and all(placement[p] == "GPU" for p in parents)) else 0
                    cost_sum += costs[ntid][(placement[ntid], on_gpu)]
                if cost_sum < best_cost:
                    best_cost = cost_sum
                    best_assign = placement

            oracle_choices.update(best_assign)
            oracle_total_s += best_cost

    return oracle_choices, oracle_total_s


# ---------------------------------------------------------------------------
# Classical FF-180 Baseline Policies (Static, Dynamic, Guided, Work-Stealing)
# ---------------------------------------------------------------------------
def make_dynamic_policy():
    """OpenMP schedule(dynamic, 1): greedily assigns to earliest-free domain
    without task-affinity or Roofline awareness."""
    state = {"n": 0}

    def _pol(_feat, cpu_wait_us: float, gpu_wait_us: float) -> str:
        state["n"] += 1
        if abs(gpu_wait_us - cpu_wait_us) < 15.0:
            return "GPU" if (state["n"] % (CPU_WORKERS + 1) == 0) else "CPU"
        return "GPU" if gpu_wait_us < cpu_wait_us else "CPU"

    return _pol


def make_guided_policy(total_tasks: int):
    """OpenMP schedule(guided): exponentially decaying chunk size ceil(rem / 2P)
    alternating across domains."""
    units = CPU_WORKERS + 1
    state = {"rem": total_tasks, "chunk_left": 0, "dev": "GPU"}

    def _pol(_feat, _cw: float = 0.0, _gw: float = 0.0) -> str:
        if state["chunk_left"] <= 0:
            chunk = max(1, math.ceil(max(state["rem"], 1) / (2.0 * units)))
            state["chunk_left"] = chunk
            state["dev"] = "CPU" if state["dev"] == "GPU" else "GPU"
        state["chunk_left"] -= 1
        state["rem"] = max(0, state["rem"] - 1)
        return state["dev"]

    return _pol


def make_work_stealing_policy(seed: int = 42):
    """Blumofe-Leiserson Cilk-style classical work-stealing (FF-180 Refs 1-3):
    Tasks push to local worker deques; idle GPU/CPU victims steal tasks
    reactively based on queue imbalance + randomized victim selection, without
    learned compute/PCIe cost prediction."""
    rng = random.Random(seed)

    def _pol(_feat, cpu_wait_us: float, gpu_wait_us: float) -> str:
        if gpu_wait_us + 25.0 < cpu_wait_us:
            return "GPU"  # Idle GPU steals from busy CPU deque
        if cpu_wait_us + 25.0 < gpu_wait_us:
            return "CPU"  # Idle CPU steals from busy GPU deque
        # Randomized deque placement proportional to worker count (1 GPU : K CPUs)
        return "GPU" if rng.random() < (1.0 / (CPU_WORKERS + 1)) else "CPU"

    return _pol


def evaluate_sequential(
    decide_fn,
    tasks: list[dict],
    costs: dict[int, dict],
    oracle_choices: dict[int, str],
    include_sched_overhead: bool,
) -> tuple[float, float, float]:
    placed: dict[int, str] = {}
    exec_s, ovh_s, correct = 0.0, 0.0, 0
    for t in tasks:
        tid = t["task_id"]
        parents = t.get("parents", [])
        is_sink = int(t.get("is_sink", 1))
        on_gpu = 1 if (parents and all(placed.get(p) == "GPU" for p in parents)) else 0
        feat = estimate_features(t["kind"], t["size"], t["dependency_depth"], on_gpu, is_sink)
        out = decide_fn(feat)
        if isinstance(out, dict):
            choice = out["device"]
            if include_sched_overhead:
                ovh_s += out.get("decision_latency_us", 0.0) * 1e-6
        else:
            choice = out
        placed[tid] = choice
        exec_s += costs[tid][(choice, on_gpu)]
        correct += int(choice == oracle_choices[tid])
    return (exec_s + ovh_s) * 1000.0, ovh_s * 1000.0, correct / len(tasks)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    warmup_devices()
    engine = SchedulingEngine(prefer_cpp=True, enable_online_adaptation=True)
    tasks = generate_mixed_stream(n_tasks=N_TASKS, seed=SEED, dag_probability=0.60)
    total_gflops = sum(t["est_flops"] for t in tasks) / 1e9

    print(
        f"[benchmark] Engine: {engine.backend_name} | GPU: {GPU_MODE} | "
        f"Tasks: {N_TASKS} (8 Kernels incl. Irregular Graph) | CPU Workers: {CPU_WORKERS}"
    )
    costs = premeasure_task_costs(tasks)
    oracle_choices, oracle_seq_s = compute_global_dag_oracle(tasks, costs)

    rt = AsyncHeterogeneousRuntime(
        cpu_workers=CPU_WORKERS,
        simulate_wallclock_gpu=True,
        wait_fn=engine.precise_wait_us,
    )

    configs = [
        (
            "Proposed (C++17 + Queue-EFT)",
            engine.decide,
            lambda: engine.decide_concurrent,
            True,
        ),
        (
            "Roofline-Heuristic",
            roofline_choice,
            lambda: (lambda f, _c, _g: roofline_choice(f)),
            False,
        ),
        (
            "Work-Stealing (Classical)",
            lambda f: make_work_stealing_policy(SEED)(f, 0.0, 0.0),
            lambda: make_work_stealing_policy(SEED),
            False,
        ),
        (
            "Dynamic Scheduling",
            lambda f: make_dynamic_policy()(f, 0.0, 0.0),
            make_dynamic_policy,
            False,
        ),
        (
            "Guided Scheduling",
            make_guided_policy(N_TASKS),
            lambda: make_guided_policy(N_TASKS),
            False,
        ),
        (
            "Static Scheduling",
            heuristic_choice,
            lambda: (lambda f, _c, _g: heuristic_choice(f)),
            False,
        ),
        (
            "Always-GPU",
            lambda _f: "GPU",
            lambda: (lambda _f, _c, _g: "GPU"),
            False,
        ),
        (
            "Always-CPU",
            lambda _f: "CPU",
            lambda: (lambda _f, _c, _g: "CPU"),
            False,
        ),
    ]

    rows = []
    proposed_events = None
    proposed_makespan = 0.0

    for name, seq_fn, conc_factory, inc_ovh in configs:
        seq_ms, ovh_ms, acc = evaluate_sequential(seq_fn, tasks, costs, oracle_choices, inc_ovh)
        makespans, gpu_utils, cpu_utils = [], [], []
        last_res = None
        for _ in range(3):
            last_res = rt.execute_stream(tasks, conc_factory())
            makespans.append(last_res["makespan_ms"])
            gpu_utils.append(last_res["gpu_utilization"])
            cpu_utils.append(last_res["cpu_utilization"])

        med_makespan = sorted(makespans)[1]
        evs = last_res["events"]
        task_latencies = [e["wall_ms"] for e in evs]
        p95_ms = float(np.percentile(task_latencies, 95))
        p99_ms = float(np.percentile(task_latencies, 99))

        gpu_cnt = sum(1 for e in evs if e["predicted_device"] == "GPU")
        gpu_share_pct = (gpu_cnt / len(evs)) * 100.0
        cpu_share_pct = 100.0 - gpu_share_pct

        avg_gpu_u = sum(gpu_utils) / len(gpu_utils)
        avg_cpu_u = sum(cpu_utils) / len(cpu_utils)
        # Combined active utilization efficiency across (1 GPU + K CPU workers)
        res_eff_pct = ((avg_gpu_u + CPU_WORKERS * avg_cpu_u) / (1.0 + CPU_WORKERS)) * 100.0
        throughput_tps = len(tasks) / max(med_makespan / 1000.0, 1e-6)
        throughput_gflops = total_gflops / max(med_makespan / 1000.0, 1e-6)

        if name.startswith("Proposed"):
            proposed_events = evs
            proposed_makespan = med_makespan

        rows.append({
            "strategy": name,
            "concurrent_makespan_ms": round(med_makespan, 3),
            "throughput_tasks_per_sec": round(throughput_tps, 1),
            "throughput_gflops_per_sec": round(throughput_gflops, 2),
            "cpu_utilization": round(avg_cpu_u, 4),
            "gpu_utilization": round(avg_gpu_u, 4),
            "p95_latency_ms": round(p95_ms, 3),
            "p99_latency_ms": round(p99_ms, 3),
            "sched_overhead_ms": round(ovh_ms, 4),
            "cpu_task_share_pct": round(cpu_share_pct, 1),
            "gpu_task_share_pct": round(gpu_share_pct, 1),
            "resource_efficiency_pct": round(res_eff_pct, 1),
            "accuracy_vs_oracle": round(acc, 4),
            "sequential_time_ms": round(seq_ms, 3),
        })

    df = pd.DataFrame(rows).sort_values("concurrent_makespan_ms").reset_index(drop=True)
    always_gpu_ms = float(df.loc[df["strategy"] == "Always-GPU", "concurrent_makespan_ms"].values[0])
    always_cpu_ms = float(df.loc[df["strategy"] == "Always-CPU", "concurrent_makespan_ms"].values[0])
    df["speedup_vs_always_gpu"] = (always_gpu_ms / df["concurrent_makespan_ms"]).round(2)
    df["speedup_vs_always_cpu"] = (always_cpu_ms / df["concurrent_makespan_ms"]).round(2)
    df["total_time_s"] = df["concurrent_makespan_ms"] / 1000.0
    df.to_csv(f"{RESULTS_DIR}/benchmark_summary.csv", index=False)

    print(f"\n[benchmark] Global DAG Oracle Sequential Lower Bound: {oracle_seq_s*1000:.2f} ms\n")
    cols = [
        "strategy",
        "concurrent_makespan_ms",
        "throughput_tasks_per_sec",
        "p99_latency_ms",
        "gpu_utilization",
        "cpu_utilization",
        "gpu_task_share_pct",
        "resource_efficiency_pct",
        "accuracy_vs_oracle",
    ]
    print(df[cols].to_string(index=False))

    if proposed_events is not None:
        plot_gantt_timeline(proposed_events, proposed_makespan, f"{RESULTS_DIR}/concurrent_gantt.png")

    colors = ["#2ca02c" if s.startswith("Proposed") else "#4C72B0" for s in df["strategy"]]

    # Plot 1: Concurrent Makespan
    fig, ax = plt.subplots(figsize=(10, 4.8))
    bars = ax.bar(df["strategy"], df["concurrent_makespan_ms"], color=colors, width=0.58)
    ax.set_ylabel("Concurrent Wall-Clock Makespan (ms, lower = faster)")
    ax.set_title(f"FF-180 Evaluation: Concurrent Makespan Across {N_TASKS} Mixed Graph/DAG/HPC Tasks")
    for bar, val in zip(bars, df["concurrent_makespan_ms"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max(df["concurrent_makespan_ms"]) * 0.015,
            f"{val:.1f}ms",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )
    ax.set_ylim(0, max(df["concurrent_makespan_ms"]) * 1.16)
    plt.xticks(rotation=22, ha="right")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/total_time_comparison.png", dpi=150)
    plt.savefig(f"{RESULTS_DIR}/concurrent_makespan_comparison.png", dpi=150)
    plt.close()

    # Plot 2: Oracle Agreement
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(df["strategy"], df["accuracy_vs_oracle"], color=colors, width=0.58)
    ax.set_ylabel("Agreement with Global DAG Oracle")
    ax.set_ylim(0, 1.05)
    ax.set_title("Device-Placement Accuracy vs. Global DAG Oracle")
    plt.xticks(rotation=22, ha="right")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/accuracy_comparison.png", dpi=150)
    plt.close()

    # Plot 3: Complete FF-180 Section 13 8-Metric Evaluation Dashboard (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes[0, 0].bar(df["strategy"], df["throughput_tasks_per_sec"], color=colors)
    axes[0, 0].set_ylabel("Tasks / Second (higher = better)")
    axes[0, 0].set_title("1. System Throughput (Tasks/sec)")
    axes[0, 0].tick_params(axis="x", rotation=25)

    x = np.arange(len(df))
    w = 0.36
    axes[0, 1].bar(x - w / 2, df["p95_latency_ms"], w, label="P95 Latency", color="#3b82f6")
    axes[0, 1].bar(x + w / 2, df["p99_latency_ms"], w, label="P99 Tail Latency", color="#ef4444")
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(df["strategy"], rotation=25, ha="right")
    axes[0, 1].set_ylabel("Latency (ms, lower = better)")
    axes[0, 1].set_title("2. Tail Latency (P95 & P99 per-task completion)")
    axes[0, 1].legend()

    axes[1, 0].bar(x - w / 2, df["gpu_utilization"] * 100.0, w, label="GPU Util %", color="#10b981")
    axes[1, 0].bar(x + w / 2, df["cpu_utilization"] * 100.0, w, label="CPU Pool Util %", color="#06b6d4")
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(df["strategy"], rotation=25, ha="right")
    axes[1, 0].set_ylabel("Utilization (%)")
    axes[1, 0].set_ylim(0, 105)
    axes[1, 0].set_title("3. Heterogeneous CPU & GPU Utilization")
    axes[1, 0].legend()

    axes[1, 1].bar(df["strategy"], df["cpu_task_share_pct"], label="CPU Tasks %", color="#3b82f6")
    axes[1, 1].bar(
        df["strategy"],
        df["gpu_task_share_pct"],
        bottom=df["cpu_task_share_pct"],
        label="GPU Tasks %",
        color="#10b981",
    )
    axes[1, 1].set_ylabel("Task Placement Share (%)")
    axes[1, 1].set_title("4. CPU vs. GPU Task Distribution")
    axes[1, 1].tick_params(axis="x", rotation=25)
    axes[1, 1].legend()

    for ax_row in axes:
        for a in ax_row:
            for lbl in a.get_xticklabels():
                lbl.set_ha("right")

    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/ff180_8metrics_dashboard.png", dpi=150)
    plt.close()

    print(f"\n[benchmark] Wrote all 8 Section 13 metrics + plots -> {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
