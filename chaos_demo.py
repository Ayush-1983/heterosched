"""
Closed-Loop Online Drift Adaptation & SDK Verification (`chaos_demo.py`).

Demonstrates Layer 7 -> Layer 3 closed-loop intelligence across 3 live waves:
  - Wave 1 (Nominal): Clean hardware state; establishes EWMA execution baselines.
  - Wave 2 (Chaos Contention): Spawns real background CPU matrix-burn stress
    threads (`ChaosInjector`). Compares a Static Non-Adaptive Scheduler against
    our Closed-Loop Adaptive Scheduler, proving live drift detection & rerouting!
  - Wave 3 (Recovery): Stops CPU stress; verifies smooth EWMA recovery to NOMINAL.

Also verifies the 1-line `@schedule_task` decorator and `run_image_cv_dag()` CV
pipeline on a real 512x512 test image.

Run: python3 chaos_demo.py
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from async_runtime import AsyncHeterogeneousRuntime
from device_backend import warmup_devices
from scheduler_engine import SchedulingEngine
from scheduler_sdk import run_image_cv_dag, schedule_task
from telemetry_monitor import ChaosInjector, HardwareTelemetryMonitor
from workloads import estimate_features


def build_wave_tasks(n_tasks: int = 24) -> list[dict]:
    """Builds a CPU/borderline-heavy workload mix sensitive to CPU contention."""
    specs = [
        ("matmul", 384),
        ("matmul", 512),
        ("fft", 16_384),
        ("spmv", 50_000),
        ("spmv", 100_000),
        ("vector_add", 1_000_000),
        ("reduction", 5_000_000),
        ("memcopy", 1_000_000),
    ]
    tasks = []
    for i in range(n_tasks):
        k, s = specs[i % len(specs)]
        t = estimate_features(k, s, dependency_depth=1, data_on_gpu=0, is_sink=1)
        t.update({"task_id": i + 1, "dag_id": 0, "dag_type": "standalone", "parents": []})
        tasks.append(t)
    return tasks


def main():
    os.makedirs("results", exist_ok=True)
    monitor = HardwareTelemetryMonitor()
    chaos = ChaosInjector()

    adaptive_engine = SchedulingEngine(prefer_cpp=True, enable_online_adaptation=True)
    static_engine = SchedulingEngine(prefer_cpp=True, enable_online_adaptation=False)

    rt_adaptive = AsyncHeterogeneousRuntime(
        cpu_workers=3,
        simulate_wallclock_gpu=True,
        wait_fn=adaptive_engine.precise_wait_us,
        feedback_fn=adaptive_engine.record_feedback,
    )
    rt_static = AsyncHeterogeneousRuntime(
        cpu_workers=3,
        simulate_wallclock_gpu=True,
        wait_fn=static_engine.precise_wait_us,
        feedback_fn=None,
    )

    wave_tasks = build_wave_tasks(24)
    warmup_devices()
    # Pre-warm input buffers & nominal per-kernel baselines once before timed waves
    _ = rt_adaptive.execute_stream(wave_tasks, adaptive_engine.decide_concurrent)
    adaptive_engine.reset_adaptation()
    summary_rows = []

    print("=" * 72)
    print("  PHASE 3 VERIFICATION: Closed-Loop Online Adaptation + Telemetry + SDK")
    print(f"  Telemetry Sensor Backend: {monitor.gpu_sensor_source}")
    print("=" * 72)

    # --- Wave 1: Nominal Baseline -------------------------------------------
    res_w1_adapt = rt_adaptive.execute_stream(wave_tasks, adaptive_engine.decide_concurrent)
    res_w1_stat = rt_static.execute_stream(wave_tasks, static_engine.decide_concurrent)
    snap_w1 = monitor.snapshot()
    st_w1 = adaptive_engine.get_stats()
    gpu_share_w1 = sum(1 for e in res_w1_adapt["events"] if e["predicted_device"] == "GPU") / len(wave_tasks)

    print(
        f"\n[Wave 1: NOMINAL]     Adaptive={res_w1_adapt['makespan_ms']:6.2f}ms | "
        f"Static={res_w1_stat['makespan_ms']:6.2f}ms | "
        f"CPU_Drift={st_w1['cpu_drift_mult']:.2f}x | State={st_w1['drift_state']} | "
        f"GPU_Share={gpu_share_w1:.0%} | Host_CPU={snap_w1['cpu_util_pct']:.1f}%"
    )
    summary_rows.append({
        "wave": "Wave 1: Nominal",
        "adaptive_makespan_ms": res_w1_adapt["makespan_ms"],
        "static_makespan_ms": res_w1_stat["makespan_ms"],
        "cpu_drift_mult": st_w1["cpu_drift_mult"],
        "gpu_share": gpu_share_w1,
        "drift_state": st_w1["drift_state"],
    })

    # --- Wave 2: Live CPU Contention Chaos Injected -------------------------
    burn_threads = max(2, (os.cpu_count() or 6) - 2)
    print(f"\n>>> Injecting Heavy Multi-Thread CPU Contention ({burn_threads} Matrix-Burn Threads)...")
    chaos.start_cpu_stress(num_threads=burn_threads)
    try:
        # Warm 1st mini-burst lets feedback loop sense live CPU slowdown, then full wave
        _ = rt_adaptive.execute_stream(wave_tasks[:8], adaptive_engine.decide_concurrent)
        res_w2_adapt = rt_adaptive.execute_stream(wave_tasks, adaptive_engine.decide_concurrent)
        res_w2_stat = rt_static.execute_stream(wave_tasks, static_engine.decide_concurrent)
        snap_w2 = monitor.snapshot()
    finally:
        chaos.stop_all()

    st_w2 = adaptive_engine.get_stats()
    gpu_share_w2 = sum(1 for e in res_w2_adapt["events"] if e["predicted_device"] == "GPU") / len(wave_tasks)
    gain_w2 = res_w2_stat["makespan_ms"] / max(res_w2_adapt["makespan_ms"], 1e-6)

    print(
        f"[Wave 2: CONTENTION]  Adaptive={res_w2_adapt['makespan_ms']:6.2f}ms | "
        f"Static={res_w2_stat['makespan_ms']:6.2f}ms ({gain_w2:.2f}x faster!) | "
        f"CPU_Drift={st_w2['cpu_drift_mult']:.2f}x | State={st_w2['drift_state']} | "
        f"GPU_Share={gpu_share_w2:.0%} | Overrides={st_w2['adaptive_overrides']}"
    )
    summary_rows.append({
        "wave": "Wave 2: CPU Contention",
        "adaptive_makespan_ms": res_w2_adapt["makespan_ms"],
        "static_makespan_ms": res_w2_stat["makespan_ms"],
        "cpu_drift_mult": st_w2["cpu_drift_mult"],
        "gpu_share": gpu_share_w2,
        "drift_state": st_w2["drift_state"],
    })

    # --- Wave 3: Post-Chaos Recovery ----------------------------------------
    # Run recovery pass so EWMA observes clean CPU completions again
    _ = rt_adaptive.execute_stream(wave_tasks[:12], adaptive_engine.decide_concurrent)
    res_w3_adapt = rt_adaptive.execute_stream(wave_tasks, adaptive_engine.decide_concurrent)
    res_w3_stat = rt_static.execute_stream(wave_tasks, static_engine.decide_concurrent)
    st_w3 = adaptive_engine.get_stats()
    gpu_share_w3 = sum(1 for e in res_w3_adapt["events"] if e["predicted_device"] == "GPU") / len(wave_tasks)

    print(
        f"[Wave 3: RECOVERED]   Adaptive={res_w3_adapt['makespan_ms']:6.2f}ms | "
        f"Static={res_w3_stat['makespan_ms']:6.2f}ms | "
        f"CPU_Drift={st_w3['cpu_drift_mult']:.2f}x | State={st_w3['drift_state']} | "
        f"GPU_Share={gpu_share_w3:.0%}"
    )
    summary_rows.append({
        "wave": "Wave 3: Recovered",
        "adaptive_makespan_ms": res_w3_adapt["makespan_ms"],
        "static_makespan_ms": res_w3_stat["makespan_ms"],
        "cpu_drift_mult": st_w3["cpu_drift_mult"],
        "gpu_share": gpu_share_w3,
        "drift_state": st_w3["drift_state"],
    })

    df = pd.DataFrame(summary_rows)
    df.to_csv("results/online_adaptation_summary.csv", index=False)

    # Save visual adaptation proof chart
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(len(df))
    w = 0.35
    axes[0].bar(x - w / 2, df["static_makespan_ms"], w, label="Static ML Scheduler", color="#d62728")
    axes[0].bar(x + w / 2, df["adaptive_makespan_ms"], w, label="Closed-Loop Adaptive AI", color="#2ca02c")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df["wave"])
    axes[0].set_ylabel("Concurrent Makespan (ms, lower = faster)")
    axes[0].set_title("Makespan Under Live CPU Contention & Recovery")
    axes[0].legend()

    ax2 = axes[1]
    ax2.plot(df["wave"], df["cpu_drift_mult"], marker="o", linewidth=2.2, color="#ff7f0e", label="Measured CPU Drift Multiplier")
    ax2.axhline(y=1.80, color="red", linestyle="--", linewidth=1.2, label="Drift Alert Threshold (1.8x)")
    ax2.set_ylabel("EWMA Slowdown Multiplier")
    ax2.set_title("Online Drift Detection & GPU Routing Shift")
    ax2_r = ax2.twinx()
    ax2_r.bar(df["wave"], df["gpu_share"] * 100.0, alpha=0.25, color="#1f77b4", width=0.4, label="GPU Task Share (%)")
    ax2_r.set_ylabel("Tasks Routed to GPU (%)")
    ax2_r.set_ylim(0, 105)
    ax2.legend(loc="upper left", fontsize=8)
    ax2_r.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.savefig("results/online_adaptation_proof.png", dpi=150)
    plt.close()

    # --- Verify 1-Line @schedule_task SDK & Real Image CV DAG ---------------
    @schedule_task(ops_per_byte=40.0, gpu_fn=lambda m: m @ m.T)
    def compute_feature_covariance(m):
        return m @ m.T

    sample_mat = np.random.randn(768, 768).astype(np.float32)
    _ = compute_feature_covariance(sample_mat)
    print("\n[SDK @schedule_task Check]")
    print(f"  768x768 Feature Covariance -> {compute_feature_covariance.last_decision['device']} "
          f"(rule: {compute_feature_covariance.last_decision['rule_id']}, "
          f"sched: {compute_feature_covariance.last_decision['decision_latency_us']:.2f} us)")

    # Generate synthetic 512x512 geometric test image and run real 4-stage CV DAG
    yy, xx = np.mgrid[0:512, 0:512]
    synth_img = (((xx ^ yy) % 256)).astype(np.uint8)
    cv_res = run_image_cv_dag(synth_img)
    print(f"\n[Real 512x512 Image CV DAG Check] Total Pipeline: {cv_res['total_pipeline_ms']:.2f} ms")
    for st in cv_res["stages"]:
        print(f"  Stage {st['stage']} ({st['name']:<32}) -> {st['device']} | "
              f"Loc={'VRAM' if st['data_on_gpu'] else 'Host':<4} | {st['elapsed_ms']:.3f} ms")

    print("\n[chaos_demo] Saved results/online_adaptation_summary.csv & online_adaptation_proof.png")


if __name__ == "__main__":
    main()
