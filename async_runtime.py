"""
Asynchronous Concurrent Dual-Queue Heterogeneous Runtime (`async_runtime.py`).

Replaces single-threaded sequential execution with a true concurrent runtime:
  - CPU Execution Domain : Multi-worker thread pool (`CPU-0` .. `CPU-(K-1)`)
  - GPU Execution Domain : Dedicated serialized hardware stream worker (`GPU-0`)
  - DAG Dependency Engine: Unlocks child tasks dynamically the instant all
    upstream `parents` complete, propagating real VRAM residency (`data_on_gpu`).
  - Queue-Horizon Tracker: Feeds exact live `cpu_wait_us` and `gpu_wait_us`
    backlogs into `SchedulingEngine.decide_concurrent()` for EFT work stealing.
  - Gantt Timeline Logger: Captures microsecond `(start_ms, end_ms, lane)` spans
    for visual inspection and real wall-clock makespan verification.
"""

from concurrent.futures import ThreadPoolExecutor
import os
import threading
import time
from typing import Callable, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from device_backend import GPU_MODE, run_on_cpu, run_on_gpu, warmup_devices
from fallback_heuristic import classify_roofline
from workloads import estimate_features

try:
    import torch
    _TORCH_OK = True
except ImportError:
    torch = None
    _TORCH_OK = False


class AsyncHeterogeneousRuntime:
    def __init__(
        self,
        cpu_workers: int = 3,
        simulate_wallclock_gpu: bool = True,
        wait_fn: Optional[Callable[[float], None]] = None,
        feedback_fn: Optional[Callable[[str, dict, float], object]] = None,
        extra_gpu_delay_fn: Optional[Callable[[], float]] = None,
    ):
        self.cpu_workers = max(1, cpu_workers)
        self.simulate_wallclock_gpu = simulate_wallclock_gpu
        self.wait_fn = wait_fn
        self.feedback_fn = feedback_fn
        self.extra_gpu_delay_fn = extra_gpu_delay_fn

    def execute_stream(
        self,
        tasks: list[dict],
        policy_fn: Callable[[dict, float, float], dict],
    ) -> dict:
        """Executes a DAG/task stream concurrently across CPU workers + GPU stream.

        `policy_fn(task_features, cpu_wait_us, gpu_wait_us)` returns either a
        decision dict (from `SchedulingEngine`) or `"CPU"` / `"GPU"`.
        """
        if not tasks:
            return {"makespan_ms": 0.0, "events": [], "sum_exec_ms": 0.0}

        warmup_devices()

        # Prevent OpenMP/PyTorch intra-op thread oversubscription across concurrent workers
        prev_threads = torch.get_num_threads() if _TORCH_OK else 1
        if _TORCH_OK and self.cpu_workers > 1:
            torch.set_num_threads(1)

        task_map = {t["task_id"]: dict(t) for t in tasks}
        children_map: dict[int, list[int]] = {t["task_id"]: [] for t in tasks}
        rem_deps: dict[int, int] = {}

        for t in tasks:
            tid = t["task_id"]
            parents = [p for p in t.get("parents", []) if p in task_map]
            rem_deps[tid] = len(parents)
            for p in parents:
                children_map[p].append(tid)

        lock = threading.Lock()
        all_done = threading.Event()
        completed_device: dict[int, str] = {}
        events: list[dict] = []
        remaining_count = [len(tasks)]

        # Track projected finish timestamp (perf_counter seconds) per hardware lane
        cpu_lane_free_at = [0.0] * self.cpu_workers
        gpu_lane_free_at = [0.0]

        cpu_executors = [
            ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"CPU-{i}")
            for i in range(self.cpu_workers)
        ]
        gpu_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="GPU-0")

        t_origin = time.perf_counter()

        def _estimate_dur_s(feat: dict, device: str) -> float:
            flops = float(feat.get("est_flops", 0.0))
            mem = float(feat.get("est_memory_bytes", 0.0))
            if device == "GPU":
                on_gpu = bool(feat.get("data_on_gpu", 0))
                is_sink = bool(feat.get("is_sink", 1))
                h2d = float(feat.get("h2d_bytes", mem * 0.5))
                d2h = float(feat.get("d2h_bytes", mem - h2d))
                tk = 65e-6 + max(flops / (33.5e12 * 0.5), mem / (640e9 * 0.6))
                th = 0.0 if on_gpu else (15e-6 + h2d / 24e9)
                td = (15e-6 + d2h / 24e9) if is_sink else 0.0
                return tk + th + td
            base = max(flops / 50e9, mem / 40e9)
            kind = feat.get("kind", "")
            mult = 12.0 if kind == "conv2d" else (6.0 if kind == "fft" else 1.8)
            return max(base * mult, 10e-6)

        def _run_task_worker(tid: int, feat: dict, decision: dict, lane_idx: int):
            device = decision["device"]
            on_gpu = bool(feat["data_on_gpu"])
            is_sink = bool(feat.get("is_sink", 1))
            lane_name = "GPU-0" if device == "GPU" else f"CPU-{lane_idx}"

            t_start = time.perf_counter()
            extra_us = 0.0
            if device == "CPU":
                exec_s = run_on_cpu(feat["kind"], feat["size"], data_on_gpu=on_gpu)
            else:
                exec_s = run_on_gpu(
                    feat["kind"],
                    feat["size"],
                    data_on_gpu=on_gpu,
                    return_to_host=is_sink,
                )
                extra_us = self.extra_gpu_delay_fn() if self.extra_gpu_delay_fn else 0.0
                # In simulated mode on Mac, hold the GPU stream for `exec_s` wall-clock
                # seconds (releasing the GIL) so concurrent makespan is 100% authentic.
                if GPU_MODE == "simulated" and self.simulate_wallclock_gpu:
                    elapsed_already = time.perf_counter() - t_start
                    rem_us = (exec_s - elapsed_already) * 1e6 + extra_us
                    if rem_us > 0:
                        if self.wait_fn is not None:
                            self.wait_fn(rem_us)
                        else:
                            deadline = t_start + exec_s + (extra_us * 1e-6)
                            while time.perf_counter() < deadline:
                                pass
                elif extra_us > 0 and self.wait_fn is not None:
                    self.wait_fn(extra_us)
            t_end = time.perf_counter()

            start_ms = (t_start - t_origin) * 1000.0
            end_ms = (t_end - t_origin) * 1000.0
            wall_ms = end_ms - start_ms

            if self.feedback_fn is not None:
                measured_us = (exec_s * 1e6) + (extra_us if device == "GPU" else 0.0)
                self.feedback_fn(device, feat, measured_us)

            unlocked_children = []
            with lock:
                # Reconcile lane horizon with actual completion timestamp
                if device == "GPU":
                    gpu_lane_free_at[0] = max(0.0, gpu_lane_free_at[0])
                    if gpu_lane_free_at[0] < t_end:
                        gpu_lane_free_at[0] = t_end
                else:
                    if cpu_lane_free_at[lane_idx] < t_end:
                        cpu_lane_free_at[lane_idx] = t_end

                completed_device[tid] = device
                events.append({
                    **feat,
                    "predicted_device": device,
                    "lane": lane_name,
                    "confidence": decision.get("confidence", 1.0),
                    "used_fallback": decision.get("used_fallback", False),
                    "tax_bypassed": decision.get("tax_bypassed", False),
                    "queue_redirected": decision.get("queue_redirected", False),
                    "adaptive_override": decision.get("adaptive_override", False),
                    "cpu_drift_mult": decision.get("cpu_drift_mult", 1.0),
                    "gpu_drift_mult": decision.get("gpu_drift_mult", 1.0),
                    "rule_id": decision.get("rule_id", 0),
                    "rule_summary": decision.get("rule_summary", ""),
                    "decision_latency_us": decision.get("decision_latency_us", 0.0),
                    "roofline_class": classify_roofline(feat),
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "elapsed_ms": exec_s * 1000.0,
                    "wall_ms": wall_ms,
                })

                for child_id in children_map[tid]:
                    rem_deps[child_id] -= 1
                    if rem_deps[child_id] == 0:
                        unlocked_children.append(child_id)

                remaining_count[0] -= 1
                if remaining_count[0] == 0:
                    all_done.set()

            for child_id in unlocked_children:
                _dispatch_ready_task(child_id)

        def _dispatch_ready_task(tid: int):
            raw = task_map[tid]
            parents = [p for p in raw.get("parents", []) if p in task_map]

            with lock:
                now = time.perf_counter()
                on_gpu = 1 if (parents and all(completed_device.get(p) == "GPU" for p in parents)) else 0
                feat = estimate_features(
                    kind=raw["kind"],
                    size=raw["size"],
                    dependency_depth=raw["dependency_depth"],
                    data_on_gpu=on_gpu,
                    is_sink=int(raw.get("is_sink", 1)),
                )
                feat.update({
                    "task_id": tid,
                    "dag_id": raw.get("dag_id", 0),
                    "dag_type": raw.get("dag_type", "standalone"),
                    "parents": str(parents),
                    "parent_ids": list(parents),
                })

                # Live queue wait horizons across CPU lanes and GPU stream
                best_cpu_lane = min(range(self.cpu_workers), key=lambda i: cpu_lane_free_at[i])
                cpu_wait_us = max(0.0, cpu_lane_free_at[best_cpu_lane] - now) * 1e6
                gpu_wait_us = max(0.0, gpu_lane_free_at[0] - now) * 1e6

                out = policy_fn(feat, cpu_wait_us, gpu_wait_us)
                if isinstance(out, dict):
                    decision = out
                else:
                    decision = {"device": str(out), "confidence": 1.0}

                device = decision["device"]
                est_s = max(
                    decision.get("est_gpu_us", 0.0) * 1e-6
                    if device == "GPU"
                    else decision.get("est_cpu_us", 0.0) * 1e-6,
                    _estimate_dur_s(feat, device),
                )

                if device == "GPU":
                    base_t = max(now, gpu_lane_free_at[0])
                    gpu_lane_free_at[0] = base_t + est_s
                    lane_idx = 0
                else:
                    base_t = max(now, cpu_lane_free_at[best_cpu_lane])
                    cpu_lane_free_at[best_cpu_lane] = base_t + est_s
                    lane_idx = best_cpu_lane

            if device == "GPU":
                gpu_executor.submit(_run_task_worker, tid, feat, decision, lane_idx)
            else:
                cpu_executors[lane_idx].submit(_run_task_worker, tid, feat, decision, lane_idx)

        try:
            root_ids = [t["task_id"] for t in tasks if rem_deps[t["task_id"]] == 0]
            for rid in root_ids:
                _dispatch_ready_task(rid)
            all_done.wait()
            makespan_ms = (time.perf_counter() - t_origin) * 1000.0
        finally:
            for ex in cpu_executors:
                ex.shutdown(wait=True)
            gpu_executor.shutdown(wait=True)
            if _TORCH_OK and self.cpu_workers > 1:
                torch.set_num_threads(prev_threads)

        events.sort(key=lambda e: e["task_id"])
        sum_exec_ms = sum(e["wall_ms"] for e in events)
        gpu_busy_ms = sum(e["wall_ms"] for e in events if e["predicted_device"] == "GPU")
        cpu_busy_ms = sum(e["wall_ms"] for e in events if e["predicted_device"] == "CPU")

        return {
            "makespan_ms": makespan_ms,
            "sum_exec_ms": sum_exec_ms,
            "parallel_speedup": sum_exec_ms / max(makespan_ms, 1e-6),
            "gpu_utilization": min(1.0, gpu_busy_ms / max(makespan_ms, 1e-6)),
            "cpu_utilization": min(1.0, cpu_busy_ms / max(makespan_ms * self.cpu_workers, 1e-6)),
            "events": events,
        }


def plot_gantt_timeline(
    events: list[dict],
    makespan_ms: float,
    out_path: str = "results/concurrent_gantt.png",
    title: str = "Concurrent Dual-Queue Execution Gantt Timeline (C++17 AI Scheduler)",
) -> None:
    """Renders a multi-lane CPU + GPU Gantt execution timeline."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    lanes = sorted(
        list({e["lane"] for e in events}),
        key=lambda x: (0 if x.startswith("GPU") else 1, x),
    )
    lane_y = {lane: idx for idx, lane in enumerate(lanes)}

    fig, ax = plt.subplots(figsize=(12, max(3.6, 0.9 * len(lanes) + 1.5)))
    palette = {
        "matmul": "#2ca02c",
        "conv2d": "#1f77b4",
        "fft": "#9467bd",
        "spmv": "#ff7f0e",
        "graph_pagerank": "#8c564b",
        "reduction": "#17becf",
        "vector_add": "#e377c2",
        "memcopy": "#7f7f7f",
    }

    for ev in events:
        y = lane_y[ev["lane"]]
        dur = max(ev["end_ms"] - ev["start_ms"], 0.04)
        color = palette.get(ev["kind"], "#4C72B0")
        edge = "#d62728" if ev.get("queue_redirected") else "#111111"
        lw = 1.4 if ev.get("queue_redirected") else 0.5
        ax.broken_barh(
            [(ev["start_ms"], dur)],
            (y - 0.34, 0.68),
            facecolors=color,
            edgecolors=edge,
            linewidth=lw,
            alpha=0.9,
        )
        if dur > makespan_ms * 0.045:
            ax.text(
                ev["start_ms"] + dur / 2.0,
                y,
                f"#{ev['task_id']} {ev['kind'][:4]}",
                ha="center",
                va="center",
                color="white",
                fontsize=7,
                fontweight="bold",
            )

    ax.set_yticks(range(len(lanes)))
    ax.set_yticklabels(lanes, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Wall-Clock Time Since Stream Start (ms)")
    ax.set_xlim(0, makespan_ms * 1.03)
    ax.set_title(f"{title}  [Makespan: {makespan_ms:.2f} ms]")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    handles = [mpatches.Patch(color=c, label=k) for k, c in palette.items()]
    handles.append(
        mpatches.Patch(facecolor="white", edgecolor="#d62728", linewidth=1.5, label="Queue-EFT Steal")
    )
    ax.legend(handles=handles, loc="upper right", ncol=4, fontsize=7.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
