"""
Runtime Core + Monitoring Layer (FF-180 Section 5.4 / 5.7 — Phase 2 Concurrent).

Supports BOTH:
  - Concurrent Dual-Queue Mode (default): Parallel CPU worker pool + async GPU
    stream with C++17 sub-microsecond inference and Queue-Aware EFT stealing.
  - Sequential Mode (`--sequential`): Single-queue task-by-task trace.

Run: python3 runtime_core.py --n_tasks 28 --seed 42
"""

import argparse
import csv
import os
from rich.console import Console
from rich.table import Table

from async_runtime import AsyncHeterogeneousRuntime, plot_gantt_timeline
from device_backend import GPU_MODE, run_on_cpu, run_on_gpu, warmup_devices
from fallback_heuristic import classify_roofline
from scheduler_engine import SchedulingEngine
from workloads import estimate_features, generate_mixed_stream

LOG_PATH = "logs/run_log.csv"


def main(n_tasks: int, seed: int = None, sequential: bool = False, cpu_workers: int = 3):
    os.makedirs("logs", exist_ok=True)
    warmup_devices()
    engine = SchedulingEngine()
    console = Console()

    stream = generate_mixed_stream(n_tasks=n_tasks, seed=seed, dag_probability=0.60)

    if not sequential:
        rt = AsyncHeterogeneousRuntime(
            cpu_workers=cpu_workers,
            simulate_wallclock_gpu=True,
            wait_fn=engine.precise_wait_us,
        )
        res = rt.execute_stream(stream, engine.decide_concurrent)
        events = res["events"]
        plot_gantt_timeline(events, res["makespan_ms"], "results/concurrent_gantt.png")

        table = Table(
            title=(
                f"Concurrent Heterogeneous Runtime  "
                f"[Engine: {engine.backend_name} | GPU: {GPU_MODE} | CPU Workers: {cpu_workers}]"
            )
        )
        for col in [
            "#",
            "DAG / Depth",
            "Kernel",
            "Size",
            "Loc",
            "Lane",
            "Flags",
            "Rule",
            "Sched(\u00b5s)",
            "Span (ms)",
        ]:
            table.add_column(col)

        for ev in events:
            dag_lbl = (
                f"D{ev['dag_id']}:{ev['dag_type'][:6]}(d={ev['dependency_depth']})"
                if ev["dag_id"] > 0
                else "single(d=1)"
            )
            loc_str = "[magenta]VRAM[/magenta]" if ev["data_on_gpu"] else "Host"
            lane = ev["lane"]
            lane_str = f"[green]{lane}[/green]" if lane.startswith("GPU") else f"[cyan]{lane}[/cyan]"
            flags = []
            if ev["tax_bypassed"]:
                flags.append("[yellow]BYP[/yellow]")
            if ev["queue_redirected"]:
                flags.append("[red]STEAL[/red]")
            flag_str = ",".join(flags) if flags else "-"
            rule_str = "roofline" if ev["rule_id"] < 0 else f"L#{ev['rule_id']}"
            span_str = f"{ev['start_ms']:.1f}->{ev['end_ms']:.1f}"

            table.add_row(
                str(ev["task_id"]),
                dag_lbl,
                ev["kind"],
                str(ev["size"]),
                loc_str,
                lane_str,
                flag_str,
                rule_str,
                f"{ev['decision_latency_us']:.2f}",
                span_str,
            )

        console.print(table)
        stats = engine.get_stats()
        vram_hits = sum(1 for e in events if e["data_on_gpu"] == 1 and e["predicted_device"] == "GPU")
        console.print("\n[bold]Concurrent Runtime Telemetry:[/bold]")
        console.print(f"  Policy Backend:           {stats['backend']}")
        console.print(f"  Avg Decision Latency:     {stats['avg_decision_latency_us']:.2f} \u00b5s")
        console.print(f"  Sum of Task Times:        {res['sum_exec_ms']:.2f} ms")
        console.print(f"  Real Wall-Clock Makespan: [bold green]{res['makespan_ms']:.2f} ms[/bold green] ({res['parallel_speedup']:.2f}x concurrent overlap)")
        console.print(f"  GPU Stream Utilization:   {res['gpu_utilization']:.1%} | CPU Pool Utilization: {res['cpu_utilization']:.1%}")
        console.print(f"  VRAM Locality Hits:       {vram_hits} | Tax-Bypassed: {stats['tax_bypassed']} | Queue-EFT Steals: {stats['queue_redirected']}")
        console.print("[dim]Saved Gantt timeline -> results/concurrent_gantt.png[/dim]")
        rows = events
    else:
        # Sequential single-queue execution
        completed_device: dict[int, str] = {}
        rows = []
        for task in stream:
            tid = task["task_id"]
            parents = task.get("parents", [])
            is_sink = int(task.get("is_sink", 1))
            on_gpu = 1 if (parents and all(completed_device.get(p) == "GPU" for p in parents)) else 0
            updated = estimate_features(
                task["kind"], task["size"], task["dependency_depth"], on_gpu, is_sink
            )
            decision = engine.decide(updated)
            device = decision["device"]
            exec_s = (
                run_on_cpu(updated["kind"], updated["size"], data_on_gpu=bool(on_gpu))
                if device == "CPU"
                else run_on_gpu(updated["kind"], updated["size"], data_on_gpu=bool(on_gpu), return_to_host=bool(is_sink))
            )
            completed_device[tid] = device
            rows.append({**updated, "predicted_device": device, "elapsed_ms": exec_s * 1000.0})
        console.print(f"Executed {len(rows)} tasks sequentially.")

    write_header = True
    if os.path.exists(LOG_PATH):
        with open(LOG_PATH, "r", newline="") as existing:
            if existing.readline().strip() == ",".join(rows[0].keys()):
                write_header = False
    with open(LOG_PATH, "w" if write_header else "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_tasks", type=int, default=28)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu_workers", type=int, default=3)
    parser.add_argument("--sequential", action="store_true")
    args = parser.parse_args()
    main(args.n_tasks, args.seed, sequential=args.sequential, cpu_workers=args.cpu_workers)
