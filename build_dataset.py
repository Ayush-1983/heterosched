"""
Stage 4 Profiling & Dataset Builder (FF-180 Section 4 / Stage 4).

Profiles all 7 HPC/AI kernels across 50 sizes x 4 DAG tensor-lifetime states
(`data_on_gpu` x `is_sink`) x 3 trials = 600 hardware-timed observations.

Run: python3 build_dataset.py
"""

import csv
import os
from workloads import sweep_tasks
from device_backend import GPU_MODE, run_on_cpu, run_on_gpu, warmup_devices

TRIALS_PER_TASK = 3
OUT_PATH = "data/profile_dataset.csv"


def main():
    os.makedirs("data", exist_ok=True)
    print(f"[build_dataset] GPU mode: {GPU_MODE}")
    print("[build_dataset] Warming up CPU and GPU execution backends...")
    warmup_devices()

    rows = []
    configs = list(sweep_tasks(include_locality=True))
    print(
        f"[build_dataset] Profiling {len(configs)} configurations x "
        f"{TRIALS_PER_TASK} trials = {len(configs) * TRIALS_PER_TASK} rows\n"
    )

    for idx, task in enumerate(configs, start=1):
        on_gpu = bool(task["data_on_gpu"])
        is_sink = bool(task["is_sink"])
        cpu_trials, gpu_trials = [], []

        for trial in range(TRIALS_PER_TASK):
            cpu_t = run_on_cpu(task["kind"], task["size"], data_on_gpu=on_gpu)
            gpu_t = run_on_gpu(
                task["kind"],
                task["size"],
                data_on_gpu=on_gpu,
                return_to_host=is_sink,
            )
            best = "GPU" if gpu_t < cpu_t else "CPU"
            speedup = cpu_t / max(gpu_t, 1e-12)
            cpu_trials.append(cpu_t)
            gpu_trials.append(gpu_t)

            row = dict(task)
            row.update({
                "trial": trial,
                "cpu_time_s": cpu_t,
                "gpu_time_s": gpu_t,
                "speedup_gpu_vs_cpu": speedup,
                "best_device": best,
                "gpu_mode": GPU_MODE,
            })
            rows.append(row)

        if idx % 4 == 1 or idx == len(configs):
            med_cpu = sorted(cpu_trials)[len(cpu_trials) // 2]
            med_gpu = sorted(gpu_trials)[len(gpu_trials) // 2]
            winner = "GPU" if med_gpu < med_cpu else "CPU"
            loc_tag = f"{'VRAM' if on_gpu else 'Host'}->{'Host' if is_sink else 'VRAM'}"
            print(
                f"  [{idx:3d}/{len(configs)}] {task['kind']:<10} size={task['size']:<10} "
                f"({loc_tag}) med_cpu={med_cpu*1e3:8.3f}ms  "
                f"med_gpu={med_gpu*1e3:8.3f}ms  -> {winner}"
            )

    fieldnames = list(rows[0].keys())
    with open(OUT_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    gpu_wins = sum(1 for r in rows if r["best_device"] == "GPU")
    cpu_wins = len(rows) - gpu_wins
    print(
        f"\n[build_dataset] Wrote {len(rows)} rows -> {OUT_PATH} "
        f"(CPU optimal: {cpu_wins}, GPU optimal: {gpu_wins})"
    )


if __name__ == "__main__":
    main()
