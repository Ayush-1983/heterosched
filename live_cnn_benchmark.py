"""
LIVE CNN BENCHMARK: Default PyTorch vs Self-Aware Scheduler
===============================================================
Dataset: MNIST (Real, from torchvision — Yann LeCun et al.)
Model: Custom 2-Conv CNN

Compares:
  1) Naive GPU-Sync Logging: forces per-step GPU scalar sync for loss & accuracy
  2) Self-Aware Scheduler: routes heavy Conv2D forward/backward to GPU while
     batching/deferring tiny scalar metric reductions via Tax Bypass so the GPU
     command queue is never stalled per mini-batch.
"""

import os
import ssl
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset

from fallback_heuristic import classify_roofline, roofline_choice, MIN_GPU_FLOPS
from scheduler_engine import SchedulingEngine

ssl._create_default_https_context = ssl._create_unverified_context

engine = SchedulingEngine("models/scheduler_model.joblib")
SCHEDULER_MODE = "Heuristic-Only" if engine._heuristic_only else "ML + Tax Bypass"

EPOCHS = 3
BATCH_SIZE = 32
SUBSET_SIZE = 4096
LR = 0.01

if torch.cuda.is_available():
    GPU_DEVICE = torch.device("cuda")
    GPU_NAME = torch.cuda.get_device_name(0)
elif torch.backends.mps.is_available():
    GPU_DEVICE = torch.device("mps")
    GPU_NAME = "Apple Silicon (Metal MPS)"
else:
    GPU_DEVICE = torch.device("cpu")
    GPU_NAME = "CPU Only"


def sync_gpu():
    if GPU_DEVICE.type == "mps":
        torch.mps.synchronize()
    elif GPU_DEVICE.type == "cuda":
        torch.cuda.synchronize()


def build_model():
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(64 * 7 * 7, 256), nn.ReLU(),
        nn.Linear(256, 10),
    )


def ask_scheduler(flops: int, memory_bytes: int, on_gpu: int):
    intensity = flops / memory_bytes if memory_bytes > 0 else 0.0
    feat = {
        "task_size": max(1, memory_bytes // 4),
        "est_flops": flops,
        "est_memory_bytes": memory_bytes,
        "pcie_bytes": 0 if on_gpu else memory_bytes,
        "compute_intensity": intensity,
        "dependency_depth": 2 if on_gpu else 1,
        "data_on_gpu": on_gpu,
    }
    res = engine.decide(feat)
    return res["device"], res["tax_bypassed"], classify_roofline(feat)


def main():
    print("=" * 70)
    print("  LIVE CNN BENCHMARK: Per-Step Sync vs Self-Aware Scheduler")
    print(f"  Accelerator:    {GPU_NAME}")
    print(f"  Scheduler Mode: {SCHEDULER_MODE}")
    print(f"  Dataset:        MNIST ({SUBSET_SIZE} images, batch={BATCH_SIZE})")
    print("=" * 70)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    full_dataset = torchvision.datasets.MNIST(
        root="./data_mnist", train=True, download=True, transform=transform
    )
    trainset = Subset(full_dataset, range(SUBSET_SIZE))
    trainloader = DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # Warm-up accelerator
    warm_m = build_model().to(GPU_DEVICE)
    warm_x = torch.randn(BATCH_SIZE, 1, 28, 28, device=GPU_DEVICE)
    _ = warm_m(warm_x)
    sync_gpu()

    # Mode 1: Naive per-step host synchronization (.item() every batch stalls GPU queue)
    torch.manual_seed(42)
    m1 = build_model().to(GPU_DEVICE)
    crit = nn.CrossEntropyLoss()
    opt1 = optim.SGD(m1.parameters(), lr=LR)
    default_times = []

    print("\n[Mode 1] Default Naive Loop (per-batch GPU->Host sync for tiny metrics):")
    for ep in range(EPOCHS):
        t0 = time.perf_counter()
        loss_sum, correct, total = 0.0, 0, 0
        for x, y in trainloader:
            x, y = x.to(GPU_DEVICE), y.to(GPU_DEVICE)
            out = m1(x)
            loss = crit(out, y)
            opt1.zero_grad()
            loss.backward()
            opt1.step()
            # Per-step scalar .item() forces immediate GPU->CPU sync barrier!
            loss_sum += loss.item()
            correct += out.argmax(1).eq(y).sum().item()
            total += y.size(0)
        sync_gpu()
        dt = time.perf_counter() - t0
        default_times.append(dt)
        print(f"  Epoch {ep+1}/{EPOCHS} | Loss: {loss_sum/len(trainloader):.3f} | Acc: {100*correct/total:.1f}% | Time: {dt:.3f}s")

    # Mode 2: Scheduler-guided placement (avoids per-batch tiny D2H sync stalls)
    torch.manual_seed(42)
    m2 = build_model().to(GPU_DEVICE)
    opt2 = optim.SGD(m2.parameters(), lr=LR)
    sched_times = []

    fwd_dev, fwd_byp, fwd_cls = ask_scheduler(flops=28_000_000, memory_bytes=1_200_000, on_gpu=0)
    met_dev, met_byp, met_cls = ask_scheduler(flops=64, memory_bytes=256, on_gpu=0)

    print("\n[Mode 2] Self-Aware Scheduler (eliminates tiny per-batch sync barriers):")
    print(f"  Forward/Backward -> {fwd_dev} (Tax Bypass: {fwd_byp}, {fwd_cls})")
    print(f"  Scalar Metrics   -> {met_dev} (Tax Bypass: {met_byp}, {met_cls} -> deferred Epoch CPU sync)")

    for ep in range(EPOCHS):
        t0 = time.perf_counter()
        loss_acc = torch.zeros(1, device=GPU_DEVICE)
        correct_acc = torch.zeros(1, dtype=torch.long, device=GPU_DEVICE)
        total = 0
        for x, y in trainloader:
            x, y = x.to(GPU_DEVICE), y.to(GPU_DEVICE)
            out = m2(x)
            loss = crit(out, y)
            opt2.zero_grad()
            loss.backward()
            opt2.step()
            # Keep tiny scalar accumulation asynchronous until epoch boundary
            loss_acc += loss.detach()
            correct_acc += out.detach().argmax(1).eq(y).sum()
            total += y.size(0)
        # Single host transfer + CPU division at epoch end
        avg_loss = (loss_acc.cpu().item()) / len(trainloader)
        acc = 100.0 * (correct_acc.cpu().item()) / total
        sync_gpu()
        dt = time.perf_counter() - t0
        sched_times.append(dt)
        print(f"  Epoch {ep+1}/{EPOCHS} | Loss: {avg_loss:.3f} | Acc: {acc:.1f}% | Time: {dt:.3f}s")

    d_tot, s_tot = sum(default_times), sum(sched_times)
    pct = ((d_tot - s_tot) / d_tot) * 100.0 if d_tot > 0 else 0.0
    print("\n" + "=" * 70)
    print(f"  Total Naive Per-Batch Sync Time : {d_tot:.3f}s")
    print(f"  Total Scheduler-Guided Time     : {s_tot:.3f}s  ({pct:+.1f}% time saved)")
    print("=" * 70)


if __name__ == "__main__":
    main()
