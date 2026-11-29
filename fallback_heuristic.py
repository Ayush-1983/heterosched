"""
Classical & Roofline-Model Heuristic Fallbacks (FF-180 Section 5.3 / Section 8).

Implements:
  1. `heuristic_choice()` : Baseline static FLOPS threshold (Baseline #4).
  2. `roofline_choice()`  : Locality-Aware Offload Roofline Heuristic grounded in
     Williams, Waterman & Patterson (CACM 2009) extended with PCIe Gen4 x16
     host-device interconnect constraints and DAG VRAM residency (`data_on_gpu`).
"""

# --- Baseline static FLOPS heuristic ---------------------------------------
FLOPS_THRESHOLD = 5e8  # tasks above 500 MFLOPs go to GPU


def heuristic_choice(features: dict) -> str:
    return "GPU" if features.get("est_flops", 0) > FLOPS_THRESHOLD else "CPU"


# --- Hardware Roofline Constants (Ryzen 5 7600X + Radeon RX 9070 XT) -------
GPU_PEAK_FLOPS = 33.5e12       # RX 9070 XT FP32 (~33.5 TFLOPS)
GPU_PEAK_BW = 640.0e9          # GDDR6 VRAM bandwidth (~640 GB/s)
GPU_RIDGE_POINT = GPU_PEAK_FLOPS / GPU_PEAK_BW  # ~52.34 FLOPS/byte

CPU_PEAK_FLOPS = 50.0e9        # Ryzen 7600X SIMD single-core ballpark (~50 GFLOPS)
CPU_PEAK_BW = 40.0e9           # DDR5-5200 dual-channel share (~40 GB/s)
CPU_RIDGE_POINT = CPU_PEAK_FLOPS / CPU_PEAK_BW  # ~1.25 FLOPS/byte

PCIE_PEAK_BW = 24.0e9          # PCIe Gen4 x16 sustained pinned DMA (~24 GB/s)

MIN_GPU_FLOPS = 1e6            # Minimum host-resident compute to amortize launch
MIN_VRAM_RESIDENT_BYTES = 200_000  # Minimum VRAM-resident footprint to stay on GPU


def roofline_choice(features: dict) -> str:
    """Locality-Aware Offload Roofline scheduling heuristic.

    Accounts for arithmetic intensity (FLOPS/byte), kernel launch overhead,
    PCIe Gen4 x16 host-to-device transfer limits, and whether upstream DAG
    execution already left the input tensor in GPU VRAM (`data_on_gpu == 1`).
    """
    ai = features.get("compute_intensity", 0.0)
    est_flops = features.get("est_flops", 0)
    mem_bytes = features.get("est_memory_bytes", 0)
    on_gpu = bool(features.get("data_on_gpu", 0))

    # Rule 0 (DAG Data Locality): If input data is already resident in GPU VRAM,
    # staying on GPU avoids D2H PCIe transfer and unlocks 640 GB/s GDDR6 bandwidth.
    if on_gpu:
        if mem_bytes >= MIN_VRAM_RESIDENT_BYTES or est_flops >= 5e5:
            return "GPU"
        return "CPU"

    # Host-resident rules (`data_on_gpu == 0`, requires PCIe H2D + D2H transfer):
    # Rule 1: Micro-tasks cannot amortize ~95us (PCIe DMA + HIP kernel launch)
    if est_flops < MIN_GPU_FLOPS and mem_bytes < 4_000_000:
        return "CPU"

    # Rule 2: High arithmetic intensity (matmul, conv2d) -> GPU parallelism wins
    if ai >= 20.0 and est_flops >= 1e7:
        return "GPU"

    # Rule 3: Transitional intensity (e.g. large FFT) with enough compute to hide PCIe
    if ai > CPU_RIDGE_POINT and est_flops >= 2e7:
        return "GPU"

    # Rule 4: Asymmetric reduction (large H2D scan, tiny 4-byte scalar D2H) exceeding L3 cache
    d2h_bytes = features.get("d2h_bytes", mem_bytes // 2)
    if d2h_bytes <= 64 and mem_bytes >= 20_000_000:
        return "GPU"

    # Rule 5: Bandwidth-bound on Host (PCIe 24 GB/s < CPU DDR5/L3 40+ GB/s) -> keep on CPU
    return "CPU"


def classify_roofline(features: dict) -> str:
    """Human-readable Roofline + Locality regime label for live CLI/UI monitoring."""
    ai = features.get("compute_intensity", 0.0)
    on_gpu = bool(features.get("data_on_gpu", 0))
    suffix = " [VRAM]" if on_gpu else ""

    if ai > GPU_RIDGE_POINT:
        return f"compute-bound (GPU){suffix}"
    if ai > CPU_RIDGE_POINT:
        return f"transitional{suffix}"
    return f"memory-bound{suffix}"
