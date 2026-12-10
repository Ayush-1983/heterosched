"""
CPU & GPU Execution Domains (FF-180 Section 5.5 / 5.6).

Models exact heterogeneous tensor lifetimes:
  - `data_on_gpu=False`: Host->Device DMA transfer happens before GPU kernel.
  - `data_on_gpu=True` : Input already resides in GPU VRAM (zero H2D on GPU;
                         switching back to CPU pays Device->Host DMA penalty).
  - `return_to_host=True` (`is_sink=1`): GPU copies final output to Host RAM (D2H).
  - `return_to_host=False` (`is_sink=0`): Intermediate DAG tensor stays in VRAM!
"""

import os
import random
import threading
import time
from collections import OrderedDict
import numpy as np

try:
    from scipy import fft as _scipy_fft
    from scipy import sparse as _scipy_sparse
    _SCIPY_OK = True
except ImportError:
    _scipy_fft = None
    _scipy_sparse = None
    _SCIPY_OK = False

try:
    import torch
    import torch.nn.functional as F
    _TORCH_IMPORTED = True
    _CUDA_OK = torch.cuda.is_available()
except ImportError:
    torch = None
    F = None
    _TORCH_IMPORTED = False
    _CUDA_OK = False

from workloads import (
    CONV_BATCH,
    CONV_CIN,
    CONV_COUT,
    CONV_K,
    GRAPH_AVG_DEGREE,
    SPMV_NNZ_PER_ROW,
    estimate_features,
)

_ENV_MODE = os.environ.get("SCHEDULER_GPU_MODE", "auto").lower()
if _ENV_MODE == "simulated":
    GPU_MODE = "simulated"
    _USE_REAL_CUDA = False
elif _CUDA_OK:
    GPU_MODE = "real"
    _USE_REAL_CUDA = True
else:
    GPU_MODE = "simulated"
    _USE_REAL_CUDA = False

_CPU_INPUT_CACHE: "OrderedDict[tuple, tuple]" = OrderedDict()
_GPU_INPUT_CACHE: "OrderedDict[tuple, tuple]" = OrderedDict()
_CACHE_LOCK = threading.Lock()
_WARMUP_LOCK = threading.Lock()
_MAX_CACHE_ENTRIES = 24
_WARMED_UP = False


def _cache_get(cache: OrderedDict, key: tuple):
    with _CACHE_LOCK:
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
    return None


def _cache_put(cache: OrderedDict, key: tuple, value: tuple) -> tuple:
    with _CACHE_LOCK:
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > _MAX_CACHE_ENTRIES:
            cache.popitem(last=False)
        return value


def _build_spmv_csr_arrays(size: int):
    nnz_row = min(SPMV_NNZ_PER_ROW, size)
    nnz = size * nnz_row
    crow = np.arange(size + 1, dtype=np.int64) * nnz_row
    base_cols = np.arange(nnz_row, dtype=np.int64) * max(1, size // max(nnz_row, 1))
    row_offsets = np.arange(size, dtype=np.int64)[:, None]
    cols = ((row_offsets + base_cols[None, :]) % size).reshape(-1)
    cols = np.sort(cols.reshape(size, nnz_row), axis=1).reshape(-1)
    vals = np.ones(nnz, dtype=np.float32) * 0.5
    vec = np.ones(size, dtype=np.float32)
    return crow, cols, vals, vec


def _get_cpu_inputs(kind: str, size: int) -> tuple:
    key = (kind, size)
    cached = _cache_get(_CPU_INPUT_CACHE, key)
    if cached is not None:
        return cached

    rng = np.random.default_rng(42)
    if kind == "matmul":
        val = (
            rng.standard_normal((size, size), dtype=np.float32),
            rng.standard_normal((size, size), dtype=np.float32),
        )
    elif kind == "conv2d":
        if _TORCH_IMPORTED:
            val = (
                torch.randn(CONV_BATCH, CONV_CIN, size, size, dtype=torch.float32),
                torch.randn(CONV_COUT, CONV_CIN, CONV_K, CONV_K, dtype=torch.float32),
            )
        else:
            val = (
                rng.standard_normal((CONV_BATCH, CONV_CIN, size, size), dtype=np.float32),
                rng.standard_normal((CONV_COUT, CONV_CIN, CONV_K, CONV_K), dtype=np.float32),
            )
    elif kind == "fft":
        val = (rng.standard_normal(size, dtype=np.float32),)
    elif kind == "spmv":
        crow, cols, vals, vec = _build_spmv_csr_arrays(size)
        if _SCIPY_OK:
            mat = _scipy_sparse.csr_matrix((vals, cols, crow), shape=(size, size), dtype=np.float32)
            val = (mat, vec)
        elif _TORCH_IMPORTED:
            mat = torch.sparse_csr_tensor(
                torch.from_numpy(crow),
                torch.from_numpy(cols),
                torch.from_numpy(vals),
                size=(size, size),
                dtype=torch.float32,
            )
            val = (mat, torch.from_numpy(vec))
        else:
            val = (crow, cols, vals, vec)
    elif kind == "graph_pagerank":
        deg = min(GRAPH_AVG_DEGREE, size)
        # Power-law skewed irregular neighbor indices exercise realistic cache/TLB misses
        src_idx = (rng.pareto(1.5, size=(size, deg)).astype(np.int64)) % size
        ranks = np.full(size, 1.0 / max(size, 1), dtype=np.float32)
        val = (src_idx, ranks)
    elif kind == "reduction":
        val = (rng.standard_normal(size, dtype=np.float32),)
    elif kind == "vector_add":
        val = (
            rng.standard_normal(size, dtype=np.float32),
            rng.standard_normal(size, dtype=np.float32),
        )
    elif kind == "memcopy":
        val = (rng.standard_normal(size, dtype=np.float32),)
    else:
        raise ValueError(f"unknown workload kind: {kind}")

    return _cache_put(_CPU_INPUT_CACHE, key, val)


def _get_gpu_real_inputs(kind: str, size: int, on_gpu: bool) -> tuple:
    key = (kind, size, bool(on_gpu))
    cached = _cache_get(_GPU_INPUT_CACHE, key)
    if cached is not None:
        return cached

    dev = torch.device("cuda" if on_gpu else "cpu")
    pin = not on_gpu

    def _safe_pin(t):
        if not pin:
            return t
        try:
            return t.pin_memory()
        except Exception:
            return t

    def _mk(shape):
        t = torch.randn(*shape, device=dev, dtype=torch.float32)
        return _safe_pin(t)

    if kind == "matmul":
        val = (_mk((size, size)), _mk((size, size)))
    elif kind == "conv2d":
        val = (
            _mk((CONV_BATCH, CONV_CIN, size, size)),
            _mk((CONV_COUT, CONV_CIN, CONV_K, CONV_K)),
        )
    elif kind == "fft":
        val = (_mk((size,)),)
    elif kind == "spmv":
        crow, cols, vals, vec = _build_spmv_csr_arrays(size)
        if on_gpu:
            c_g = torch.from_numpy(crow).to("cuda")
            col_g = torch.from_numpy(cols).to("cuda")
            val_g = torch.from_numpy(vals).to("cuda")
            v_g = torch.from_numpy(vec).to("cuda")
            try:
                mat = torch.sparse_csr_tensor(c_g, col_g, val_g, size=(size, size), dtype=torch.float32, device="cuda")
            except Exception:
                mat = None
            val = (mat, col_g, val_g, v_g)
        else:
            val = (
                _safe_pin(torch.from_numpy(crow)),
                _safe_pin(torch.from_numpy(cols)),
                _safe_pin(torch.from_numpy(vals)),
                _safe_pin(torch.from_numpy(vec)),
            )
    elif kind == "graph_pagerank":
        deg = min(GRAPH_AVG_DEGREE, size)
        rng_np = np.random.default_rng(42)
        src_np = (rng_np.pareto(1.5, size=(size, deg)).astype(np.int64)) % size
        ranks_np = np.full(size, 1.0 / max(size, 1), dtype=np.float32)
        if on_gpu:
            val = (torch.from_numpy(src_np).to("cuda"), torch.from_numpy(ranks_np).to("cuda"))
        else:
            val = (_safe_pin(torch.from_numpy(src_np)), _safe_pin(torch.from_numpy(ranks_np)))
    elif kind == "reduction":
        val = (_mk((size,)),)
    elif kind == "vector_add":
        val = (_mk((size,)), _mk((size,)))
    elif kind == "memcopy":
        val = (_mk((size,)),)
    else:
        raise ValueError(f"unknown workload kind: {kind}")

    return _cache_put(_GPU_INPUT_CACHE, key, val)


def warmup_devices() -> None:
    global _WARMED_UP
    if _WARMED_UP:
        return
    with _WARMUP_LOCK:
        if _WARMED_UP:
            return
        _WARMED_UP = True

    tiny_sizes = {
        "matmul": 32,
        "conv2d": 16,
        "fft": 4096,
        "spmv": 1000,
        "graph_pagerank": 2000,
        "reduction": 10000,
        "vector_add": 10000,
        "memcopy": 10000,
    }
    for k, s in tiny_sizes.items():
        _run_cpu_kernel(k, s)
        if _USE_REAL_CUDA:
            _run_gpu_real(k, s, data_on_gpu=False, return_to_host=True)
            _run_gpu_real(k, s, data_on_gpu=True, return_to_host=False)


def _run_cpu_kernel(kind: str, size: int) -> float:
    inputs = _get_cpu_inputs(kind, size)
    t0 = time.perf_counter()

    if kind == "matmul":
        a, b = inputs
        _ = a @ b
    elif kind == "conv2d":
        x, w = inputs
        if _TORCH_IMPORTED:
            _ = F.conv2d(x, w, padding=1)
        else:
            _ = x[:, :, :size, :size].sum()
    elif kind == "fft":
        (a,) = inputs
        _ = _scipy_fft.rfft(a) if _SCIPY_OK else np.fft.rfft(a)
    elif kind == "spmv":
        if _SCIPY_OK:
            mat, vec = inputs
            _ = mat @ vec
        elif _TORCH_IMPORTED:
            mat, vec = inputs
            _ = torch.mv(mat, vec)
        else:
            _, _, vals, _ = inputs
            _ = vals.sum()
    elif kind == "graph_pagerank":
        src_idx, ranks = inputs
        _ = np.float32(0.85) * ranks[src_idx].sum(axis=1) + np.float32(0.15 / max(size, 1))
    elif kind == "reduction":
        (a,) = inputs
        _ = float(np.dot(a, a))
    elif kind == "vector_add":
        a, b = inputs
        _ = a + b
    elif kind == "memcopy":
        (a,) = inputs
        _ = a.copy()
    else:
        raise ValueError(f"unknown workload kind: {kind}")

    return time.perf_counter() - t0


def _run_gpu_real(
    kind: str,
    size: int,
    data_on_gpu: bool = False,
    return_to_host: bool = True,
) -> float:
    device = torch.device("cuda")
    inputs = _get_gpu_real_inputs(kind, size, on_gpu=data_on_gpu)

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    if kind == "matmul":
        a, b = inputs
        if not data_on_gpu:
            a = a.to(device, non_blocking=True)
            b = b.to(device, non_blocking=True)
        out = a @ b
        if return_to_host:
            _ = out.to("cpu")

    elif kind == "conv2d":
        x, w = inputs
        if not data_on_gpu:
            x = x.to(device, non_blocking=True)
            w = w.to(device, non_blocking=True)
        out = F.conv2d(x, w, padding=1)
        if return_to_host:
            _ = out.to("cpu")

    elif kind == "fft":
        (a,) = inputs
        if not data_on_gpu:
            a = a.to(device, non_blocking=True)
        out = torch.fft.rfft(a)
        if return_to_host:
            _ = out.to("cpu")

    elif kind == "spmv":
        if data_on_gpu:
            mat, col_g, val_g, v = inputs
        else:
            c_t, col_t, val_t, v_t = inputs
            col_g = col_t.to(device, non_blocking=True)
            val_g = val_t.to(device, non_blocking=True)
            v = v_t.to(device, non_blocking=True)
            try:
                mat = torch.sparse_csr_tensor(
                    c_t.to(device, non_blocking=True),
                    col_g,
                    val_g,
                    size=(size, size),
                    dtype=torch.float32,
                    device=device,
                )
            except Exception:
                mat = None
        try:
            if mat is None:
                raise RuntimeError("fallback_spmv")
            out = torch.mv(mat, v)
        except Exception:
            # Irregular indirect gather + row reduction fallback for ROCm/WSL builds lacking hipSPARSE CSR
            out = (val_g * v[col_g]).view(size, -1).sum(dim=1)
        if return_to_host:
            _ = out.to("cpu")

    elif kind == "graph_pagerank":
        src_t, ranks_t = inputs
        if not data_on_gpu:
            src_t = src_t.to(device, non_blocking=True)
            ranks_t = ranks_t.to(device, non_blocking=True)
        out = 0.85 * ranks_t[src_t].sum(dim=1) + (0.15 / max(size, 1))
        if return_to_host:
            _ = out.to("cpu")

    elif kind == "reduction":
        (a,) = inputs
        if not data_on_gpu:
            a = a.to(device, non_blocking=True)
        out = torch.dot(a, a)
        if return_to_host:
            _ = out.item()

    elif kind == "vector_add":
        a, b = inputs
        if not data_on_gpu:
            a = a.to(device, non_blocking=True)
            b = b.to(device, non_blocking=True)
        out = a + b
        if return_to_host:
            _ = out.to("cpu")

    elif kind == "memcopy":
        (a,) = inputs
        if not data_on_gpu:
            a = a.to(device, non_blocking=True)
        out = a.clone()
        if return_to_host:
            _ = out.to("cpu")

    else:
        raise ValueError(f"unknown workload kind: {kind}")

    torch.cuda.synchronize()
    return time.perf_counter() - t0


_RX9070XT_PEAK_FLOPS = 33.5e12
_RX9070XT_VRAM_BW = 640.0e9
_PCIE_GEN4_X16_BW = 24.0e9
_PCIE_DMA_LATENCY_S = 15.0e-6
_HIP_LAUNCH_OVERHEAD_S = 65.0e-6

_KERNEL_PROFILE = {
    "matmul":         (0.75, 0.75, 1.5e8),
    "conv2d":         (0.65, 0.70, 1.2e8),
    "fft":            (0.35, 0.65, 2.0e6),
    "spmv":           (0.15, 0.35, 4.0e6),
    "graph_pagerank": (0.12, 0.28, 5.0e6),
    "reduction":      (0.50, 0.78, 2.0e6),
    "vector_add":     (0.50, 0.80, 2.0e6),
    "memcopy":        (1.00, 0.85, 2.0e6),
}


def _sim_pcie_transfer_s(num_bytes: int) -> float:
    if num_bytes <= 0:
        return 0.0
    return _PCIE_DMA_LATENCY_S + (num_bytes / _PCIE_GEN4_X16_BW)


def _run_gpu_simulated(
    kind: str,
    size: int,
    data_on_gpu: bool = False,
    return_to_host: bool = True,
) -> float:
    feat = estimate_features(
        kind, size, data_on_gpu=int(data_on_gpu), is_sink=int(return_to_host)
    )
    flops = feat["est_flops"]
    vram_bytes = feat["est_memory_bytes"]
    comp_eff, bw_eff, half_sat = _KERNEL_PROFILE[kind]

    work_metric = flops if kind in ("matmul", "conv2d") else vram_bytes
    occupancy = max(0.08, work_metric / (work_metric + half_sat))

    t_compute = (flops / (_RX9070XT_PEAK_FLOPS * comp_eff * occupancy)) if flops > 0 else 0.0
    t_mem = vram_bytes / (_RX9070XT_VRAM_BW * bw_eff * occupancy)
    t_kernel = _HIP_LAUNCH_OVERHEAD_S + max(t_compute, t_mem)

    t_h2d = 0.0 if data_on_gpu else _sim_pcie_transfer_s(feat["h2d_bytes"])
    t_d2h = _sim_pcie_transfer_s(feat["d2h_bytes"]) if return_to_host else 0.0

    jitter = random.uniform(0.98, 1.02)
    return (t_kernel + t_h2d + t_d2h) * jitter


def run_on_cpu(kind: str, size: int, data_on_gpu: bool = False) -> float:
    warmup_devices()
    cpu_s = _run_cpu_kernel(kind, size)

    if data_on_gpu:
        feat = estimate_features(kind, size, data_on_gpu=1)
        if _USE_REAL_CUDA:
            n_floats = max(1, feat["h2d_bytes"] // 4)
            tmp_gpu = torch.empty(n_floats, device="cuda", dtype=torch.float32)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = tmp_gpu.to("cpu")
            torch.cuda.synchronize()
            cpu_s += (time.perf_counter() - t0)
        else:
            cpu_s += _sim_pcie_transfer_s(feat["h2d_bytes"])

    return cpu_s


def run_on_gpu(
    kind: str,
    size: int,
    data_on_gpu: bool = False,
    return_to_host: bool = None,
    cpu_time_hint: float = None,
) -> float:
    warmup_devices()
    if return_to_host is None:
        return_to_host = not data_on_gpu
    if _USE_REAL_CUDA:
        return _run_gpu_real(
            kind, size, data_on_gpu=data_on_gpu, return_to_host=return_to_host
        )
    return _run_gpu_simulated(
        kind, size, data_on_gpu=data_on_gpu, return_to_host=return_to_host
    )
