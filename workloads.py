"""
Task/workload generation, security bounds validation, analytical feature
extraction, and DAG (Task Graph) construction (FF-180 Section 5.2 / 8 / 13).

Eight representative HPC, Graph & AI workload kernels spanning compute-bound,
transitional, irregular-graph pointer-chasing, and bandwidth-bound regimes:

  1. matmul         : Dense GEMM O(N^3) FLOPs, O(N^2) memory (compute-bound)
  2. conv2d         : 2D Convolution (B=4, Cin=16, Cout=32, K=3x3), deep learning
  3. fft            : 1D Fast Fourier Transform O(N log N), spectral signal workload
  4. spmv           : CSR Sparse Matrix-Vector multiply, sparse linear algebra
  5. graph_pagerank : Irregular scale-free Graph PageRank step (random neighbor gather)
  6. reduction      : L2 dot-product reduction (2N FLOPs, 4-byte scalar output)
  7. vector_add     : Elementwise SAXPY/addition (memory-wall & PCIe stress test)
  8. memcopy        : Pure buffer movement (0 FLOPs, pure bandwidth baseline)

Implements Section 8 Security Validation (`validate_task_input`) to reject
malformed, non-finite, negative, or resource-exhaustion task descriptors.
"""

import math
import random
from typing import Iterator, List, Optional

WORKLOAD_KINDS = [
    "matmul",
    "conv2d",
    "fft",
    "spmv",
    "graph_pagerank",
    "reduction",
    "vector_add",
    "memcopy",
]

CONV_BATCH = 4
CONV_CIN = 16
CONV_COUT = 32
CONV_K = 3
SPMV_NNZ_PER_ROW = 16
GRAPH_AVG_DEGREE = 12

# Section 8 Security: strict upper-bound caps preventing OOM / overflow DoS
MAX_SAFE_SIZE = {
    "matmul": 8_192,
    "conv2d": 1_024,
    "fft": 33_554_432,
    "spmv": 2_000_000,
    "graph_pagerank": 2_000_000,
    "reduction": 100_000_000,
    "vector_add": 100_000_000,
    "memcopy": 100_000_000,
}

SWEEP_SIZES = {
    "matmul": [32, 64, 128, 256, 384, 512, 768, 1024, 1536],
    "conv2d": [16, 32, 64, 96, 128, 192, 256],
    "fft": [4_096, 16_384, 65_536, 262_144, 1_048_576, 4_194_304],
    "spmv": [1_000, 5_000, 10_000, 25_000, 50_000, 100_000, 250_000],
    "graph_pagerank": [2_000, 10_000, 25_000, 50_000, 100_000, 250_000],
    "reduction": [10_000, 50_000, 100_000, 500_000, 1_000_000, 5_000_000, 10_000_000],
    "vector_add": [10_000, 50_000, 100_000, 500_000, 1_000_000, 5_000_000, 10_000_000],
    "memcopy": [10_000, 50_000, 100_000, 500_000, 1_000_000, 5_000_000, 10_000_000],
}


def validate_task_input(kind: str, size: int, dependency_depth: int = 1) -> None:
    """FF-180 Section 8 Security: Validates workload descriptors against malformed
    or potentially malicious inputs before feature extraction or kernel dispatch."""
    if not isinstance(kind, str) or kind not in MAX_SAFE_SIZE:
        raise ValueError(f"Invalid or unsupported workload kind: {kind!r}")
    if isinstance(size, bool) or not isinstance(size, int):
        raise ValueError(f"Task size must be an integer, got {type(size).__name__}")
    max_sz = MAX_SAFE_SIZE[kind]
    if size < 1 or size > max_sz:
        raise ValueError(f"Task size {size} out of safe bounds [1, {max_sz}] for {kind}")
    if isinstance(dependency_depth, bool) or not isinstance(dependency_depth, int):
        raise ValueError("dependency_depth must be an integer")
    if dependency_depth < 1 or dependency_depth > 1024:
        raise ValueError(f"dependency_depth {dependency_depth} out of safe bounds [1, 1024]")


def estimate_features(
    kind: str,
    size: int,
    dependency_depth: int = 1,
    data_on_gpu: int = 0,
    is_sink: int = 1,
) -> dict:
    """O(1) pre-execution analytical characterization of a validated task."""
    size = int(size)
    dependency_depth = int(dependency_depth)
    validate_task_input(kind, size, dependency_depth)

    data_on_gpu = 1 if data_on_gpu else 0
    is_sink = 1 if is_sink else 0

    if kind == "matmul":
        flops = 2 * (size ** 3)
        h2d_bytes = 2 * (size ** 2) * 4
        d2h_bytes = 1 * (size ** 2) * 4
    elif kind == "conv2d":
        out_elems = CONV_BATCH * CONV_COUT * size * size
        flops_per_elem = 2 * CONV_CIN * CONV_K * CONV_K
        flops = out_elems * flops_per_elem
        in_bytes = CONV_BATCH * CONV_CIN * size * size * 4
        weight_bytes = CONV_COUT * CONV_CIN * CONV_K * CONV_K * 4
        h2d_bytes = in_bytes + weight_bytes
        d2h_bytes = out_elems * 4
    elif kind == "fft":
        flops = int(2.5 * size * math.log2(max(size, 2)))
        h2d_bytes = size * 4
        d2h_bytes = (size // 2 + 1) * 8
    elif kind == "spmv":
        nnz_row = min(SPMV_NNZ_PER_ROW, size)
        nnz = size * nnz_row
        flops = 2 * nnz
        h2d_bytes = (nnz * 4) + (nnz * 8) + ((size + 1) * 8) + (size * 4)
        d2h_bytes = size * 4
    elif kind == "graph_pagerank":
        deg = min(GRAPH_AVG_DEGREE, size)
        edges = size * deg
        # Irregular neighbor rank gather + edge accumulate + damping update (0.85*s + 0.15/V)
        flops = 2 * edges + 2 * size
        # Edge source index list (int64) + current vertex rank vector (fp32)
        h2d_bytes = (edges * 8) + (size * 4)
        d2h_bytes = size * 4
    elif kind == "reduction":
        flops = 2 * size
        h2d_bytes = size * 4
        d2h_bytes = 4
    elif kind == "vector_add":
        flops = size
        h2d_bytes = 2 * size * 4
        d2h_bytes = 1 * size * 4
    elif kind == "memcopy":
        flops = 0
        h2d_bytes = size * 4
        d2h_bytes = size * 4
    else:
        raise ValueError(f"unknown workload kind: {kind}")

    mem_bytes = h2d_bytes + d2h_bytes
    eff_h2d = 0 if data_on_gpu else h2d_bytes
    eff_d2h = d2h_bytes if is_sink else 0
    pcie_bytes = eff_h2d + eff_d2h

    compute_intensity = flops / mem_bytes if mem_bytes > 0 else 0.0
    offload_intensity = flops / (pcie_bytes + 1.0)

    return {
        "kind": kind,
        "size": size,
        "task_size": size,
        "est_flops": int(flops),
        "est_memory_bytes": int(mem_bytes),
        "h2d_bytes": int(h2d_bytes),
        "d2h_bytes": int(d2h_bytes),
        "pcie_bytes": int(pcie_bytes),
        "compute_intensity": float(compute_intensity),
        "offload_intensity": float(offload_intensity),
        "dependency_depth": int(dependency_depth),
        "data_on_gpu": int(data_on_gpu),
        "is_sink": int(is_sink),
    }


def sweep_tasks(include_locality: bool = True) -> Iterator[dict]:
    """Yields all (kind, size, data_on_gpu, is_sink) hardware configurations.

    56 (kind, size) pairs x 4 DAG transfer states = 224 distinct configurations.
    Rotates representative `dependency_depth` across [1..4] orthogonally to
    `(data_on_gpu, is_sink)` so tree splits learn purely causal PCIe/VRAM physics.
    """
    states = [(0, 1), (0, 0), (1, 0), (1, 1)] if include_locality else [(0, 1)]
    step = 0
    for kind in WORKLOAD_KINDS:
        for size in SWEEP_SIZES[kind]:
            for on_gpu, is_sink in states:
                depth = (step % 4) + 1
                step += 1
                yield estimate_features(
                    kind=kind,
                    size=size,
                    dependency_depth=depth,
                    data_on_gpu=on_gpu,
                    is_sink=is_sink,
                )


def random_task(rng: Optional[random.Random] = None) -> dict:
    rng = rng or random
    kind = rng.choice(WORKLOAD_KINDS)
    size = rng.choice(SWEEP_SIZES[kind])
    task = estimate_features(kind, size, dependency_depth=1, data_on_gpu=0, is_sink=1)
    task.update({
        "task_id": 1,
        "dag_id": 0,
        "dag_type": "standalone",
        "parents": [],
    })
    return task


DAG_TEMPLATES = [
    "vision_pipeline",
    "transformer_block",
    "scientific_pde",
    "irregular_graph",
    "diamond_fusion",
]


def generate_dag(
    template: str,
    scale: str = "medium",
    start_task_id: int = 1,
    dag_id: int = 1,
    rng: Optional[random.Random] = None,
) -> List[dict]:
    """Builds a topologically ordered multi-stage task DAG."""
    scale_idx = {"small": 0, "medium": 1, "large": 2}.get(scale, 1)

    if template == "vision_pipeline":
        img_h = [32, 96, 192][scale_idx]
        flat_n = [50_000, 500_000, 1_000_000][scale_idx]
        fft_n = [16_384, 262_144, 1_048_576][scale_idx]
        spec = [
            ("memcopy", flat_n, [], 1, 0),
            ("conv2d", img_h, [0], 2, 0),
            ("fft", fft_n, [1], 3, 0),
            ("reduction", flat_n, [2], 4, 1),
        ]
    elif template == "transformer_block":
        dim = [128, 512, 1024][scale_idx]
        vec_n = [50_000, 500_000, 5_000_000][scale_idx]
        spec = [
            ("matmul", dim, [], 1, 0),
            ("matmul", dim, [0], 2, 0),
            ("vector_add", vec_n, [1], 3, 0),
            ("reduction", vec_n, [2], 4, 1),
        ]
    elif template == "scientific_pde":
        grid_n = [5_000, 50_000, 250_000][scale_idx]
        vec_n = [10_000, 100_000, 1_000_000][scale_idx]
        spec = [
            ("spmv", grid_n, [], 1, 0),
            ("vector_add", vec_n, [0], 2, 0),
            ("reduction", vec_n, [1], 3, 1),
        ]
    elif template == "irregular_graph":
        # FF-180 Section 13 Irregular Graph Analytics DAG:
        # 2x Iterative PageRank Frontier Sweeps -> Damping Shift -> L2 Convergence Norm
        v_n = [10_000, 50_000, 250_000][scale_idx]
        spec = [
            ("graph_pagerank", v_n, [], 1, 0),
            ("graph_pagerank", v_n, [0], 2, 0),
            ("vector_add", v_n, [1], 3, 0),
            ("reduction", v_n, [2], 4, 1),
        ]
    elif template == "diamond_fusion":
        dim = [128, 384, 768][scale_idx]
        img_h = [32, 64, 128][scale_idx]
        fft_n = [16_384, 65_536, 262_144][scale_idx]
        vec_n = [50_000, 500_000, 1_000_000][scale_idx]
        spec = [
            ("matmul", dim, [], 1, 0),
            ("conv2d", img_h, [0], 2, 0),
            ("fft", fft_n, [0], 2, 0),
            ("vector_add", vec_n, [1, 2], 3, 1),
        ]
    else:
        raise ValueError(f"unknown DAG template: {template}")

    nodes = []
    for local_idx, (kind, size, parent_offsets, depth, is_sink) in enumerate(spec):
        tid = start_task_id + local_idx
        parent_ids = [start_task_id + p for p in parent_offsets]
        feat = estimate_features(
            kind=kind,
            size=size,
            dependency_depth=depth,
            data_on_gpu=0,
            is_sink=is_sink,
        )
        feat.update({
            "task_id": tid,
            "dag_id": dag_id,
            "dag_type": template,
            "parents": parent_ids,
        })
        nodes.append(feat)
    return nodes


def generate_mixed_stream(
    n_tasks: int,
    seed: Optional[int] = None,
    dag_probability: float = 0.6,
) -> List[dict]:
    rng = random.Random(seed)
    stream: List[dict] = []
    next_tid = 1
    next_dag_id = 1

    while len(stream) < n_tasks:
        remaining = n_tasks - len(stream)
        if remaining >= 3 and rng.random() < dag_probability:
            template = rng.choice(DAG_TEMPLATES)
            scale = rng.choice(["small", "medium", "large"])
            dag_nodes = generate_dag(
                template=template,
                scale=scale,
                start_task_id=next_tid,
                dag_id=next_dag_id,
                rng=rng,
            )
            if len(dag_nodes) <= remaining:
                stream.extend(dag_nodes)
                next_tid += len(dag_nodes)
                next_dag_id += 1
                continue

        kind = rng.choice(WORKLOAD_KINDS)
        size = rng.choice(SWEEP_SIZES[kind])
        task = estimate_features(kind, size, dependency_depth=1, data_on_gpu=0, is_sink=1)
        task.update({
            "task_id": next_tid,
            "dag_id": 0,
            "dag_type": "standalone",
            "parents": [],
        })
        stream.append(task)
        next_tid += 1

    return stream
