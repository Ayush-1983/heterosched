"""
GitHub `.zip` Repository Static AST Analyzer & Live Heterogeneous Benchmarker
(`project_analyzer.py` -- FF-180 Section 5.2 / Section 8 / Developer Tooling).

Safely inspects an uploaded Python / OpenCV / PyTorch / NumPy / Jupyter (`.ipynb`)
project `.zip` archive strictly in memory. No code from the archive is ever
imported or executed; the archive is never extracted to disk (immune to
Zip-Slip path traversal) and per-file / total uncompressed byte budgets are
enforced (Zip-Bomb guard).

Pipeline
  1. Parse every `.py` file and every `.ipynb` code cell with `ast.parse`.
  2. Discover compute operations (`cv2.*`, `torch.*`, `F.*`, `np.*`, `scipy.*`,
     `nx.*`, the `@` operator, and `self.<layer>(x)` calls that resolve to
     `nn.Conv2d` / `nn.Linear` / `nn.MultiheadAttention` declared in `__init__`).
  3. Recover a per-function data-flow DAG with def-use analysis: an op depends
     on the ops that produced the variables it reads (and on nested calls whose
     results it consumes directly).
  4. Flag static performance anti-patterns at `file:line`
     (`.item()` sync stalls in loops, `.to("cuda")` in loops, ...).
  5. Place every op with the compiled C++17 `SchedulingEngine`, then run a
     function-level residency planner that compares
     {per-op greedy, whole-function on CPU, whole-function on GPU} using the
     engine's Roofline + PCIe cost model, so a chain of cheap memory-bound ops
     is not split across PCIe one op at a time.
  6. Execute the recovered DAG as a multi-iteration stream on the real
     concurrent runtime (3 CPU worker lanes + 1 GPU stream) under
     `Always-CPU`, `Always-GPU`, `Work-Stealing (Classical)` and
     `HeteroSched`, and report measured makespan / P99 / utilization.

Limitations (reported to the user, not hidden)
  * Tensor shapes are inferred from literal arguments where present
    (e.g. `cv2.resize(img, (640, 480))`); otherwise per-API defaults are used.
  * Calls through user-defined wrappers (`model(x)`) are not inlined.
  * On a machine without a supported discrete GPU the GPU lane runs in
    calibrated simulation mode (`GPU_MODE == "simulated"`), stated in the result.
"""

import ast
import io
import json
import os
import time
from typing import Callable, Optional
import zipfile
import numpy as np

from async_runtime import AsyncHeterogeneousRuntime
from benchmark import make_work_stealing_policy
from device_backend import GPU_MODE
from fallback_heuristic import classify_roofline
from scheduler_engine import SchedulingEngine
from workloads import MAX_SAFE_SIZE, estimate_features

MAX_ZIP_FILES = 250
MAX_SINGLE_FILE_BYTES = 2 * 1024 * 1024
MAX_TOTAL_UNCOMPRESSED_BYTES = 25 * 1024 * 1024
MAX_OPS_ANALYZED = 48
MAX_DIAGNOSTICS = 14
TRAINED_MAX_DEPTH = 4  # dependency_depth range seen by the trained decision tree

# Recognized call suffix -> (framework, mapped_kernel, default_size, description)
CALL_SIGNATURES = {
    # OpenCV (Computer Vision)
    "cvtColor": ("OpenCV", "vector_add", 921_600, "Color-space conversion (BGR/HSV/Gray)"),
    "resize": ("OpenCV", "memcopy", 921_600, "Spatial frame interpolation / resize"),
    "flip": ("OpenCV", "memcopy", 921_600, "Frame buffer mirror flip"),
    "inRange": ("OpenCV", "vector_add", 921_600, "HSV/RGB pixel range threshold mask"),
    "threshold": ("OpenCV", "vector_add", 921_600, "Binary pixel thresholding"),
    "bitwise_and": ("OpenCV", "vector_add", 921_600, "Bitwise pixel mask intersection"),
    "bitwise_or": ("OpenCV", "vector_add", 921_600, "Bitwise pixel mask union"),
    "bitwise_not": ("OpenCV", "vector_add", 921_600, "Bitwise pixel mask inversion"),
    "addWeighted": ("OpenCV", "vector_add", 921_600, "Alpha-blended frame composition"),
    "absdiff": ("OpenCV", "vector_add", 921_600, "Frame-to-frame motion difference"),
    "morphologyEx": ("OpenCV", "vector_add", 921_600, "Morphological open/close mask filter"),
    "dilate": ("OpenCV", "vector_add", 921_600, "Morphological mask dilation"),
    "erode": ("OpenCV", "vector_add", 921_600, "Morphological mask erosion"),
    "GaussianBlur": ("OpenCV", "conv2d", 128, "2D Gaussian spatial convolution filter"),
    "medianBlur": ("OpenCV", "conv2d", 128, "2D median spatial filter"),
    "filter2D": ("OpenCV", "conv2d", 128, "2D custom kernel spatial convolution"),
    "Sobel": ("OpenCV", "conv2d", 128, "2D Sobel spatial gradient convolution"),
    "Canny": ("OpenCV", "conv2d", 128, "Multi-stage Canny edge detector"),
    "Laplacian": ("OpenCV", "conv2d", 128, "2D Laplacian second-derivative filter"),
    "blobFromImage": ("OpenCV-DNN", "vector_add", 500_000, "DNN tensor normalization / NCHW pack"),
    "calcHist": ("OpenCV", "reduction", 921_600, "Channel intensity histogram reduction"),
    "countNonZero": ("OpenCV", "reduction", 921_600, "Active mask pixel count reduction"),
    "dft": ("OpenCV", "fft", 262_144, "2D Discrete Fourier Transform"),
    "convolve2d": ("SciPy-Signal", "conv2d", 128, "2D spatial signal convolution"),
    # PyTorch / Keras / NumPy
    "Conv2d": ("PyTorch", "conv2d", 128, "2D convolutional layer"),
    "Conv2D": ("Keras/TF", "conv2d", 128, "2D convolutional layer"),
    "conv2d": ("PyTorch", "conv2d", 128, "Functional 2D spatial convolution"),
    "Linear": ("PyTorch", "matmul", 512, "Dense linear projection (GEMM)"),
    "Dense": ("Keras/TF", "matmul", 512, "Dense fully-connected layer (GEMM)"),
    "linear": ("PyTorch", "matmul", 512, "Functional dense matrix projection"),
    "MultiheadAttention": ("PyTorch", "matmul", 768, "Scaled dot-product multi-head attention"),
    "matmul": ("PyTorch/NumPy", "matmul", 512, "Dense matrix-matrix multiplication"),
    "bmm": ("PyTorch", "matmul", 512, "Batched matrix-matrix multiplication"),
    "mm": ("PyTorch", "matmul", 512, "2D matrix multiplication"),
    "einsum": ("PyTorch/NumPy", "matmul", 512, "Einstein tensor contraction"),
    "backward": ("PyTorch-Autograd", "conv2d", 128, "Reverse-mode autograd pass (modeled as conv-class work)"),
    "rfft": ("PyTorch/NumPy", "fft", 262_144, "1D real Fast Fourier Transform"),
    "fft": ("PyTorch/NumPy", "fft", 262_144, "Fast Fourier Transform"),
    "fft2": ("PyTorch/NumPy", "fft", 262_144, "2D spectral Fast Fourier Transform"),
    "stft": ("PyTorch", "fft", 262_144, "Short-Time Fourier Transform spectrogram"),
    "spmm": ("PyTorch-Sparse", "spmv", 50_000, "Sparse matrix multiplication"),
    "csr_matrix": ("SciPy-Sparse", "spmv", 50_000, "CSR sparse linear operator"),
    "pagerank": ("Graph-Analytics", "graph_pagerank", 50_000, "Irregular scale-free graph PageRank"),
    "bfs_edges": ("Graph-Analytics", "graph_pagerank", 50_000, "Irregular breadth-first graph traversal"),
    "relu": ("PyTorch", "vector_add", 500_000, "Elementwise ReLU activation"),
    "softmax": ("PyTorch", "reduction", 100_000, "Softmax normalization reduction"),
    "cross_entropy": ("PyTorch", "reduction", 50_000, "Cross-entropy log-softmax loss reduction"),
    "CrossEntropyLoss": ("PyTorch", "reduction", 50_000, "Cross-entropy loss module"),
    "mse_loss": ("PyTorch", "reduction", 100_000, "Mean-squared error reduction"),
    "item": ("PyTorch-Sync", "reduction", 10_000, "Device-to-host scalar sync (.item)"),
    "argmax": ("PyTorch/NumPy", "reduction", 100_000, "Top-1 index argmax reduction"),
    "norm": ("PyTorch/NumPy", "reduction", 500_000, "Vector/tensor L2 norm reduction"),
    "mean": ("PyTorch/NumPy", "reduction", 500_000, "Statistical mean reduction"),
    "sum": ("PyTorch/NumPy", "reduction", 500_000, "Elementwise sum reduction"),
    "hypot": ("NumPy", "vector_add", 1_000_000, "Elementwise Euclidean magnitude"),
    "add": ("PyTorch/NumPy", "vector_add", 500_000, "Elementwise tensor addition"),
    "clone": ("PyTorch", "memcopy", 500_000, "Device tensor memory clone"),
    "copy": ("NumPy", "memcopy", 500_000, "Host buffer memory copy"),
}

# nn.Module constructors: inside a class these are *declarations*, executed when called.
LAYER_CONSTRUCTORS = {"Conv2d", "Conv2D", "Linear", "Dense", "MultiheadAttention", "CrossEntropyLoss"}

# Ambiguous method names that only count with an explicit array/tensor library prefix
PREFIX_REQUIRED_CALLS = {"sum", "mean", "add", "copy", "clone", "norm", "resize", "relu", "softmax"}
ARRAY_PREFIXES = ("np.", "numpy.", "torch.", "F.", "functional.", "cv2.", "scipy.", "tf.", "jnp.", "linalg.")

SEVERITY_ORDER = {"CRITICAL": 0, "WARN": 1, "OPTIMIZED": 2, "INFO": 3}


# --------------------------------------------------------------------------- #
#  Safe in-memory archive reader
# --------------------------------------------------------------------------- #
def _extract_python_sources_from_zip(zip_bytes: bytes) -> list[tuple[str, str, Optional[list[str]]]]:
    """Reads `.py` sources and `.ipynb` code cells in memory with Zip-Bomb guards."""
    sources: list[tuple[str, str, Optional[list[str]]]] = []
    total_bytes = 0

    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        candidates: list[tuple[zipfile.ZipInfo, list[str]]] = []
        for info in zf.infolist():
            if info.is_dir():
                continue
            norm_path = os.path.normpath(info.filename).lstrip("/\\")
            parts = [p for p in norm_path.replace("\\", "/").split("/") if p and p != "."]
            if not parts or ".." in parts:
                continue
            if any(
                p.startswith(".")
                or p in ("__pycache__", "venv", "env", "node_modules", "build", "dist", "site-packages")
                for p in parts
            ):
                continue
            candidates.append((info, parts))

        # Strip a single GitHub wrapper folder (`repo-main/...`) only if every file shares it
        roots = {parts[0] for _, parts in candidates}
        strip_root = len(roots) == 1 and all(len(parts) > 1 for _, parts in candidates)

        for info, parts in candidates:
            if len(sources) >= MAX_ZIP_FILES:
                break
            rel_name = "/".join(parts[1:]) if strip_root else "/".join(parts)
            low = rel_name.lower()
            if not (low.endswith(".py") or low.endswith(".ipynb")):
                continue
            if info.file_size <= 0 or info.file_size > MAX_SINGLE_FILE_BYTES:
                continue
            if total_bytes + info.file_size > MAX_TOTAL_UNCOMPRESSED_BYTES:
                break

            # Never trust the header size alone: cap the actual decompressed read
            with zf.open(info) as fh:
                raw = fh.read(MAX_SINGLE_FILE_BYTES + 1)
            if len(raw) > MAX_SINGLE_FILE_BYTES:
                continue
            total_bytes += len(raw)

            if low.endswith(".py"):
                sources.append((rel_name, raw.decode("utf-8", errors="ignore"), None))
            else:
                try:
                    nb = json.loads(raw.decode("utf-8", errors="ignore"))
                    code_lines: list[str] = []
                    line_labels: list[str] = []
                    cell_no = 0
                    for c in nb.get("cells", []):
                        if c.get("cell_type") != "code":
                            continue
                        cell_no += 1
                        src = c.get("source", [])
                        src = "".join(src) if isinstance(src, list) else str(src)
                        for ln_no, ln in enumerate(src.splitlines(), start=1):
                            # Blank out IPython magics / shell escapes (keeps line numbering exact)
                            code_lines.append("" if ln.lstrip().startswith(("%", "!")) else ln)
                            line_labels.append(f"cell{cell_no}:{ln_no}")
                        code_lines.append("")
                        line_labels.append(f"cell{cell_no}:end")
                    if code_lines:
                        sources.append((rel_name, "\n".join(code_lines), line_labels))
                except (ValueError, AttributeError, TypeError):
                    pass

    return sources


# --------------------------------------------------------------------------- #
#  AST scanning with def-use data-flow recovery
# --------------------------------------------------------------------------- #
def _call_chain_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _call_chain_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    if isinstance(node, ast.Call):
        return _call_chain_name(node.func)
    return ""


def _infer_size_from_args(short_name: str, kernel: str, call_node: ast.Call, default_size: int) -> int:
    """Infers a problem size from literal arguments, else returns the API default."""
    # Explicit 2D spatial resolution tuples, e.g. cv2.resize(img, (640, 480)).
    # 3-tuples (HSV colors) and small filter kernels such as (3, 3) are ignored.
    for arg in call_node.args:
        if isinstance(arg, ast.Tuple) and len(arg.elts) == 2:
            dims = [
                el.value
                for el in arg.elts
                if isinstance(el, ast.Constant) and isinstance(el.value, int) and not isinstance(el.value, bool)
            ]
            if len(dims) == 2 and dims[0] >= 64 and dims[1] >= 64:
                if kernel in ("vector_add", "memcopy", "reduction"):
                    return max(10_000, min(10_000_000, dims[0] * dims[1]))
                if kernel in ("matmul", "conv2d"):
                    return max(64, min(1024, max(dims)))

    int_literals = [
        arg.value
        for arg in call_node.args
        if isinstance(arg, ast.Constant)
        and isinstance(arg.value, int)
        and not isinstance(arg.value, bool)
        and arg.value > 0
    ]
    if int_literals:
        mx = max(int_literals)
        if kernel == "conv2d":
            # Conv2d(in_ch, out_ch, k): ints are channel counts, keep spatial default unless large
            return max(default_size, min(256, mx)) if mx >= 128 else default_size
        if kernel == "matmul":
            return max(64, min(1536, mx)) if mx >= 64 else default_size
        if kernel in ("fft", "spmv", "graph_pagerank", "reduction", "vector_add", "memcopy") and short_name != "inRange":
            if mx >= 4096:
                return min(10_000_000, mx)
    return default_size


def _names_read(node: Optional[ast.AST]) -> set[str]:
    if node is None:
        return set()
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def _target_names(target: ast.AST) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        out = []
        for el in target.elts:
            out.extend(_target_names(el))
        return out
    if isinstance(target, ast.Starred):
        return _target_names(target.value)
    return []


class _RepoASTScanner(ast.NodeVisitor):
    """Collects compute ops (post-order, so producers precede consumers) with
    intra-function def-use parent edges, plus static anti-pattern diagnostics."""

    def __init__(self, filename: str, line_labels: Optional[list[str]] = None):
        self.filename = filename
        self.line_labels = line_labels
        self.scope_stack: list[str] = ["<module>"]
        self.class_stack: list[str] = []
        self.loop_depth = 0
        self.ops: list[dict] = []
        self.diagnostics: list[dict] = []
        self.layer_decls: dict[tuple[str, str], tuple[str, int]] = {}  # (class, attr) -> (ctor, size)
        self.layer_decl_count = 0
        self.producers: list[dict[str, int]] = [{}]  # per-scope var -> local op index
        self.signatures: dict[str, str] = {}

    @property
    def current_scope(self) -> str:
        return self.scope_stack[-1]

    def line_label(self, lineno: int) -> str:
        if self.line_labels and 1 <= lineno <= len(self.line_labels):
            return self.line_labels[lineno - 1]
        return str(lineno)

    def loc(self, lineno: int) -> str:
        return f"{self.filename}:{self.line_label(lineno)}"

    # --- scopes ------------------------------------------------------------ #
    def visit_ClassDef(self, node: ast.ClassDef):
        self.class_stack.append(node.name)
        # Pass 1: harvest `self.x = nn.Layer(...)` declarations anywhere in the class
        for sub in ast.walk(node):
            if isinstance(sub, ast.Assign) and isinstance(sub.value, ast.Call):
                ctor = _call_chain_name(sub.value.func).split(".")[-1]
                if ctor in LAYER_CONSTRUCTORS:
                    for tgt in sub.targets:
                        if (
                            isinstance(tgt, ast.Attribute)
                            and isinstance(tgt.value, ast.Name)
                            and tgt.value.id == "self"
                        ):
                            kind = CALL_SIGNATURES[ctor][1]
                            size = _infer_size_from_args(ctor, kind, sub.value, CALL_SIGNATURES[ctor][2])
                            self.layer_decls[(node.name, tgt.attr)] = (ctor, size)
        self.generic_visit(node)
        self.class_stack.pop()

    def _visit_function(self, node):
        qual = f"{self.class_stack[-1]}.{node.name}" if self.class_stack else node.name
        try:
            self.signatures[qual] = ast.unparse(node.args)
        except Exception:
            self.signatures[qual] = "*args"
        self.scope_stack.append(qual)
        self.producers.append({})
        saved_loop = self.loop_depth
        self.loop_depth = 0
        self.generic_visit(node)
        self.loop_depth = saved_loop
        self.producers.pop()
        self.scope_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef):
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
        self._visit_function(node)

    def visit_For(self, node: ast.For):
        self.visit(node.iter)
        self.loop_depth += 1
        self.visit(node.target)
        for stmt in node.body:
            self.visit(stmt)
        self.loop_depth -= 1
        for stmt in node.orelse:
            self.visit(stmt)

    def visit_While(self, node: ast.While):
        self.loop_depth += 1
        self.generic_visit(node)
        self.loop_depth -= 1

    # --- data flow --------------------------------------------------------- #
    def _scope_op_indices(self) -> list[int]:
        scope = self.current_scope
        return [i for i, o in enumerate(self.ops) if o["scope"] == scope]

    def _bind_targets(self, targets: list[ast.AST], first_new: int):
        if len(self.ops) <= first_new:
            # Plain re-assignment (`y = x`) propagates producer identity
            return
        producer = len(self.ops) - 1  # post-order: outermost call of the RHS is last
        for tgt in targets:
            for name in _target_names(tgt):
                self.producers[-1][name] = producer

    def visit_Assign(self, node: ast.Assign):
        first_new = len(self.ops)
        self.visit(node.value)
        self._bind_targets(node.targets, first_new)
        if len(self.ops) == first_new:
            # `b = a` aliasing: b inherits a's producer
            if isinstance(node.value, ast.Name) and node.value.id in self.producers[-1]:
                for tgt in node.targets:
                    for name in _target_names(tgt):
                        self.producers[-1][name] = self.producers[-1][node.value.id]
        for tgt in node.targets:
            self.visit(tgt)

    def visit_AugAssign(self, node: ast.AugAssign):
        first_new = len(self.ops)
        self.visit(node.value)
        self._bind_targets([node.target], first_new)

    def visit_AnnAssign(self, node: ast.AnnAssign):
        first_new = len(self.ops)
        if node.value is not None:
            self.visit(node.value)
            self._bind_targets([node.target], first_new)

    # --- op discovery ------------------------------------------------------ #
    def _append_op(self, node: ast.AST, expr: str, framework: str, kind: str, size: int,
                   description: str, read_names: set[str], nested_from: int):
        size = int(max(1, min(size, MAX_SAFE_SIZE[kind])))
        parents = set()
        for name in read_names:
            if name in self.producers[-1]:
                parents.add(self.producers[-1][name])
        # Ops nested inside this call's arguments feed it directly
        for i in range(nested_from, len(self.ops)):
            if self.ops[i]["scope"] == self.current_scope:
                parents.add(i)
        self.ops.append({
            "file": self.filename,
            "line": getattr(node, "lineno", 1),
            "line_label": self.line_label(getattr(node, "lineno", 1)),
            "location": self.loc(getattr(node, "lineno", 1)),
            "scope": self.current_scope,
            "in_loop": self.loop_depth > 0,
            "expr": expr,
            "framework": framework,
            "kind": kind,
            "size": size,
            "description": description,
            "parents_local": sorted(parents),
        })

    def visit_BinOp(self, node: ast.BinOp):
        nested_from = len(self.ops)
        self.generic_visit(node)
        if isinstance(node.op, ast.MatMult):
            self._append_op(
                node, "A @ B", "Python-MatMult", "matmul", 512,
                "Matrix multiplication operator (@)",
                _names_read(node.left) | _names_read(node.right), nested_from,
            )

    def visit_Call(self, node: ast.Call):
        full_name = _call_chain_name(node.func)
        short_name = full_name.split(".")[-1] if full_name else ""
        lineno = getattr(node, "lineno", 1)

        # Anti-pattern: explicit host->device moves inside a loop
        is_cuda_move = short_name == "cuda" or (
            short_name == "to"
            and any(
                isinstance(a, ast.Constant) and isinstance(a.value, str) and "cuda" in a.value.lower()
                for a in list(node.args) + [k.value for k in node.keywords]
            )
        )
        if is_cuda_move and self.loop_depth > 0:
            self.diagnostics.append({
                "severity": "WARN",
                "code": "PCIE_TRANSFER_IN_LOOP",
                "location": self.loc(lineno),
                "message": f"`{full_name}(...)` inside a loop issues a host-to-device PCIe copy every iteration; "
                           f"prefetch with pinned memory (`pin_memory=True`, `non_blocking=True`) or keep data resident.",
            })

        # Anti-pattern: .item() / .cpu() / .numpy() sync barrier inside a loop
        if short_name in ("item", "cpu", "numpy") and self.loop_depth > 0 and isinstance(node.func, ast.Attribute):
            self.diagnostics.append({
                "severity": "CRITICAL",
                "code": "SYNC_STALL_IN_LOOP",
                "location": self.loc(lineno),
                "message": f"`{full_name}()` inside a loop in `{self.current_scope}` blocks the host until the GPU "
                           f"queue drains, every iteration. Accumulate on-device and sync once after the loop.",
            })

        nested_from = len(self.ops)
        self.generic_visit(node)

        receiver_names = _names_read(node.func.value) if isinstance(node.func, ast.Attribute) else set()
        arg_names = set()
        for a in node.args:
            arg_names |= _names_read(a)
        for k in node.keywords:
            arg_names |= _names_read(k.value)

        # `self.conv1(x)` resolving to an nn.Module layer declared on the enclosing class
        if (
            self.class_stack
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "self"
            and (self.class_stack[-1], node.func.attr) in self.layer_decls
        ):
            ctor, size = self.layer_decls[(self.class_stack[-1], node.func.attr)]
            fw, kind, _def, desc = CALL_SIGNATURES[ctor]
            self._append_op(node, f"self.{node.func.attr}  [{ctor}]", fw, kind, size,
                            f"{desc} (layer call)", arg_names, nested_from)
            return

        if short_name not in CALL_SIGNATURES:
            return
        if short_name in PREFIX_REQUIRED_CALLS and not any(
            full_name.startswith(pfx) or f".{pfx}" in full_name for pfx in ARRAY_PREFIXES
        ):
            return
        if short_name in LAYER_CONSTRUCTORS:
            # Constructing a layer allocates weights; it is not the forward compute
            self.layer_decl_count += 1
            return

        fw, kind, def_sz, desc = CALL_SIGNATURES[short_name]
        size = _infer_size_from_args(short_name, kind, node, def_sz)
        reads = arg_names | (receiver_names - {"self", "np", "torch", "cv2", "F", "nn", "nx", "scipy"})
        self._append_op(node, full_name or short_name, fw, kind, size, desc, reads, nested_from)


# --------------------------------------------------------------------------- #
#  Function-level residency planner
# --------------------------------------------------------------------------- #
def _fmt_lines(lines: list[str]) -> str:
    uniq = list(dict.fromkeys(str(x) for x in lines))
    return ", ".join(uniq[:8]) + (", ..." if len(uniq) > 8 else "")


def _loc_key(location: str) -> tuple:
    fname, _, line = location.rpartition(":")
    return (fname, int(line) if line.isdigit() else 0)


def _critical_path_us(nodes: list[dict], costs: list[float]) -> float:
    finish = [0.0] * len(nodes)
    for i, nd in enumerate(nodes):
        finish[i] = costs[i] + max((finish[p] for p in nd["parents"]), default=0.0)
    return max(finish, default=0.0)


def _group_costs_us(sched: SchedulingEngine, nodes: list[dict], cpu_workers: int) -> dict:
    """Estimated cost of one function DAG under each placement mode, using the
    same Roofline + PCIe cost model as the engine's Queue-EFT layer.
    `nodes` are topologically ordered with group-local `parents`.

    CPU work is spread over `cpu_workers` lanes, so its span is
    max(critical path, total work / lanes); the GPU is a single in-order stream,
    so its span is the sum of its kernels."""
    n = len(nodes)
    w = max(1, cpu_workers)
    has_child = [False] * n
    for nd in nodes:
        for p in nd["parents"]:
            has_child[p] = True

    def feat(i: int, on_gpu: int) -> dict:
        nd = nodes[i]
        return estimate_features(nd["kind"], nd["size"], nd["depth"], on_gpu, 0 if has_child[i] else 1)

    cpu_costs = [sched._estimate_runtime_cpu_us(feat(i, 0)) for i in range(n)]
    gpu_costs = [sched._estimate_gpu_time_us(feat(i, 1 if nodes[i]["parents"] else 0)) for i in range(n)]

    greedy_dev: list[str] = []
    greedy_dec: list[dict] = []
    greedy_costs: list[float] = []
    for i in range(n):
        ps = nodes[i]["parents"]
        on_gpu = 1 if ps and all(greedy_dev[p] == "GPU" for p in ps) else 0
        f = feat(i, on_gpu)
        dec = sched.decide(f)
        greedy_dev.append(dec["device"])
        greedy_dec.append(dec)
        greedy_costs.append(
            sched._estimate_gpu_time_us(f) if dec["device"] == "GPU" else sched._estimate_runtime_cpu_us(f)
        )

    greedy_cpu_work = sum(c for c, d in zip(greedy_costs, greedy_dev) if d == "CPU")
    greedy_gpu_work = sum(c for c, d in zip(greedy_costs, greedy_dev) if d == "GPU")
    cpu_work = sum(cpu_costs)
    gpu_work = sum(gpu_costs)
    cpu_cp = _critical_path_us(nodes, cpu_costs)
    greedy_cp = _critical_path_us(nodes, greedy_costs)
    return {
        "workers": w,
        "cpu_work_us": cpu_work,
        "cpu_cp_us": cpu_cp,
        "cpu_us": max(cpu_cp, cpu_work / w),
        "gpu_us": gpu_work,
        "greedy_cpu_work_us": greedy_cpu_work,
        "greedy_gpu_work_us": greedy_gpu_work,
        "greedy_cp_us": greedy_cp,
        "greedy_us": max(greedy_cp, greedy_cpu_work / w, greedy_gpu_work),
        "greedy_devices": greedy_dev,
        "greedy_decisions": greedy_dec,
        "has_child": has_child,
    }


def _mode_efts(costs: dict, cpu_wait_us: float = 0.0, gpu_wait_us: float = 0.0) -> dict:
    w = costs["workers"]
    return {
        "GREEDY": max(
            costs["greedy_cp_us"],
            (cpu_wait_us + costs["greedy_cpu_work_us"] / w) if costs["greedy_cpu_work_us"] > 0 else 0.0,
            (gpu_wait_us + costs["greedy_gpu_work_us"]) if costs["greedy_gpu_work_us"] > 0 else 0.0,
        ),
        "CPU": max(costs["cpu_cp_us"], cpu_wait_us + costs["cpu_work_us"] / w),
        "GPU": gpu_wait_us + costs["gpu_us"],
    }


def _choose_mode(costs: dict, cpu_wait_us: float = 0.0, gpu_wait_us: float = 0.0) -> str:
    """Pin a whole function to one device only when its earliest-finish estimate
    beats the engine's per-op greedy plan by >= 10% (hysteresis keeps the learned
    per-op decisions unless the function-level gain is clear)."""
    eft = _mode_efts(costs, cpu_wait_us, gpu_wait_us)
    best_pin = min(("CPU", "GPU"), key=lambda k: eft[k])
    return best_pin if eft[best_pin] < 0.90 * eft["GREEDY"] else "GREEDY"


def make_function_planner_policy(
    sched: SchedulingEngine, group_costs: dict[str, dict], cpu_workers: int
) -> Callable:
    """HeteroSched runtime policy: Queue-Aware EFT per op (C++17 engine), plus a
    function-level residency decision taken once at the first dispatched op of
    each DAG instance. The policy keeps its own reservation horizon for the GPU
    stream and the CPU pool, so later instances see the projected backlog of
    already-planned functions (HEFT-style list scheduling)."""
    pins: dict[int, str] = {}
    gpu_free = [0.0]
    cpu_pool_free = [0.0]
    w = max(1, cpu_workers)

    def _policy(feat: dict, cpu_wait_us: float, gpu_wait_us: float):
        dec = sched.decide_concurrent(feat, cpu_wait_us, gpu_wait_us)
        dag_id = int(feat.get("dag_id", 0))
        costs = group_costs.get(feat.get("dag_type", ""))
        if dag_id == 0 or costs is None:
            return dec
        if dag_id not in pins:
            now = time.perf_counter()
            cw = max(cpu_wait_us, (cpu_pool_free[0] - now) * 1e6)
            gw = max(gpu_wait_us, (gpu_free[0] - now) * 1e6)
            mode = _choose_mode(costs, cw, gw)
            pins[dag_id] = mode
            cpu_work = costs["cpu_work_us"] if mode == "CPU" else (
                costs["greedy_cpu_work_us"] if mode == "GREEDY" else 0.0)
            gpu_work = costs["gpu_us"] if mode == "GPU" else (
                costs["greedy_gpu_work_us"] if mode == "GREEDY" else 0.0)
            if cpu_work > 0:
                cpu_pool_free[0] = max(now, cpu_pool_free[0]) + (cpu_work / w) * 1e-6
            if gpu_work > 0:
                gpu_free[0] = max(now, gpu_free[0]) + gpu_work * 1e-6
        mode = pins[dag_id]
        if mode in ("CPU", "GPU") and dec["device"] != mode:
            dec = dict(dec)
            dec["device"] = mode
            dec["rule_summary"] = f"{dec.get('rule_summary', '')} [Function pin -> {mode}]"
        return dec

    return _policy


# --------------------------------------------------------------------------- #
#  Public entry point
# --------------------------------------------------------------------------- #
def analyze_and_benchmark_zip(
    zip_bytes: bytes,
    archive_name: str = "uploaded_repo.zip",
    engine: Optional[SchedulingEngine] = None,
    cpu_workers: int = 3,
    trials: int = 3,
) -> dict:
    """Scans the archive's AST, places every op with the C++17 engine plus the
    function-level planner, and benchmarks the recovered DAG live under 4 policies."""
    t0 = time.perf_counter()
    try:
        sources = _extract_python_sources_from_zip(zip_bytes)
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Not a valid .zip archive: {exc}") from exc
    if not sources:
        raise ValueError("No Python (.py) or Jupyter (.ipynb) source files found in archive.")

    sched = engine or SchedulingEngine(prefer_cpp=True, enable_online_adaptation=True)

    all_ops: list[dict] = []
    diagnostics: list[dict] = []
    scanned_files: list[str] = []
    parse_errors: list[str] = []
    layer_decls = 0
    total_lines = 0
    signatures: dict[str, str] = {}

    for fname, code_txt, line_labels in sources:
        try:
            tree = ast.parse(code_txt, filename=fname)
        except (SyntaxError, ValueError):
            parse_errors.append(fname)
            continue
        scanned_files.append(fname)
        total_lines += code_txt.count("\n") + 1
        scanner = _RepoASTScanner(fname, line_labels)
        scanner.visit(tree)
        base = len(all_ops)
        for op in scanner.ops:
            op["parents_global"] = [base + p for p in op.pop("parents_local")]
            all_ops.append(op)
        diagnostics.extend(scanner.diagnostics)
        for qual, sig in scanner.signatures.items():
            signatures[f"{fname}::{qual}"] = sig
        layer_decls += scanner.layer_decl_count + len(scanner.layer_decls)

    if not scanned_files:
        raise ValueError("None of the Python sources in the archive could be parsed.")
    if not all_ops:
        raise ValueError(
            f"Scanned {len(scanned_files)} file(s) but found no recognized compute operations "
            "(OpenCV / PyTorch / NumPy / SciPy / NetworkX calls)."
        )

    truncated = len(all_ops) > MAX_OPS_ANALYZED
    kept = all_ops[:MAX_OPS_ANALYZED]
    kept_ids = set(range(len(kept)))

    # Group into per-function DAGs (ops are already topologically ordered: post-order)
    groups: dict[str, list[int]] = {}
    for gi, op in enumerate(kept):
        groups.setdefault(f"{op['file']}::{op['scope']}", []).append(gi)

    ast_plan: list[dict] = []
    group_templates: dict[str, list[dict]] = {}
    group_costs: dict[str, dict] = {}
    group_modes: dict[str, str] = {}
    planner_notes: list[dict] = []

    for gkey, members in groups.items():
        local_of = {g: i for i, g in enumerate(members)}
        nodes = []
        ancestors: list[set[int]] = []
        for g in members:
            op = kept[g]
            raw_parents = {local_of[p] for p in op["parents_global"] if p in kept_ids and p in local_of}
            # Transitive reduction: drop a parent already reachable through another parent
            parents = sorted(p for p in raw_parents if not any(p in ancestors[q] for q in raw_parents if q != p))
            anc: set[int] = set()
            for p in parents:
                anc.add(p)
                anc |= ancestors[p]
            ancestors.append(anc)
            depth = 1 + max((nodes[p]["depth"] for p in parents), default=0)
            nodes.append({
                "kind": op["kind"],
                "size": op["size"],
                "parents": parents,
                "depth": min(depth, TRAINED_MAX_DEPTH),
                "true_depth": depth,
            })
        costs = _group_costs_us(sched, nodes, cpu_workers)
        mode = _choose_mode(costs) if len(nodes) > 1 else "GREEDY"
        group_costs[gkey] = costs
        group_modes[gkey] = mode
        group_templates[gkey] = nodes

        if mode != "GREEDY":
            chosen_us = costs["gpu_us"] if mode == "GPU" else costs["cpu_us"]
            planner_notes.append({
                "severity": "OPTIMIZED",
                "code": "FUNCTION_RESIDENCY_PIN",
                "location": kept[members[0]]["location"],
                "message": f"`{kept[members[0]]['scope']}` ({len(nodes)} ops) pinned to {mode}: estimated "
                           f"{chosen_us:.0f} us vs {costs['greedy_us']:.0f} us per-op greedy "
                           f"(CPU {costs['cpu_us']:.0f} us / GPU {costs['gpu_us']:.0f} us).",
            })

        final_dev: list[str] = []
        pinned_cpu_lines: list[str] = []
        resident_lines: list[str] = []
        resident_bytes = 0.0
        for i, g in enumerate(members):
            op = kept[g]
            dec = costs["greedy_decisions"][i]
            device = dec["device"] if mode == "GREEDY" else mode
            ps = nodes[i]["parents"]
            on_gpu = 1 if ps and all(final_dev[p] == "GPU" for p in ps) else 0
            final_dev.append(device)
            f = estimate_features(op["kind"], op["size"], nodes[i]["depth"], on_gpu,
                                  0 if costs["has_child"][i] else 1)

            if device == "CPU" and op["framework"].startswith("OpenCV") and f["compute_intensity"] < 1.25 \
                    and op["kind"] in ("vector_add", "memcopy"):
                pinned_cpu_lines.append(op["line_label"])
            if on_gpu and device == "GPU":
                resident_lines.append(op["line_label"])
                resident_bytes += f["h2d_bytes"]

            rule_summary = dec["rule_summary"]
            if mode != "GREEDY" and dec["device"] != mode:
                rule_summary = f"{rule_summary} [Function pin -> {mode}]"
            ast_plan.append({
                "op_index": g + 1,
                "location": op["location"],
                "file": op["file"],
                "line": op["line"],
                "scope": op["scope"],
                "in_loop": op["in_loop"],
                "expr": op["expr"],
                "framework": op["framework"],
                "description": op["description"],
                "kind": op["kind"],
                "size": op["size"],
                "parents": [members[p] + 1 for p in ps],
                "est_flops": f["est_flops"],
                "est_memory_bytes": f["est_memory_bytes"],
                "compute_intensity": round(f["compute_intensity"], 3),
                "data_on_gpu": on_gpu,
                "device": device,
                "greedy_device": dec["device"],
                "function_mode": mode,
                "confidence": round(dec["confidence"], 3),
                "tax_bypassed": dec["tax_bypassed"],
                "rule_id": dec["rule_id"],
                "rule_summary": rule_summary,
                "roofline_class": classify_roofline(f),
                "decision_latency_us": round(dec["decision_latency_us"], 2),
            })

        first_op = kept[members[0]]
        if pinned_cpu_lines:
            diagnostics.append({
                "severity": "INFO",
                "code": "ROOFLINE_CPU_PINNED",
                "location": f"{first_op['file']}:{pinned_cpu_lines[0]}",
                "message": f"`{first_op['scope']}`: {len(pinned_cpu_lines)} bandwidth-bound OpenCV op(s) below the "
                           f"1.25 FLOP/B ridge kept on CPU (lines {_fmt_lines(pinned_cpu_lines)}) to avoid PCIe round trips.",
            })
        if resident_lines:
            diagnostics.append({
                "severity": "OPTIMIZED",
                "code": "VRAM_RESIDENT_CHAIN",
                "location": f"{first_op['file']}:{resident_lines[0]}",
                "message": f"`{first_op['scope']}`: {len(resident_lines)} op(s) consume GPU-resident inputs "
                           f"(lines {_fmt_lines(resident_lines)}), skipping {resident_bytes / 1e6:.1f} MB of "
                           f"host-to-device copies per call.",
            })

    ast_plan.sort(key=lambda r: r["op_index"])

    # ---- Build a multi-iteration stream (frames / batches) of the recovered DAG ----
    n_template = len(kept)
    repeats = max(2, min(12, 40 // max(n_template, 1)))
    bench_tasks: list[dict] = []
    next_id = 1
    next_dag = 1
    for _ in range(repeats):
        for gkey, nodes in group_templates.items():
            local_to_tid: list[int] = []
            d_id = 0
            if len(nodes) > 1:
                d_id = next_dag
                next_dag += 1
            has_child = group_costs[gkey]["has_child"]
            for i, nd in enumerate(nodes):
                t = estimate_features(nd["kind"], nd["size"], nd["depth"], 0, 0 if has_child[i] else 1)
                t.update({
                    "task_id": next_id,
                    "dag_id": d_id,
                    "dag_type": gkey,
                    "parents": [local_to_tid[p] for p in nd["parents"]],
                })
                bench_tasks.append(t)
                local_to_tid.append(next_id)
                next_id += 1

    runtime = AsyncHeterogeneousRuntime(
        cpu_workers=cpu_workers,
        simulate_wallclock_gpu=True,
        wait_fn=sched.precise_wait_us,
        feedback_fn=None,
    )
    contenders_spec: list[tuple[str, Callable[[], Callable]]] = [
        ("Always-CPU", lambda: (lambda _f, _c, _g: "CPU")),
        ("Always-GPU", lambda: (lambda _f, _c, _g: "GPU")),
        ("Work-Stealing (Classical)", lambda: make_work_stealing_policy(7)),
        ("HeteroSched", lambda: make_function_planner_policy(sched, group_costs, cpu_workers)),
    ]

    # Interleave trials across policies so thermal / background drift hits all equally
    runs: dict[str, list[dict]] = {name: [] for name, _ in contenders_spec}
    for _ in range(max(1, trials)):
        for name, factory in contenders_spec:
            runs[name].append(runtime.execute_stream(bench_tasks, factory()))

    bench_results = []
    prop_exec = None
    for name, _ in contenders_spec:
        ms_list = [r["makespan_ms"] for r in runs[name]]
        median_idx = int(np.argsort(ms_list)[len(ms_list) // 2])
        rep = runs[name][median_idx]
        lats = [e["wall_ms"] for r in runs[name] for e in r["events"]] or [0.0]
        entry = {
            "strategy": name,
            "makespan_ms": round(float(np.median(ms_list)), 3),
            "makespan_min_ms": round(float(min(ms_list)), 3),
            "makespan_max_ms": round(float(max(ms_list)), 3),
            "p99_latency_ms": round(float(np.percentile(lats, 99)), 3),
            "iterations_per_sec": round(repeats / max(float(np.median(ms_list)) / 1000.0, 1e-9), 1),
            "gpu_utilization": round(rep["gpu_utilization"], 4),
            "cpu_utilization": round(rep["cpu_utilization"], 4),
            "gpu_tasks": sum(1 for e in rep["events"] if e["predicted_device"] == "GPU"),
            "cpu_tasks": sum(1 for e in rep["events"] if e["predicted_device"] == "CPU"),
        }
        bench_results.append(entry)
        if name == "HeteroSched":
            prop_exec = rep

    by_name = {r["strategy"]: r for r in bench_results}
    cpu_ms = by_name["Always-CPU"]["makespan_ms"]
    gpu_ms = by_name["Always-GPU"]["makespan_ms"]
    ws_ms = by_name["Work-Stealing (Classical)"]["makespan_ms"]
    prop_ms = by_name["HeteroSched"]["makespan_ms"]
    best_baseline_ms = min(cpu_ms, gpu_ms, ws_ms)
    for r in bench_results:
        r["speedup_vs_cpu"] = round(cpu_ms / max(r["makespan_ms"], 1e-9), 2)
        r["speedup_vs_gpu"] = round(gpu_ms / max(r["makespan_ms"], 1e-9), 2)
    bench_results.sort(key=lambda x: x["makespan_ms"])

    gpu_ops = sum(1 for x in ast_plan if x["device"] == "GPU")
    h2d_saved = sum(
        estimate_features(x["kind"], x["size"])["h2d_bytes"]
        for x in ast_plan
        if x["data_on_gpu"] == 1 and x["device"] == "GPU"
    )

    diagnostics.extend(planner_notes)
    # De-duplicate and order by severity, then location
    seen = set()
    uniq = []
    for d in sorted(diagnostics, key=lambda d: (SEVERITY_ORDER.get(d["severity"], 9), _loc_key(d["location"]))):
        key = (d["code"], d["location"])
        if key not in seen:
            seen.add(key)
            uniq.append(d)
    severity_counts = {s: sum(1 for d in uniq if d["severity"] == s) for s in SEVERITY_ORDER}

    # ---- @schedule_task migration patch for discovered functions ----
    patch_lines = [
        f"# HeteroSched SDK migration plan for {archive_name}",
        "# Generated from static analysis; review before applying.",
        "from scheduler_sdk import schedule_task",
        "",
    ]
    stall_by_scope: dict[str, list[str]] = {}
    for d in uniq:
        if d["code"] in ("SYNC_STALL_IN_LOOP", "PCIE_TRANSFER_IN_LOOP"):
            stall_by_scope.setdefault(d["location"].split(":")[0], []).append(d["code"])
    emitted = 0
    for gkey, members in groups.items():
        if emitted >= 5:
            break
        first = ast_plan[members[0]]
        scope = first["scope"]
        plan_rows = [ast_plan[g] for g in members]
        peak = max(plan_rows, key=lambda r: r["est_flops"])
        tot_flops = sum(r["est_flops"] for r in plan_rows)
        tot_bytes = max(1.0, sum(r["est_memory_bytes"] for r in plan_rows))
        opb = max(0.01, round(tot_flops / tot_bytes, 2))
        mode = group_modes[gkey]
        devs = sorted({r["device"] for r in plan_rows})
        plan_txt = f"pinned {mode}" if mode != "GREEDY" else "per-op " + "/".join(devs)
        patch_lines.append(
            f"# {first['location']}  {scope}  {len(plan_rows)} op(s)  "
            f"dominant {peak['expr']} ({peak['roofline_class']})  plan: {plan_txt}"
        )
        if mode == "GPU" and any(r["framework"].startswith("OpenCV") for r in plan_rows):
            patch_lines.append("#   OpenCV GPU path: upload once with cv2.UMat(frame) (OpenCL T-API) or "
                               "cv2.cuda_GpuMat, keep intermediates on device, download the final frame only.")
        if first["file"] in stall_by_scope and any(r["in_loop"] for r in plan_rows):
            if "SYNC_STALL_IN_LOOP" in stall_by_scope[first["file"]]:
                patch_lines.append("#   Sync stall: replace per-iteration `.item()` with an on-device accumulator "
                                   "(`acc += t.detach()`) and call `.item()` once after the loop.")
        if scope == "<module>":
            patch_lines.append("#   module-level code: move into a function to route it as one task")
        elif "." in scope:
            patch_lines.append(f"#   method: route at the call site, e.g. "
                               f"out = schedule_task(ops_per_byte={opb})(obj.{scope.split('.')[-1]})(x)")
        else:
            sig = signatures.get(f"{first['file']}::{scope}", "*args")
            patch_lines.extend([
                f"@schedule_task(ops_per_byte={opb})",
                f"def {scope}({sig}):",
                "    ...  # body unchanged",
            ])
        patch_lines.append("")
        emitted += 1

    return {
        "archive_name": archive_name,
        "gpu_mode": GPU_MODE,
        "analysis_seconds": round(time.perf_counter() - t0, 3),
        "files_scanned": len(scanned_files),
        "file_list": scanned_files,
        "parse_errors": parse_errors,
        "lines_scanned": total_lines,
        "layer_declarations": layer_decls,
        "functions": len(groups),
        "ops_discovered": len(all_ops),
        "ops_analyzed": len(ast_plan),
        "ops_truncated": truncated,
        "dataflow_edges": sum(len(x["parents"]) for x in ast_plan),
        "cpu_assigned_ops": len(ast_plan) - gpu_ops,
        "gpu_assigned_ops": gpu_ops,
        "function_modes": {k: v for k, v in group_modes.items()},
        "burst_iterations": repeats,
        "total_bench_tasks": len(bench_tasks),
        "trials": max(1, trials),
        "h2d_bytes_saved_per_iter": h2d_saved,
        "always_cpu_ms": cpu_ms,
        "always_gpu_ms": gpu_ms,
        "work_stealing_ms": ws_ms,
        "heterosched_ms": prop_ms,
        "speedup_vs_cpu": round(cpu_ms / max(prop_ms, 1e-9), 2),
        "speedup_vs_gpu": round(gpu_ms / max(prop_ms, 1e-9), 2),
        "speedup_vs_best_baseline": round(best_baseline_ms / max(prop_ms, 1e-9), 2),
        "winner": bench_results[0]["strategy"],
        "ast_plan": ast_plan,
        "diagnostics": uniq[:MAX_DIAGNOSTICS],
        "diagnostics_total": len(uniq),
        "severity_counts": severity_counts,
        "contenders": bench_results,
        "refactoring_patch": "\n".join(patch_lines),
        "events": prop_exec["events"] if prop_exec else [],
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("usage: python3 project_analyzer.py <repo.zip>")
        raise SystemExit(2)
    path = sys.argv[1]
    with open(path, "rb") as fh:
        res = analyze_and_benchmark_zip(fh.read(), os.path.basename(path))
    print(f"{res['archive_name']}: {res['files_scanned']} files, {res['ops_analyzed']} ops, "
          f"{res['dataflow_edges']} edges, GPU mode={res['gpu_mode']}")
    for row in res["ast_plan"]:
        print(f"  #{row['op_index']:<3} {row['location']:<28} {row['expr']:<34} {row['kind']:<14} "
              f"AI={row['compute_intensity']:<8} parents={row['parents']} -> {row['device']}")
    for d in res["diagnostics"]:
        print(f"  [{d['severity']}] {d['code']} {d['location']}: {d['message']}")
    for c in res["contenders"]:
        print(f"  {c['strategy']:<28} {c['makespan_ms']:>9.3f} ms  P99 {c['p99_latency_ms']:.3f} ms  "
              f"x{c['speedup_vs_cpu']} vs CPU")
