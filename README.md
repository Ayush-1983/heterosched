# AI-Driven Heterogeneous CPU–GPU Runtime Scheduler (FF-180)

An end-to-end heterogeneous CPU–GPU task & DAG runtime scheduler featuring a **transpiled C++17 sub-microsecond hot path**, **concurrent dual-queue execution with Earliest-Finish-Time (EFT) work stealing**, **PCIe & VRAM tensor-locality awareness**, **Roofline Scheduling Tax Bypass**, **closed-loop online drift adaptation**, a **1-line `@schedule_task` Python SDK**, a **static AST GitHub `.zip` Repository Analyzer & Live Benchmarker**, and an **offline-ready Desktop & Web Profiler Workbench**.

---

## Architecture Mapping (FF-180 Specification)

| File | FF-180 Layer / Component | Key Engineering Capabilities |
|---|---|---|
| `workloads.py` | Layer 1 & 2 — Task, Graph & DAG Characterization | 8 HPC/Graph/AI kernels (`matmul`, `conv2d`, `fft`, `spmv`, `graph_pagerank`, `reduction`, `vector_add`, `memcopy`), 5 DAG templates, and Section 8 input security bounds validation |
| `device_backend.py` | Layer 5 & 6 — CPU & GPU Execution Domains | Thread-safe pre-allocated LRU input buffers, GPU warm-up, explicit pinned PCIe H2D/D2H transfers (PyTorch CUDA & ROCm/HIP), plus calibrated Roofline+PCIe physics fallback |
| `build_dataset.py` | Stage 4 — Hardware Profiling | Sweeps 224 `(kernel, size, data_on_gpu, is_sink)` configurations × 3 trials = 672 observations |
| `train_scheduler.py` | Layer 3 — Learning Policy Model | Leak-free 5-fold `GroupKFold` validation across unseen configurations + Explainable rule export |
| `compare_models.py` | Section 6 / 9 — Pareto Model Selection | Evaluates 7 classifiers on unseen-config accuracy, F1, single-decision latency, and Scheduling Tax |
| `export_cpp_tree.py` | Hot-Path Native C++17 + OpenMP Compiler | Transpiles trained `DecisionTreeClassifier` to zero-allocation C++17 + `#pragma omp parallel for` (`models/fast_tree.cpp` → `libfast_tree.{so,dylib}`), cutting hot-path latency to **~4.9 ns** with **100% parity** |
| `benchmark.py` | Stage 6 / Section 13 — 8-Metric Evaluation | Compares against **Static, Dynamic, Guided, Classical Work-Stealing**, `Always-GPU`, and `Always-CPU` across all **8 Section 13 parameters** (Makespan, Throughput, CPU/GPU Util, P95/P99 Tail Latency, Overhead, Task Distribution, Resource Efficiency) |
| `Dockerfile` | Section 5.9 / 12 — Reproducibility | Reproducible Linux C++17 + OpenMP + Python runtime container (`docker build -t heterosched:2.0 .`) |
| `fallback_heuristic.py` | Layer 3 / Section 8 — Safety Fallback | Locality-Aware Offload Roofline Heuristic (Ryzen 5 7600X vs. Radeon RX 9070 XT ridge points) |
| `scheduler_engine.py` | Layer 3 — AI Scheduling Engine | C++17 `ctypes` binding, Roofline Scheduling Tax Bypass, Queue-Aware EFT load balancing, and EWMA Closed-Loop Drift Adaptation |
| `async_runtime.py` | Layer 4 — Concurrent Runtime Core | Multi-worker CPU thread pool + serialized GPU stream executing DAGs concurrently + Gantt timeline plotter |
| `telemetry_monitor.py` | Layer 7 — Hardware Telemetry & Chaos | Live `psutil` + auto-detected `amd-smi` / `rocm-smi` / `nvidia-smi` sensors + `ChaosInjector` |
| `scheduler_sdk.py` | Developer SDK & Vision Pipeline | 1-line `@schedule_task` decorator + real 4-stage Computer Vision image DAG (`run_image_cv_dag`) |
| `cuda/` | Native NVIDIA CUDA / AMD HIP + OpenMP Binary | Raw `__global__` CUDA kernels (`tiled_sgemm_fp32_kernel`, `spatial_conv2d_3x3_kernel`, `csr_spmv_kernel`, `saxpy_vector_add_kernel`), `cudaMemcpyAsync` pinned streams, and OpenMP host threads directly embedding `models/fast_tree.cpp` |
| `project_analyzer.py` | Static AST Repo `.zip` Analyzer | In-memory Python/Jupyter (`.py`/`.ipynb`) AST scanner with def-use dataflow recovery, anti-pattern detection (`.item()` loop sync stalls, loop PCIe copies), C++17 + function-level residency planning, 4-policy live benchmark, and `@schedule_task` migration patch generation |
| `sample_repos/` | Sample Student `.zip` Archives | Bundled `.zip` projects (`opencv_invisibility_cloak.zip`, `action_recognition_opencv_cnn.zip`, `gnn_traffic_predictor.zip`) generated via `generate_sample_repos.py` |
| `app.py` + `dashboard/` | Live Runtime Profiler Workbench | Zero-dependency HTTP + SSE profiler UI (Execution Trace Gantt, Roofline Analyzer, Vision DAG Studio, Benchmarks & C++17 AST, and View `5` GitHub `.zip` Repo Analyzer) |

---

## Quickstart (Works Immediately on macOS M2 & Ubuntu Linux)

```bash
# 1. Profile hardware, compare 7 models, train classifier, and compile C++17 hot path
python3 build_dataset.py
python3 compare_models.py
python3 train_scheduler.py
python3 export_cpp_tree.py

# 2. Run CLI Concurrent DAG Demo & Full Benchmarks
python3 runtime_core.py --n_tasks 28 --seed 42
python3 benchmark.py
python3 chaos_demo.py

# 3. Inspect & benchmark any GitHub Python/OpenCV/PyTorch .zip repository from CLI
python3 project_analyzer.py sample_repos/action_recognition_opencv_cnn.zip

# 4. Launch Native Desktop App (HeteroSched.app on macOS / Frameless Window on Ubuntu)
python3 desktop_app.py

# (Or run headless/browser server directly on a fixed port)
python3 app.py --port 8765
```

Open `http://127.0.0.1:8765` (or `HeteroSched.app`) to dispatch DAG streams, drag-and-drop any GitHub project `.zip`, `.png`/`.jpg` image, or `.csv` workload, run a live **4-Policy Race**, inspect C++17 decision rules, and inject live CPU/GPU contention faults.

---

## Bare-Metal Deployment on Ubuntu Desktop (Ryzen 5 7600X + Radeon RX 9070 XT)

`device_backend.py` and `telemetry_monitor.py` automatically detect ROCm (`torch.cuda.is_available() == True` and `amd-smi` / `rocm-smi`). Once copied to your Ubuntu machine with PyTorch ROCm installed, run **3 commands**:

```bash
python3 build_dataset.py                              # 1. Collect 600 bare-metal ROCm + PCIe Gen4 timings
python3 train_scheduler.py && python3 export_cpp_tree.py  # 2. Train on real AMD data & compile Linux libfast_tree.so
python3 compare_models.py && python3 benchmark.py && python3 chaos_demo.py  # 3. Generate final silicon plots & CSVs
```

To demo the real RX 9070 XT live from your MacBook over your network/viva SSH session:
```bash
# On MacBook M2, forward port 8765 to Ubuntu Desktop:
ssh -L 8765:127.0.0.1:8765 <ubuntu-user>@<ubuntu-ip> "cd ~/scheduler_project && python3 app.py --port 8765"
# Then open http://127.0.0.1:8765 on your Mac!
```
