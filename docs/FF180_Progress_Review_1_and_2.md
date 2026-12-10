# Form FF No. 180 — Official Progress Review Reports (Review 1 & Review 2)
## AI-Driven Runtime Scheduling System for Heterogeneous CPU–GPU Architecture

---

| Institutional Registration Details | Value |
| :--- | :--- |
| **Institute** | Vishwakarma Institute of Technology (VIT), Pune *(Issue 01 : Rev No. 00 : Dt. 05/02/26)* |
| **Department** | Computer Engineering |
| **Academic Year & Semester** | 2026–2027 · Semester 5 · Division CS-B · **Group No. 7** |
| **Project Area** | Computer Systems / High-Performance Computing (Parallel & Heterogeneous Computing) with ML |
| **Internal Guide** | Prof. Vidula Meshram |

### Group No. 7 Student Roster

| Sr. No. | Class & Div. | Name of Student |
| :--- | :--- | :--- |
| **1** | CS-B | Ayush Rajendra Wable |
| **2** | CS-B | Atharv Rahul Bacchewar |
| **3** | CS-B | Shivam Sanjay Badgujar |
| **4** | CS-B | Atharva Dyaneshwar Bagade |

### Activity Review Schedule Checklist

| Group No. | Activity | Review Schedule | Progress Review Report Submitted |
| :--- | :--- | :--- | :--- |
| **Group 7** | **Review 1** | Mid Sem. Semester *(24 Sept 2026)* | **Yes** |
| **Group 7** | **Review 2** | End of Semester *(Dec 2026)* | **Yes** |

---

## Format of Progress Review Report — Review No. 1 (Mid-Semester)

- **Review No.:** `1` · **Group No.:** `7 (CS-B)` · **Date:** `24 / 09 / 2026`

### Progress Summary (Stages 1 – 4 Completed: 15 July 2026 – 24 September 2026)
1. **Literature Review & Problem Formulation (Stages 1–2):** Surveyed 10 foundational papers spanning Cilk randomized work stealing (Blumofe & Leiserson), Chase-Lev lock-free deques, HPX, StarPU, and 2024–2026 ML/agentic CPU–GPU scheduling surveys. Identified the dual gap between static rule-based OpenMP/CUDA heuristics and high-latency neural schedulers.
2. **7-Layer Architecture & Baseline Implementation (Stage 3):** Implemented the end-to-end vertical slice across Task Characterization (`workloads.py`), CPU/GPU Execution Domains (`device_backend.py`), AI Scheduling Engine (`scheduler_engine.py`), Williams Roofline Fallback (`fallback_heuristic.py`), and Live Runtime Core (`runtime_core.py`).
3. **Offline Oracle Profiling & 7-Model Selection (Stage 4):** Profiled `matmul`, `vector_add`, and `memcopy` across CPU and discrete GPU execution paths. Evaluated 7 candidate classifiers (`Decision Tree`, `Random Forest`, `Gradient Boosting`, `Logistic Regression`, `KNN`, `SVM`, `Naive Bayes`) on both accuracy and microsecond inference latency (`compare_models.py`), selecting Decision Tree for explainability and hot-path speed, paired with **Scheduling Tax Bypass** and **Confidence Gating ($0.65$)**.
4. **SRS Baseline v1.0:** Formalized IEEE 830 / ISO 29148 Software Requirements Specification (`v1.0`) per Mid-Semester review guidance.

---

## Format of Progress Review Report — Review No. 2 (End-of-Semester)

- **Review No.:** `2` · **Group No.:** `7 (CS-B)` · **Date:** `12 / 12 / 2026`

### Progress Summary (Stages 5 – 7 Completed: 25 September 2026 – December 2026)
1. **8-Kernel & Irregular Graph DAG Expansion:** Expanded characterization and execution to 8 representative kernels (`matmul`, `conv2d`, `fft`, `spmv`, `graph_pagerank` irregular graph analytics, `reduction`, `vector_add`, `memcopy`) and 5 multi-stage DAG topologies with explicit PCIe H2D/D2H and GPU VRAM residency (`data_on_gpu`, `is_sink`), validated via leak-free 5-fold `GroupKFold` across 672 hardware-timed observations.
2. **Native C++17 + OpenMP Hot-Path Compiler (Stage 5 & 7):** Built `export_cpp_tree.py` to transpile the trained Decision Tree into zero-allocation C++17 with `#pragma omp parallel for` batch evaluation (`models/fast_tree.cpp` -> `libfast_tree.{so,dylib}`), reducing policy decision latency to **`4.9 ns` in native C++17** (`19,400x` speedup) with **100.0% scikit-learn parity**.
3. **Concurrent Dual-Queue Runtime & Closed-Loop Self-Healing (Stage 5 & 7):** Implemented `async_runtime.py` (parallel CPU worker pool + async GPU stream with Queue-Aware Earliest-Finish-Time work stealing) and `telemetry_monitor.py` (`psutil` + `nvidia-smi` / `amd-smi` + EWMA contention drift detection & live fault recovery).
4. **Comprehensive FF-180 Benchmarking & Tooling (Stage 6):** Benchmarked against **Static, Dynamic, Guided, Classical Work-Stealing**, `Always-GPU`, and `Always-CPU` across all **8 Section 13 parameters** (Execution Time, Throughput, CPU Util, GPU Util, P95/P99 Tail Latency, Scheduling Overhead, Task Distribution, Resource Utilization Efficiency), achieving **#1 overall makespan** (`~2x` faster than `Always-GPU`). Packaged `@schedule_task` SDK, `Dockerfile`, native `HeteroSched` desktop profiler, and complete IEEE 29148 SRS `v2.0`.
