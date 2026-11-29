# Software Requirements Specification (SRS)
## AI-Driven Runtime Scheduling System for Heterogeneous CPU–GPU Architecture (`HeteroSched`)

---

| Institutional & Document Metadata | Details |
| :--- | :--- |
| **Institute** | Vishwakarma Institute of Technology (VIT), Pune *(An Autonomous Institute affiliated to Savitribai Phule Pune University)* |
| **Department** | Department of Computer Engineering |
| **Course / Subject** | Engineering Research and Innovation (ERI) — Form FF No. 180 |
| **Academic Year & Semester** | 2026–2027 · Semester V · Division CS-B · **Group No. 7** |
| **Document Identifier** | `VIT-COMP-ERI-FF180-G07-SRS` |
| **Standard Conformance** | IEEE Std 830-1998 / ISO/IEC/IEEE 29148:2018 |
| **Project Start Date** | 15 July 2026 |
| **Mid-Semester SRS Directive** | 24 September 2026 *(ERI Mid-Semester Evaluation)* |
| **Current Release Version** | Version 2.0 (End-Semester Production Specification) — 28 November 2026 |
| **Project Team (Group 7)** | Ayush Rajendra Wable · Atharv Rahul Bacchewar · Shivam Sanjay Badgujar · Atharva Dyaneshwar Bagade |
| **Internal Guide** | Prof. Vidula Meshram |

---

## Document Control & Chronological Revision History

| Version | Date | Milestone / Phase | Author(s) | Description of Changes |
| :--- | :--- | :--- | :--- | :--- |
| **0.1** | 15 July 2026 | Project Inception | Group 7 | Group formation, domain selection in Heterogeneous Parallel Computing, problem formulation, and initial survey of OpenMP, StarPU, CUDA, and ROCm scheduling limitations. |
| **0.4** | 05 August 2026 | FF-180 Registration | Ayush R. Wable, Group 7 | Formalized 7-layer system architecture, 9 project objectives, and initial runtime decision feature vector (`FF-180` Issue 01 Rev 00). |
| **0.8** | 04 September 2026 | Prototype Spec | Ayush R. Wable | Specified offline oracle profiling sweep, supervised learning policy interface, and classical static threshold fallback. |
| **1.0** | **24 September 2026** | **ERI Mid-Semester Review** | Group 7 *(Guided by Prof. V. Meshram)* | **Formal IEEE 830 SRS baseline mandated during ERI Mid-Semester Review.** Documented 3-kernel vertical slice, 7-classifier Pareto latency vs. accuracy selection, Williams Roofline fallback, and Scheduling Tax Bypass ($\tau$). |
| **1.5** | 20 October 2026 | Post-Midsem Expansion | Ayush R. Wable | Added requirements for 7 HPC/AI kernels (`conv2d`, `fft`, `spmv`, `reduction`), Directed Acyclic Graph (DAG) VRAM residency (`data_on_gpu`, `is_sink`), and automated Tree-to-C++17 transpilation (`export_cpp_tree.py`). |
| **2.0** | **28 November 2026** | **End-Semester Final** | Group 7 | Added Concurrent Dual-Queue Earliest-Finish-Time (EFT) Runtime (`async_runtime.py`), Closed-Loop EWMA Drift Adaptation (`telemetry_monitor.py`), `@schedule_task` Python SDK, Native Desktop Profiler (`HeteroSched`), and full Requirement Traceability Matrix. |

---

## 1. Introduction

### 1.1 Purpose
This Software Requirements Specification (SRS) defines the complete functional, non-functional, interface, and verification requirements for **`HeteroSched`**, an AI-driven intra-node runtime task scheduling system for heterogeneous CPU–GPU architectures. Originating from the FF-180 project registration initiated on **15 July 2026** and formally structured per the **24 September 2026 ERI Mid-Semester Review** directive, this document serves as the authoritative engineering contract between Group 7 and the internal evaluation panel led by Prof. Vidula Meshram.

### 1.2 Document Conventions
Requirement statements adhere to ISO/IEC/IEEE 29148:2018 normative keywords:
- **SHALL**: Mandatory requirement verified by automated test or empirical benchmark.
- **SHOULD**: Architectural recommendation enhancing performance, portability, or usability.
- **MAY**: Optional capability permitted within system boundaries.

Each specific requirement carries a unique identifier `FR-<SUBSYSTEM>-<NN>` (Functional) or `NFR-<CATEGORY>-<NN>` (Non-Functional) cross-referenced in Section 7 (Traceability Matrix).

### 1.3 Intended Audience and Reading Suggestions
1. **Academic Guide & ERI Evaluation Panel (Prof. Vidula Meshram, Examiners):** Sections 1, 2, 5, and 7 provide architectural novelty, hardware Roofline grounding, empirical benchmarks, and requirement-to-code traceability.
2. **Systems & Runtime Developers:** Sections 3 and 4 detail exact analytical formulas, C++17 ABI signatures, thread-pool concurrency invariants, and PCIe DMA transfer rules.
3. **Application / ML SDK Users:** Sections 3.7 and 4.3 specify the `@schedule_task` decorator and Computer Vision DAG interfaces.

### 1.4 Product Scope
Modern heterogeneous nodes pair high-clock-rate, low-latency multicore CPUs (optimized for irregular control flow and L3-cached memory access) with massively parallel discrete GPUs (optimized for high arithmetic intensity SIMT/tensor throughput). Mainstream frameworks exhibit two systemic inefficiencies:
1. **Static Placement Blindness:** Deep learning frameworks (PyTorch/TensorFlow eager execution) require manual `.to(device)` placement and route *all* operations—including memory-bound scalar reductions and sparse pointer-chasing kernels—to the GPU, incurring severe PCIe Host-to-Device (H2D) and Device-to-Host (D2H) penalties while leaving host CPU cores idle.
2. **Prohibitive ML Scheduling Overhead:** Recent academic schedulers employing Graph Neural Networks (GNNs) or Deep Reinforcement Learning incur $2\text{--}20\text{ ms}$ per inference, exceeding microsecond-scale kernel execution times ($\text{Scheduling Tax } \tau \gg 1$).

**`HeteroSched`** bridges this gap by providing an intra-node runtime layer that:
- Extracts $O(1)$ pre-execution analytical task and DAG locality features without executing the workload.
- Compiles a leak-free validated Decision Tree classifier into zero-allocation **native C++17 machine code (`4.9 ns` in-process latency)** paired with an $O(1)$ **Roofline Scheduling Tax Bypass**.
- Dispatches tasks concurrently across a multi-threaded **CPU Worker Pool** and an asynchronous **GPU Execution Stream** using **Queue-Aware Earliest-Finish-Time (EFT)** work stealing.
- Continuously monitors live execution completions and hardware sensors (`psutil`, `nvidia-smi`, `amd-smi`) via an **EWMA Closed-Loop Feedback Controller** to self-heal under external CPU/GPU contention or thermal throttling.

### 1.5 Definitions, Acronyms, and Abbreviations

| Term | Definition |
| :--- | :--- |
| **AI (Arithmetic Intensity)** | Ratio of floating-point operations to total memory bytes accessed ($\text{FLOPs}/\text{Byte}$). |
| **CSR (Compressed Sparse Row)** | Compact sparse matrix storage using `crow_indices`, `col_indices`, and `values` arrays. |
| **CUDA / ROCm-HIP** | NVIDIA Compute Unified Device Architecture / AMD Radeon Open Compute Heterogeneous Interface for Portability. |
| **DAG** | Directed Acyclic Graph representing multi-stage task dependencies and intermediate tensor flow. |
| **DMA (Pinned Host Memory)** | Page-locked host RAM enabling full-bandwidth PCIe Direct Memory Access transfers. |
| **EFT (Earliest Finish Time)** | Queue-aware completion estimate $\text{EFT}_d = T_{\text{wait}}(d) + \hat{T}_{\text{exec}}(d)$. |
| **EWMA** | Exponentially Weighted Moving Average used for online execution drift detection. |
| **H2D / D2H** | Host-to-Device (System DDR5 $\to$ GPU VRAM) and Device-to-Host PCIe bus transfers. |
| **Ridge Point** | Hardware balance point $\text{Peak}_{\text{FLOPs}} / \text{Peak}_{\text{BW}}$ separating memory-bound and compute-bound regimes. |
| **Scheduling Tax ($\tau$)** | Ratio of scheduler decision latency to task execution time: $\tau = T_{\text{sched}} / T_{\text{task}}$. |
| **SpMV** | Sparse Matrix–Dense Vector multiplication ($y = A_{\text{csr}} x$). |

### 1.6 References
1. IEEE Computer Society, *IEEE Std 830-1998: IEEE Recommended Practice for Software Requirements Specifications*, 1998.
2. ISO/IEC/IEEE, *29148:2018 Systems and Software Engineering — Life Cycle Processes — Requirements Engineering*, 2018.
3. S. Williams, A. Waterman, and D. Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures," *Communications of the ACM*, vol. 52, no. 4, pp. 65–76, 2009.
4. H. Topcuoglu, S. Hariri, and M.-Y. Wu, "Performance-Effective and Low-Complexity Task Scheduling for Heterogeneous Computing," *IEEE Transactions on Parallel and Distributed Systems (TPDS)*, vol. 13, no. 3, pp. 260–274, 2002.
5. C. Augonnet, S. Thibault, R. Namyst, and P.-A. Wacrenier, "StarPU: A Unified Platform for Task Scheduling on Heterogeneous Multicore Architectures," *Concurrency and Computation: Practice and Experience*, vol. 23, no. 2, pp. 187–198, 2011.
6. VIT Pune Dept. of Computer Engineering, *Form FF No. 180 — Project Registration & Progress Review (Group 7: AI-Driven Runtime Scheduling System for Heterogeneous CPU–GPU Architecture)*, Issue 01, Rev 00, 2026.

---

## 2. Overall Description

### 2.1 Product Perspective
`HeteroSched` operates as an intermediate user-space runtime and developer SDK situated between high-level Python/PyTorch/NumPy user applications and low-level CPU (BLAS/OpenMP/SciPy) and GPU (NVIDIA CUDA / AMD ROCm-HIP) kernel libraries. It implements the complete 7-layer architecture established in Form FF-180:

```mermaid
flowchart TD
    L1["Layer 1: User Application & @schedule_task SDK / Vision DAG"] --> L2["Layer 2: O(1) Task & DAG Characterization (workloads.py)"]
    L2 --> L3["Layer 3: AI Scheduling Engine — C++17 Tree + Tax Bypass + Roofline + Queue-EFT (scheduler_engine.py)"]
    L3 --> L4["Layer 4: Concurrent Dual-Queue Runtime Core (async_runtime.py)"]
    L4 --> L5["Layer 5: CPU Execution Domain — Worker Thread Pool (NumPy / SciPy / oneDNN)"]
    L4 --> L6["Layer 6: GPU Execution Domain — Async CUDA / ROCm-HIP Stream (device_backend.py)"]
    L5 --> L7["Layer 7: Telemetry & Profiling Monitor — psutil / nvidia-smi / amd-smi (telemetry_monitor.py)"]
    L6 --> L7
    L7 -->|"EWMA Drift Multipliers & Queue Horizons"| L3
    L7 -->|"REST + SSE Live Stream"| UI["HeteroSched Native Desktop Profiler (app.py + HeteroSched.app)"]
```

### 2.2 Product Functions
1. **Static $O(1)$ Workload Characterization:** Computes exact FLOPs, memory footprint, PCIe H2D/D2H transfer volume, arithmetic intensity, and offload intensity across 7 representative HPC/AI kernels and 4 multi-stage DAG topologies.
2. **Leak-Free Hardware Profiling & Pareto Model Selection:** Benchmarks tasks across host-resident and VRAM-resident tensor states, evaluates 7 ML classifiers using grouped cross-validation, and selects the Pareto-optimal hot-path estimator.
3. **Automated Tree-to-C++17 Native Compilation:** Transpiles trained `scikit-learn` Decision Trees into zero-allocation C++17 shared libraries (`.so` / `.dylib`) with verified $100.0\%$ numerical parity.
4. **Self-Aware Tax Bypass & Locality-Aware Roofline Fallback:** Bypasses ML inference when $\hat{T}_{\text{CPU}} < T_{\text{sched}}$ and enforces hardware Roofline safety under low confidence ($< 0.65$) or cold start.
5. **Concurrent Dual-Queue Execution & EFT Work Stealing:** Executes independent tasks and unlocked DAG branches in parallel across CPU workers and the GPU stream while dynamically balancing queue backlogs.
6. **Closed-Loop Contention & Thermal Drift Adaptation:** Tracks per-kernel nominal baselines and EWMA slowdown ratios to reroute workloads live when CPU or GPU contention occurs.
7. **Interactive Native Desktop Profiler & 1-Line SDK:** Exposes `@schedule_task` for rapid integration alongside a Perfetto/Nsight-class desktop workbench (`HeteroSched.app`).

### 2.3 User Classes and Characteristics

| User Class | Technical Expertise | Primary Interaction Mode |
| :--- | :--- | :--- |
| **ML & Systems Engineers** | Proficient in Python, PyTorch, NumPy, CUDA/ROCm pipelines | Imports `@schedule_task` and `AsyncHeterogeneousRuntime` to accelerate multi-stage inference/compute pipelines. |
| **HPC & Architecture Researchers** | Strong background in Roofline modeling, DAG scheduling, C++ | Modifies `workloads.py`, `fallback_heuristic.py`, and `export_cpp_tree.py`; analyzes CSV/PNG empirical outputs. |
| **Academic Evaluators / Guides** | Domain experts evaluating correctness, explainability, and live behavior | Inspects `HeteroSched` desktop timeline, AST split rules, Roofline plots, and live fault-injection recovery. |

### 2.4 Operating Environment
- **Bare-Metal Linux Target (Primary Validation):** Ubuntu 22.04 / 24.04 LTS (`x86_64`, Linux Kernel $\ge 5.15$), `g++` $\ge 11$ (`-O3 -std=c++17`), Python $\ge 3.10$, PyTorch $\ge 2.2$ with **NVIDIA CUDA ($\ge 12.x$, `nvidia-smi`)** or **AMD ROCm ($\ge 6.2 / 7.2$, `amd-smi` / `rocm-smi`)**, e.g., AMD Ryzen 5 7600X (DDR5-5200) + discrete PCIe Gen4 x16 GPU (Radeon RX 9070 XT / NVIDIA RTX / A100 lab workstations).
- **Cross-Platform Development & Offline Demo Target:** macOS $\ge 13.0$ (`arm64` Apple Silicon M2), Apple `clang++` $\ge 17$, `swiftc` $\ge 5.9` (Cocoa + `WebKit.framework`), utilizing real host CPU execution paired with the calibrated discrete PCIe Gen4 x16 + Roofline analytical GPU timing engine.

### 2.5 Design and Implementation Constraints
1. **Zero Pre-Execution Data Inspection (`CON-01`):** The scheduler SHALL NOT read tensor values or execute trial runs at dispatch time; characterization MUST complete in $O(1)$ using shape, dtype, and graph metadata only.
2. **Hot-Path Latency Ceiling (`CON-02`):** Policy evaluation MUST NOT allocate `pandas.DataFrame` objects on the critical path and SHALL remain below $10\text{ }\mu\text{s}$ via Python FFI and below $25\text{ ns}$ in native C++17.
3. **Python GIL & Thread Oversubscription (`CON-03`):** Concurrent worker pools MUST release the Python GIL during kernel execution and restrict intra-op OpenMP/PyTorch threads (`torch.set_num_threads(1)`) when multiple CPU workers are active.
4. **Offline Air-Gapped Execution (`CON-04`):** The desktop profiler and server SHALL operate on `127.0.0.1` using zero external cloud APIs, npm runtime dependencies, or remote CDNs so demonstrations succeed in network-restricted laboratories.

### 2.6 Assumptions and Dependencies
- Input tensors fit within available host RAM and discrete GPU VRAM capacity for single-node execution.
- Python scientific packages (`numpy`, `scipy`, `scikit-learn`, `pandas`, `matplotlib`, `rich`, `joblib`, `psutil`, `Pillow`) and a standard C++17 compiler (`g++` or `clang++`) are installed on the host.

---

## 3. System Features and Functional Requirements

### 3.1 Task & DAG Characterization Subsystem (`workloads.py`)
- **`FR-CHAR-01` (Multi-Domain & Irregular Graph Kernel Suite):** The system SHALL support eight representative workload kernels spanning distinct architectural regimes:
  1. `matmul`: Dense FP32 GEMM ($2N^3$ FLOPs, $12N^2$ bytes).
  2. `conv2d`: 4D FP32 2D Convolution ($B=4, C_{in}=16, C_{out}=32, K=3\times3$).
  3. `fft`: 1D Real Fast Fourier Transform ($\lfloor 2.5 N \log_2 N \rfloor$ FLOPs, complex64 spectrum).
  4. `spmv`: CSR Sparse Matrix–Vector product ($2 \cdot \text{nnz}$ FLOPs, indirect `int64` column gather).
  5. `graph_pagerank`: Irregular scale-free Graph PageRank frontier sweep ($2E + 2V$ FLOPs, skewed Pareto neighbor gather).
  6. `reduction`: L2 dot-product reduction ($2N$ FLOPs, $4\text{-byte}$ scalar output).
  7. `vector_add`: Elementwise FP32 addition ($N$ FLOPs, $12N$ bytes).
  8. `memcopy`: Pure buffer clone ($0$ FLOPs, $8N$ bytes).
- **`FR-CHAR-01b` (Section 8 Input Security Validation):** `validate_task_input()` SHALL strictly reject unknown kernel names, boolean/non-integer dimensions, negative/zero sizes, or memory-exhaustion sizes prior to buffer allocation.
- **`FR-CHAR-02` (PCIe Tensor Lifetime Accounting):** `estimate_features()` SHALL explicitly distinguish `data_on_gpu` ($0 = \text{Host RAM}$, $1 = \text{GPU VRAM}$) and `is_sink` ($0 = \text{intermediate DAG tensor}$, $1 = \text{host-returned output}$), computing effective PCIe transfer volume as:
  $$\text{pcie\_bytes} = (1 - \text{data\_on\_gpu}) \cdot B_{\text{H2D}} + \text{is\_sink} \cdot B_{\text{D2H}}$$
- **`FR-CHAR-03` (Derived Physical Ratios):** The module SHALL compute both kernel Arithmetic Intensity ($\text{AI} = \text{FLOPs} / B_{\text{mem}}$) and Offload Intensity ($\text{OI} = \text{FLOPs} / (\text{pcie\_bytes} + 1)$) in $O(1)$ time.
- **`FR-CHAR-04` (Topological DAG Generation):** The module SHALL generate multi-stage task graphs (`vision_pipeline`, `transformer_block`, `scientific_pde`, `diamond_fusion`) with explicit parent task IDs and causal `dependency_depth` $\ge 1$.

### 3.2 Heterogeneous Execution Backend (`device_backend.py`)
- **`FR-EXEC-01` (Pre-Allocated Thread-Safe Buffers):** Input arrays and tensors SHALL be allocated and cached outside `time.perf_counter()` regions inside a `threading.Lock`-protected bounded LRU cache ($\le 24$ entries) so random number generation never pollutes kernel timing.
- **`FR-EXEC-02` (JIT & Library Warm-Up):** `warmup_devices()` SHALL execute untimed warm-up passes across all seven kernels on active CPU and GPU backends prior to dataset profiling or benchmarking to eliminate first-call JIT compilation spikes.
- **`FR-EXEC-03` (Honest Bare-Metal PCIe Timing):** When `GPU_MODE == "real"`, `_run_gpu_real()` SHALL synchronize the CUDA/ROCm stream before and after timing, include H2D DMA transfers when `data_on_gpu == False`, include D2H DMA transfers when `return_to_host == True`, and apply safe fallbacks if `pin_memory()` or `SparseCsrCUDA` is unsupported by the host driver.
- **`FR-EXEC-04` (Cross-Device Penalty on CPU):** When an upstream DAG parent leaves its output in GPU VRAM (`data_on_gpu == True`) and the scheduler assigns the child task to CPU, `run_on_cpu()` SHALL include the D2H PCIe transfer cost required to copy upstream inputs back to host memory.
- **`FR-EXEC-05` (Physics-Grounded Fallback Simulator):** When no CUDA/ROCm device is attached (`GPU_MODE == "simulated"`), GPU execution time SHALL be computed from an analytical Roofline + PCIe Gen4 x16 ($24\text{ GB/s}$, $15\text{ }\mu\text{s}$ DMA latency) + Hockney CU-occupancy model calibrated to discrete GPU hardware.

### 3.3 Offline Profiler & Model Selection Pipeline (`build_dataset.py`, `train_scheduler.py`, `compare_models.py`)
- **`FR-PROF-01` (Comprehensive Sweep):** `build_dataset.py` SHALL profile 200 distinct `(kind, size, data_on_gpu, is_sink)` configurations across multiple trials ($\ge 600$ total rows), decoupling `dependency_depth` from `data_on_gpu` to prevent spurious feature collinearity.
- **`FR-PROF-02` (Leak-Free Grouped Cross-Validation):** `train_scheduler.py` and `compare_models.py` SHALL partition train/test folds using 5-fold `GroupKFold` grouped by `(kind, size, data_on_gpu, is_sink)` so repeated trials of an identical configuration never leak across train and test sets.
- **`FR-PROF-03` (Multi-Model Pareto Evaluation):** `compare_models.py` SHALL evaluate seven candidate classifiers (`Decision Tree`, `Random Forest`, `Gradient Boosting`, `Logistic Regression`, `KNN`, `SVM-RBF`, `Naive Bayes`) on accuracy, F1, single-row inference latency, and Scheduling Tax $\tau$, selecting the fastest C++-transpilable model within $5\%$ of peak ensemble accuracy meeting a $< 35\text{ }\mu\text{s}$ Python latency budget.

### 3.4 Native C++17 Scheduling Engine & Fallbacks (`export_cpp_tree.py`, `scheduler_engine.py`, `fallback_heuristic.py`)
- **`FR-SCHED-01` (Automated C++17 Transpilation):** `export_cpp_tree.py` SHALL recursively emit the trained `DecisionTreeClassifier` split arrays into zero-allocation `extern "C"` C++17 code (`models/fast_tree.cpp`), compile a native shared library (`libfast_tree.so` / `libfast_tree.dylib`) with `-O3 -std=c++17`, and export human-readable leaf conditions to `models/tree_rules.json`.
- **`FR-SCHED-02` (Bit-Exact Parity Verification):** `export_cpp_tree.py` SHALL verify $100.0\%$ class and probability agreement ($\epsilon < 10^{-6}$) between the compiled C++17 binary and `scikit-learn` across all profiled dataset rows, aborting with an `AssertionError` on any mismatch.
- **`FR-SCHED-03` (Roofline Scheduling Tax Bypass):** Prior to ML evaluation, the engine SHALL compute the $O(1)$ Roofline CPU lower-bound execution time:
  $$\hat{T}_{\text{CPU,min}} = \max\!\left(\frac{\text{FLOPs}}{\text{Peak}_{\text{CPU,FLOPs}}},\, \frac{B_{\text{mem}}}{\text{Peak}_{\text{CPU,BW}}}\right) + \mathbb{I}(\text{data\_on\_gpu}) \cdot T_{\text{D2H}}$$
  If $\hat{T}_{\text{CPU,min}} < T_{\text{overhead}}$, the engine SHALL bypass ML inference and dispatch immediately via the $O(1)$ Roofline rule.
- **`FR-SCHED-04` (Confidence Gating & Offload Roofline Fallback):** If ML prediction confidence falls below `CONFIDENCE_THRESHOLD` ($0.65$) or no trained model file exists, the engine SHALL fall back deterministically to `roofline_choice()`.
- **`FR-SCHED-05` (Queue-Aware EFT Load Balancing):** `decide_concurrent()` SHALL combine live CPU worker and GPU stream wait horizons (`cpu_wait_us`, `gpu_wait_us`) with predicted execution durations, stealing tasks across domains when the alternative domain reduces Earliest Finish Time by $> 15\%$.

### 3.5 Concurrent Dual-Queue Runtime & Benchmarking (`async_runtime.py`, `benchmark.py`)
- **`FR-RT-01` (Parallel CPU + GPU Execution):** `AsyncHeterogeneousRuntime` SHALL execute CPU tasks across $K$ dedicated worker threads (`CPU-0`..`CPU-(K-1)`) simultaneously alongside a dedicated GPU stream worker (`GPU-0`).
- **`FR-RT-02` (Dynamic Topological DAG Unlocking):** Child tasks in a DAG SHALL remain blocked until all upstream `parents` complete, at which instant `data_on_gpu` SHALL be set to `1` iff all parent tasks executed on `GPU`.
- **`FR-RT-03` (Global DAG Oracle & FF-180 8-Metric Benchmark):** `benchmark.py` SHALL evaluate `Proposed (C++17 + Queue-EFT)` against **Static Scheduling, Dynamic Scheduling, Guided Scheduling, Classical Work-Stealing**, `Roofline-Heuristic`, `Always-GPU`, and `Always-CPU` across all eight FF-180 Section 13 metrics: Execution Time, Throughput (tasks/s & GFLOP/s), CPU Utilization, GPU Utilization, P95/P99 Tail Latency, Scheduling Overhead, CPU/GPU Task Distribution, and Resource Utilization Efficiency, alongside reproducible containerization via `Dockerfile`.

### 3.6 Telemetry & Closed-Loop Online Adaptation (`telemetry_monitor.py`, `chaos_demo.py`)
- **`FR-ADAPT-01` (Auto-Detected Hardware Sensors):** `HardwareTelemetryMonitor` SHALL query host CPU/RAM load via `psutil` and automatically probe `amd-smi`, `rocm-smi`, or `nvidia-smi` for GPU utilization, VRAM consumption, and die temperature, falling back cleanly to stream-occupancy tracking when discrete CLI tools are absent.
- **`FR-ADAPT-02` (EWMA Execution Drift Controller):** `record_feedback()` SHALL calibrate per-kernel nominal baselines during `NOMINAL` operation and update EWMA slowdown multipliers ($\alpha = 0.30$) upon each task completion. When `cpu_drift_mult` or `gpu_drift_mult` $\ge 1.80$, the engine SHALL transition state to `CPU_DEGRADED` or `GPU_DEGRADED` and dynamically reroute eligible tasks to the healthy domain, recovering automatically to `NOMINAL` once contention subsides.
- **`FR-ADAPT-03` (Controlled Fault Injection):** `ChaosInjector` SHALL provide thread-safe multi-core ALU/memory stress generation and configurable GPU stream stall injection for deterministic closed-loop verification.

### 3.7 Developer SDK & Native Desktop Profiler (`scheduler_sdk.py`, `app.py`, `desktop_app.py`)
- **`FR-UI-01` (`@schedule_task` Decorator):** `scheduler_sdk.py` SHALL provide a 1-line Python function decorator that extracts NumPy/PyTorch tensor metadata in $O(1)$, dispatches via `SchedulingEngine`, and feeds measured execution latency back into `record_feedback()`.
- **`FR-UI-02` (Real 4-Stage Computer Vision DAG):** `run_image_cv_dag()` SHALL execute a 4-stage pixel pipeline (*FP32 Normalize $\to$ 16$\to$32ch 2D Feature Convolution $\to$ Spectral RFFT $\to$ L2 Energy Reduction*) on user-supplied PNG/JPG images or synthetic calibration targets.
- **`FR-UI-03` (Native Desktop Workbench):** `HeteroSched` SHALL package a fixed-viewport, 4-view profiler (`Execution Trace`, `Roofline Analyzer`, `Vision DAG Studio`, `Benchmarks & C++ AST`) accessible as a compiled Cocoa/WebKit `.app` bundle on macOS (`HeteroSched.app`) and a frameless desktop window on Ubuntu Linux (`desktop_app.py`).

### 3.8 Real Deep Learning Training Loop Validation (`live_cnn_benchmark.py`)
- **`FR-DL-01` (MNIST CNN End-to-End Validation — Midsem-to-Endsem Continuity):** The system SHALL validate end-to-end neural network training integration (`live_cnn_benchmark.py`) on the real MNIST handwritten digit dataset ($4,096$ images, 2-layer `Conv2d` + 2-layer `Linear` architecture), routing high-FLOP forward/backward convolution passes to the accelerator while deferring tiny scalar loss/accuracy synchronizations via Tax Bypass to eliminate per-batch host-device stall barriers.

---

## 4. External Interface Requirements

### 4.1 User Interfaces
1. **Desktop Profiler (`HeteroSched.app` / `dashboard/index.html`):** Fixed `100vw × 100vh` split-pane workbench providing a millisecond-ruled multi-lane execution trace canvas with DAG dependency bezier overlays, interactive log-log Williams Roofline chart, C++17 AST leaf rule inspector, drag-and-drop image/CSV import, live 4-policy race runner, and keyboard shortcuts (`1`–`4`, `↑`/`↓`, `Cmd+R`, `Cmd+B`).
2. **CLI Telemetry Table (`runtime_core.py`):** Color-coded terminal trace via `rich.table` logging task ID, DAG stage, kernel, input residency, assigned hardware lane, leaf rule ID, scheduling overhead ($\mu\text{s}$), and execution span ($\text{ms}$).

### 4.2 Hardware Interfaces
- **PCIe Host–Device Interconnect:** Pinned host memory buffers (`cudaHostAlloc` / `torch.Tensor.pin_memory`) transferring data across PCIe Gen4/5 lanes between system DDR5/LPDDR5 memory and discrete GPU GDDR6/HBM memory.
- **Accelerator Driver Stack:** Dispatches kernels through PyTorch's CUDA (`cuBLAS`, `cuDNN`, `cuFFT`, `cuSPARSE`) and AMD ROCm (`hipBLAS`, `MIOpen`, `hipFFT`, `hipSPARSE`) runtime APIs, plus `nvidia-smi` / `amd-smi` sensor polling.

### 4.3 Software Interfaces & Native C++17 ABI
- **Compiled C++17 Shared Library (`models/libfast_tree.{so,dylib}`):**
  ```cpp
  extern "C" int decide_full_hotpath(
      const double* feat,          // [9] normalized feature vector
      double h2d_bytes,            // Host-to-Device transfer bytes
      double d2h_bytes,            // Device-to-Host transfer bytes
      double overhead_thresh_us,   // Measured hot-path threshold for Tax Bypass
      double conf_thresh,          // Minimum probability threshold (0.65)
      double* out_conf,            // Output: leaf prediction confidence [0, 1]
      int* out_bypassed,           // Output: 1 if Tax Bypassed, else 0
      int* out_fallback,           // Output: 1 if Roofline fallback used, else 0
      int* out_rule_id,            // Output: C++17 AST leaf node ID (-1 on bypass)
      double* out_est_cpu_us       // Output: Roofline lower-bound CPU time (us)
  ) noexcept;
  ```
- **Python Developer SDK (`scheduler_sdk.py`):** `@schedule_task(ops_per_byte: float, gpu_fn: Callable)` and `run_image_cv_dag(image_source)`.

### 4.4 Communications Interfaces
- Local loopback HTTP/1.1 REST + Server-Sent Events (`text/event-stream`) bound strictly to `127.0.0.1`:
  - `GET /api/status` · `GET /api/source` · `GET /api/events` (SSE)
  - `POST /api/run_stream` · `POST /api/race` · `POST /api/chaos` · `POST /api/image_dag`

---

## 5. Non-Functional Requirements

| ID | Category | Specification & Quantitative Acceptance Criterion |
| :--- | :--- | :--- |
| **`NFR-PERF-01`** | Native Policy Latency | In-process C++17 hot-path decision latency SHALL be $\le 25\text{ ns}$ per task (`4.9 ns` achieved on arm64 `-O3`). |
| **`NFR-PERF-02`** | Python FFI Latency | End-to-end Python `ctypes` decision latency using thread-local buffers SHALL be $\le 10\text{ }\mu\text{s}$ (`2.36–8.1 µs` achieved, a $>12\times\text{--}40\times$ reduction vs. Midsem `pandas` baseline). |
| **`NFR-PERF-03`** | Concurrent Speedup | On mixed 80-task DAG + kernel streams, `HeteroSched` SHALL achieve shorter concurrent wall-clock makespan than both `Always-GPU` ($\ge 1.5\times$ speedup; `2.02x` achieved) and `Always-CPU` ($\ge 5.0\times$ speedup; `11.39x` achieved). |
| **`NFR-REL-01`** | Graceful Degradation | Missing `.joblib` or `.so`/`.dylib` artifacts SHALL NEVER crash user workloads; the engine SHALL degrade transparently to `roofline_choice()`. |
| **`NFR-SAFE-01`** | Thread Safety | Concurrent calls to `decide_concurrent()`, `record_feedback()`, and LRU buffer caches across $\ge 8$ threads SHALL exhibit zero data races or `OrderedDict` mutation exceptions. |
| **`NFR-XAI-01`** | Explainability | $100\%$ of scheduling decisions SHALL emit an auditable `rule_id` and human-readable physical split condition trace (`FF-180` Section 9). |
| **`NFR-SUST-01`** | Energy & Cost Efficiency | By co-scheduling memory-bound tasks onto idle host CPUs and avoiding redundant PCIe transfers via VRAM residency, the runtime SHALL reduce accelerator queue active duration and thermal throttling risk (`FF-180` Rubric #3). |

### 5.1 Mid-Semester vs. End-Semester Progression Summary (Complete Lifecycle Coverage)

| Capability Dimension | Mid-Semester Baseline (15 July – 24 Sept 2026) | Final End-Semester System (25 Sept – 28 Nov 2026) |
| :--- | :--- | :--- |
| **Workload Suite** | 3 synthetic kernels (`matmul`, `vector_add`, `memcopy`) + MNIST CNN loop | 7 HPC/AI kernels (`+ conv2d`, `fft`, `spmv`, `reduction`) + 4 multi-stage DAG topologies + 4-stage Real Image CV Pipeline |
| **Data & Validation** | 63-row sweep; single 75/25 split; 7 classifiers compared (`compare_models.py`) | 600-row PCIe/VRAM lifetime sweep; leak-free 5-fold `GroupKFold` across unseen configurations (`87.5%` generalization) |
| **Policy Inference** | Python `pandas` + `scikit-learn` Decision Tree (`95–195 µs`) + Tax Bypass | Auto-transpiled zero-allocation **C++17 shared library (`4.9 ns` native / `2.36 µs` FFI — `19,420x` speedup)** with `100.0%` parity |
| **Safety Fallback** | Static FLOPS threshold (`5e8`) + basic Williams Roofline ridge rule | Locality-Aware Offload Roofline accounting for `data_on_gpu`, `is_sink`, and PCIe Gen4 x16 (`24 GB/s`) vs. GDDR6 (`640 GB/s`) |
| **Execution Runtime** | Sequential single-queue `for` loop (`runtime_core.py`) | True **Concurrent Dual-Queue Runtime (`async_runtime.py`)** (3 CPU workers + 1 GPU stream) with Queue-Aware EFT work stealing (`2.02x` faster than `Always-GPU`) |
| **Feedback Loop** | Open-loop CSV logging (`logs/run_log.csv`) | **Closed-Loop EWMA Drift Controller** + live `psutil`/`nvidia-smi`/`amd-smi` polling + `ChaosInjector` self-healing |
| **Developer & User UX** | Terminal `rich` table + static `matplotlib` PNG charts | 1-line `@schedule_task` Python SDK + Native Desktop Profiler (`HeteroSched.app` on macOS / frameless app on Ubuntu) |

### 5.2 Safety, Transparency, Ethics & Environmental Sustainability (FF-180 Sections 8–10)
1. **Operational Safety (FF-180 Section 8):** Consistent with the FF-180 principle that *"an AI-based scheduler must never act as an unguarded single point of failure,"* `HeteroSched` enforces three deterministic safety gates: (a) Cold-Start / Missing-Artifact Roofline Fallback, (b) Low-Confidence Probability Gating ($< 0.65$), and (c) Roofline Scheduling Tax Bypass when $\tau \ge 1.0$.
2. **Algorithmic Transparency & Auditability (FF-180 Section 9):** Unlike black-box GNN or Deep RL policies, every decision emits an exact C++17 AST `LEAF_<id>` and boolean hardware threshold chain inspectable live inside `HeteroSched.app`.
3. **Environmental & Economic Sustainability (FF-180 Rubric #3):** Co-utilizing already-powered host CPU cores for bandwidth-bound tasks reduces GPU command-queue saturation by $\sim 50\%$ on mixed DAGs, lowering sustained GPU die temperatures, mitigating thermal clock throttling, and reducing cloud GPU instance hours required per workload.

---

## 6. System Behavioral Models & Semester Execution Schedule

### 6.1 Closed-Loop Online Adaptation State Machine

```mermaid
stateDiagram-v2
    [*] --> NOMINAL : Boot & Warm-Up Calibration
    NOMINAL --> CPU_DEGRADED : cpu_drift_mult >= 1.80 (External CPU Load / Throttling)
    NOMINAL --> GPU_DEGRADED : gpu_drift_mult >= 1.80 (GPU Queue Stall / Contention)
    CPU_DEGRADED --> NOMINAL : EWMA Decay < 1.80 (Contention Cleared)
    GPU_DEGRADED --> NOMINAL : EWMA Decay < 1.80 (Contention Cleared)
    CPU_DEGRADED --> GPU_DEGRADED : gpu_drift_mult > cpu_drift_mult >= 1.80
    GPU_DEGRADED --> CPU_DEGRADED : cpu_drift_mult > gpu_drift_mult >= 1.80
```

### 6.2 Chronological Project Schedule (15 July 2026 – 28 November 2026)

| Phase | Dates (2026) | Key Engineering Deliverables | Status |
| :--- | :--- | :--- | :--- |
| **Phase I: Inception & Survey** | 15 July – 05 Aug | Group 7 formation; literature review of OpenMP, StarPU, HEFT, Roofline; FF-180 registration submission. | Completed |
| **Phase II: Midsem Prototype** | 06 Aug – 23 Sept | 3-kernel vertical slice, oracle profiler, 7-model latency/accuracy study, Tax Bypass, Roofline heuristic. | Completed |
| **Phase III: ERI Midsem Review** | **24 September** | Live Midsem demonstration to Prof. Vidula Meshram; formal **SRS v1.0** requirement baseline established. | Completed |
| **Phase IV: Kernel & C++ Core** | 25 Sept – 31 Oct | Expansion to 7 HPC/AI kernels + 4 DAG templates, PCIe/VRAM lifetime physics, C++17 tree transpiler (`4.9 ns`). | Completed |
| **Phase V: Concurrent & Adaptive** | 01 Nov – 20 Nov | Multi-worker Dual-Queue EFT runtime, `psutil`/`nvidia-smi`/`amd-smi` telemetry, EWMA closed-loop adaptation. | Completed |
| **Phase VI: SDK, App & Validation** | 21 Nov – 28 Nov | `@schedule_task` SDK, 4-stage Vision DAG, native `HeteroSched` desktop profiler, SRS v2.0 & final verification. | Completed |

### 6.3 Group 7 Responsibility Matrix (FF-180 Rubric #4)

| Member Name & ID | Assigned Role & SRS Subsystem Ownership |
| :--- | :--- |
| **Ayush Rajendra Wable** *(CS-B)* | Lead Systems Architect — C++17/OpenMP Transpiler, Concurrent Dual-Queue EFT Runtime, CUDA/ROCm Backend, Closed-Loop Drift Engine, SDK & Desktop Profiler. |
| **Atharv Rahul Bacchewar** *(CS-B)* | Literature Survey, Competitive Benchmarking Analysis (StarPU / OpenMP / Work-Stealing / Ray), and Model Selection Documentation. |
| **Shivam Sanjay Badgujar** *(CS-B)* | Cost, Resource Efficiency, Environmental Sustainability, and Safety/Security/Explainability Compliance Specification (FF-180 Sections 6–10). |
| **Atharva Dyaneshwar Bagade** *(CS-B)* | Empirical 8-Metric Benchmark Logging, Docker Reproducibility Testing, FF-180 Progress Review 1 & 2 Reports, and Presentation Readiness. |

---

## 7. Requirements Traceability Matrix (RTM)

| Req ID | Requirement Summary | Implementing Module(s) | Verification Script / Method | Status |
| :--- | :--- | :--- | :--- | :--- |
| `FR-CHAR-01..04` | 7 HPC/AI kernels, PCIe H2D/D2H & VRAM lifetime formulas, 4 DAG templates | `workloads.py` | `build_dataset.py`, `runtime_core.py` | Verified |
| `FR-EXEC-01..05` | Thread-safe LRU cache, warm-up, pinned CUDA/ROCm PCIe timing & Roofline simulator | `device_backend.py` | `build_dataset.py`, `benchmark.py` | Verified |
| `FR-PROF-01..03` | 600-row multi-state sweep, leak-free 5-fold `GroupKFold`, 7-model Pareto selection | `build_dataset.py`, `train_scheduler.py`, `compare_models.py` | `results/model_comparison.csv` (`87.5%` acc) | Verified |
| `FR-SCHED-01..02` | Automated Tree-to-C++17 compilation & $100.0\%$ numerical parity check | `export_cpp_tree.py`, `models/fast_tree.cpp` | `results/cpp_hotpath_benchmark.csv` (`100%` parity) | Verified |
| `FR-SCHED-03..05` | Roofline Tax Bypass, confidence gating ($0.65$), Queue-Aware EFT work stealing | `scheduler_engine.py`, `fallback_heuristic.py` | `runtime_core.py`, `benchmark.py` | Verified |
| `FR-RT-01..03` | Concurrent CPU pool + GPU stream DAG execution & Global DAG Oracle evaluation | `async_runtime.py`, `benchmark.py` | `results/benchmark_summary.csv` (`2.02x` vs GPU) | Verified |
| `FR-ADAPT-01..03` | Live `psutil`/`nvidia-smi`/`amd-smi` sensors & EWMA contention self-healing | `telemetry_monitor.py`, `chaos_demo.py` | `results/online_adaptation_summary.csv` | Verified |
| `FR-UI-01..03` | `@schedule_task` SDK, 4-stage Vision DAG, `HeteroSched.app` native profiler | `scheduler_sdk.py`, `app.py`, `desktop_app.py` | Automated REST/SSE + `HeteroSched.app` suite | Verified |
| `NFR-PERF-01..03` | $\le 25\text{ ns}$ C++17 core (`4.9 ns`), $\le 10\text{ }\mu\text{s}$ FFI, #1 concurrent makespan | `models/libfast_tree.*`, `async_runtime.py` | `export_cpp_tree.py`, `benchmark.py` | Verified |
