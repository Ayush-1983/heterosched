# Software Requirements Specification (SRS — Mid-Semester Baseline v1.0)
## AI-Driven Runtime Scheduling System for Heterogeneous CPU–GPU Architecture

---

| Institutional & Document Metadata | Details |
| :--- | :--- |
| **Institute** | Vishwakarma Institute of Technology (VIT), Pune *(An Autonomous Institute affiliated to Savitribai Phule Pune University)* |
| **Department** | Department of Computer Engineering |
| **Course / Subject** | Engineering Research and Innovation (ERI) — Form FF No. 180 |
| **Academic Year & Semester** | 2026–2027 · Semester V · Division CS-B · **Group No. 7** |
| **Document Identifier** | `VIT-COMP-ERI-FF180-G07-SRS-V1` |
| **Standard Conformance** | IEEE Std 830-1998 / ISO/IEC/IEEE 29148:2018 |
| **Project Commencement Date** | 15 July 2026 |
| **Baseline Release Date** | **24 September 2026** *(ERI Mid-Semester Review Submission)* |
| **Document Version** | Version 1.0 (Mid-Semester Baseline) |
| **Project Team (Group 7)** | Ayush Rajendra Wable · Atharv Rahul Bacchewar · Shivam Sanjay Badgujar · Atharva Dyaneshwar Bagade |
| **Internal Guide** | Prof. Vidula Meshram |

---

## Revision History (15 July 2026 – 24 September 2026)

| Version | Date | Author(s) | Summary of Progress |
| :--- | :--- | :--- | :--- |
| **0.1** | 15 July 2026 | Group 7 | Project initiation, problem identification, and survey of static/dynamic/work-stealing CPU–GPU schedulers (OpenMP, oneTBB, StarPU, CUDA, ROCm/HIP). |
| **0.4** | 05 August 2026 | Ayush R. Wable, Group 7 | Finalized 7-layer system architecture, 9 core objectives, and runtime feature set in Form FF-180. |
| **0.8** | 04 September 2026 | Ayush R. Wable | Specified Stage 4 offline oracle profiler (`build_dataset.py`), supervised learning policy (`train_scheduler.py`), and safety fallback (`fallback_heuristic.py`). |
| **1.0** | **24 September 2026** | Group 7 | **Formal ERI Mid-Semester SRS Release.** Incorporates 7-model inference-latency tradeoff specification (`compare_models.py`), Roofline ridge-point heuristic, and Scheduling Tax Bypass ($\tau$) alongside Stage 5–7 End-Semester target requirements. |

---

## 1. Introduction

### 1.1 Purpose
This document specifies the Mid-Semester Software Requirements Baseline (v1.0) for the *AI-Driven Runtime Scheduling System for Heterogeneous CPU–GPU Architecture*, initiated on **15 July 2026** under VIT Pune's Engineering Research and Innovation (ERI) curriculum. It captures both the verified Mid-Semester vertical slice (Stages 1–4) and the formal engineering requirements governing End-Semester runtime integration, native hot-path optimization, and multi-workload evaluation (Stages 5–7).

### 1.2 Product Scope
Traditional heterogeneous schedulers (OpenMP, Intel oneTBB, CUDA/HIP static placement) rely on fixed, hand-tuned rules that fail to adapt across compute-bound and memory-bound workloads. Conversely, heavy neural schedulers introduce scheduling latency exceeding fine-grained kernel execution times. This system introduces a lightweight, explainable machine-learning scheduling engine paired with a hardware Roofline safety fallback and self-aware overhead gating.

### 1.3 Definitions & Acronyms
- **Arithmetic Intensity (AI):** $\text{FLOPs} / \text{Bytes Transferred}$.
- **Oracle Label:** Offline ground-truth faster device ($\arg\min_{d \in \{\text{CPU},\text{GPU}\}} T_d$) used strictly during dataset generation and post-hoc evaluation.
- **Ridge Point:** Hardware ratio $\text{Peak}_{\text{FLOPs}} / \text{Peak}_{\text{BW}}$ (`52.3 FLOPs/B` on discrete GPU vs. `1.25 FLOPs/B` on host CPU).
- **Scheduling Tax ($\tau$):** Ratio of model inference latency to task execution time ($T_{\text{model}} / T_{\text{task}}$).

---

## 2. Overall Description

### 2.1 System Architecture (7-Layer FF-180 Specification)
1. **User Application Layer:** Submits heterogeneous compute tasks (`matmul`, `vector_add`, `memcopy`, and planned Endsem CNN/FFT/SpMV/DAG pipelines).
2. **Task Characterization Module (`workloads.py`):** Extracts pre-execution task size, estimated FLOPs, estimated memory footprint, arithmetic intensity, and dependency depth in $O(1)$ time.
3. **AI-Driven Scheduling Engine (`scheduler_engine.py`, `fallback_heuristic.py`):** Combines the supervised Decision Tree classifier, confidence threshold ($0.65$), Scheduling Tax Bypass, and Williams Roofline fallback.
4. **Runtime Core (`runtime_core.py`):** Manages task dispatch, device synchronization, and execution logging (upgrading from single-queue Midsem loop to concurrent Dual-Queue EFT execution in Endsem).
5. **CPU Execution Domain (`device_backend.py`):** Executes host workloads via vectorized NumPy/BLAS worker threads.
6. **GPU Execution Domain (`device_backend.py`):** Executes accelerator kernels via PyTorch CUDA / AMD ROCm-HIP backend (with calibrated fallback simulation when discrete hardware is detached).
7. **Monitoring & Profiling Layer (`benchmark.py`, `logs/`):** Captures execution time, scheduling overhead, and oracle agreement to feed runtime adaptation.

### 2.2 Mid-Semester Schedule Completed (15 July – 24 September 2026)
- **15 July – 31 July 2026:** Literature review of 10 foundational papers across OpenMP, StarPU, HEFT, and ML-guided scheduling.
- **01 August – 20 August 2026:** Problem formulation, decision parameter selection, and 7-layer system design (FF-180 submission).
- **21 August – 15 September 2026:** Implementation of task characterization, CPU/GPU execution backend, offline oracle dataset builder, and supervised training pipeline.
- **16 September – 24 September 2026:** Multi-model latency vs. accuracy study across 7 classifiers, Roofline + Tax Bypass integration, baseline benchmark harness, and ERI Mid-Semester SRS v1.0 release.

---

## 3. Specific Requirements (Midsem Verified & Endsem Target)

### 3.1 Functional Requirements
- **`FR-01` (Pre-Execution Characterization):** The system SHALL compute `task_size`, `est_flops`, `est_memory_bytes`, `compute_intensity`, and `dependency_depth` without executing the task. *(Status at 24 Sept: Implemented)*
- **`FR-02` (Offline Oracle Profiling):** `build_dataset.py` SHALL execute task sweeps across CPU and GPU backends to construct labeled training observations (`best_device`). *(Status at 24 Sept: Implemented)*
- **`FR-03` (Pareto Model Selection):** `compare_models.py` SHALL evaluate candidate classifiers (`Decision Tree`, `Random Forest`, `Gradient Boosting`, `Logistic Regression`, `KNN`, `SVM`, `Naive Bayes`) on both accuracy and per-decision microsecond latency. *(Status at 24 Sept: Implemented)*
- **`FR-04` (Scheduling Tax Bypass):** `SchedulingEngine.decide()` SHALL bypass ML inference when estimated CPU execution duration is shorter than measured ML decision latency. *(Status at 24 Sept: Implemented)*
- **`FR-05` (Confidence-Gated Roofline Fallback):** Predictions with confidence $< 0.65$ (or cold-start runs without a model) SHALL route via `roofline_choice()`. *(Status at 24 Sept: Implemented)*
- **`FR-06` (Endsem Target — Expanded Kernels & DAG Locality):** The system SHALL expand beyond 3 synthetic kernels to include 2D Convolution, FFT, Sparse Matrix-Vector (`spmv`), and multi-stage DAGs with VRAM residency tracking (`data_on_gpu`). *(Target: Oct 2026)*
- **`FR-07` (Endsem Target — Compiled Native Hot Path):** The trained classifier SHALL be compiled into a native C++ shared library to eliminate Python/DataFrame wrapper overhead ($< 1\text{ }\mu\text{s}$ target). *(Target: Oct–Nov 2026)*
- **`FR-08` (Endsem Target — Concurrent Dual-Queue & Closed-Loop Feedback):** The runtime SHALL execute CPU and GPU queues concurrently and dynamically adapt to runtime contention using live hardware telemetry. *(Target: Nov 2026)*

### 3.2 Non-Functional Requirements
- **`NFR-01` (Explainability):** The chosen ML policy SHALL expose human-readable `if/else` split rules (`FF-180` Section 9).
- **`NFR-02` (Safety & Graceful Fallback):** Absence of trained model artifacts or discrete GPU drivers SHALL NEVER cause unhandled runtime crashes.
- **`NFR-03` (Empirical Baseline Superiority):** The scheduler SHALL outperform static-threshold, round-robin, and single-device baselines on mixed workloads.

---

## 4. Approval & Sign-Off (ERI Mid-Semester Review — 24 September 2026)

- **Submitted By (CS-B, Group 7):** Ayush Rajendra Wable · Atharv Rahul Bacchewar · Shivam Sanjay Badgujar · Atharva Dyaneshwar Bagade
- **Reviewed By (Internal Guide):** Prof. Vidula Meshram, Dept. of Computer Engineering, VIT Pune
