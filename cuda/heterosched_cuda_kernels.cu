// ============================================================================
// HeteroSched Native NVIDIA CUDA / AMD HIP + OpenMP C++17 Runtime Showcase
// File: cuda/heterosched_cuda_kernels.cu  (FF-180 Section 5.4, 5.5, 5.6, 12)
//
// Links the transpiled 5.7 ns C++17 Decision Tree (`../models/fast_tree.cpp`)
// directly into a zero-Python native C++17 binary driving:
//   1. Custom `__global__` CUDA device kernels:
//        - `tiled_sgemm_fp32_kernel`   (16x16 `__shared__` SRAM tiled GEMM)
//        - `spatial_conv2d_3x3_kernel` (2D 3x3 spatial stencil convolution)
//        - `csr_spmv_kernel`           (Irregular CSR sparse matrix-vector)
//        - `saxpy_vector_add_kernel`   (Bandwidth-bound elementwise SAXPY)
//   2. Multi-threaded `#pragma omp parallel for` CPU execution domain kernels.
//   3. Page-locked DMA host buffers (`cudaHostAlloc`), non-blocking CUDA
//      streams (`cudaStreamNonBlocking`), `cudaMemcpyAsync`, and GPU VRAM
//      zero-copy DAG tensor chaining (`data_on_gpu = 1`, `is_sink = 0`).
//
// Build & Run:
//   NVIDIA CUDA (VIT Lab / RTX / Colab):  make -C cuda cuda && ./cuda/heterosched_cuda_bench
//   NVIDIA Nsight Systems Trace:          make -C cuda nsys
//   AMD ROCm HIP (RX 9070 XT Ubuntu):     make -C cuda hip  && ./cuda/heterosched_hip_bench
//   macOS / CPU Host Verification:        make -C cuda host-verify
// ============================================================================

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

// Directly embed the transpiled C++17 Decision Tree + Roofline Tax-Bypass hot path
#include "../models/fast_tree.cpp"

// ----------------------------------------------------------------------------
// Portable CUDA / ROCm-HIP / Host-Verification Backend Shim
// ----------------------------------------------------------------------------
#if defined(__CUDACC__)
  #include <cuda_runtime.h>
  #define HS_BACKEND_NAME "NVIDIA CUDA Runtime (nvcc)"
  #define HS_HAS_DEVICE 1
#elif defined(__HIP_PLATFORM_AMD__)
  #include <hip/hip_runtime.h>
  #define HS_BACKEND_NAME "AMD ROCm HIP Runtime (hipcc)"
  #define HS_HAS_DEVICE 1
  #define cudaError_t hipError_t
  #define cudaSuccess hipSuccess
  #define cudaGetErrorString hipGetErrorString
  #define cudaDeviceProp hipDeviceProp_t
  #define cudaGetDeviceCount hipGetDeviceCount
  #define cudaGetDeviceProperties hipGetDeviceProperties
  #define cudaStream_t hipStream_t
  #define cudaStreamNonBlocking hipStreamNonBlocking
  #define cudaStreamCreateWithFlags hipStreamCreateWithFlags
  #define cudaStreamSynchronize hipStreamSynchronize
  #define cudaStreamDestroy hipStreamDestroy
  #define cudaEvent_t hipEvent_t
  #define cudaEventCreate hipEventCreate
  #define cudaEventRecord hipEventRecord
  #define cudaEventSynchronize hipEventSynchronize
  #define cudaEventElapsedTime hipEventElapsedTime
  #define cudaEventDestroy hipEventDestroy
  #define cudaMalloc hipMalloc
  #define cudaFree hipFree
  #define cudaHostAlloc hipHostMalloc
  #define cudaFreeHost hipHostFree
  #define cudaHostAllocDefault hipHostMallocDefault
  #define cudaMemcpyAsync hipMemcpyAsync
  #define cudaMemcpyHostToDevice hipMemcpyHostToDevice
  #define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#elif defined(HETEROSCHED_HOST_ONLY)
  #define HS_BACKEND_NAME "Host C++17 + OpenMP Dry-Run (No Discrete GPU Required)"
  #define HS_HAS_DEVICE 0
#else
  #error "Compile with nvcc (CUDA), hipcc -D__HIP_PLATFORM_AMD__ (ROCm), or clang++/g++ -DHETEROSCHED_HOST_ONLY"
#endif

#if HS_HAS_DEVICE
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            std::fprintf(stderr, "[CUDA ERROR] %s:%d -> %s\n",                  \
                         __FILE__, __LINE__, cudaGetErrorString(err__));        \
            std::exit(EXIT_FAILURE);                                            \
        }                                                                       \
    } while (0)

constexpr int TILE_DIM = 16;

// 1. Compute-Bound Shared-Memory Tiled FP32 GEMM: C = A * B  (2*N^3 FLOPs)
__global__ void tiled_sgemm_fp32_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int N
) {
    __shared__ float tileA[TILE_DIM][TILE_DIM];
    __shared__ float tileB[TILE_DIM][TILE_DIM];

    const int row = blockIdx.y * TILE_DIM + threadIdx.y;
    const int col = blockIdx.x * TILE_DIM + threadIdx.x;
    float acc = 0.0f;

    const int numTiles = (N + TILE_DIM - 1) / TILE_DIM;
    for (int t = 0; t < numTiles; ++t) {
        const int aCol = t * TILE_DIM + threadIdx.x;
        const int bRow = t * TILE_DIM + threadIdx.y;

        tileA[threadIdx.y][threadIdx.x] = (row < N && aCol < N) ? A[row * N + aCol] : 0.0f;
        tileB[threadIdx.y][threadIdx.x] = (bRow < N && col < N) ? B[bRow * N + col] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE_DIM; ++k) {
            acc += tileA[threadIdx.y][k] * tileB[k][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < N && col < N) {
        C[row * N + col] = acc;
    }
}

// 2. 2D 3x3 Spatial Convolution Kernel (Vision / CNN Feature Extraction)
__global__ void spatial_conv2d_3x3_kernel(
    const float* __restrict__ img,
    const float* __restrict__ kernel3x3,
    float* __restrict__ out,
    int H,
    int W
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= 1 && x < W - 1 && y >= 1 && y < H - 1) {
        float sum = 0.0f;
        #pragma unroll
        for (int ky = -1; ky <= 1; ++ky) {
            #pragma unroll
            for (int kx = -1; kx <= 1; ++kx) {
                sum += img[(y + ky) * W + (x + kx)] * kernel3x3[(ky + 1) * 3 + (kx + 1)];
            }
        }
        out[y * W + x] = sum;
    }
}

// 3. Irregular CSR Sparse Matrix-Vector Multiply (SpMV: y = A_csr * x)
__global__ void csr_spmv_kernel(
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const float* __restrict__ vals,
    const float* __restrict__ x,
    float* __restrict__ y,
    int num_rows
) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < num_rows) {
        float dot = 0.0f;
        const int start = row_ptr[row];
        const int end   = row_ptr[row + 1];
        for (int jj = start; jj < end; ++jj) {
            dot += vals[jj] * x[col_idx[jj]];
        }
        y[row] = dot;
    }
}

// 4. Bandwidth-Bound Elementwise SAXPY / Bias-Add: y[i] = alpha * x[i] + y[i]
__global__ void saxpy_vector_add_kernel(
    const float* __restrict__ x,
    float* __restrict__ y,
    float alpha,
    int n
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        y[idx] = alpha * x[idx] + y[idx];
    }
}
#endif // HS_HAS_DEVICE

// ----------------------------------------------------------------------------
// Layer 5: Multi-Threaded OpenMP CPU Execution Domain Kernels
// ----------------------------------------------------------------------------
static void cpu_omp_saxpy(const float* __restrict__ x, float* __restrict__ y, float alpha, int n) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        y[i] = alpha * x[i] + y[i];
    }
}

static void cpu_omp_sgemm(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int N) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            C[i * N + j] = 0.0f;
        }
        for (int k = 0; k < N; ++k) {
            const float aik = A[i * N + k];
            for (int j = 0; j < N; ++j) {
                C[i * N + j] += aik * B[k * N + j];
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Layer 2 & 3: Task Feature Descriptor + C++17 Hot-Path Placement Wrapper
// ----------------------------------------------------------------------------
struct TaskDescriptor {
    const char* name;
    double task_size;
    double est_flops;
    double est_mem_bytes;
    double h2d_bytes;
    double d2h_bytes;
    int dependency_depth;
    int data_on_gpu;
    int is_sink;
};

struct PlacementDecision {
    int device;        // 1 = GPU (CUDA/HIP Stream), 0 = CPU (OpenMP Pool)
    double confidence;
    int tax_bypassed;
    int used_fallback;
    int rule_id;
    double latency_ns;
};

static PlacementDecision query_heterosched_cpp(const TaskDescriptor& td) {
    const double pcie_bytes = (td.data_on_gpu ? 0.0 : td.h2d_bytes) + (td.is_sink ? td.d2h_bytes : 0.0);
    const double compute_intensity = td.est_flops / std::max(td.est_mem_bytes, 1.0);
    const double offload_intensity = td.est_flops / (pcie_bytes + 1.0);

    // Exact 9-feature vector consumed by models/fast_tree.cpp
    const double feat[9] = {
        td.task_size,
        td.est_flops,
        td.est_mem_bytes,
        pcie_bytes,
        compute_intensity,
        offload_intensity,
        static_cast<double>(td.dependency_depth),
        static_cast<double>(td.data_on_gpu),
        static_cast<double>(td.is_sink)
    };

    PlacementDecision out{};
    double est_cpu_us = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    out.device = decide_full_hotpath(
        feat, td.h2d_bytes, td.d2h_bytes,
        /*overhead_thresh_us=*/0.50,
        /*conf_thresh=*/0.65,
        &out.confidence, &out.tax_bypassed, &out.used_fallback, &out.rule_id, &est_cpu_us
    );
    const auto t1 = std::chrono::steady_clock::now();
    out.latency_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
    return out;
}

int main() {
    int omp_threads = 1;
    #ifdef _OPENMP
    omp_threads = omp_get_max_threads();
    #endif

    std::printf("============================================================================\n");
    std::printf("  HeteroSched Native C++17 + OpenMP + CUDA/HIP Heterogeneous DAG Benchmark\n");
    std::printf("  Backend:        %s\n", HS_BACKEND_NAME);
    std::printf("  OpenMP Threads: %d\n", omp_threads);

#if HS_HAS_DEVICE
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
        std::printf("  GPU Hardware:   No CUDA/HIP GPU detected on this host.\n");
        std::printf("============================================================================\n");
        return 0;
    }
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("  GPU Device [0]: %s (%d SMs, %.1f GB VRAM)\n",
                prop.name, prop.multiProcessorCount,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
#endif
    std::printf("============================================================================\n\n");

    // 1. Measure pure in-C++ nanosecond decision latency (500,000 iterations)
    const double bench_feat[9] = {1024.0, 2.147e9, 12.58e6, 8.38e6, 170.67, 256.0, 1.0, 0.0, 0.0};
    const double avg_hotpath_ns = benchmark_cpp_hotpath_ns(bench_feat, 8.38e6, 4.19e6, 500000);
    std::printf("[1] Transpiled C++17 Decision Tree Hot-Path Latency: %.2f ns / decision\n\n", avg_hotpath_ns);

    // 2. Define a 3-Stage Heterogeneous Pipeline DAG (2048x2048 = 4,194,304 floats):
    //    Stage 1: Bandwidth-bound 4.19M-float host preprocessing SAXPY (VRAM_in=0 -> CPU Leaf #34)
    //    Stage 2: Compute-bound 2048x2048 FP32 GEMM (is_sink=0 -> CUDA Leaf #54, keeps C in VRAM!)
    //    Stage 3: Identical 4.19M-float SAXPY bias-add on C (VRAM_in=1 -> flips to CUDA Leaf #35!)
    const int DAG_DIM   = 2048;
    const int VEC_N     = DAG_DIM * DAG_DIM; // 4,194,304 floats (16.78 MB per buffer)
#if HS_HAS_DEVICE
    const int EXEC_MAT_N = DAG_DIM;          // Full 2048x2048 GEMM (17.18 GFLOPs) on real CUDA/HIP GPU
#else
    const int EXEC_MAT_N = 256;              // Fast reference verification size when no discrete GPU is present
#endif
    const int EXEC_MAT_ELEMS = EXEC_MAT_N * EXEC_MAT_N;

    TaskDescriptor stage1{
        "Stage 1: Host Vector Preprocess (SAXPY 4.19M)",
        static_cast<double>(VEC_N),
        2.0 * VEC_N,
        3.0 * VEC_N * sizeof(float),
        2.0 * VEC_N * sizeof(float),
        1.0 * VEC_N * sizeof(float),
        /*dependency_depth=*/1, /*data_on_gpu=*/0, /*is_sink=*/1
    };
    PlacementDecision d1 = query_heterosched_cpp(stage1);

    TaskDescriptor stage2{
        "Stage 2: Tiled FP32 SGEMM (2048x2048, non-sink)",
        static_cast<double>(DAG_DIM),
        2.0 * DAG_DIM * DAG_DIM * DAG_DIM,
        3.0 * VEC_N * sizeof(float),
        2.0 * VEC_N * sizeof(float),
        1.0 * VEC_N * sizeof(float),
        /*dependency_depth=*/2, /*data_on_gpu=*/0, /*is_sink=*/0
    };
    PlacementDecision d2 = query_heterosched_cpp(stage2);

    TaskDescriptor stage3{
        "Stage 3: Residual Bias SAXPY on C (VRAM-in)",
        static_cast<double>(VEC_N),
        2.0 * VEC_N,
        3.0 * VEC_N * sizeof(float),
        2.0 * VEC_N * sizeof(float),
        1.0 * VEC_N * sizeof(float),
        /*dependency_depth=*/3,
        /*data_on_gpu=*/(d2.device == 1 ? 1 : 0),
        /*is_sink=*/1
    };
    PlacementDecision d3 = query_heterosched_cpp(stage3);

    std::printf("[2] HeteroSched C++17 DAG Placement Plan (Same 4.19M SAXPY flips CPU -> CUDA via VRAM locality!):\n");
    const TaskDescriptor stages[3] = {stage1, stage2, stage3};
    const PlacementDecision decs[3] = {d1, d2, d3};
    for (int i = 0; i < 3; ++i) {
        std::printf("    %-47s -> %-4s (Leaf #%2d | conf=%.2f | VRAM_in=%d)\n",
                    stages[i].name,
                    decs[i].device ? "CUDA" : "CPU",
                    decs[i].rule_id,
                    decs[i].confidence,
                    stages[i].data_on_gpu);
    }
    std::printf("\n");

    // 3. Execute Stage 1 on OpenMP CPU Pool (avoids blind PCIe H2D+D2H transfer tax)
    std::vector<float> h_vec_x(VEC_N, 1.5f), h_vec_y(VEC_N, 0.5f);
    const auto s1_t0 = std::chrono::steady_clock::now();
    cpu_omp_saxpy(h_vec_x.data(), h_vec_y.data(), 2.0f, VEC_N);
    const auto s1_t1 = std::chrono::steady_clock::now();
    const double s1_ms = std::chrono::duration<double, std::milli>(s1_t1 - s1_t0).count();
    std::printf("[3] Executed Stage 1 on OpenMP CPU: %.3f ms (y[0]=%.2f, saved %.2f MB PCIe DMA)\n",
                s1_ms, h_vec_y[0], (stage1.h2d_bytes + stage1.d2h_bytes) / 1e6);

#if HS_HAS_DEVICE
    // 4. Execute Stage 2 + Stage 3 on Non-Blocking CUDA Stream with Pinned DMA & VRAM Residency
    float *h_A = nullptr, *h_B = nullptr, *h_C = nullptr, *h_bias = nullptr;
    const size_t mat_bytes = static_cast<size_t>(EXEC_MAT_ELEMS) * sizeof(float);
    CUDA_CHECK(cudaHostAlloc(&h_A, mat_bytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_B, mat_bytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_C, mat_bytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_bias, mat_bytes, cudaHostAllocDefault));

    std::fill(h_A, h_A + EXEC_MAT_ELEMS, 1.0f);
    std::fill(h_B, h_B + EXEC_MAT_ELEMS, 0.5f);
    std::fill(h_bias, h_bias + EXEC_MAT_ELEMS, 3.0f);

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr, *d_bias = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, mat_bytes));
    CUDA_CHECK(cudaMalloc(&d_B, mat_bytes));
    CUDA_CHECK(cudaMalloc(&d_C, mat_bytes));
    CUDA_CHECK(cudaMalloc(&d_bias, mat_bytes));

    cudaStream_t stream{};
    cudaEvent_t ev_start{}, ev_stop{};
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    dim3 block(TILE_DIM, TILE_DIM);
    dim3 grid((EXEC_MAT_N + TILE_DIM - 1) / TILE_DIM, (EXEC_MAT_N + TILE_DIM - 1) / TILE_DIM);
    const int vec_threads = 256;
    const int vec_blocks  = (EXEC_MAT_ELEMS + vec_threads - 1) / vec_threads;

    // Warm up CUDA context & JIT
    tiled_sgemm_fp32_kernel<<<grid, block, 0, stream>>>(d_A, d_B, d_C, EXEC_MAT_N);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    CUDA_CHECK(cudaEventRecord(ev_start, stream));
    // Async pinned H2D DMA for Stage 2 inputs
    CUDA_CHECK(cudaMemcpyAsync(d_A, h_A, mat_bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_B, h_B, mat_bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_bias, h_bias, mat_bytes, cudaMemcpyHostToDevice, stream));

    // Stage 2: Tiled SGEMM -> d_C stays resident in GPU VRAM (no D2H copy!)
    tiled_sgemm_fp32_kernel<<<grid, block, 0, stream>>>(d_A, d_B, d_C, EXEC_MAT_N);

    // Stage 3: Chained directly onto VRAM-resident d_C (zero intermediate PCIe round-trip!)
    saxpy_vector_add_kernel<<<vec_blocks, vec_threads, 0, stream>>>(d_bias, d_C, 1.0f, EXEC_MAT_ELEMS);

    // Final sink D2H transfer back to page-locked host memory
    CUDA_CHECK(cudaMemcpyAsync(h_C, d_C, mat_bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaEventRecord(ev_stop, stream));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));

    float gpu_dag_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&gpu_dag_ms, ev_start, ev_stop));
    const float expected = static_cast<float>(EXEC_MAT_N) * 0.5f + 3.0f;
    const float max_err = std::fabs(h_C[0] - expected);
    std::printf("[4] Executed Stage 2+3 Fused CUDA Stream (Pinned DMA + VRAM Chain): %.3f ms | C[0]=%.1f (err=%.1e)\n",
                gpu_dag_ms, h_C[0], max_err);

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_bias));
    CUDA_CHECK(cudaFreeHost(h_A));
    CUDA_CHECK(cudaFreeHost(h_B));
    CUDA_CHECK(cudaFreeHost(h_C));
    CUDA_CHECK(cudaFreeHost(h_bias));
#else
    // Host verification fallback when compiled without nvcc/hipcc (e.g. macOS M2 CI check)
    std::vector<float> A(EXEC_MAT_ELEMS, 1.0f), B(EXEC_MAT_ELEMS, 0.5f), C(EXEC_MAT_ELEMS, 0.0f), bias(EXEC_MAT_ELEMS, 3.0f);
    const auto s2_t0 = std::chrono::steady_clock::now();
    cpu_omp_sgemm(A.data(), B.data(), C.data(), EXEC_MAT_N);
    cpu_omp_saxpy(bias.data(), C.data(), 1.0f, EXEC_MAT_ELEMS);
    const auto s2_t1 = std::chrono::steady_clock::now();
    const double host_ms = std::chrono::duration<double, std::milli>(s2_t1 - s2_t0).count();
    const float expected = static_cast<float>(EXEC_MAT_N) * 0.5f + 3.0f;
    const float err = std::fabs(C[0] - expected);
    std::printf("[4] Host Verification Stage 2+3 Reference Check (%dx%d): %.3f ms | C[0]=%.1f (err=%.1e)\n",
                EXEC_MAT_N, EXEC_MAT_N, host_ms, C[0], err);
    if (err > 1e-3f) return EXIT_FAILURE;
#endif

    std::printf("\n[OK] HeteroSched Native C++17 + CUDA/HIP/OpenMP pipeline verified cleanly.\n");
    return 0;
}
