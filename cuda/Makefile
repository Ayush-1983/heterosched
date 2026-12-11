# ============================================================================
# HeteroSched Native CUDA / ROCm-HIP / OpenMP C++17 Build System (FF-180 Sec 12)
#
# Targets:
#   make cuda         -> Compile native NVIDIA CUDA + OpenMP binary via `nvcc`
#   make nsys         -> Profile CUDA stream & PCIe DMA trace with Nsight Systems
#   make hip          -> Compile native AMD ROCm HIP + OpenMP binary via `hipcc`
#   make host-verify  -> Compile & run C++17 + OpenMP host check (macOS / Linux)
# ============================================================================

NVCC     ?= nvcc
HIPCC    ?= hipcc
HOST_CXX := $(shell [ -x /opt/homebrew/opt/llvm/bin/clang++ ] && echo /opt/homebrew/opt/llvm/bin/clang++ || echo c++)

SRC      := heterosched_cuda_kernels.cu

.PHONY: cuda nsys hip host-verify clean

cuda: $(SRC) ../models/fast_tree.cpp
	$(NVCC) -O3 -std=c++17 -Xcompiler -fopenmp $(SRC) -o heterosched_cuda_bench

nsys: cuda
	nsys profile --stats=true -o heterosched_nsight_report ./heterosched_cuda_bench

hip: $(SRC) ../models/fast_tree.cpp
	$(HIPCC) -O3 -std=c++17 -fopenmp -D__HIP_PLATFORM_AMD__ $(SRC) -o heterosched_hip_bench

host-verify: $(SRC) ../models/fast_tree.cpp
	@if $(HOST_CXX) -O3 -std=c++17 -fopenmp -DHETEROSCHED_HOST_ONLY -x c++ $(SRC) \
		-L/opt/homebrew/opt/libomp/lib -L/opt/homebrew/opt/llvm/lib -Wl,-rpath,/opt/homebrew/opt/llvm/lib \
		-o heterosched_host_bench 2>/dev/null; then \
		echo "[Makefile] Built heterosched_host_bench with OpenMP ($(HOST_CXX) -fopenmp)"; \
	else \
		c++ -O3 -std=c++17 -Wall -Wextra -DHETEROSCHED_HOST_ONLY -x c++ $(SRC) -o heterosched_host_bench; \
		echo "[Makefile] Built heterosched_host_bench with standard C++17 (c++)"; \
	fi
	./heterosched_host_bench

clean:
	rm -f heterosched_cuda_bench heterosched_hip_bench heterosched_host_bench *.nsys-rep *.sqlite
