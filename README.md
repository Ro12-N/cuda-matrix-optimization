# CUDA Matrix Multiply Optimization

CUDA/C++ project for studying GPU kernel optimization through matrix multiplication. The project compares a naive kernel against shared-memory tiled kernels, validates GPU results against a CPU reference, and provides a workflow for benchmarking with `cudaEvent`, profiling with Nsight Compute, and inspecting PTX output.

## Highlights

- CUDA matrix multiply in C++
- Naive global-memory kernel
- Shared-memory tiled kernel
- Tiled kernel with transposed shared-memory layout for `B`
- CPU reference validation
- GFLOPS and speedup reporting
- Nsight Compute / Nsight Systems profiling workflow
- PTX inspection notes for interview and resume discussions

## Kernels

### 1. `naive_global`

One thread computes one output element:

```text
C[row][col] = sum(A[row][k] * B[k][col])
```

This version is simple and correct, but it repeatedly reloads data from global memory and usually becomes memory-bound.

### 2. `tiled_shared`

Each thread block loads tiles of `A` and `B` into shared memory, synchronizes with `__syncthreads()`, and reuses those values before loading the next tile.

This reduces global-memory traffic and is typically the first major performance win.

### 3. `tiled_transpose`

This version still uses tiling, but stores the `B` tile transposed in shared memory. It is useful for discussing:

- coalesced loads
- shared-memory access patterns
- bank-conflict reduction

## Project Structure

```text
cuda-matmul-opt/
|-- CMakeLists.txt
|-- README.md
|-- docs/
|   |-- nsight_workflow.md
|   `-- ptx_notes.md
|-- include/
|   |-- Benchmark.h
|   |-- CudaUtils.h
|   |-- MatmulHost.h
|   `-- MatmulKernels.h
|-- results/
|   `-- benchmark_template.md
|-- scripts/
|   |-- build_windows.ps1
|   |-- dump_ptx.ps1
|   `-- profile_ncu.ps1
`-- src/
    |-- benchmark.cu
    |-- main.cu
    |-- matmul_host.cpp
    `-- matmul_kernels.cu
```

## How It Works

For each benchmark size:

1. Generate deterministic input matrices on the CPU.
2. Build a CPU reference result when validation is enabled.
3. Copy matrices to GPU memory.
4. Warm up the kernel.
5. Time repeated launches with `cudaEventRecord`.
6. Copy the GPU result back.
7. Compare against the CPU reference.
8. Print average runtime, GFLOPS, and speedup versus the naive kernel.

## Requirements

- NVIDIA GPU with CUDA support
- CUDA Toolkit 12.x recommended
- `nvcc`
- Nsight Compute for kernel profiling
- CMake 3.24+ if building with CMake

## Build

### Option 1: CMake

```powershell
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --config Release
```

Common architecture values:

- RTX 30-series: `86`
- RTX 40-series: `89`
- A100: `80`

### Option 2: Direct `nvcc`

```powershell
nvcc -O3 -std=c++17 -lineinfo -arch=sm_86 -Iinclude `
  src\main.cu src\benchmark.cu src\matmul_host.cpp src\matmul_kernels.cu `
  -o cuda_matmul_bench.exe
```

### Option 3: Helper Script

```powershell
.\scripts\build_windows.ps1 -Arch 86
```

## Run

If you built with the helper script:

```powershell
.\build-direct\cuda_matmul_bench.exe --sizes=512,1024,2048 --iters=20 --warmup=5 --tile=16
```

If you built directly:

```powershell
.\cuda_matmul_bench.exe --sizes=512,1024,2048 --iters=20 --warmup=5 --tile=16
```

Useful variants:

```powershell
.\build-direct\cuda_matmul_bench.exe --sizes=1024 --iters=30 --tile=32
.\build-direct\cuda_matmul_bench.exe --sizes=2048 --iters=20 --no-validate
```

## Example Output

```text
=== Benchmark Results ===
N       Kernel              Avg ms        GFLOPS        Speedup       Validation
--------------------------------------------------------------------------------
512     naive_global        4.821         55.67         1.00          ok (diff=1.220703e-04)
512     tiled_shared        1.944         138.07        2.48          ok (diff=1.220703e-04)
512     tiled_transpose     1.617         165.99        2.98          ok (diff=1.220703e-04)
```

## Profiling With Nsight

Profile a representative run:

```powershell
ncu --set full --kernel-name regex:matmul.* .\build-direct\cuda_matmul_bench.exe --sizes=1024 --iters=5 --tile=16
```

Metrics worth comparing across kernels:

- achieved occupancy
- SM throughput
- DRAM throughput
- global load/store efficiency
- shared memory utilization
- warp stall reasons

See [docs/nsight_workflow.md](docs/nsight_workflow.md) for a focused workflow.

## PTX Inspection

Generate PTX:

```powershell
nvcc -O3 -ptx -arch=sm_86 -Iinclude src\matmul_kernels.cu -o build\matmul_kernels.ptx
```

Look for:

- `ld.global`
- `st.global`
- `ld.shared`
- `st.shared`
- `bar.sync`
- `fma.rn.f32`

See [docs/ptx_notes.md](docs/ptx_notes.md) for what these patterns mean.

## Suggested Results Table

Use [results/benchmark_template.md](results/benchmark_template.md) to record:

- matrix size
- runtime
- GFLOPS
- speedup
- validation result
- Nsight observations

## Resume Bullet

After collecting real benchmark numbers on your GPU, you can use a line like:

> Optimized CUDA matrix-multiply kernels in C++, achieving 3x-6x speedup over a naive baseline via shared-memory tiling and improved memory access patterns; validated correctness against a CPU reference and analyzed PTX plus memory throughput in Nsight Compute.

## Next Improvements

- add a cuBLAS baseline
- add `float4` vectorized loads
- experiment with WMMA / Tensor Cores
- add convolution kernels
- add a roofline-style discussion to the results
