# Nsight Compute Workflow

## 1. Build With Line Information

Use `-lineinfo` so Nsight can map metrics back to source lines:

```powershell
nvcc -O3 -std=c++17 -lineinfo -arch=sm_86 -Iinclude `
  src\main.cu src\benchmark.cu src\matmul_host.cpp src\matmul_kernels.cu `
  -o cuda_matmul_bench.exe
```

## 2. Profile One Kernel at a Time

Start with a single size:

```powershell
ncu --set full --kernel-name regex:matmul.* .\cuda_matmul_bench.exe --sizes=1024 --iters=5 --tile=16
```

If the full set is too slow, use a smaller metric set:

```powershell
ncu --section SpeedOfLight --section MemoryWorkloadAnalysis `
  .\cuda_matmul_bench.exe --sizes=1024 --iters=5 --tile=16
```

## 3. Metrics to Compare

For `naive_global`:
- low arithmetic intensity
- higher global-memory pressure
- lower effective reuse

For `tiled_shared`:
- reduced global traffic
- more shared-memory activity
- better throughput if tile size matches the GPU well

For `tiled_transpose`:
- look for cleaner memory access patterns
- compare shared-memory behavior and warp stall reasons

Important counters:
- achieved occupancy
- SM utilization
- DRAM throughput
- L1/TEX cache throughput
- global load efficiency
- shared memory transactions
- warp stall reasons such as memory dependency or barrier stalls

## 4. Questions to Answer in Your README

- Is the kernel memory-bound or compute-bound?
- How much speedup came from tiling?
- Did tile size `16` or `32` perform better?
- Did the transposed shared-memory layout reduce stalls?
- What changed in PTX between kernels?

## 5. Nsight Systems

Use Nsight Systems when you want timeline context:

```powershell
nsys profile --stats=true .\cuda_matmul_bench.exe --sizes=1024 --iters=10 --tile=16
```

This is useful for:
- kernel launch cadence
- host-device overlap
- overall runtime breakdown

Nsight Systems shows the big picture. Nsight Compute explains why a kernel itself is fast or slow.
