# How to Read PTX for This Project

## Generate PTX

```powershell
nvcc -O3 -ptx -arch=sm_86 -Iinclude src\matmul_kernels.cu -o build\matmul_kernels.ptx
```

Or run:

```powershell
.\scripts\dump_ptx.ps1 -Arch 86
```

## What to Look For

### Global memory instructions
- `ld.global`
- `st.global`

The naive kernel will rely heavily on these because every thread repeatedly reads from global memory.

### Shared memory instructions
- `ld.shared`
- `st.shared`

The tiled kernels should show these because tiles are staged in shared memory before reuse.

### Synchronization
- `bar.sync`

This corresponds to `__syncthreads()`. You should expect it around tile load and compute boundaries.

### Arithmetic
- `fma.rn.f32`

This represents fused multiply-add work, which is central to matrix multiplication.

## What the Differences Mean

If the tiled kernels are better, you should be able to explain:
- fewer repeated `ld.global` operations per output value
- more reuse through `ld.shared`
- why barriers are necessary after loading tiles

For the transposed shared-memory kernel, the PTX story supports a memory-access discussion:
- the kernel still uses shared memory
- the indexing pattern changes
- the goal is better access regularity and fewer shared-memory conflicts

## Interview-Ready Explanation

You can say:

> I started with a naive CUDA matmul where each thread computed one output element directly from global memory. Then I introduced tiling with shared memory to reuse input tiles across threads in a block, and finally changed the shared-memory layout of the `B` tile to improve access patterns. I verified the performance changes with Nsight Compute and inspected PTX to confirm the shift from mostly global-memory traffic toward shared-memory staging plus synchronized reuse.
