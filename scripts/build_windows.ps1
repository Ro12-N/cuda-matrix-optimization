param(
    [int]$Arch = 86,
    [string]$OutDir = "build-direct"
)

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

nvcc -O3 -std=c++17 -lineinfo -arch=("sm_" + $Arch) -Iinclude `
  src\main.cu src\benchmark.cu src\matmul_host.cpp src\matmul_kernels.cu `
  -o (Join-Path $OutDir "cuda_matmul_bench.exe")
