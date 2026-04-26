param(
    [int]$Arch = 86,
    [string]$OutDir = "build-direct"
)

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

nvcc -O3 -ptx -arch=("sm_" + $Arch) -Iinclude `
  src\matmul_kernels.cu `
  -o (Join-Path $OutDir "matmul_kernels.ptx")
