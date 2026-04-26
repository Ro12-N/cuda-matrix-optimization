param(
    [string]$Exe = ".\build-direct\cuda_matmul_bench.exe",
    [int]$Size = 1024,
    [int]$Tile = 16,
    [int]$Iters = 5
)

ncu --set full --kernel-name regex:matmul.* `
  $Exe --sizes=$Size --iters=$Iters --tile=$Tile
