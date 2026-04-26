# Benchmark Template

Fill this after running on your GPU.

| GPU | Tile | N | Kernel | Avg ms | GFLOPS | Speedup vs naive | Validation | Nsight notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RTX 3060 | 16 | 512 | naive_global |  |  | 1.00 | ok | baseline |
| RTX 3060 | 16 | 512 | tiled_shared |  |  |  | ok | |
| RTX 3060 | 16 | 512 | tiled_transpose |  |  |  | ok | |
| RTX 3060 | 16 | 1024 | naive_global |  |  | 1.00 | ok | |
| RTX 3060 | 16 | 1024 | tiled_shared |  |  |  | ok | |
| RTX 3060 | 16 | 1024 | tiled_transpose |  |  |  | ok | |
| RTX 3060 | 16 | 2048 | naive_global |  |  | 1.00 | skipped or ok | |
| RTX 3060 | 16 | 2048 | tiled_shared |  |  |  | skipped or ok | |
| RTX 3060 | 16 | 2048 | tiled_transpose |  |  |  | skipped or ok | |
