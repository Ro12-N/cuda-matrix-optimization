#pragma once

#include <cuda_runtime.h>

#include <string>
#include <vector>

namespace matmul {

enum class KernelVariant {
    Naive,
    TiledShared,
    TiledTranspose
};

const char* kernelName(KernelVariant variant);
std::vector<KernelVariant> allKernelVariants();

void launchKernel(KernelVariant variant,
                  const float* dA,
                  const float* dB,
                  float* dC,
                  int n,
                  int tileSize,
                  cudaStream_t stream = 0);

} // namespace matmul
