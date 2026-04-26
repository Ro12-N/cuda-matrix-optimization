#include "MatmulKernels.h"

#include "CudaUtils.h"

#include <stdexcept>

namespace matmul {
namespace {

__global__ void matmulNaiveKernel(const float* __restrict__ a,
                                  const float* __restrict__ b,
                                  float* __restrict__ c,
                                  const int n) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= n || col >= n) {
        return;
    }

    float sum = 0.0f;
    for (int k = 0; k < n; ++k) {
        sum += a[row * n + k] * b[k * n + col];
    }

    c[row * n + col] = sum;
}

template <int TileSize>
__global__ void matmulTiledSharedKernel(const float* __restrict__ a,
                                        const float* __restrict__ b,
                                        float* __restrict__ c,
                                        const int n) {
    __shared__ float tileA[TileSize][TileSize];
    __shared__ float tileB[TileSize][TileSize];

    const int row = blockIdx.y * TileSize + threadIdx.y;
    const int col = blockIdx.x * TileSize + threadIdx.x;
    float sum = 0.0f;

    for (int tile = 0; tile < divUp(n, TileSize); ++tile) {
        const int aCol = tile * TileSize + threadIdx.x;
        const int bRow = tile * TileSize + threadIdx.y;

        tileA[threadIdx.y][threadIdx.x] =
            (row < n && aCol < n) ? a[row * n + aCol] : 0.0f;
        tileB[threadIdx.y][threadIdx.x] =
            (bRow < n && col < n) ? b[bRow * n + col] : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TileSize; ++k) {
            sum += tileA[threadIdx.y][k] * tileB[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < n && col < n) {
        c[row * n + col] = sum;
    }
}

template <int TileSize>
__global__ void matmulTiledTransposeKernel(const float* __restrict__ a,
                                           const float* __restrict__ b,
                                           float* __restrict__ c,
                                           const int n) {
    __shared__ float tileA[TileSize][TileSize];
    __shared__ float tileB[TileSize][TileSize + 1];

    const int row = blockIdx.y * TileSize + threadIdx.y;
    const int col = blockIdx.x * TileSize + threadIdx.x;
    float sum = 0.0f;

    for (int tile = 0; tile < divUp(n, TileSize); ++tile) {
        const int aCol = tile * TileSize + threadIdx.x;
        const int bRow = tile * TileSize + threadIdx.y;

        tileA[threadIdx.y][threadIdx.x] =
            (row < n && aCol < n) ? a[row * n + aCol] : 0.0f;
        tileB[threadIdx.x][threadIdx.y] =
            (bRow < n && col < n) ? b[bRow * n + col] : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TileSize; ++k) {
            sum += tileA[threadIdx.y][k] * tileB[threadIdx.x][k];
        }

        __syncthreads();
    }

    if (row < n && col < n) {
        c[row * n + col] = sum;
    }
}

template <int TileSize>
void launchTiledShared(const float* dA,
                       const float* dB,
                       float* dC,
                       const int n,
                       const cudaStream_t stream) {
    const dim3 block(TileSize, TileSize);
    const dim3 grid(divUp(n, TileSize), divUp(n, TileSize));
    matmulTiledSharedKernel<TileSize><<<grid, block, 0, stream>>>(dA, dB, dC, n);
}

template <int TileSize>
void launchTiledTranspose(const float* dA,
                          const float* dB,
                          float* dC,
                          const int n,
                          const cudaStream_t stream) {
    const dim3 block(TileSize, TileSize);
    const dim3 grid(divUp(n, TileSize), divUp(n, TileSize));
    matmulTiledTransposeKernel<TileSize><<<grid, block, 0, stream>>>(dA, dB, dC, n);
}

} // namespace

const char* kernelName(const KernelVariant variant) {
    switch (variant) {
    case KernelVariant::Naive:
        return "naive_global";
    case KernelVariant::TiledShared:
        return "tiled_shared";
    case KernelVariant::TiledTranspose:
        return "tiled_transpose";
    }

    return "unknown";
}

std::vector<KernelVariant> allKernelVariants() {
    return {
        KernelVariant::Naive,
        KernelVariant::TiledShared,
        KernelVariant::TiledTranspose
    };
}

void launchKernel(const KernelVariant variant,
                  const float* dA,
                  const float* dB,
                  float* dC,
                  const int n,
                  const int tileSize,
                  const cudaStream_t stream) {
    switch (variant) {
    case KernelVariant::Naive: {
        const dim3 block(16, 16);
        const dim3 grid(divUp(n, 16), divUp(n, 16));
        matmulNaiveKernel<<<grid, block, 0, stream>>>(dA, dB, dC, n);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    case KernelVariant::TiledShared:
        if (tileSize == 16) {
            launchTiledShared<16>(dA, dB, dC, n, stream);
        } else if (tileSize == 32) {
            launchTiledShared<32>(dA, dB, dC, n, stream);
        } else {
            throw std::runtime_error("Supported tile sizes are 16 or 32.");
        }
        CUDA_CHECK(cudaGetLastError());
        return;

    case KernelVariant::TiledTranspose:
        if (tileSize == 16) {
            launchTiledTranspose<16>(dA, dB, dC, n, stream);
        } else if (tileSize == 32) {
            launchTiledTranspose<32>(dA, dB, dC, n, stream);
        } else {
            throw std::runtime_error("Supported tile sizes are 16 or 32.");
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
}

} // namespace matmul
