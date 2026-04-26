#pragma once

#include <cuda_runtime.h>

#include <sstream>
#include <stdexcept>
#include <string>

namespace matmul {

inline void cudaCheck(const cudaError_t error,
                      const char* expression,
                      const char* file,
                      const int line) {
    if (error == cudaSuccess) {
        return;
    }

    std::ostringstream out;
    out << "CUDA error at " << file << ":" << line
        << " for " << expression << ": "
        << cudaGetErrorString(error);
    throw std::runtime_error(out.str());
}

inline int divUp(const int value, const int divisor) {
    return (value + divisor - 1) / divisor;
}

} // namespace matmul

#define CUDA_CHECK(expr) ::matmul::cudaCheck((expr), #expr, __FILE__, __LINE__)
