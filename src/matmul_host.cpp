#include "MatmulHost.h"

#include <algorithm>
#include <cmath>

namespace matmul {

void fillMatrix(Matrix& matrix, const int n, const unsigned int seed) {
    matrix.resize(static_cast<std::size_t>(n) * static_cast<std::size_t>(n));

    for (std::size_t index = 0; index < matrix.size(); ++index) {
        const unsigned int value = static_cast<unsigned int>((index * 37u + seed * 17u) % 1024u);
        matrix[index] = static_cast<float>(value) / 256.0f - 2.0f;
    }
}

void cpuMatmulReference(const Matrix& a, const Matrix& b, Matrix& c, const int n) {
    c.assign(static_cast<std::size_t>(n) * static_cast<std::size_t>(n), 0.0f);

    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < n; ++col) {
            float sum = 0.0f;
            for (int k = 0; k < n; ++k) {
                sum += a[static_cast<std::size_t>(row) * n + k] *
                       b[static_cast<std::size_t>(k) * n + col];
            }
            c[static_cast<std::size_t>(row) * n + col] = sum;
        }
    }
}

float maxAbsDiff(const Matrix& lhs, const Matrix& rhs) {
    if (lhs.size() != rhs.size()) {
        return INFINITY;
    }

    float maxDiff = 0.0f;
    for (std::size_t index = 0; index < lhs.size(); ++index) {
        maxDiff = std::max(maxDiff, std::fabs(lhs[index] - rhs[index]));
    }

    return maxDiff;
}

} // namespace matmul
