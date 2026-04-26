#pragma once

#include <vector>

namespace matmul {

using Matrix = std::vector<float>;

void fillMatrix(Matrix& matrix, int n, unsigned int seed);
void cpuMatmulReference(const Matrix& a, const Matrix& b, Matrix& c, int n);
float maxAbsDiff(const Matrix& lhs, const Matrix& rhs);

} // namespace matmul
