#pragma once

#include <iosfwd>
#include <string>
#include <vector>

namespace matmul {

struct BenchmarkOptions {
    std::vector<int> sizes{512, 1024, 2048};
    int warmupIterations = 3;
    int timedIterations = 10;
    int tileSize = 16;
    bool validate = true;
    int maxValidationSize = 1024;
};

struct BenchmarkResult {
    std::string kernelName;
    int matrixSize = 0;
    float averageMilliseconds = 0.0f;
    double gflops = 0.0;
    double speedupVsNaive = 1.0;
    bool validationPerformed = false;
    bool valid = true;
    float maxAbsDiff = 0.0f;
};

std::vector<BenchmarkResult> runBenchmarks(const BenchmarkOptions& options);
void printResults(const std::vector<BenchmarkResult>& results, std::ostream& out);

} // namespace matmul
