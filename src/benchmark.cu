#include "Benchmark.h"

#include "CudaUtils.h"
#include "MatmulHost.h"
#include "MatmulKernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace matmul {
namespace {

class DeviceBuffer {
public:
    DeviceBuffer() = default;

    explicit DeviceBuffer(const std::size_t bytes) {
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&ptr_), bytes));
    }

    ~DeviceBuffer() {
        if (ptr_ != nullptr) {
            cudaFree(ptr_);
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept : ptr_(other.ptr_) {
        other.ptr_ = nullptr;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this == &other) {
            return *this;
        }

        if (ptr_ != nullptr) {
            cudaFree(ptr_);
        }

        ptr_ = other.ptr_;
        other.ptr_ = nullptr;
        return *this;
    }

    float* get() noexcept {
        return ptr_;
    }

    const float* get() const noexcept {
        return ptr_;
    }

private:
    float* ptr_ = nullptr;
};

class EventPair {
public:
    EventPair() {
        CUDA_CHECK(cudaEventCreate(&start_));
        CUDA_CHECK(cudaEventCreate(&stop_));
    }

    ~EventPair() {
        if (start_ != nullptr) {
            cudaEventDestroy(start_);
        }
        if (stop_ != nullptr) {
            cudaEventDestroy(stop_);
        }
    }

    cudaEvent_t start() const noexcept {
        return start_;
    }

    cudaEvent_t stop() const noexcept {
        return stop_;
    }

private:
    cudaEvent_t start_ = nullptr;
    cudaEvent_t stop_ = nullptr;
};

double gflopsFor(const int n, const float milliseconds) {
    const double operations = 2.0 * static_cast<double>(n) * n * n;
    return operations / (static_cast<double>(milliseconds) * 1.0e6);
}

bool shouldValidate(const int n, const BenchmarkOptions& options) {
    return options.validate && n <= options.maxValidationSize;
}

BenchmarkResult benchmarkKernel(KernelVariant variant,
                                const BenchmarkOptions& options,
                                const Matrix& hostA,
                                const Matrix& hostB,
                                const Matrix& reference,
                                const bool validationPerformed,
                                DeviceBuffer& deviceA,
                                DeviceBuffer& deviceB,
                                DeviceBuffer& deviceC,
                                const int n) {
    const std::size_t bytes = static_cast<std::size_t>(n) * static_cast<std::size_t>(n) * sizeof(float);
    Matrix gpuOutput;
    gpuOutput.resize(static_cast<std::size_t>(n) * static_cast<std::size_t>(n));

    CUDA_CHECK(cudaMemcpy(deviceA.get(), hostA.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(deviceB.get(), hostB.data(), bytes, cudaMemcpyHostToDevice));

    for (int iteration = 0; iteration < options.warmupIterations; ++iteration) {
        launchKernel(variant, deviceA.get(), deviceB.get(), deviceC.get(), n, options.tileSize);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    EventPair events;
    CUDA_CHECK(cudaEventRecord(events.start()));
    for (int iteration = 0; iteration < options.timedIterations; ++iteration) {
        launchKernel(variant, deviceA.get(), deviceB.get(), deviceC.get(), n, options.tileSize);
    }
    CUDA_CHECK(cudaEventRecord(events.stop()));
    CUDA_CHECK(cudaEventSynchronize(events.stop()));

    float elapsedMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsedMs, events.start(), events.stop()));
    const float averageMs = elapsedMs / static_cast<float>(options.timedIterations);

    CUDA_CHECK(cudaMemcpy(gpuOutput.data(), deviceC.get(), bytes, cudaMemcpyDeviceToHost));

    BenchmarkResult result;
    result.kernelName = kernelName(variant);
    result.matrixSize = n;
    result.averageMilliseconds = averageMs;
    result.gflops = gflopsFor(n, averageMs);
    result.validationPerformed = validationPerformed;

    if (validationPerformed) {
        result.maxAbsDiff = maxAbsDiff(gpuOutput, reference);
        result.valid = result.maxAbsDiff <= 1.0e-2f;
    }

    return result;
}

std::string validationSummary(const BenchmarkResult& result) {
    if (!result.validationPerformed) {
        return "skipped";
    }

    std::ostringstream out;
    out << (result.valid ? "ok" : "FAIL") << " (diff=" << std::scientific << result.maxAbsDiff << ")";
    return out.str();
}

} // namespace

std::vector<BenchmarkResult> runBenchmarks(const BenchmarkOptions& options) {
    if (options.sizes.empty()) {
        throw std::runtime_error("Provide at least one matrix size.");
    }

    if (options.tileSize != 16 && options.tileSize != 32) {
        throw std::runtime_error("This project currently supports --tile=16 or --tile=32.");
    }

    if (options.warmupIterations < 0 || options.timedIterations <= 0) {
        throw std::runtime_error("Warmup must be >= 0 and timed iterations must be > 0.");
    }

    std::vector<BenchmarkResult> allResults;

    for (const int n : options.sizes) {
        if (n <= 0) {
            throw std::runtime_error("Matrix sizes must be positive integers.");
        }

        std::cout << "Running N=" << n << " ..." << std::endl;

        Matrix hostA;
        Matrix hostB;
        Matrix reference;
        fillMatrix(hostA, n, 11u);
        fillMatrix(hostB, n, 23u);

        const bool validationPerformed = shouldValidate(n, options);
        if (validationPerformed) {
            std::cout << "  Building CPU reference for validation..." << std::endl;
            cpuMatmulReference(hostA, hostB, reference, n);
        } else {
            std::cout << "  Skipping CPU reference because N exceeds --max-validate-size." << std::endl;
        }

        const std::size_t bytes = static_cast<std::size_t>(n) * static_cast<std::size_t>(n) * sizeof(float);
        DeviceBuffer deviceA(bytes);
        DeviceBuffer deviceB(bytes);
        DeviceBuffer deviceC(bytes);

        std::vector<BenchmarkResult> perSizeResults;
        for (const KernelVariant variant : allKernelVariants()) {
            perSizeResults.push_back(benchmarkKernel(
                variant,
                options,
                hostA,
                hostB,
                reference,
                validationPerformed,
                deviceA,
                deviceB,
                deviceC,
                n));
        }

        const auto naiveIt = std::find_if(perSizeResults.begin(), perSizeResults.end(), [](const BenchmarkResult& result) {
            return result.kernelName == "naive_global";
        });

        const float naiveMs = naiveIt != perSizeResults.end()
            ? naiveIt->averageMilliseconds
            : std::numeric_limits<float>::quiet_NaN();

        for (BenchmarkResult& result : perSizeResults) {
            result.speedupVsNaive = result.averageMilliseconds > 0.0f
                ? static_cast<double>(naiveMs) / result.averageMilliseconds
                : 0.0;
            allResults.push_back(result);
        }
    }

    return allResults;
}

void printResults(const std::vector<BenchmarkResult>& results, std::ostream& out) {
    out << "\n=== Benchmark Results ===\n";
    out << std::left
        << std::setw(8) << "N"
        << std::setw(20) << "Kernel"
        << std::setw(14) << "Avg ms"
        << std::setw(14) << "GFLOPS"
        << std::setw(14) << "Speedup"
        << "Validation\n";
    out << std::string(80, '-') << "\n";

    for (const BenchmarkResult& result : results) {
        out << std::left
            << std::setw(8) << result.matrixSize
            << std::setw(20) << result.kernelName
            << std::setw(14) << std::fixed << std::setprecision(3) << result.averageMilliseconds
            << std::setw(14) << std::fixed << std::setprecision(2) << result.gflops
            << std::setw(14) << std::fixed << std::setprecision(2) << result.speedupVsNaive
            << validationSummary(result)
            << "\n";
    }
}

} // namespace matmul
