#include "Benchmark.h"

#include <exception>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<int> parseCsvIntegers(const std::string& text) {
    std::vector<int> values;
    std::stringstream stream(text);
    std::string item;

    while (std::getline(stream, item, ',')) {
        if (item.empty()) {
            continue;
        }
        values.push_back(std::stoi(item));
    }

    return values;
}

int parsePositiveInt(const std::string& text, const std::string& flag) {
    const int value = std::stoi(text);
    if (value <= 0) {
        throw std::runtime_error(flag + " must be a positive integer.");
    }
    return value;
}

int parseNonNegativeInt(const std::string& text, const std::string& flag) {
    const int value = std::stoi(text);
    if (value < 0) {
        throw std::runtime_error(flag + " must be a non-negative integer.");
    }
    return value;
}

void printUsage(const char* programName) {
    std::cout
        << "Usage: " << programName << " [options]\n"
        << "Options:\n"
        << "  --sizes=512,1024,2048      Matrix sizes to benchmark\n"
        << "  --iters=10                 Timed iterations per kernel\n"
        << "  --warmup=3                 Warmup iterations per kernel\n"
        << "  --tile=16                  Tile size for tiled kernels (16 or 32)\n"
        << "  --no-validate              Skip CPU reference validation\n"
        << "  --max-validate-size=1024   Skip CPU validation above this size\n"
        << "  --help                     Show this message\n\n"
        << "Example:\n"
        << "  " << programName << " --sizes=512,1024 --iters=20 --tile=16\n";
}

} // namespace

int main(const int argc, char* argv[]) {
    matmul::BenchmarkOptions options;

    try {
        for (int index = 1; index < argc; ++index) {
            const std::string arg = argv[index];

            if (arg == "--help") {
                printUsage(argv[0]);
                return 0;
            }

            if (arg == "--no-validate") {
                options.validate = false;
                continue;
            }

            if (arg.rfind("--sizes=", 0) == 0) {
                options.sizes = parseCsvIntegers(arg.substr(8));
                continue;
            }

            if (arg.rfind("--iters=", 0) == 0) {
                options.timedIterations = parsePositiveInt(arg.substr(8), "--iters");
                continue;
            }

            if (arg.rfind("--warmup=", 0) == 0) {
                options.warmupIterations = parseNonNegativeInt(arg.substr(9), "--warmup");
                continue;
            }

            if (arg.rfind("--tile=", 0) == 0) {
                options.tileSize = parsePositiveInt(arg.substr(7), "--tile");
                continue;
            }

            if (arg.rfind("--max-validate-size=", 0) == 0) {
                options.maxValidationSize = parsePositiveInt(arg.substr(20), "--max-validate-size");
                continue;
            }

            throw std::runtime_error("Unknown option: " + arg);
        }

        const std::vector<matmul::BenchmarkResult> results = matmul::runBenchmarks(options);
        matmul::printResults(results, std::cout);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << "\n";
        std::cerr << "Run with --help for usage.\n";
        return 1;
    }
}
