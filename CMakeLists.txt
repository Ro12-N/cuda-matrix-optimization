cmake_minimum_required(VERSION 3.24)

project(cuda_matmul_opt LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    message(STATUS "CMAKE_CUDA_ARCHITECTURES not set. Example: -DCMAKE_CUDA_ARCHITECTURES=86")
endif()

option(ENABLE_FAST_MATH "Enable --use_fast_math for CUDA compilation." OFF)

find_package(CUDAToolkit REQUIRED)

add_executable(cuda_matmul_bench
    src/main.cu
    src/benchmark.cu
    src/matmul_host.cpp
    src/matmul_kernels.cu
)

target_include_directories(cuda_matmul_bench PRIVATE include)
target_link_libraries(cuda_matmul_bench PRIVATE CUDA::cudart)

set_target_properties(cuda_matmul_bench PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

target_compile_options(cuda_matmul_bench PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/W4>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wall -Wextra -Wpedantic>
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
)

if(ENABLE_FAST_MATH)
    target_compile_options(cuda_matmul_bench PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>
    )
endif()
