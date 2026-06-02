cmake_minimum_required(VERSION 3.10)
project(BitMamba2 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Optimization flags
# Target ISA selection. Default 'native' adapts to the build machine and picks up
# AVX-VNNI automatically on capable CPUs (Alder Lake+, Zen4+) — the kernel then
# compiles a VPDPBUSD dot-product path. Use an explicit value to build a portable
# binary or to force a feature level for a specific deployment CPU:
#   native   : -march=native  (build == run machine; best local perf)
#   avx2     : x86-64-v3 baseline (AVX2+FMA+BMI2) — portable, no VNNI
#   avxvnni  : x86-64-v3 + AVX-VNNI (VPDPBUSD)
#   avx512   : x86-64-v3 + AVX-512 VNNI
set(BITMAMBA_ISA "native" CACHE STRING "Target ISA: native | avx2 | avxvnni | avx512")

if(BITMAMBA_ISA STREQUAL "native")
    set(BITMAMBA_ISA_FLAGS "-march=native")
elseif(BITMAMBA_ISA STREQUAL "avx2")
    set(BITMAMBA_ISA_FLAGS "-march=x86-64-v3 -mtune=native")
elseif(BITMAMBA_ISA STREQUAL "avxvnni")
    set(BITMAMBA_ISA_FLAGS "-march=x86-64-v3 -mavxvnni -mtune=native")
elseif(BITMAMBA_ISA STREQUAL "avx512")
    set(BITMAMBA_ISA_FLAGS "-march=x86-64-v3 -mavx512f -mavx512bw -mavx512vl -mavx512vnni -mtune=native")
else()
    message(FATAL_ERROR "Unknown BITMAMBA_ISA='${BITMAMBA_ISA}' (native|avx2|avxvnni|avx512)")
endif()
message(STATUS "BitMamba ISA: ${BITMAMBA_ISA} (${BITMAMBA_ISA_FLAGS})")

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 ${BITMAMBA_ISA_FLAGS} -fopenmp")

# Include directories
include_directories(include)
include_directories(src) # For tokenizer.h

# Core library
add_library(bitmamba_lib
    src/basic_utils.cpp
    src/quantization.cpp
    src/kernels.cpp
    src/lora.cpp
    src/block.cpp
    src/model.cpp
)

# CLI Executable
add_executable(bitmamba
    examples/main.cpp
)

target_link_libraries(bitmamba bitmamba_lib)
