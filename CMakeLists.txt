cmake_minimum_required(VERSION 3.22)

project(ProvSim DESCRIPTION "Provenance-aware GPU performance simulator" LANGUAGES CXX)

# The simulator uses portable ISO C++17. Extensions stay off so all build lanes
# compile the same language.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")
include(warnings)
include(layer-library)
include(toolchain-identity)
include(cuda-guard)
include(host-optimization)

set(NVARCHSIM_CUDA_MODE "AUTO" CACHE STRING
    "CUDA configuration mode: AUTO detects nvcc, ON requires it, OFF omits CUDA targets")
set_property(CACHE NVARCHSIM_CUDA_MODE PROPERTY STRINGS AUTO ON OFF)
option(NVARCHSIM_ENABLE_SM120_COMPAT
       "Build the sm_120 CUDA/NVBit runtime compatibility test" OFF)

nvarchsim_configure_host_optimization()
nvarchsim_write_toolchain_identity()
nvarchsim_configure_cuda_guard()

if(NVARCHSIM_ENABLE_SM120_COMPAT AND NOT NVARCHSIM_CUDA_AVAILABLE)
  message(FATAL_ERROR
          "NVARCHSIM_ENABLE_SM120_COMPAT requires NVARCHSIM_CUDA_MODE=ON and a CUDA toolkit")
endif()

find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter)

enable_testing()

add_subdirectory(include)
add_subdirectory(src)
add_subdirectory(tools)
add_subdirectory(tests)

# The only conditional add_subdirectory in this file, and the reason the guard
# exists: a development host with no NVIDIA toolkit omits these two and
# configures, rather than failing on a language it cannot enable.
if(NVARCHSIM_CUDA_AVAILABLE)
  add_subdirectory(tracer)
  add_subdirectory(microbench)
endif()
