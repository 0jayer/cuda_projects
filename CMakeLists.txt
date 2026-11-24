cmake_minimum_required(VERSION 3.24)

# ---------------------------------------------------------------------------
# GPU architecture. Must be set BEFORE project() so compiler detection and
# every target agree on it.
#   120 = Blackwell consumer (RTX 5060 Ti). Needs CUDA 12.8+ (you have 13.1).
# Override on the command line if you ever change GPU:
#   cmake -B build -DCMAKE_CUDA_ARCHITECTURES=89
# ---------------------------------------------------------------------------
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "CUDA architectures to build for")
endif()

project(cuda_projects LANGUAGES CXX CUDA)

# ---------------------------------------------------------------------------
# Language standards
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# ---------------------------------------------------------------------------
# Build type: Release unless told otherwise (-O3 for host and device code).
# ---------------------------------------------------------------------------
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# -lineinfo lets Nsight Compute map metrics back to source lines.
# It does not change the generated code or its speed.
# We deliberately do NOT use -use_fast_math: it changes floating-point
# results and would muddy the correctness check against cuSPARSE.
add_compile_options(
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
  $<$<COMPILE_LANGUAGE:CXX>:-Wall>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall>
)

# Put all executables in build/bin so scripts can find them in one place.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# ---------------------------------------------------------------------------
# CUDA libraries (ship with the toolkit)
# ---------------------------------------------------------------------------
find_package(CUDAToolkit REQUIRED)

# ---------------------------------------------------------------------------
# harness: generic, header-only code shared by every problem folder
# (timer, error-check macros, registry, bench runner, comparison).
# A problem links it with:  target_link_libraries(<target> PRIVATE harness)
# and then includes headers as:  #include <harness/common.cuh>
# ---------------------------------------------------------------------------
add_library(harness INTERFACE)
target_include_directories(harness INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(harness INTERFACE
  CUDA::cudart
  CUDA::cusparse
  CUDA::cublas
)

# ---------------------------------------------------------------------------
# Problem folders (spmv/, later kvcache/, ...)
# Any top-level folder that contains its own CMakeLists.txt is picked up
# automatically, so adding a new problem never requires editing this file.
# Re-run cmake after adding a folder.
# ---------------------------------------------------------------------------
file(GLOB problem_cmakes CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/*/CMakeLists.txt")
list(FILTER problem_cmakes EXCLUDE REGEX "/(build[^/]*|\\.git)/")

foreach(problem_cmake IN LISTS problem_cmakes)
  get_filename_component(problem_dir "${problem_cmake}" DIRECTORY)
  get_filename_component(problem_name "${problem_dir}" NAME)
  message(STATUS "Adding problem: ${problem_name}")
  add_subdirectory(${problem_dir} ${problem_name})
endforeach()

enable_testing()

message(STATUS "CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")