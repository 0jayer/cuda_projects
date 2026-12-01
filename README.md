# CUDA Kernel Harness and Projects

This repository contains a reusable, domain-agnostic CUDA harness and problem
projects that use it. The active project is Phase 1: sparse matrix-vector
multiplication (SpMV). The harness is intended to support SpMV now and other
GPU workloads, such as a future KV-cache project, without adding domain logic
to shared utilities.

## Status: harness foundation vs. Phase 1

The planned generic harness components for the Phase 1 workflow are
implemented: device ownership/transfers, error checks, comparison, timing,
statistics, benchmark orchestration, CSV serialization, a measured copy
bandwidth baseline, opt-in L2 eviction, NVTX ranges, device information,
registry utilities, and warp helpers.

**This does not mean the full SpMV Phase 1 project is complete.** The current
SpMV implementation contains only the CSR scalar kernel and a small
correctness smoke test. The remaining project work includes:

| Phase 1 deliverable | Current status |
|---|---|
| About ten SuiteSparse matrices with varied row lengths | Not yet integrated |
| CSR scalar kernel | Implemented |
| CSR vector, ELL, SELL-C-σ, and merge-based CSR kernels | Not yet implemented |
| Full correctness checks against cuSPARSE | Not yet implemented |
| Matrix-driven benchmark and results table | Not yet implemented |
| SpMV-specific effective-bandwidth and warp-efficiency reporting | Not yet implemented |
| Conjugate-gradient integration and evaluation | Not yet implemented |

The harness provides reusable pieces for these tasks; matrix parsing,
format-specific traffic models, SpMV metrics, and solver logic belong under
`spmv/`.

## Repository layout

This tree lists current source files; generated build output and local
SuiteSparse files are omitted.

```text
cuda_projects/
├── CMakeLists.txt
├── README.md
├── harness/
│   ├── CMakeLists.txt
│   ├── check/
│   │   ├── check.cuh
│   │   └── check_readme.md
│   ├── device_info/
│   │   ├── device_info.cuh
│   │   ├── device_info_print.hpp
│   │   └── device_info_readme.md
│   ├── timer/
│   │   ├── gpu_timer.cuh
│   │   └── timer_readme.md
│   ├── buffer/
│   │   ├── device_allocator.cuh
│   │   ├── device_buffer.cuh
│   │   ├── device_transfer.cuh
│   │   └── buffer_readme.md
│   ├── compare/
│   │   ├── compare.hpp
│   │   ├── compare_traits.hpp
│   │   └── compare_cuda_types.cuh
│   ├── benchmark/
│   │   ├── bench_runner.cuh
│   │   └── stats.hpp
│   ├── bandwidth/
│   │   ├── peak_bandwidth.cuh
│   │   └── bandwidth_readme.md
│   ├── cache/
│   │   ├── l2_flush.cuh
│   │   └── cache_readme.md
│   ├── profiling/
│   │   ├── nvtx_range.cuh
│   │   └── profiling_readme.md
│   ├── output/
│   │   └── csv_writer.hpp
│   ├── registry/
│   │   ├── registry.hpp
│   │   ├── registry_errors.hpp
│   │   ├── registry_listing.hpp
│   │   └── registry_readme.md
│   └── warp/
│       ├── warp_config.cuh
│       ├── warp_index.cuh
│       ├── warp_ops.cuh
│       ├── warp_reduce.cuh
│       └── warp_readme.md
├── tests/
│   ├── CMakeLists.txt
│   ├── check/test_check.cu
│   ├── compare/test_compare.cu
│   ├── benchmark/test_stats.cpp
│   ├── benchmark/test_bench_runner.cu
│   ├── bandwidth/test_peak_bandwidth.cu
│   ├── cache/test_l2_flush.cu
│   ├── output/test_csv_writer.cpp
│   ├── profiling/test_nvtx_range.cpp
│   ├── device_buffer/
│   ├── device_info/
│   ├── registry/
│   ├── timer/
│   └── warp/
├── spmv/
│   ├── CMakeLists.txt
│   ├── include/spmv/kernel.hpp
│   ├── src/kernels/csr_scalar.cu
│   └── apps/test_correctness.cu
└── matrices/                       # Local inputs; ignored by Git
```

The root CMake project creates the header-only `harness` INTERFACE target.
Consumers link that target and include headers with repository-root paths,
for example `<harness/buffer/device_buffer.cuh>`. Top-level problem directories
with their own `CMakeLists.txt` are discovered by the root project.

## Requirements and build

- CMake 3.24 or newer
- C++17 host compiler
- CUDA Toolkit with `nvcc`, CUDA Runtime, cuSPARSE, and cuBLAS
- NVIDIA GPU and compatible driver for GPU tests and benchmarks

The default CUDA architecture is `120` (SM 12.0), which requires a Toolkit
that supports it (CUDA 12.8 or newer). Select a different architecture when
configuring if needed.

Configure, build, and run all registered tests:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build --output-on-failure
```

For example, target SM 8.9 instead:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89
```

Executables are placed in `build/bin/`. List the configured tests with
`ctest --test-dir build -N`, or run one by name:

```sh
ctest --test-dir build --output-on-failure -R '^compare_harness$'
```

### Registered tests

| CTest name(s) | Test source |
|---|---|
| `check_harness` | `tests/check/test_check.cu` |
| `compare_harness` | `tests/compare/test_compare.cu` |
| `stats_harness`, `bench_runner_harness` | `tests/benchmark/` |
| `peak_bandwidth_harness` | `tests/bandwidth/test_peak_bandwidth.cu` |
| `l2_flush_harness` | `tests/cache/test_l2_flush.cu` |
| `csv_writer_harness` | `tests/output/test_csv_writer.cpp` |
| `nvtx_range_harness` | `tests/profiling/test_nvtx_range.cpp` |
| `device_allocator_harness`, `device_buffer_harness`, `device_transfer_harness` | `tests/device_buffer/` |
| `device_info_harness` | `tests/device_info/test_device_info.cu` |
| `gpu_timer_harness` | `tests/timer/test_gpu_timer.cu` |
| `registry_harness`, `registry_errors_harness`, `registry_listing_harness` | `tests/registry/` |
| `warp_config_harness`, `warp_index_harness`, `warp_ops_harness`, `warp_reduce_harness` | `tests/warp/` |
| `spmv_correctness` | `spmv/apps/test_correctness.cu` |

Most tests that allocate device memory or launch kernels need a compatible GPU.
The host-only statistics, CSV, comparison, and NVTX smoke tests do not.

## Harness modules and typical use

All harness headers are under `harness/` and are intended to remain independent
of SpMV, KV-cache, and other problem domains.

| Module | Main API and responsibility |
|---|---|
| `check/` | `CUDA_CHECK`, `CUDA_CHECK_LAST`, and library error reporting. `HARNESS_DEBUG_SYNC` enables extra synchronization for debugging; leave it disabled for performance runs. |
| `buffer/` | `DeviceBuffer<T>` owns device allocation; `upload` and `download` provide host/device transfers. |
| `device_info/` | `query_device()` returns device facts; `print_device_info()` formats them. |
| `timer/` | `GpuTimer` measures CUDA work ordered between events on the same stream. |
| `compare/` | `compare_ranges()` compares host-accessible ranges using absolute and relative tolerances and reports error metrics. Copy device results to host before comparing. Include `compare_cuda_types.cuh` for supported CUDA low-precision types. |
| `benchmark/` | `run_benchmark()` orchestrates preparation, warmups, timed repetitions, samples, and statistics. `summarize_statistics()` supports mean, min/max, median, p95, and sample variance. |
| `bandwidth/` | `measure_streaming_copy_bandwidth()` measures an SM-issued copy-kernel baseline in GiB/s; it is not a hardware-specification peak. |
| `cache/` | `L2FlushHook` is an opt-in, best-effort cache-eviction callback. No hook means no eviction. |
| `profiling/` | `NvtxRange` marks a host thread range for Nsight; it does not calculate warp efficiency. |
| `output/` | `write_csv_row()` serializes caller-provided fields and handles CSV quoting. The harness does not choose application columns. |
| `registry/` | `Registry<Interface>` provides a generic factory registry; `ordered_names()` returns deterministic names for listing. |
| `warp/` | Reusable warp configuration, indexing, operations, and reductions. |

### Correctness comparison

`compare_ranges()` is host-side and domain-agnostic. Select tolerances for the
precision and operation being tested; do not assume one tolerance fits every
kernel.

```cpp
#include <vector>

#include <harness/buffer/device_transfer.cuh>
#include <harness/compare/compare.hpp>

std::vector<float> actual;
harness::download(device_y, actual);
const harness::ComparisonResult check = harness::compare_ranges(
    actual.data(),
    reference.data(),
    actual.size(),
    harness::CompareOptions{1e-5, 1e-5});
if (!check.passed) {
    // Report check.mismatch_count, check.first_mismatch,
    // check.max_absolute_error, and check.relative_l2_error.
}
```

### Benchmarking a kernel

Do setup or format conversion before timing, then submit measured work to the
stream supplied to the callback:

```cpp
#include <harness/benchmark/bench_runner.cuh>

const harness::BenchmarkOptions options{5, 30, stream};
const harness::BenchmarkResult result = harness::run_benchmark(
    [&](cudaStream_t work_stream) {
        // One-time initialization or conversion, before warmups.
    },
    [&](cudaStream_t work_stream) {
        kernel.multiply(
            rows,
            row_offsets,
            column_indices,
            values,
            x,
            y,
            work_stream);
    },
    options);

const double median_ms = result.timing.median;
```

The `prepare` callback runs once before warmups. The `run` callback runs for
warmups and timed repetitions. Timed work must use the supplied stream; work
on other streams must be synchronized explicitly. The result contains raw
`samples_ms` and a `StatisticsSummary`. Percentiles use the nearest-rank
convention; median averages the middle pair for even sample counts; sample
variance is undefined for one sample.

Warm-cache behavior is the default. To request cold-cache-style samples, pass
an `L2FlushHook` as the optional `before_sample` callback:

```cpp
harness::L2FlushHook evict_l2;
const harness::BenchmarkResult result = harness::run_benchmark(
    prepare, run, options, evict_l2);
```

The hook is queued before the timed start event on the same stream. Its
scratch area is twice the current device's L2 size by default, or can be set
explicitly. This encourages replacement but does not guarantee invalidation;
do not use one hook instance concurrently from multiple streams.

### Measuring a bandwidth baseline and writing output

The streaming-copy result includes logical bytes read and written per
iteration, raw GiB/s samples, and their summary:

```cpp
const harness::StreamingCopyBandwidthResult baseline =
    harness::measure_streaming_copy_bandwidth();
const double measured_baseline_gib_per_second =
    baseline.bandwidth_gib_per_second.median;
```

GiB/s uses `1,073,741,824` bytes per GiB. This measured baseline is not a
hardware-specification peak. Its byte counts describe the copy kernel's
logical payload; physical DRAM traffic can differ due to cache and memory
system behavior.

For application results, supply the CSV columns and rows yourself:

```cpp
#include <fstream>
#include <string>
#include <vector>

#include <harness/output/csv_writer.hpp>

std::ofstream csv("results.csv");
harness::write_csv_row(csv, std::vector<std::string>{
    "matrix", "kernel", "time_ms", "effective_gib_per_second"});

harness::write_csv_field(csv, matrix_name);
csv.put(',');
harness::write_csv_field(csv, kernel_name);
csv.put(',');
harness::write_csv_field(csv, median_ms);
csv.put(',');
harness::write_csv_field(csv, effective_gib_per_second);
csv.put('\n');
```

Serialize each result row with `write_csv_row()` as well. This keeps matrix,
kernel, and other problem-specific fields out of the generic harness.

## Adding a kernel and connecting it to tests

For a new SpMV kernel:

1. Add a new `.cu` file under `spmv/src/kernels/`. The directory is discovered
   by the source glob in `spmv/CMakeLists.txt`; reconfigure CMake after adding
   a file.
2. Implement a default-constructible class derived from
   `spmv::SpmvKernel<float>` and implement its `multiply()` method. The method
   receives CSR arrays and the CUDA stream to use.
3. Register a factory in the new source file. For example:

   ```cpp
   #include <memory>

   #include <harness/registry/registry.hpp>
   #include <spmv/kernel.hpp>

   [[maybe_unused]] const bool registered =
       harness::Registry<spmv::SpmvKernel<float>>::instance().register_factory(
           "my_kernel",
           []() -> std::unique_ptr<spmv::SpmvKernel<float>> {
               return std::make_unique<spmv::MyKernel>();
           });
   ```

4. Reconfigure, build, and run the existing smoke test:

   ```sh
   cmake -S . -B build
   cmake --build build --target test_correctness -j2
   ./build/bin/test_correctness
   ```

The smoke test discovers registered kernels and checks them against a tiny
hand-computed CSR result. It is not a substitute for matrix-wide correctness
tests or comparison against cuSPARSE. Add those problem-specific tests and
benchmark applications under `spmv/`; link them to `harness` and add their
targets to `spmv/CMakeLists.txt`.

For a new **harness** component, add a focused header under `harness/<module>/`
and a focused test under `tests/<module>/`; register the test in
`tests/CMakeLists.txt`. Keep domain-specific data formats, metrics, and
workflows in the problem directory rather than changing generic harness code.

## SpMV metrics and remaining Phase 1 work

The benchmark application should define and report SpMV metrics separately
from the generic harness:

- If one multiply-add counts as two floating-point operations, use
  `GFLOP/s = (2 * nnz) / (elapsed_seconds * 1e9)`.
- Define each format's logical bytes moved explicitly before computing
  effective bandwidth. Include format padding and state assumptions about
  repeated/gathered vector accesses; do not reuse the copy baseline's byte
  count as an SpMV traffic model.
- Define warp efficiency per kernel (useful lanes divided by the chosen
  participating-lane denominator) and state how tail lanes, empty rows, and
  padding are treated. NVTX marks ranges for profiler tools but does not
  calculate this metric.
- Use cuSPARSE as the correctness reference and report the tolerance used.
  Keep format conversion and other setup outside the timed region unless the
  experiment explicitly measures them.

The five planned SpMV implementations are CSR scalar, CSR vector, ELL,
SELL-C-σ, and merge-based CSR. Select matrices with both relatively uniform
and highly uneven row lengths. For conjugate gradient, use matrices known to
be symmetric positive definite; a similarly named companion file alone does
not prove suitability.

Local SuiteSparse inputs belong in `matrices/`, which is ignored by Git.
Matrix selection/parsing, SpMV format conversion, cuSPARSE reference execution,
format-specific byte models, warp-efficiency collection, benchmark result
tables, and conjugate-gradient integration remain application work in `spmv/`.
