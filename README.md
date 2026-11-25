# CUDA Kernel Benchmarking Framework

A CUDA/C++ framework for implementing, testing, and benchmarking GPU kernels.
The project is planned in three stages:

1. **SpMV:** compare sparse matrix formats and kernels against cuSPARSE. This
   stage will also shape the shared framework.
2. **KV-cache:** reuse the harness to benchmark sparse and uniform KV-cache
   workloads and layouts.
3. **Refine:** simplify kernel creation and benchmarking based on experience
   from the first two stages.

The goal is for a new kernel or problem to plug into shared correctness checks,
timing, CSV output, and plotting.

## Current status

The shared CUDA harness and its registered tests are available. SpMV is the
active project stage; its kernels, applications, and benchmark workflow are
still being developed. KV-cache benchmarking is a later stage.

## Project layout

```text
cuda_projects/
├── CMakeLists.txt   # Build configuration and automatic problem discovery
├── harness/         # Problem-independent CUDA utilities
├── spmv/            # SpMV project (currently under development)
├── tests/           # Tests registered with CTest
└── matrices/        # SuiteSparse Matrix Market inputs; ignored by Git
```

The top-level CMake configuration automatically adds any top-level directory
that contains a `CMakeLists.txt`. To add a problem, create its directory and
`CMakeLists.txt`, then rerun CMake configuration; the top-level file does not
need to be edited.

## Requirements

- CMake 3.24 or newer
- CUDA Toolkit with `nvcc`, CUDA Runtime, cuSPARSE, and cuBLAS
- A CUDA-capable NVIDIA GPU and compatible driver
- A C++17-capable host compiler

Nsight Compute (`ncu`) is optional and is only needed for profiling. Python and
the plotting packages are only needed once the plotting scripts are available.

The default target architecture is `120` (SM 12.0). The selected CUDA Toolkit
must support the target architecture. The project currently uses CUDA C++17
and C++17.

## Configure and build

From the project root:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

To target a different GPU, specify its CUDA architecture during configuration.
For example, `89` targets compute capability 8.9:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89
```

Executables are placed in `build/bin/`.

## Run the available tests

Build and run all tests registered with CTest:

```bash
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Currently registered tests:

| Test | Coverage |
|---|---|
| `check_harness` | CUDA, cuSPARSE, and cuBLAS error-checking helpers |
| `device_buffer_harness` | Device buffer allocation, transfers, zeroing, and move ownership |
| `warp_harness` | Warp IDs, masks, shuffles, and reductions |

Run one test by name, for example:

```bash
ctest --test-dir build --output-on-failure -R '^warp_harness$'
```

## SpMV plan

The SpMV stage will compare these implementations with cuSPARSE:

1. CSR scalar — one thread per row
2. CSR vector — one warp per row
3. ELL
4. SELL-C-σ
5. Merge-based CSR

CSR will be the canonical input format. Each format will be prepared from CSR
before timing; conversion and setup will not be included in kernel timings.
Correctness will be checked against cuSPARSE using a documented floating-point
tolerance.

The benchmark results are intended to include:

- Kernel time and GFLOP/s, using `2 × nnz` floating-point operations per SpMV
- Effective bandwidth, with the byte-counting method documented per format
- Warp efficiency, with useful work and participating lanes defined for each
  implementation
- Matrix name and relevant format parameters

The CG comparison will use symmetric positive-definite matrices. A companion
`*_b.mtx` file alone does not establish that its matrix is suitable for CG.
Synthetic SPD matrices with a known solution are useful for validating the
solver; imported matrices should only be used when their suitability is
established.

### Planned SpMV commands

These are examples for when the corresponding applications have been added;
they are not runnable targets yet. CMake places the eventual executables in
`build/bin/`:

```bash
./build/bin/test_correctness matrices/<name>.mtx
./build/bin/matrix_stats matrices/<name>.mtx
./build/bin/bench_spmv matrices/<name>.mtx
./build/bin/run_cg matrices/<spd-matrix-name>.mtx
```

## Matrices and results

Download SuiteSparse Matrix Market files into `matrices/`. Choose a mix of
matrices with relatively even row lengths and matrices with highly uneven row
lengths. Inspect each matrix's header and symmetry properties; do not assume
every matrix is square, symmetric, or suitable for CG.

The `matrices/` directory is ignored by Git, so downloaded matrix files are
local inputs and are not committed with the source.

Benchmark outputs are intended to go under `results/`, with raw measurements
kept separate from derived plots and profiler reports. The results directory
and result-generation scripts are not available yet.

## Adding a kernel or problem

The intended workflow for a new kernel is:

1. Implement the kernel and any format-specific preparation.
2. Connect it to the problem's kernel registry and correctness runner.
3. Check its output against the appropriate reference.
4. Benchmark it using the shared harness.
5. Include its name, parameters, and measurements in the results output.

Problem-specific behavior belongs in that problem's directory. Keep reusable
timing, device-memory, error-checking, device-information, and warp utilities
in `harness/`.
