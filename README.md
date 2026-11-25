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
active project stage. The CSR scalar kernel and a minimal correctness smoke
test are implemented; the other kernels, matrix-driven applications, and
benchmark workflow are still being developed. KV-cache benchmarking is a
later stage.

## Project layout

```text
cuda_projects/
├── CMakeLists.txt   # Build configuration and automatic problem discovery
├── harness/         # Problem-independent CUDA utilities and generic kernel registry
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
| `registry_harness` | Generic registration, factory creation, and interface isolation |
| `spmv_correctness` | All registered SpMV kernels on a tiny CSR matrix |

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

### Run the current SpMV smoke test

The test prints all registered SpMV kernel names at startup, then runs each
kernel against a tiny CSR matrix:

```bash
./build/bin/test_correctness
```

Or run it through CTest:

```bash
ctest --test-dir build --output-on-failure -R '^spmv_correctness$'
```

### Planned SpMV commands

The matrix-driven correctness, statistics, benchmark, and CG applications are
not available yet. Their planned commands are:

```bash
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

For a kernel using the current SpMV interface:

1. Add a `.cu` file under `spmv/src/kernels/`.
2. Implement a default-constructible class derived from
   `spmv::SpmvKernel<float>`.
3. Implement `multiply()` and register the class in that file:
   ```cpp
   REGISTER_KERNEL_NAMED(
       spmv::SpmvKernel<float>,
       "kernel_name",
       spmv::YourKernel);
   ```
4. Build and run `test_correctness`. Its kernel-source glob automatically
   detects the new file, and the correctness runner checks every registered
   kernel on the tiny CSR test matrix.

No edits to the registry, SpMV CMake file, or correctness app are needed for
another kernel that follows this interface. The smoke test is not a substitute
for matrix-wide tests or cuSPARSE comparisons; those will be added to the full
correctness suite.

Problem-specific behavior belongs in that problem's directory. Keep reusable
timing, device-memory, error-checking, device-information, and warp utilities
in `harness/`.

Kernel registration uses static initialization. SpMV kernel sources are
collected into the `spmv_kernels` CMake object library and linked into each
consumer executable, so their registration initializers are included. Avoid
moving these sources into an ordinary static library unless its objects are
explicitly force-linked. The current smoke test verifies the registration and
correctness of the implemented CSR scalar kernel; the other kernel
registrations will be verified as they are added.
