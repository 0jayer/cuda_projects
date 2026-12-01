# CUDA error checks

This folder contains the shared error-reporting layer for CUDA runtime,
cuSPARSE, and cuBLAS calls. It is header-only, lives in namespace `harness`
(except for its macros), and is included from the repository root:

```cpp
#include <harness/check/check.cuh>
```

## File and responsibility

### `check.cuh`

Provides one consistent way to turn failed library calls into exceptions with
the library name, status, description, original expression, file, and line.
The header owns the common error type and formatting logic, with one typed
`check()` overload per currently supported library.

`harness::CudaError` derives from `std::runtime_error` and exposes:

- `what()`: the formatted diagnostic.
- `out_of_memory()`: whether the returned status was classified as an
  allocation failure.

`harness::detail::throw_error()` constructs and throws `CudaError`. The
`detail::check()` overloads classify these statuses as out-of-memory:

- CUDA Runtime: `cudaErrorMemoryAllocation`.
- cuSPARSE: `CUSPARSE_STATUS_ALLOC_FAILED`.
- cuBLAS: `CUBLAS_STATUS_ALLOC_FAILED`.

All other non-success statuses throw the same exception with
`out_of_memory() == false`. A successful status returns normally.

## Macros

Each macro accepts one expression, evaluates it once, and forwards its result
to the overload matching the returned status type. The expression text and
call-site file and line are captured for the diagnostic.

| Macro | Expected expression result | Behavior |
|---|---|---|
| `CUDA_CHECK(expr)` | `cudaError_t` | Checks a CUDA Runtime call. |
| `CUSPARSE_CHECK(expr)` | `cusparseStatus_t` | Checks a cuSPARSE call. |
| `CUBLAS_CHECK(expr)` | `cublasStatus_t` | Checks a cuBLAS call. |
| `CUDA_CHECK_LAST()` | n/a | Checks the most recent CUDA launch error with `cudaGetLastError()`. |

The macros use a `do { ... } while (0)` wrapper, so they are safe in
single-statement control-flow positions:

```cpp
CUDA_CHECK(cudaSetDevice(0));

try {
    CUSPARSE_CHECK(cusparseCreate(&handle));
} catch (const harness::CudaError& error) {
    if (error.out_of_memory()) {
        // Handle an allocation failure.
    }
    throw;
}

kernel<<<grid, block>>>(args...);
CUDA_CHECK_LAST();
```

`CUDA_CHECK_LAST()` checks launch configuration and other errors reported by
`cudaGetLastError()`. By default it does not wait for the kernel to finish, so
execution errors may be reported by a later synchronizing CUDA call. Defining
`HARNESS_DEBUG_SYNC` changes it to call `cudaDeviceSynchronize()` after the
launch-error check. This helps attribute asynchronous execution errors to the
launch that caused them, but adds synchronization and should not be enabled
when measuring normal asynchronous performance.

## SRP and OCP

The header has one responsibility: normalize failures from the project's
supported CUDA libraries into a common diagnostic and exception type. The
three status overloads are adapters for that responsibility, rather than
unrelated features, so the current organization does not split or mix
independent concerns.

The common formatter is separate from those overloads. If another library
needs error checking, add a library-specific adapter header that includes this
header and supplies a compatible `harness::detail::check()` overload and its
own named macro. Include that adapter before using the macro. This keeps new
library integration out of the existing checker and allows adding support
without changing `check.cuh`. Do not put domain- or kernel-specific behavior
here.

## Test coverage

`tests/check/test_check.cu` is built as `test_check`; CTest registers it as
`check_harness` from `tests/CMakeLists.txt`. It covers:

- successful CUDA allocation/free and cuSPARSE/cuBLAS handle lifecycle calls;
- allocation failure classification and non-allocation error classification;
- diagnostic library name, expression, and source-file content;
- single evaluation and use in an unbraced `if`/`else`;
- valid and invalid kernel launch checking through `CUDA_CHECK_LAST()`.

The test intentionally exercises real CUDA calls and kernel launches, so it
requires a configured CUDA Toolkit and a usable NVIDIA GPU.

Run just this test with:

```sh
cmake -S . -B build
cmake --build build --target test_check -j2
ctest --test-dir build -R '^check_harness$' --output-on-failure
```

## Scope and caveats

- The built-in overloads cover CUDA Runtime, cuSPARSE, and cuBLAS only.
- The macros throw; they do not log, recover, or terminate the process.
- The allocation-failure flag reflects the specific status codes checked
  above; other library statuses are not inferred to be out-of-memory.
- `CUDA_CHECK_LAST()` is a launch-error check, not a general synchronization
  or completion check unless `HARNESS_DEBUG_SYNC` is enabled.
