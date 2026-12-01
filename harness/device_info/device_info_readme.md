# Device information

This folder provides a CUDA-runtime-based snapshot of GPU properties and a
separate text formatter. The code is header-only and lives in namespace
`harness`; include it with repository-rooted paths:

```cpp
#include <harness/device_info/device_info.cuh>
#include <harness/device_info/device_info_print.hpp>
```

## Files and responsibilities

### `device_info.cuh`

Defines the `harness::DeviceInfo` value type and query/calculation functions.

| Field | Meaning |
|---|---|
| `device` | CUDA device ordinal queried. |
| `name` | Device name from `cudaGetDeviceProperties`. |
| `cc_major`, `cc_minor` | Compute-capability major and minor versions. |
| `sm_count` | Multiprocessor count. |
| `total_memory_bytes` | Total global memory reported by device properties. |
| `free_memory_bytes` | Free memory at query time; this snapshot can change as allocations are made or released. |
| `l2_cache_bytes` | L2 cache size. |
| `memory_bus_width_bits` | Global-memory bus width in bits. |
| `memory_clock_khz` | Memory clock rate in kHz, or `0` if the optional runtime attribute is unavailable. |

`harness::DeviceInfo query_device(int device = 0)`:

- Input: CUDA device ordinal; defaults to device `0`.
- Output: a populated `DeviceInfo`.
- Side effect: calls `cudaSetDevice(device)`, leaving that device current.
- Errors: failures selecting the device, querying required properties or
  attributes, or obtaining memory information propagate as
  `harness::CudaError` through `CUDA_CHECK`.
- Optional attribute: memory-clock lookup may be unavailable. In that case it
  clears the runtime error state and records `0` instead of throwing.

`harness::theoretical_peak_gbs(const DeviceInfo&)` estimates decimal GB/s as
twice the memory clock (double data rate) times bus width in bytes. It is an
informational estimate, not a measured bandwidth result. For GDDR7 it can
differ from real or vendor-rated bandwidth; use a measured streaming-copy
result when calculating a fraction of peak.

### `device_info_print.hpp`

Defines `harness::print_device_info(const DeviceInfo&, FILE* out = stdout)`.
It prints the device ordinal, name, compute capability, SM count, total/free
memory in GiB, L2 size in MiB, and bus width. It prints the theoretical peak
line only when `memory_clock_khz > 0`.

- Input: a `DeviceInfo` value and an optional C `FILE*` output stream.
- Output: formatted text; it returns no value.
- A null output stream is a no-op.

Formatting is separate from querying and the data type, so callers can use
`DeviceInfo` without depending on this text representation.

## SRP and OCP

The current split follows SRP: `device_info.cuh` owns the data snapshot and
CUDA-runtime queries, while `device_info_print.hpp` owns presentation. The
theoretical-bandwidth helper derives a value from the snapshot; it does not
perform a separate hardware query or introduce an unrelated responsibility.
No architectural refactor is needed for the current scope.

The base `DeviceInfo` fields are a public, intentionally small snapshot. If a
future feature needs a separate metric or a different information source, add
a helper or a composed extension type in a new header rather than turning the
existing type into a domain-specific analytics container. Adding a new core
field to `DeviceInfo` is a deliberate public data-contract change, so the
query and formatter may need corresponding updates; independent extensions
do not require changing them.

## Usage

```cpp
const harness::DeviceInfo info = harness::query_device(0);
harness::print_device_info(info);

const double estimate = harness::theoretical_peak_gbs(info);
```

For a fit check, compare required bytes with `free_memory_bytes` from a fresh
query, and account for allocations that may occur after the snapshot. Do not
use `theoretical_peak_gbs()` as the denominator for measured bandwidth
efficiency when the GPU's memory technology makes the estimate inaccurate.

## Test coverage

`tests/device_info/test_device_info.cu` is built as `test_device_info`; CTest
registers it as `device_info_harness` from `tests/CMakeLists.txt`. It checks:

- sane values from querying device `0`;
- repeatability of stable properties;
- error reporting for an invalid device ordinal;
- the theoretical-bandwidth formula using known sample inputs;
- formatted output, including conditional display of the theoretical peak.

The test queries a real GPU, so it requires a configured CUDA Toolkit and a
usable NVIDIA GPU.

Run just this test with:

```sh
cmake -S . -B build
cmake --build build --target test_device_info -j2
ctest --test-dir build -R '^device_info_harness$' --output-on-failure
```
