# Warp utilities

This folder contains small, domain-agnostic CUDA warp helpers in namespace
`harness`. The headers are split by responsibility; there is no umbrella
`warp.cuh` header. Include only the pieces a kernel needs, using repository-rooted
paths such as:

```cpp
#include <harness/warp/warp_config.cuh>
#include <harness/warp/warp_index.cuh>
#include <harness/warp/warp_ops.cuh>
#include <harness/warp/warp_reduce.cuh>
```

## Files and API

### `warp_config.cuh`

Host-side compile-time warp constants and width validation. It does not depend
on CUDA headers.

- `constexpr int kWarpSize`
  - Output: fixed warp width, `32`.
- `constexpr unsigned kFullWarpMask`
  - Output: mask with all 32 lane bits set (`0xffffffffu`).
- `constexpr bool is_valid_width(int w)`
  - Input: candidate group width.
  - Output: `true` only for powers of two in `[2, kWarpSize]` (2, 4, 8, 16,
    or 32); otherwise `false`.

### `warp_index.cuh`

Device-only helpers for 1D thread blocks:

- `__device__ int lane_id()`
  - Input: none; reads `threadIdx.x`.
  - Output: lane index in `[0, 31]`.
- `__device__ int warp_id_in_block()`
  - Input: none; reads `threadIdx.x`.
  - Output: warp index within the block, computed as
    `threadIdx.x / kWarpSize`.
- `__device__ int global_warp_id()`
  - Input: none; reads `blockIdx.x`, `blockDim.x`, and `threadIdx.x`.
  - Output: `(blockIdx.x * blockDim.x + threadIdx.x) / kWarpSize`.

These formulas assume a 1D block and, for the global ID, a 1D grid. They do not
flatten multidimensional thread or grid coordinates.

### `warp_ops.cuh`

Defines device-callable binary operator functors:

- `Sum{}(a, b)` returns `a + b`.
- `Max{}(a, b)` returns the greater of `a` and `b`.

Both operators are templated on the operand type. The type must support the
corresponding arithmetic or comparison operation and return a compatible type.
These are ordinary binary operators; the reduction helpers take an operator
object and do not hard-code sum or maximum.

### `warp_reduce.cuh`

Defines two device-only, templated shuffle reductions. Both default to
`Width = kWarpSize`; `Width` must be a power of two in `[2, 32]`, enforced by a
compile-time assertion.

- `warp_reduce<Width>(T value, Op op)`
  - Inputs: the lane's initial value and a binary operator object.
  - Output: the reduction result in the first lane of each `Width`-lane group.
    Other lanes also return values, but callers must not treat them as the
    group result.
- `warp_allreduce<Width>(T value, Op op)`
  - Inputs: the lane's initial value and a binary operator object.
  - Output: the same reduction result in every lane of each group.

The shuffle instructions use `kFullWarpMask`; therefore all 32 lanes of the
physical warp must execute each helper call together. Logically inactive lanes
must still participate with the operator's identity value (for example, `0`
for sum or a suitable lowest value for maximum). Exits from the reduction path
must be warp-uniform. The shuffle width parameter keeps subgroup reductions
within their own `Width`-lane groups.

Example:

```cpp
const int lane_value = harness::lane_id() + 1;
const int total_in_warp = harness::warp_reduce(
    lane_value,
    harness::Sum{});
if (harness::lane_id() == 0) {
    // total_in_warp is 528 for values 1 through 32.
}
```

## Design and extension notes

The module currently provides only configuration, 1D indexing, `Sum`/`Max`,
and generic reductions. It does not provide active masks, ballots, general
shuffle wrappers, 2D indexing, or named `warp_reduce_sum` /
`warp_reduce_max` functions.

Keep additions focused and additive. For a different index layout, add a
separate header (for example, a 2D index helper) rather than changing the 1D
contract. If adding another stock operator while keeping existing files
closed to edits, put it in a new operator header and include it where needed;
do not add domain-specific behavior to this folder.

## Tests

Four focused tests live in `tests/warp/` and are registered in
`tests/CMakeLists.txt`:

- `test_warp_config.cu` / `warp_config_harness`: constants and valid/invalid
  widths. The test logic is host-side and does not need a GPU at runtime.
- `test_warp_index.cu` / `warp_index_harness`: lane, block-warp, and global
  warp IDs for two 64-thread blocks. Requires a usable CUDA device.
- `test_warp_ops.cu` / `warp_ops_harness`: `Sum` and `Max` with integer and
  floating-point operands. Requires a usable CUDA device.
- `test_warp_reduce.cu` / `warp_reduce_harness`: full-warp reductions and
  width-eight subgroup reductions using both operators. It checks that subgroup
  results do not cross group boundaries. Requires a usable CUDA device.

The GPU tests allocate results with `harness::DeviceBuffer`, launch a CUDA
kernel, synchronize, and download results with the synchronous helpers in
`harness/buffer/device_transfer.cuh`.

```sh
cmake -S . -B build
cmake --build build --target test_warp_config -j2
cmake --build build --target test_warp_index -j2
cmake --build build --target test_warp_ops -j2
cmake --build build --target test_warp_reduce -j2
ctest --test-dir build -R '^(warp_config_harness|warp_index_harness|warp_ops_harness|warp_reduce_harness)$' --output-on-failure
```
