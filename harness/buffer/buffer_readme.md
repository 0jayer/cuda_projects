# Device buffer

This folder provides a small, header-only CUDA device-memory owner and
synchronous host/device transfer helpers. The code is in namespace `harness`;
include headers using paths rooted at the repository, for example:

```cpp
#include <harness/buffer/device_buffer.cuh>
#include <harness/buffer/device_transfer.cuh>
```

## Files and responsibilities

### `device_allocator.cuh`

Defines the default allocation policy, `harness::CudaMallocAllocator`.
`DeviceBuffer` uses an allocator policy so that storage management can be
changed without changing the owner.

- `static void *allocate(std::size_t bytes)`
  - Input: allocation size in bytes.
  - Output: the device pointer returned by `cudaMalloc`.
  - Failure: CUDA errors are raised through `CUDA_CHECK` as `CudaError`. If the
    error is out-of-memory, the CUDA last-error state is cleared before the
    original exception is rethrown.
- `static void release(void *ptr) noexcept`
  - Input: a pointer previously allocated by this policy.
  - Output: none; calls `cudaFree`.
  - `cudaFree`'s return value is ignored because this release function is
    `noexcept`. Device-buffer destruction may synchronize CUDA work, so avoid
    destroying a buffer inside a timed region.

A custom allocator used with `DeviceBuffer<T, Allocator>` must provide static
`allocate(bytes)` and `release(ptr)` functions with compatible behavior. The
allocator must return storage that can be used as `T` elements and release that
storage exactly once.

### `device_buffer.cuh`

Defines `harness::DeviceBuffer<T, Allocator = CudaMallocAllocator>`, a
move-only RAII owner of a contiguous allocation.

- Constructor: `explicit DeviceBuffer(std::size_t size = 0)`
  - Input: element count, not byte count.
  - Output: owns storage for `size` elements. The byte count is
    `size * sizeof(T)`.
  - A zero-sized buffer has a null data pointer and does not call the
    allocator. A byte-count overflow throws `std::overflow_error`; allocator
    failures propagate from the allocator.
- Destructor: releases owned storage, if any.
- Copy construction and copy assignment: disabled; the buffer is not
  copyable.
- Move construction and move assignment: transfer the pointer and element
  count, leaving the source empty. Move assignment first releases the
  destination's existing allocation.
- `T *data() noexcept` / `const T *data() const noexcept`
  - Output: non-owning pointer to the first element, or `nullptr` when empty.
- `std::size_t size() const noexcept`
  - Output: number of elements.
- `std::size_t bytes() const noexcept`
  - Output: allocation size in bytes.

`T` must be trivially copyable. The class does not initialize allocated
elements, provide indexing, or perform transfers; those responsibilities are
separate.

### `device_transfer.cuh`

Defines synchronous transfer helpers that operate on `DeviceBuffer`:

- `upload(DeviceBuffer<T, A>& dst, const T *src)`
  - Copies `dst.bytes()` from host pointer `src` to the device buffer.
  - A non-empty destination with a null source throws
    `std::invalid_argument`. An empty destination is a no-op, including when
    `src` is null.
- `upload(DeviceBuffer<T, A>& dst, const std::vector<T>& src)`
  - Requires `src.size() == dst.size()`; otherwise throws
    `std::invalid_argument`.
  - On a matching size, forwards to the pointer overload.
- `download(const DeviceBuffer<T, A>& src, T *dst)`
  - Copies `src.bytes()` from the device buffer to host pointer `dst`.
  - A non-empty source with a null destination throws
    `std::invalid_argument`. An empty source is a no-op, including when
    `dst` is null.
- `download(const DeviceBuffer<T, A>& src, std::vector<T>& dst)`
  - Resizes `dst` to `src.size()`, then forwards to the pointer overload.
- `fill_zero(DeviceBuffer<T, A>& buf)`
  - Sets all bytes in the allocation to zero with `cudaMemset`. Empty buffers
    are a no-op. This is a byte-zero operation; it does not construct or
    initialize elements according to arbitrary user-defined type semantics.

CUDA transfer errors are reported through `CUDA_CHECK`. These helpers are
synchronous; asynchronous and device-to-device transfers are not currently
provided.

## Usage pattern

```cpp
harness::DeviceBuffer<float> values(count);
harness::upload(values, host_values);

// For a kernel, pass the non-owning device pointer and a suitably wide count.
my_kernel<<<grid, block>>>(values.data(), values.size());

std::vector<float> result;
harness::download(values, result);
```

Keep the owning `DeviceBuffer` alive until work using its pointer has completed.
Do not pass the owning C++ object itself as a kernel argument. A future
non-owning `DeviceSpan<T>` could package a pointer and a subrange size, but no
such type exists in this folder yet.

For large buffers, preserve 64-bit offsets in kernels: `size()` is
`std::size_t`, but converting it or an element offset to `int` can overflow.
Before using CUDA types such as `__half` or `__nv_bfloat16`, verify they satisfy
the trivially-copyable requirement with the active CUDA compiler/toolkit; this
has not yet been specifically tested here.

## Tests

The three focused test programs are in `tests/device_buffer/`:

- `test_device_allocator.cu`: checks the CUDA allocator's allocation/release
  and out-of-memory error reporting. Requires a usable CUDA device.
- `test_device_buffer.cu`: checks size/overflow handling, move-only ownership,
  release behavior, and use in return values and `std::vector`. It uses a
  tracking allocator so these ownership checks do not need device allocations.
- `test_device_transfer.cu`: checks raw-pointer and vector transfers,
  zero-filling, null-pointer validation, and empty-buffer behavior. Requires a
  usable CUDA device.

The targets and CTest names are registered in `tests/CMakeLists.txt`.

```sh
cmake -S . -B build
cmake --build build --target test_device_allocator test_device_buffer test_device_transfer -j2
ctest --test-dir build -R 'device_(allocator|buffer|transfer)_harness' --output-on-failure
```

## Current scope

This folder does not provide pinned host memory, managed memory, asynchronous
copies, device-to-device copies, sub-buffer ownership, kernel wrappers, or
`DeviceSpan`. Add those as separate policies/helpers when needed rather than
silently changing the synchronous ownership and transfer behavior described
above.
