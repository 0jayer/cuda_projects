# Profiling ranges

`nvtx_range.cuh` provides `harness::NvtxRange`, a host-side RAII wrapper for a
named NVTX thread range. Constructing it pushes the range; destroying it pops
the range. Nested scopes create nested ranges. The type is non-copyable and
non-movable so push/pop nesting stays on the creating thread.

```cpp
#include <harness/profiling/nvtx_range.cuh>

void run_phase()
{
    harness::NvtxRange phase("SpMV benchmark");
    {
        harness::NvtxRange kernel("CSR vector");
        launch_kernel();
    }
}
```

The range only annotates execution for Nsight tools. It has no dependency on
the benchmark runner and does not compute warp efficiency or other metrics.
The header uses the NVTX3 headers provided by the CUDA Toolkit.

## Test and capture

Build and run the smoke test:

```sh
cmake -S . -B build
cmake --build build --target test_nvtx_range -j2
ctest --test-dir build -R '^nvtx_range_harness$' --output-on-failure
```

To confirm the named ranges in an Nsight Systems capture:

```sh
nsys profile --trace=nvtx --force-overwrite=true \
  -o build/nvtx_range_smoke build/bin/test_nvtx_range
nsys stats --report nvtx_sum build/nvtx_range_smoke.nsys-rep
```
