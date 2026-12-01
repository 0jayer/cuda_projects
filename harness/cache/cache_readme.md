# L2 cache eviction hook

`l2_flush.cuh` provides `harness::L2FlushHook`, an opt-in benchmark callback.
It owns a device scratch buffer and enqueues a read/write kernel on the stream
passed to its call operator.

The default constructor allocates scratch storage equal to twice the current
device's reported L2 size. Alternatively, pass a scratch size in bytes:

```cpp
#include <harness/benchmark/bench_runner.cuh>
#include <harness/cache/l2_flush.cuh>

harness::L2FlushHook evict_l2;
const harness::BenchmarkResult result = harness::run_benchmark(
    prepare,
    run,
    options,
    evict_l2);
```

The runner calls the hook before each timed sample, outside the timer. Since
the hook and timer use the same stream, the timer's start event is queued after
the eviction work. Without a hook, the runner does no cache eviction and
warm-cache behavior remains unchanged.

This is best-effort eviction, not a hardware cache-invalidation operation. A
scratch area larger than L2 encourages replacement but does not guarantee that
every cache line is invalidated. An explicit size is rounded up to a
`uint32_t` boundary; zero is rejected. Create and use a hook with the same
current CUDA device, and do not invoke one instance concurrently on multiple
streams because invocations share its scratch storage.

## Test

`tests/cache/test_l2_flush.cu` checks default and explicit sizing, stream
execution, and use as a benchmark hook. It deliberately makes no cache-hit or
timing assertions.

```sh
cmake -S . -B build
cmake --build build --target test_l2_flush -j2
ctest --test-dir build -R '^l2_flush_harness$' --output-on-failure
```
