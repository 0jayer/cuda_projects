# Streaming-copy bandwidth baseline

`peak_bandwidth.cuh` provides a generic, SM-issued streaming-copy benchmark.
It is a **measured baseline**, not a hardware-specification peak. It uses a
CUDA kernel to read one device buffer and write another, and reuses the
benchmark runner for warmups, timing, and repetitions.

```cpp
#include <harness/bandwidth/peak_bandwidth.cuh>

const harness::StreamingCopyBandwidthResult result =
    harness::measure_streaming_copy_bandwidth();
```

By default, each buffer is twice the current device's reported L2 size. An
explicit `buffer_bytes` may be supplied, but it must be at least twice L2 size
and divisible by `sizeof(uint32_t)`. The benchmark allocates separate source
and destination buffers and initializes the source before warmups.

The result reports per iteration:

- `bytes_read_per_iteration`: bytes read from the source buffer.
- `bytes_written_per_iteration`: bytes written to the destination buffer.
- `bytes_moved_per_iteration`: their sum.
- `samples_gib_per_second`: raw throughput samples.
- `bandwidth_gib_per_second`: a `StatisticsSummary` of those samples.

Throughput uses binary GiB/s: bytes moved divided by elapsed seconds and
`1,073,741,824` bytes per GiB. Keep SpMV's format-specific bytes-moved
calculation in `spmv/`; compare its effective bandwidth with this measured
baseline only after documenting that calculation. The generic harness does
not estimate SpMV traffic or calculate a percentage of peak. The byte counts
are logical copy payload; physical DRAM traffic may differ because of cache
and memory-system behavior.

## Test

`tests/bandwidth/test_peak_bandwidth.cu` checks auto and explicit sizing,
reported byte counts, sample/statistics shape, and invalid input. It does not
assert a particular throughput.

```sh
cmake -S . -B build
cmake --build build --target test_peak_bandwidth -j2
ctest --test-dir build -R '^peak_bandwidth_harness$' --output-on-failure
```
