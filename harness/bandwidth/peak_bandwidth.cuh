#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>

#include <harness/benchmark/bench_runner.cuh>
#include <harness/buffer/device_buffer.cuh>
#include <harness/check/check.cuh>

namespace harness {

struct StreamingCopyBandwidthOptions {
    std::size_t buffer_bytes = 0;
    BenchmarkOptions benchmark{};
};

struct StreamingCopyBandwidthResult {
    std::size_t buffer_bytes = 0;
    std::size_t bytes_read_per_iteration = 0;
    std::size_t bytes_written_per_iteration = 0;
    std::size_t bytes_moved_per_iteration = 0;
    std::vector<double> samples_gib_per_second;
    StatisticsSummary bandwidth_gib_per_second;
};

namespace detail {

inline std::size_t streaming_copy_l2_bytes()
{
    int device = 0;
    int l2_bytes = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, device));
    if (l2_bytes <= 0) {
        throw std::runtime_error("CUDA device reported an invalid L2 cache size");
    }
    return static_cast<std::size_t>(l2_bytes);
}

inline std::size_t resolve_streaming_copy_buffer_bytes(
    std::size_t requested_bytes,
    std::size_t l2_bytes)
{
    if (l2_bytes > std::numeric_limits<std::size_t>::max() / 2) {
        throw std::overflow_error("minimum streaming-copy buffer size overflowed");
    }

    const std::size_t minimum_bytes = l2_bytes * 2;
    if (requested_bytes == 0) {
        return minimum_bytes;
    }
    if (requested_bytes < minimum_bytes) {
        throw std::invalid_argument(
            "streaming-copy buffer must be at least twice the device L2 size");
    }
    if (requested_bytes % sizeof(std::uint32_t) != 0) {
        throw std::invalid_argument(
            "streaming-copy buffer size must be divisible by sizeof(uint32_t)");
    }
    return requested_bytes;
}

template <typename UInt>
__global__ void streaming_copy_kernel(
    const UInt *source,
    UInt *destination,
    std::size_t element_count)
{
    const std::size_t first =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride =
        static_cast<std::size_t>(blockDim.x) * gridDim.x;

    for (std::size_t index = first; index < element_count;) {
        destination[index] = source[index];
        if (element_count - index <= stride) {
            break;
        }
        index += stride;
    }
}

inline double streaming_copy_gib_per_second(
    std::size_t bytes_moved,
    double elapsed_ms)
{
    if (!std::isfinite(elapsed_ms) || elapsed_ms <= 0.0) {
        throw std::runtime_error(
            "streaming-copy benchmark produced a non-positive sample duration");
    }

    constexpr long double bytes_per_gib = 1024.0L * 1024.0L * 1024.0L;
    const long double bytes_per_second =
        static_cast<long double>(bytes_moved) /
        (static_cast<long double>(elapsed_ms) / 1000.0L);
    const long double gib_per_second = bytes_per_second / bytes_per_gib;
    if (!std::isfinite(gib_per_second) ||
        gib_per_second > static_cast<long double>(
            std::numeric_limits<double>::max())) {
        throw std::overflow_error(
            "streaming-copy throughput cannot be represented as a finite double");
    }
    return static_cast<double>(gib_per_second);
}

}  // namespace detail

// Measures a copy-kernel baseline, not a hardware-specification peak. The
// reported traffic is logical payload bytes. A zero buffer_bytes value selects
// a buffer twice as large as the current device's L2 cache.
inline StreamingCopyBandwidthResult measure_streaming_copy_bandwidth(
    const StreamingCopyBandwidthOptions &options = {})
{
    if (options.benchmark.repetitions == 0) {
        throw std::invalid_argument(
            "benchmark repetitions must be greater than zero");
    }

    const std::size_t l2_bytes = detail::streaming_copy_l2_bytes();
    const std::size_t buffer_bytes =
        detail::resolve_streaming_copy_buffer_bytes(options.buffer_bytes, l2_bytes);
    if (buffer_bytes > std::numeric_limits<std::size_t>::max() / 2) {
        throw std::overflow_error("streaming-copy byte count overflowed");
    }

    constexpr std::size_t word_size = sizeof(std::uint32_t);
    const std::size_t element_count = buffer_bytes / word_size;
    DeviceBuffer<std::uint32_t> source(element_count);
    DeviceBuffer<std::uint32_t> destination(element_count);

    constexpr unsigned int threads_per_block = 256;
    constexpr std::size_t max_blocks = 65535;
    const std::size_t required_blocks =
        element_count / threads_per_block +
        (element_count % threads_per_block != 0 ? 1 : 0);
    const unsigned int block_count = static_cast<unsigned int>(
        std::min(required_blocks, max_blocks));

    const BenchmarkResult benchmark = run_benchmark(
        [&](cudaStream_t stream) {
            CUDA_CHECK(cudaMemsetAsync(
                source.data(), 0x5A, source.bytes(), stream));
        },
        [&](cudaStream_t stream) {
            detail::streaming_copy_kernel<<<
                block_count, threads_per_block, 0, stream>>>(
                    source.data(), destination.data(), element_count);
        },
        options.benchmark);

    StreamingCopyBandwidthResult result;
    result.buffer_bytes = buffer_bytes;
    result.bytes_read_per_iteration = buffer_bytes;
    result.bytes_written_per_iteration = buffer_bytes;
    result.bytes_moved_per_iteration = buffer_bytes * 2;
    result.samples_gib_per_second.reserve(benchmark.samples_ms.size());
    for (const double elapsed_ms : benchmark.samples_ms) {
        result.samples_gib_per_second.push_back(
            detail::streaming_copy_gib_per_second(
                result.bytes_moved_per_iteration, elapsed_ms));
    }
    result.bandwidth_gib_per_second =
        summarize_statistics(result.samples_gib_per_second);
    return result;
}

}  // namespace harness
