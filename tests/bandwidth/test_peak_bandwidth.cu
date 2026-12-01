#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

#include <harness/bandwidth/peak_bandwidth.cuh>

namespace {

int failures = 0;

#define EXPECT(condition)                                                       \
    do {                                                                        \
        if (!(condition)) {                                                     \
            std::printf("  FAIL (line %d): %s\n", __LINE__, #condition);        \
            ++failures;                                                         \
        }                                                                       \
    } while (0)

void check_result(const harness::StreamingCopyBandwidthResult &result)
{
    EXPECT(result.buffer_bytes > 0);
    EXPECT(result.bytes_read_per_iteration == result.buffer_bytes);
    EXPECT(result.bytes_written_per_iteration == result.buffer_bytes);
    EXPECT(result.bytes_moved_per_iteration == result.buffer_bytes * 2);
    EXPECT(result.samples_gib_per_second.size() == 2);
    EXPECT(result.bandwidth_gib_per_second.count == 2);
    EXPECT(std::isfinite(result.bandwidth_gib_per_second.mean));

    for (const double sample : result.samples_gib_per_second) {
        EXPECT(std::isfinite(sample));
        EXPECT(sample > 0.0);
    }
}

void test_default_and_explicit_buffer_sizes()
{
    harness::StreamingCopyBandwidthOptions options;
    options.benchmark = harness::BenchmarkOptions{0, 2, 0};
    const harness::StreamingCopyBandwidthResult automatic =
        harness::measure_streaming_copy_bandwidth(options);
    check_result(automatic);

    options.buffer_bytes = automatic.buffer_bytes;
    const harness::StreamingCopyBandwidthResult explicit_size =
        harness::measure_streaming_copy_bandwidth(options);
    check_result(explicit_size);
    EXPECT(explicit_size.buffer_bytes == automatic.buffer_bytes);
}

void test_small_buffer_and_zero_repetitions_are_rejected()
{
    harness::StreamingCopyBandwidthOptions too_small;
    too_small.buffer_bytes = sizeof(std::uint32_t);
    bool size_threw = false;
    try {
        (void)harness::measure_streaming_copy_bandwidth(too_small);
    } catch (const std::invalid_argument &) {
        size_threw = true;
    }
    EXPECT(size_threw);

    harness::StreamingCopyBandwidthOptions no_repetitions;
    no_repetitions.benchmark.repetitions = 0;
    bool repetitions_threw = false;
    try {
        (void)harness::measure_streaming_copy_bandwidth(no_repetitions);
    } catch (const std::invalid_argument &) {
        repetitions_threw = true;
    }
    EXPECT(repetitions_threw);
}

}  // namespace

int main()
{
    test_default_and_explicit_buffer_sizes();
    test_small_buffer_and_zero_repetitions_are_rejected();

    if (failures == 0) {
        std::printf("all streaming-copy bandwidth tests passed\n");
        return 0;
    }
    std::printf("%d streaming-copy bandwidth check(s) failed\n", failures);
    return 1;
}
