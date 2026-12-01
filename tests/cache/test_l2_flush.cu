#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include <harness/benchmark/bench_runner.cuh>
#include <harness/buffer/device_buffer.cuh>
#include <harness/cache/l2_flush.cuh>
#include <harness/check/check.cuh>

namespace {

int failures = 0;

#define EXPECT(condition)                                                       \
    do {                                                                        \
        if (!(condition)) {                                                     \
            std::printf("  FAIL (line %d): %s\n", __LINE__, #condition);        \
            ++failures;                                                         \
        }                                                                       \
    } while (0)

__global__ void increment(unsigned int *value)
{
    ++(*value);
}

void test_default_sizing()
{
    harness::L2FlushHook hook;
    EXPECT(hook.scratch_bytes() > 0);
}

void test_explicit_size_and_benchmark_hook()
{
    constexpr std::size_t requested_bytes = 1024 * 1024 + 1;
    harness::L2FlushHook eviction(requested_bytes);
    EXPECT(eviction.scratch_bytes() >= requested_bytes);

    harness::DeviceBuffer<unsigned int> value(1);
    std::vector<std::size_t> flushed_samples;
    const harness::BenchmarkResult result = harness::run_benchmark(
        [&](cudaStream_t stream) {
            CUDA_CHECK(cudaMemsetAsync(value.data(), 0, value.bytes(), stream));
        },
        [&](cudaStream_t stream) {
            increment<<<1, 1, 0, stream>>>(value.data());
        },
        harness::BenchmarkOptions{0, 2, 0},
        [&](cudaStream_t stream, std::size_t sample) {
            eviction(stream, sample);
            flushed_samples.push_back(sample);
        });

    EXPECT(result.samples_ms.size() == 2);
    EXPECT(flushed_samples == std::vector<std::size_t>({0, 1}));

    unsigned int final_value = 0;
    CUDA_CHECK(cudaMemcpy(
        &final_value, value.data(), value.bytes(), cudaMemcpyDeviceToHost));
    EXPECT(final_value == 2);
}

void test_zero_size_is_rejected()
{
    bool threw = false;
    try {
        harness::L2FlushHook hook(0);
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    EXPECT(threw);
}

}  // namespace

int main()
{
    test_default_sizing();
    test_explicit_size_and_benchmark_hook();
    test_zero_size_is_rejected();

    if (failures == 0) {
        std::printf("all L2 flush tests passed\n");
        return 0;
    }
    std::printf("%d L2 flush check(s) failed\n", failures);
    return 1;
}
