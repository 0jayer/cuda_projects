#include <cmath>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include <harness/benchmark/bench_runner.cuh>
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

__global__ void increment(int *value)
{
    ++(*value);
}

void test_callback_order_and_samples()
{
    int *device_value = nullptr;
    CUDA_CHECK(cudaMalloc(&device_value, sizeof(int)));

    std::vector<int> callback_order;
    const harness::BenchmarkOptions options{2, 3, 0};

    const harness::BenchmarkResult result = harness::run_benchmark(
        [&](cudaStream_t stream) {
            callback_order.push_back(0);
            CUDA_CHECK(cudaMemsetAsync(device_value, 0, sizeof(int), stream));
        },
        [&](cudaStream_t stream) {
            callback_order.push_back(1);
            increment<<<1, 1, 0, stream>>>(device_value);
        },
        options,
        [&](cudaStream_t, std::size_t sample) {
            callback_order.push_back(10 + static_cast<int>(sample));
        });

    const std::vector<int> expected_order{0, 1, 1, 10, 1, 11, 1, 12, 1};
    EXPECT(callback_order == expected_order);
    EXPECT(result.samples_ms.size() == options.repetitions);
    EXPECT(result.timing.count == options.repetitions);
    EXPECT(result.timing.sample_variance.has_value());
    for (const double sample : result.samples_ms) {
        EXPECT(std::isfinite(sample));
        EXPECT(sample >= 0.0);
    }

    int final_value = 0;
    CUDA_CHECK(cudaMemcpy(
        &final_value, device_value, sizeof(int), cudaMemcpyDeviceToHost));
    EXPECT(final_value == static_cast<int>(options.warmup_runs + options.repetitions));
    CUDA_CHECK(cudaFree(device_value));
}

void test_no_setup_or_hook_overload()
{
    int *device_value = nullptr;
    CUDA_CHECK(cudaMalloc(&device_value, sizeof(int)));
    CUDA_CHECK(cudaMemset(device_value, 0, sizeof(int)));

    const harness::BenchmarkResult result = harness::run_benchmark(
        [&](cudaStream_t stream) {
            increment<<<1, 1, 0, stream>>>(device_value);
        },
        harness::BenchmarkOptions{0, 1, 0});

    EXPECT(result.samples_ms.size() == 1);
    EXPECT(result.timing.count == 1);
    EXPECT(!result.timing.sample_variance.has_value());
    CUDA_CHECK(cudaFree(device_value));
}

void test_zero_repetitions_throw_before_setup()
{
    bool setup_called = false;
    bool threw = false;
    try {
        (void)harness::run_benchmark(
            [&](cudaStream_t) { setup_called = true; },
            [](cudaStream_t) {},
            harness::BenchmarkOptions{0, 0, 0});
    } catch (const std::invalid_argument &) {
        threw = true;
    }

    EXPECT(threw);
    EXPECT(!setup_called);
}

}  // namespace

int main()
{
    test_callback_order_and_samples();
    test_no_setup_or_hook_overload();
    test_zero_repetitions_throw_before_setup();

    if (failures == 0) {
        std::printf("all benchmark runner tests passed\n");
        return 0;
    }
    std::printf("%d benchmark runner check(s) failed\n", failures);
    return 1;
}
