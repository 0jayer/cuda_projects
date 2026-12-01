#include <chrono>
#include <cstdio>
#include <stdexcept>

#include <harness/check/check.cuh>
#include <harness/timer/gpu_timer.cuh>

namespace {

int failures = 0;

#define EXPECT(condition)                                                       \
    do {                                                                        \
        if (!(condition)) {                                                     \
            std::printf("  FAIL (line %d): %s\n", __LINE__, #condition);        \
            ++failures;                                                         \
        }                                                                       \
    } while (0)

__global__ void spin_kernel(int iterations)
{
    for (int i = 0; i < iterations; ++i) {
        __nanosleep(1000);
    }
}

float time_spin(int iterations)
{
    harness::GpuTimer timer;
    timer.start();
    spin_kernel<<<1, 1>>>(iterations);
    timer.stop();
    CUDA_CHECK_LAST();
    return timer.elapsed_ms();
}

void test_positive_time()
{
    std::printf("a real kernel gives a positive time\n");
    const float ms = time_spin(20000);
    std::printf("  20000 iterations: %.3f ms\n", ms);
    EXPECT(ms > 0.0f);
}

void test_longer_work_takes_longer()
{
    std::printf("10x the work takes clearly longer\n");
    const float short_ms = time_spin(20000);
    const float long_ms = time_spin(200000);
    std::printf("  short: %.3f ms, long: %.3f ms\n", short_ms, long_ms);
    EXPECT(long_ms > 5.0f * short_ms);
}

void test_timer_is_reusable()
{
    std::printf("one timer can measure twice\n");
    harness::GpuTimer timer;

    timer.start();
    spin_kernel<<<1, 1>>>(20000);
    timer.stop();
    const float first = timer.elapsed_ms();

    timer.start();
    spin_kernel<<<1, 1>>>(20000);
    timer.stop();
    const float second = timer.elapsed_ms();

    std::printf("  first: %.3f ms, second: %.3f ms\n", first, second);
    EXPECT(first > 0.0f);
    EXPECT(second > 0.0f);
}

void test_measures_gpu_time_not_launch_time()
{
    std::printf("the timer measures the GPU, not the CPU launch\n");
    (void)time_spin(1);

    harness::GpuTimer timer;
    const auto t0 = std::chrono::steady_clock::now();
    timer.start();
    spin_kernel<<<1, 1>>>(200000);
    timer.stop();
    const auto t1 = std::chrono::steady_clock::now();

    const float gpu_ms = timer.elapsed_ms();
    const double cpu_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("  CPU saw %.3f ms, GPU measured %.3f ms\n", cpu_ms, gpu_ms);
    EXPECT(gpu_ms > 5.0 * cpu_ms);
}

void test_elapsed_before_recording_throws()
{
    std::printf("elapsed_ms() before start()/stop() throws\n");
    bool threw = false;
    try {
        harness::GpuTimer timer;
        (void)timer.elapsed_ms();
    } catch (const std::logic_error &) {
        threw = true;
    }
    EXPECT(threw);
}

}  // namespace

int main()
{
    test_positive_time();
    test_longer_work_takes_longer();
    test_timer_is_reusable();
    test_measures_gpu_time_not_launch_time();
    test_elapsed_before_recording_throws();

    if (failures == 0) {
        std::printf("all tests passed\n");
        return 0;
    }
    std::printf("%d check(s) failed\n", failures);
    return 1;
}
