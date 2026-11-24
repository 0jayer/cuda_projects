// test_gpu_timer.cu
#include <chrono>
#include <cstdio>

#include <harness/check.cuh>
#include <harness/gpu_timer.cuh>

static int failures = 0;

#define EXPECT(cond)                                                    \
    do {                                                                \
        if (!(cond)) {                                                  \
            printf("  FAIL (line %d): %s\n", __LINE__, #cond);          \
            ++failures;                                                 \
        }                                                               \
    } while (0)

// GPU work of adjustable length: one thread sleeping about 1 microsecond
// per iteration. The sleep is approximate, so the tests below use loose
// comparisons instead of exact times.
__global__ void spin_kernel(int iterations)
{
    for (int i = 0; i < iterations; ++i)
        __nanosleep(1000);
}

static float time_spin(int iterations)
{
    harness::GpuTimer timer;
    timer.start();
    spin_kernel<<<1, 1>>>(iterations);
    timer.stop();
    CUDA_CHECK_LAST();
    return timer.elapsed_ms();
}

static void test_positive_time()
{
    printf("a real kernel gives a positive time\n");
    float ms = time_spin(20000);
    printf("  20000 iterations: %.3f ms\n", ms);
    EXPECT(ms > 0.0f);
}

static void test_longer_work_takes_longer()
{
    printf("10x the work takes clearly longer\n");
    float short_ms = time_spin(20000);
    float long_ms = time_spin(200000);
    printf("  short: %.3f ms, long: %.3f ms\n", short_ms, long_ms);
    EXPECT(long_ms > 5.0f * short_ms);
}

static void test_timer_is_reusable()
{
    printf("one timer can measure twice\n");
    harness::GpuTimer timer;

    timer.start();
    spin_kernel<<<1, 1>>>(20000);
    timer.stop();
    float first = timer.elapsed_ms();

    timer.start();
    spin_kernel<<<1, 1>>>(20000);
    timer.stop();
    float second = timer.elapsed_ms();

    printf("  first: %.3f ms, second: %.3f ms\n", first, second);
    EXPECT(first > 0.0f);
    EXPECT(second > 0.0f);
}

static void test_measures_gpu_time_not_launch_time()
{
    printf("the timer measures the GPU, not the CPU launch\n");
    time_spin(1);   // warm-up: the very first launch is slow for unrelated reasons

    harness::GpuTimer timer;
    auto t0 = std::chrono::steady_clock::now();
    timer.start();
    spin_kernel<<<1, 1>>>(200000);
    timer.stop();
    auto t1 = std::chrono::steady_clock::now();   // CPU is already past the launch here

    float gpu_ms = timer.elapsed_ms();
    double cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    printf("  CPU saw %.3f ms, GPU measured %.3f ms\n", cpu_ms, gpu_ms);
    EXPECT(gpu_ms > 5.0 * cpu_ms);
}

static void test_elapsed_before_recording_throws()
{
    printf("elapsed_ms() before start()/stop() throws\n");
    bool threw = false;
    try {
        harness::GpuTimer timer;
        timer.elapsed_ms();
    } catch (const harness::CudaError &) {
        threw = true;
    }
    cudaGetLastError();   // clear the recorded error
    EXPECT(threw);
}

int main()
{
    test_positive_time();
    test_longer_work_takes_longer();
    test_timer_is_reusable();
    test_measures_gpu_time_not_launch_time();
    test_elapsed_before_recording_throws();

    if (failures == 0) {
        printf("all tests passed\n");
        return 0;
    }
    printf("%d check(s) failed\n", failures);
    return 1;
}