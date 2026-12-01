#include <cstdio>
#include <vector>

#include <harness/buffer/device_buffer.cuh>
#include <harness/buffer/device_transfer.cuh>
#include <harness/check/check.cuh>
#include <harness/warp/warp_config.cuh>
#include <harness/warp/warp_ops.cuh>

namespace {

struct WarpOperationResult {
    int sum;
    int max;
    float float_sum;
    float float_max;
};

__global__ void apply_warp_operations(WarpOperationResult *results)
{
    const int lane = threadIdx.x;
    WarpOperationResult &result = results[lane];
    result.sum = harness::Sum{}(lane, 2);
    result.max = harness::Max{}(lane, 16);
    result.float_sum = harness::Sum{}(1.25f, 2.5f);
    result.float_max = harness::Max{}(1.25f, 2.5f);
}

int failures = 0;

#define EXPECT(condition)                                                       \
    do {                                                                        \
        if (!(condition)) {                                                     \
            std::printf("  FAIL (line %d): %s\n", __LINE__, #condition);        \
            ++failures;                                                         \
        }                                                                       \
    } while (0)

void test_sum_and_max_operations()
{
    std::printf("Sum and Max operations for integer and floating-point values\n");

    harness::DeviceBuffer<WarpOperationResult> device_results(
        harness::kWarpSize);
    apply_warp_operations<<<1, harness::kWarpSize>>>(device_results.data());
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<WarpOperationResult> results;
    harness::download(device_results, results);

    for (int lane = 0; lane < harness::kWarpSize; ++lane) {
        EXPECT(results[lane].sum == lane + 2);
        EXPECT(results[lane].max == (lane > 16 ? lane : 16));
        EXPECT(results[lane].float_sum == 3.75f);
        EXPECT(results[lane].float_max == 2.5f);
    }
}

}  // namespace

int main()
{
    test_sum_and_max_operations();

    if (failures == 0) {
        std::printf("all tests passed\n");
        return 0;
    }
    std::printf("%d test(s) failed\n", failures);
    return 1;
}
