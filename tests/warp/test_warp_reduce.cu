#include <cstdio>
#include <vector>

#include <harness/buffer/device_buffer.cuh>
#include <harness/buffer/device_transfer.cuh>
#include <harness/check/check.cuh>
#include <harness/warp/warp_config.cuh>
#include <harness/warp/warp_ops.cuh>
#include <harness/warp/warp_reduce.cuh>

namespace {

struct WarpReductionResult {
    int sum_reduce;
    int max_reduce;
    int sum_allreduce;
    int max_allreduce;
    int sum_reduce_8;
    int max_reduce_8;
    int sum_allreduce_8;
    int max_allreduce_8;
};

__global__ void collect_warp_reductions(WarpReductionResult *results)
{
    const int lane = threadIdx.x;
    const int value = lane + 1;
    WarpReductionResult &result = results[lane];

    result.sum_reduce = harness::warp_reduce(value, harness::Sum{});
    result.max_reduce = harness::warp_reduce(value, harness::Max{});
    result.sum_allreduce = harness::warp_allreduce(value, harness::Sum{});
    result.max_allreduce = harness::warp_allreduce(value, harness::Max{});
    result.sum_reduce_8 = harness::warp_reduce<8>(value, harness::Sum{});
    result.max_reduce_8 = harness::warp_reduce<8>(value, harness::Max{});
    result.sum_allreduce_8 =
        harness::warp_allreduce<8>(value, harness::Sum{});
    result.max_allreduce_8 =
        harness::warp_allreduce<8>(value, harness::Max{});
}

int failures = 0;

#define EXPECT(condition)                                                       \
    do {                                                                        \
        if (!(condition)) {                                                     \
            std::printf("  FAIL (line %d): %s\n", __LINE__, #condition);        \
            ++failures;                                                         \
        }                                                                       \
    } while (0)

void test_full_warp_reductions()
{
    std::printf("full-warp reduction and all-reduction results\n");

    harness::DeviceBuffer<WarpReductionResult> device_results(
        harness::kWarpSize);
    collect_warp_reductions<<<1, harness::kWarpSize>>>(device_results.data());
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<WarpReductionResult> results;
    harness::download(device_results, results);

    for (int lane = 0; lane < harness::kWarpSize; ++lane) {
        EXPECT(results[lane].sum_allreduce == 528);
        EXPECT(results[lane].max_allreduce == 32);
        if (lane == 0) {
            EXPECT(results[lane].sum_reduce == 528);
            EXPECT(results[lane].max_reduce == 32);
        }
    }
}

void test_eight_lane_subgroups()
{
    std::printf("width-eight reductions stay within each subgroup\n");

    std::vector<WarpReductionResult> results;
    harness::DeviceBuffer<WarpReductionResult> device_results(
        harness::kWarpSize);
    collect_warp_reductions<<<1, harness::kWarpSize>>>(device_results.data());
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    harness::download(device_results, results);

    for (int lane = 0; lane < harness::kWarpSize; ++lane) {
        const int group_start = (lane / 8) * 8;
        int expected_sum = 0;
        for (int offset = 1; offset <= 8; ++offset) {
            expected_sum += group_start + offset;
        }
        const int expected_max = group_start + 8;

        EXPECT(results[lane].sum_allreduce_8 == expected_sum);
        EXPECT(results[lane].max_allreduce_8 == expected_max);
        if (lane % 8 == 0) {
            EXPECT(results[lane].sum_reduce_8 == expected_sum);
            EXPECT(results[lane].max_reduce_8 == expected_max);
        }
    }
}

}  // namespace

int main()
{
    test_full_warp_reductions();
    test_eight_lane_subgroups();

    if (failures == 0) {
        std::printf("all tests passed\n");
        return 0;
    }
    std::printf("%d test(s) failed\n", failures);
    return 1;
}
