#include <cstdio>
#include <vector>

#include <harness/check.cuh>
#include <harness/device_buffer.cuh>
#include <harness/warp.cuh>

namespace {

struct WarpResults {
    int lane_id;
    int warp_id_in_block;
    int block_warp_id;
    int global_warp_id;
    unsigned active_mask;
    unsigned mask_lt;
    unsigned mask_le;
    unsigned mask_gt;
    int popcount;
    int ballot_count;
    int shuffled_down;
    int shuffled_up;
};

__global__ void collect_warp_results(WarpResults *results)
{
    const int lane = harness::lane_id();
    WarpResults &out = results[lane];

    out.lane_id = lane;
    out.warp_id_in_block = harness::warp_id_in_block();
    out.block_warp_id = harness::block_warp_id();
    out.global_warp_id = harness::global_warp_id();
    out.active_mask = harness::active_lane_mask();
    out.mask_lt = harness::lane_mask_lt();
    out.mask_le = harness::lane_mask_le();
    out.mask_gt = harness::lane_mask_gt();
    out.popcount = harness::popcount(harness::kFullWarpMask);
    out.ballot_count = harness::ballot_count(
        harness::kFullWarpMask,
        lane % 2 == 0);
    out.shuffled_down = harness::shfl_down(
        lane, 1, harness::kFullWarpMask);
    out.shuffled_up = harness::shfl_up(
        lane, 1, harness::kFullWarpMask);
}

__global__ void collect_warp_reductions(
    int *sum_result,
    int *max_result)
{
    const int lane = harness::lane_id();
    const int value = lane + 1;

    const int sum = harness::warp_reduce_sum(value);
    const int max = harness::warp_reduce_max(value);

    if (lane == 0) {
        *sum_result = sum;
        *max_result = max;
    }
}

int failures = 0;

#define EXPECT(condition)                                                       \
    do {                                                                        \
        if (!(condition)) {                                                     \
            std::printf("  FAIL (line %d): %s\n", __LINE__, #condition);       \
            ++failures;                                                         \
        }                                                                       \
    } while (0)

}  // namespace

int main()
{
    std::printf("warp primitives\n");

    harness::DeviceBuffer<WarpResults> results(harness::kWarpSize);
    collect_warp_results<<<1, harness::kWarpSize>>>(results.data());
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<WarpResults> host_results(harness::kWarpSize);
    results.download(host_results.data());

    for (int lane = 0; lane < harness::kWarpSize; ++lane) {
        const WarpResults &out = host_results[lane];

        EXPECT(out.lane_id == lane);
        EXPECT(out.warp_id_in_block == 0);
        EXPECT(out.block_warp_id == 0);
        EXPECT(out.global_warp_id == 0);
        EXPECT(out.active_mask == harness::kFullWarpMask);
        EXPECT(out.popcount == harness::kWarpSize);
        EXPECT(out.ballot_count == harness::kWarpSize / 2);
        EXPECT(out.mask_lt == (lane == 0 ? 0u : (1u << lane) - 1u));
        EXPECT(out.mask_le ==
               (lane == harness::kWarpSize - 1
                    ? harness::kFullWarpMask
                    : (2u << lane) - 1u));
        EXPECT(out.mask_gt ==
               (harness::kFullWarpMask ^ out.mask_le));

        if (lane < harness::kWarpSize - 1) {
            EXPECT(out.shuffled_down == lane + 1);
        } else {
            EXPECT(out.shuffled_down == lane);
        }

        if (lane > 0) {
            EXPECT(out.shuffled_up == lane - 1);
        } else {
            EXPECT(out.shuffled_up == lane);
        }
    }

    harness::DeviceBuffer<int> sum(1);
    harness::DeviceBuffer<int> max(1);
    collect_warp_reductions<<<1, harness::kWarpSize>>>(
        sum.data(),
        max.data());
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    int host_sum = -1;
    int host_max = -1;
    sum.download(&host_sum);
    max.download(&host_max);

    EXPECT(host_sum == 528);
    EXPECT(host_max == 32);

    if (failures == 0) {
        std::printf("all tests passed\n");
        return 0;
    }

    std::printf("%d test(s) failed\n", failures);
    return 1;
}
