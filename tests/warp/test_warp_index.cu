#include <cstddef>
#include <cstdio>
#include <vector>

#include <harness/buffer/device_buffer.cuh>
#include <harness/buffer/device_transfer.cuh>
#include <harness/check/check.cuh>
#include <harness/warp/warp_index.cuh>

namespace {

constexpr int kThreadsPerBlock = 64;
constexpr int kBlockCount = 2;
constexpr int kThreadCount = kThreadsPerBlock * kBlockCount;

struct WarpIndexResult {
    int lane;
    int warp_in_block;
    int global_warp;
};

__global__ void collect_warp_indices(WarpIndexResult *results)
{
    const int global_thread = blockIdx.x * blockDim.x + threadIdx.x;
    WarpIndexResult &result = results[global_thread];
    result.lane = harness::lane_id();
    result.warp_in_block = harness::warp_id_in_block();
    result.global_warp = harness::global_warp_id();
}

int failures = 0;

#define EXPECT(condition)                                                       \
    do {                                                                        \
        if (!(condition)) {                                                     \
            std::printf("  FAIL (line %d): %s\n", __LINE__, #condition);        \
            ++failures;                                                         \
        }                                                                       \
    } while (0)

void test_index_helpers()
{
    std::printf("lane and warp indices for 1D blocks\n");

    harness::DeviceBuffer<WarpIndexResult> device_results(kThreadCount);
    collect_warp_indices<<<kBlockCount, kThreadsPerBlock>>>(
        device_results.data());
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<WarpIndexResult> results;
    harness::download(device_results, results);

    for (int thread = 0; thread < kThreadCount; ++thread) {
        const int thread_in_block = thread % kThreadsPerBlock;
        EXPECT(results[thread].lane == thread_in_block % harness::kWarpSize);
        EXPECT(results[thread].warp_in_block ==
               thread_in_block / harness::kWarpSize);
        EXPECT(results[thread].global_warp == thread / harness::kWarpSize);
    }
}

}  // namespace

int main()
{
    test_index_helpers();

    if (failures == 0) {
        std::printf("all tests passed\n");
        return 0;
    }
    std::printf("%d test(s) failed\n", failures);
    return 1;
}
