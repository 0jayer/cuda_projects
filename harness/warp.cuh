// warp.cuh
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace harness {

constexpr int kWarpSize = 32;
constexpr unsigned kFullWarpMask = 0xffffffffu;

__device__ __forceinline__ int lane_id()
{
    return threadIdx.x & (kWarpSize - 1);
}

__device__ __forceinline__ int warp_id_in_block()
{
    return threadIdx.x / kWarpSize;
}

__device__ __forceinline__ int block_warp_id()
{
    return (threadIdx.x + blockIdx.x * blockDim.x) / kWarpSize;
}

__device__ __forceinline__ int global_warp_id()
{
    int global_thread = static_cast<int>(
        (blockIdx.x * blockDim.x) + threadIdx.x);
    return global_thread / kWarpSize;
}

__device__ __forceinline__ unsigned lane_mask_lt()
{
    return (1u << lane_id()) - 1u;
}

__device__ __forceinline__ unsigned lane_mask_le()
{
    if (lane_id() == kWarpSize - 1) {
        return kFullWarpMask;
    }
    return (2u << lane_id()) - 1u;
}

__device__ __forceinline__ unsigned lane_mask_gt()
{
    return kFullWarpMask ^ lane_mask_le();
}

__device__ __forceinline__ unsigned active_lane_mask()
{
    return __activemask();
}

__device__ __forceinline__ int popcount(unsigned mask)
{
    return __popc(mask);
}

__device__ __forceinline__ int ballot_count(
    unsigned active_mask,
    bool predicate)
{
    return popcount(__ballot_sync(active_mask, predicate));
}

template <typename T>
__device__ __forceinline__ T shfl_down(
    T value,
    unsigned offset,
    unsigned mask = kFullWarpMask)
{
    return __shfl_down_sync(mask, value, offset);
}

template <typename T>
__device__ __forceinline__ T shfl_up(
    T value,
    unsigned offset,
    unsigned mask = kFullWarpMask)
{
    return __shfl_up_sync(mask, value, offset);
}

template <typename T>
__device__ __forceinline__ T warp_reduce_sum(
    T value,
    unsigned mask = kFullWarpMask)
{
    for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
        T other = shfl_down(value, offset, mask);

        int source_lane = lane_id() + offset;
        if (source_lane < kWarpSize &&
            (mask & (1u << lane_id())) &&
            (mask & (1u << source_lane))) {
            value += other;
        }
    }
    return value;
}

template <typename T>
__device__ __forceinline__ T warp_reduce_max(
    T value,
    unsigned mask = kFullWarpMask)
{
    for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
        T other = shfl_down(value, offset, mask);

        int source_lane = lane_id() + offset;
        if (source_lane < kWarpSize &&
            (mask & (1u << lane_id())) &&
            (mask & (1u << source_lane))) {
            value = value > other ? value : other;
        }
    }
    return value;
}

}  // namespace harness