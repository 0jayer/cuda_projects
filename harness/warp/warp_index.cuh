#pragma once

#include <cuda_runtime.h>

#include <harness/warp/warp_config.cuh>

namespace harness {

// Assumes a 1D thread block. A 2D layout gets its own header (e.g. warp_index_2d.cuh).
__device__ __forceinline__ int lane_id() { return threadIdx.x & (kWarpSize - 1); }
__device__ __forceinline__ int warp_id_in_block() { return threadIdx.x / kWarpSize; }
__device__ __forceinline__ int global_warp_id()
{
    return (blockIdx.x * blockDim.x + threadIdx.x) / kWarpSize;
}

}  // namespace harness