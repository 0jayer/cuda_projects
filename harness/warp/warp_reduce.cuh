#pragma once

#include <cuda_runtime.h>

#include <harness/warp/warp_config.cuh>

namespace harness {

// Rules: every lane of the warp calls together; inactive lanes pass the
// operator's identity value; early exits must be warp-uniform.

// Reduces within groups of Width lanes. Result valid in the first lane of each group.
template <int Width = kWarpSize, typename T, typename Op>
__device__ __forceinline__ T warp_reduce(T v, Op op)
{
    static_assert(Width >= 2 && Width <= kWarpSize &&
                      (Width & (Width - 1)) == 0,
                  "Width must be a power of two in [2, 32]");
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1)
        v = op(v, __shfl_down_sync(kFullWarpMask, v, offset, Width));
    return v;
}

// Same, but the result is valid in every lane of the group (bit-identical across lanes).
template <int Width = kWarpSize, typename T, typename Op>
__device__ __forceinline__ T warp_allreduce(T v, Op op)
{
    static_assert(Width >= 2 && Width <= kWarpSize &&
                      (Width & (Width - 1)) == 0,
                  "Width must be a power of two in [2, 32]");
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1)
        v = op(v, __shfl_xor_sync(kFullWarpMask, v, offset, Width));
    return v;
}

}  // namespace harness