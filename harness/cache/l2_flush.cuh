#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include <cuda_runtime.h>

#include <harness/buffer/device_buffer.cuh>
#include <harness/check/check.cuh>

namespace harness {

namespace detail {

inline std::size_t l2_flush_word_count(std::size_t bytes)
{
    if (bytes == 0) {
        throw std::invalid_argument("L2 flush scratch size must be greater than zero");
    }

    constexpr std::size_t word_size = sizeof(std::uint32_t);
    return bytes / word_size + (bytes % word_size != 0 ? 1 : 0);
}

inline std::size_t recommended_l2_flush_bytes()
{
    int device = 0;
    int l2_bytes = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(
        &l2_bytes, cudaDevAttrL2CacheSize, device));
    if (l2_bytes <= 0) {
        throw std::runtime_error("CUDA device reported an invalid L2 cache size");
    }

    const std::size_t cache_bytes = static_cast<std::size_t>(l2_bytes);
    if (cache_bytes > std::numeric_limits<std::size_t>::max() / 2) {
        throw std::overflow_error("recommended L2 flush scratch size overflowed");
    }
    return cache_bytes * 2;
}

template <typename UInt>
__global__ void l2_eviction_kernel(UInt *scratch, std::size_t element_count)
{
    const std::size_t first =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride =
        static_cast<std::size_t>(blockDim.x) * gridDim.x;

    for (std::size_t index = first; index < element_count;) {
        scratch[index] += UInt{1};
        if (element_count - index <= stride) {
            break;
        }
        index += stride;
    }
}

}  // namespace detail

class L2FlushHook {
public:
    L2FlushHook()
        : L2FlushHook(detail::recommended_l2_flush_bytes())
    {
    }

    explicit L2FlushHook(std::size_t scratch_bytes)
        : scratch_(detail::l2_flush_word_count(scratch_bytes))
    {
        CUDA_CHECK(cudaMemset(scratch_.data(), 0, scratch_.bytes()));
    }

    std::size_t scratch_bytes() const noexcept
    {
        return scratch_.bytes();
    }

    void operator()(cudaStream_t stream, std::size_t)
    {
        constexpr unsigned int threads_per_block = 256;
        constexpr std::size_t max_blocks = 65535;

        const std::size_t element_count = scratch_.size();
        const std::size_t required_blocks =
            element_count / threads_per_block +
            (element_count % threads_per_block != 0 ? 1 : 0);
        const unsigned int block_count = static_cast<unsigned int>(
            std::min(required_blocks, max_blocks));

        detail::l2_eviction_kernel<<<block_count, threads_per_block, 0, stream>>>(
            scratch_.data(), element_count);
        CUDA_CHECK_LAST();
    }

private:
    DeviceBuffer<std::uint32_t> scratch_;
};

}  // namespace harness
