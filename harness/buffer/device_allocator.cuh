#pragma once

#include <cstddef>

#include <cuda_runtime.h>

#include <harness/check/check.cuh>

namespace harness {

// Allocation policy. A new strategy (async pool, managed memory) is a new struct
// with the same two functions; DeviceBuffer never changes.
struct CudaMallocAllocator {
    static void *allocate(std::size_t bytes)
    {
        void *ptr = nullptr;
        try {
            CUDA_CHECK(cudaMalloc(&ptr, bytes));
        } catch (const CudaError &e) {
            if (e.out_of_memory()) (void)cudaGetLastError();  // don't leak into later checks
            throw;
        }
        return ptr;
    }

    static void release(void *ptr) noexcept { cudaFree(ptr); }
};

}  // namespace harness