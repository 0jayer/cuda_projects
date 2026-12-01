#pragma once

#include <cstddef>
#include <string>

#include <cuda_runtime.h>

#include <harness/check/check.cuh>

namespace harness {

// Plain facts about one GPU. No behavior.
struct DeviceInfo {
    int device = 0;
    std::string name;
    int cc_major = 0;
    int cc_minor = 0;
    int sm_count = 0;
    std::size_t total_memory_bytes = 0;
    std::size_t free_memory_bytes = 0;   // use this for "will it fit" checks
    std::size_t l2_cache_bytes = 0;
    int memory_bus_width_bits = 0;
    int memory_clock_khz = 0;            // 0 = runtime did not provide it
};

namespace detail {

// Required attribute: throws on failure.
inline int attribute(cudaDeviceAttr attr, int device)
{
    int value = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&value, attr, device));
    return value;
}

// Optional attribute: returns 0 on failure and clears the runtime error state.
inline int optional_attribute(cudaDeviceAttr attr, int device)
{
    int value = 0;
    if (cudaDeviceGetAttribute(&value, attr, device) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return value;
}

}  // namespace detail

inline DeviceInfo query_device(int device = 0)
{
    CUDA_CHECK(cudaSetDevice(device));  // cudaMemGetInfo reports on the current device

    DeviceInfo info;
    info.device = device;

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    info.name = prop.name;
    info.total_memory_bytes = prop.totalGlobalMem;

    info.cc_major = detail::attribute(cudaDevAttrComputeCapabilityMajor, device);
    info.cc_minor = detail::attribute(cudaDevAttrComputeCapabilityMinor, device);
    info.sm_count = detail::attribute(cudaDevAttrMultiProcessorCount, device);
    info.l2_cache_bytes =
        static_cast<std::size_t>(detail::attribute(cudaDevAttrL2CacheSize, device));
    info.memory_bus_width_bits = detail::attribute(cudaDevAttrGlobalMemoryBusWidth, device);
    info.memory_clock_khz = detail::optional_attribute(cudaDevAttrMemoryClockRate, device);

    std::size_t free_bytes = 0, total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    info.free_memory_bytes = free_bytes;

    return info;
}

// Informational only. For GDDR7 this may be off, so never use it as the
// denominator of "fraction of peak". Use the measured peak for that.
inline double theoretical_peak_gbs(const DeviceInfo &info)
{
    // kHz -> Hz, x2 double data rate, bits -> bytes, B/s -> GB/s
    return 2.0 * info.memory_clock_khz * 1e3 * (info.memory_bus_width_bits / 8.0) / 1e9;
}

}  // namespace harness