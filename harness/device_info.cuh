#pragma once

#include <cstddef>
#include <string>
#include <cstdio>

#include <cuda_runtime.h>

#include <harness/check.cuh>

namespace harness {

    // Plain facts about one GPU. No behavior, just data.
    struct DeviceInfo {
        int device = 0;
        std::string name;
        int sm_count = 0;
        std::size_t total_memory_bytes = 0;
        std::size_t l2_cache_bytes = 0;
        int memory_bus_width_bits = 0;
        int memory_clock_khz = 0;
        double peak_bandwidth_gbs = 0.0;   // theoretical peak, in GB/s
        bool peak_is_override = false;     // true if it was given instead of computed
    };

    inline DeviceInfo query_device(int device = 0, double peak_override_gbs = 0.0)
    {
        DeviceInfo info;
        info.device = device;

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
        info.name = prop.name;
        info.total_memory_bytes = prop.totalGlobalMem;

        int value = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&value, cudaDevAttrMultiProcessorCount, device));
        info.sm_count = value;
        CUDA_CHECK(cudaDeviceGetAttribute(&value, cudaDevAttrL2CacheSize, device));
        info.l2_cache_bytes = static_cast<std::size_t>(value);
        CUDA_CHECK(cudaDeviceGetAttribute(&value, cudaDevAttrGlobalMemoryBusWidth, device));
        info.memory_bus_width_bits = value;
        CUDA_CHECK(cudaDeviceGetAttribute(&value, cudaDevAttrMemoryClockRate, device));
        info.memory_clock_khz = value;

        if (peak_override_gbs > 0.0) {
            info.peak_bandwidth_gbs = peak_override_gbs;
            info.peak_is_override = true;
        } else {
            // clock is in kHz, bus width in bits; x2 because memory transfers
            // twice per clock (double data rate); /8 turns bits into bytes.
            info.peak_bandwidth_gbs =
                2.0 * info.memory_clock_khz * 1e3 * (info.memory_bus_width_bits / 8.0) / 1e9;
        }

        return info;
    }

    // Prints a short summary. The benchmark will call this at startup so every
    // results file records which GPU and which peak bandwidth were used.
    inline void print_device_info(const DeviceInfo &info, FILE *out = stdout)
    {
        std::fprintf(out, "GPU %d: %s\n", info.device, info.name.c_str());
        std::fprintf(out, "  SMs:            %d\n", info.sm_count);
        std::fprintf(out, "  memory:         %.2f GiB\n",
                    info.total_memory_bytes / (1024.0 * 1024.0 * 1024.0));
        std::fprintf(out, "  L2 cache:       %.2f MiB\n",
                    info.l2_cache_bytes / (1024.0 * 1024.0));
        std::fprintf(out, "  memory bus:     %d bits\n", info.memory_bus_width_bits);
        std::fprintf(out, "  peak bandwidth: %.1f GB/s (%s)\n", info.peak_bandwidth_gbs,
                    info.peak_is_override ? "override"
                                        : "computed from memory clock and bus width");
    }

}  // namespace harness