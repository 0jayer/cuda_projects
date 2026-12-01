#pragma once

#include <cstdio>

#include <harness/device_info/device_info.cuh>

namespace harness {

inline void print_device_info(const DeviceInfo &d, FILE *out = stdout)
{
    if (!out) {
        return;
    }
    constexpr double GiB = 1024.0 * 1024.0 * 1024.0;
    constexpr double MiB = 1024.0 * 1024.0;

    std::fprintf(out, "GPU %d: %s (sm_%d%d)\n", d.device, d.name.c_str(), d.cc_major, d.cc_minor);
    std::fprintf(out, "  SMs:         %d\n", d.sm_count);
    std::fprintf(out, "  memory:      %.2f GiB total, %.2f GiB free\n",
                 d.total_memory_bytes / GiB, d.free_memory_bytes / GiB);
    std::fprintf(out, "  L2 cache:    %.2f MiB\n", d.l2_cache_bytes / MiB);
    std::fprintf(out, "  memory bus:  %d bits\n", d.memory_bus_width_bits);
    if (d.memory_clock_khz > 0) {
        std::fprintf(out, "  peak (theory, informational): %.1f GB/s\n", theoretical_peak_gbs(d));
    }
}

}  // namespace harness