// test_device_info.cu
#include <cstdio>

#include <harness/check.cuh>
#include <harness/device_info.cuh>

static int failures = 0;

#define EXPECT(cond)                                                    \
    do {                                                                \
        if (!(cond)) {                                                  \
            printf("  FAIL (line %d): %s\n", __LINE__, #cond);          \
            ++failures;                                                 \
        }                                                               \
    } while (0)

static void test_query_gives_sane_values()
{
    printf("query_device(0) gives sane values\n");
    harness::DeviceInfo info = harness::query_device(0);

    printf("  name:             %s\n", info.name.c_str());
    printf("  SMs:              %d\n", info.sm_count);
    printf("  total memory:     %.2f GiB\n", info.total_memory_bytes / (1024.0 * 1024.0 * 1024.0));
    printf("  L2 cache:         %.2f MiB\n", info.l2_cache_bytes / (1024.0 * 1024.0));
    printf("  memory bus width: %d bits\n", info.memory_bus_width_bits);
    printf("  memory clock:     %d kHz\n", info.memory_clock_khz);

    // Preview of step 2: peak = 2 (double data rate) x clock x bus width in bytes.
    double preview_gbs = 2.0 * info.memory_clock_khz * 1e3 * (info.memory_bus_width_bits / 8.0) / 1e9;
    printf("  naive peak preview: %.1f GB/s (your card's spec is about 448)\n", preview_gbs);

    EXPECT(!info.name.empty());
    EXPECT(info.sm_count > 0);
    EXPECT(info.total_memory_bytes > 0);
    EXPECT(info.l2_cache_bytes > 0);
    EXPECT(info.memory_bus_width_bits > 0);
    EXPECT(info.memory_clock_khz > 0);
}

static void test_query_is_repeatable()
{
    printf("querying twice gives the same answer\n");
    harness::DeviceInfo a = harness::query_device(0);
    harness::DeviceInfo b = harness::query_device(0);
    EXPECT(a.name == b.name);
    EXPECT(a.sm_count == b.sm_count);
    EXPECT(a.total_memory_bytes == b.total_memory_bytes);
    EXPECT(a.l2_cache_bytes == b.l2_cache_bytes);
    EXPECT(a.memory_bus_width_bits == b.memory_bus_width_bits);
    EXPECT(a.memory_clock_khz == b.memory_clock_khz);
}

static void test_invalid_device_throws()
{
    printf("a device that does not exist throws\n");
    bool threw = false;
    bool oom = true;
    try {
        harness::query_device(9999);
    } catch (const harness::CudaError &e) {
        threw = true;
        oom = e.out_of_memory();
        printf("  message: %s\n", e.what());
    }
    cudaGetLastError();   // clear the recorded error
    EXPECT(threw);
    EXPECT(!oom);
}

static void test_peak_bandwidth()
{
    printf("peak bandwidth: computed, and the override wins\n");

    harness::DeviceInfo computed = harness::query_device(0);
    printf("  computed: %.1f GB/s\n", computed.peak_bandwidth_gbs);
    EXPECT(computed.peak_bandwidth_gbs > 0.0);
    EXPECT(!computed.peak_is_override);

    harness::DeviceInfo overridden = harness::query_device(0, 123.0);
    EXPECT(overridden.peak_bandwidth_gbs == 123.0);
    EXPECT(overridden.peak_is_override);
}

static std::string capture_print(const harness::DeviceInfo &info)
{
    FILE *f = std::tmpfile();
    harness::print_device_info(info, f);
    std::rewind(f);

    std::string text;
    char buffer[256];
    while (std::fgets(buffer, sizeof(buffer), f))
        text += buffer;
    std::fclose(f);
    return text;
}

static void test_print()
{
    printf("print_device_info shows the name and where the peak came from\n");

    harness::DeviceInfo computed = harness::query_device(0);
    std::string text = capture_print(computed);
    printf("%s", text.c_str());
    EXPECT(text.find(computed.name) != std::string::npos);
    EXPECT(text.find("computed") != std::string::npos);
    EXPECT(text.find("override") == std::string::npos);

    harness::DeviceInfo overridden = harness::query_device(0, 123.0);
    std::string text2 = capture_print(overridden);
    EXPECT(text2.find("override") != std::string::npos);
    EXPECT(text2.find("123.0") != std::string::npos);
}

int main()
{
    test_query_gives_sane_values();
    test_query_is_repeatable();
    test_invalid_device_throws();
    test_peak_bandwidth();
    test_print();

    if (failures == 0) {
        printf("all tests passed\n");
        return 0;
    }
    printf("%d check(s) failed\n", failures);
    return 1;
}