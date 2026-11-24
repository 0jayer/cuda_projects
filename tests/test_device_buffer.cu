#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <utility>
#include <vector>

#include <harness/check.cuh>
#include <harness/device_buffer.cuh>

static int failures = 0;

#define EXPECT(condition)                                                       \
    do {                                                                        \
        if (!(condition)) {                                                     \
            std::printf("  FAIL (line %d): %s\n", __LINE__, #condition);       \
            ++failures;                                                         \
        }                                                                       \
    } while (0)

static void test_empty_buffer()
{
    std::printf("empty buffer\n");

    harness::DeviceBuffer<int> buffer;

    EXPECT(buffer.data() == nullptr);
    EXPECT(buffer.size() == 0);
    EXPECT(buffer.bytes() == 0);

    buffer.upload(nullptr);
    buffer.download(nullptr);
    buffer.fill_zero();
}

static void test_upload_download_and_size()
{
    std::printf("upload, download, and accessors\n");

    const std::vector<int> host_input = {1, 2, 3, 4, 5};
    harness::DeviceBuffer<int> buffer(host_input.size());

    EXPECT(buffer.data() != nullptr);
    EXPECT(buffer.size() == host_input.size());
    EXPECT(buffer.bytes() == host_input.size() * sizeof(int));

    buffer.upload(host_input.data());

    std::vector<int> host_output(host_input.size(), -1);
    buffer.download(host_output.data());

    for (std::size_t i = 0; i < host_input.size(); ++i) {
        EXPECT(host_output[i] == host_input[i]);
    }
}

static void test_fill_zero()
{
    std::printf("fill_zero\n");

    const std::vector<int> host_input = {7, 8, 9};
    harness::DeviceBuffer<int> buffer(host_input.size());
    buffer.upload(host_input.data());
    buffer.fill_zero();

    std::vector<int> host_output(host_input.size(), -1);
    buffer.download(host_output.data());

    for (int value : host_output) {
        EXPECT(value == 0);
    }
}

static void test_move_constructor()
{
    std::printf("move constructor transfers ownership\n");

    harness::DeviceBuffer<int> source(3);
    int *source_pointer = source.data();

    harness::DeviceBuffer<int> destination(std::move(source));

    EXPECT(destination.data() == source_pointer);
    EXPECT(destination.size() == 3);
    EXPECT(source.data() == nullptr);
    EXPECT(source.size() == 0);
}

static void test_move_assignment()
{
    std::printf("move assignment frees the old allocation\n");

    harness::DeviceBuffer<int> source(2);
    harness::DeviceBuffer<int> destination(5);
    int *source_pointer = source.data();

    destination = std::move(source);

    EXPECT(destination.data() == source_pointer);
    EXPECT(destination.size() == 2);
    EXPECT(source.data() == nullptr);
    EXPECT(source.size() == 0);
}

static void test_null_host_pointers()
{
    std::printf("null host pointers are rejected\n");

    harness::DeviceBuffer<int> buffer(4);
    bool upload_threw = false;
    bool download_threw = false;

    try {
        buffer.upload(nullptr);
    } catch (const std::invalid_argument &) {
        upload_threw = true;
    }

    try {
        buffer.download(nullptr);
    } catch (const std::invalid_argument &) {
        download_threw = true;
    }

    EXPECT(upload_threw);
    EXPECT(download_threw);
}

static void test_out_of_memory_exception()
{
    std::printf("allocation failure throws CudaError and is marked as OOM\n");

    bool threw = false;
    bool out_of_memory = false;

    try {
        harness::DeviceBuffer<std::uint8_t> impossible(std::size_t(1) << 50);
    } catch (const harness::CudaError &error) {
        threw = true;
        out_of_memory = error.out_of_memory();
    }

    EXPECT(threw);
    EXPECT(out_of_memory);
}

int main()
{
    test_empty_buffer();
    test_upload_download_and_size();
    test_fill_zero();
    test_move_constructor();
    test_move_assignment();
    test_null_host_pointers();
    test_out_of_memory_exception();

    if (failures == 0) {
        std::printf("all tests passed\n");
        return 0;
    }

    std::printf("%d test(s) failed\n", failures);
    return 1;
}
