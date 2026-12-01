#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include <harness/buffer/device_buffer.cuh>
#include <harness/buffer/device_transfer.cuh>

static int failures = 0;

#define EXPECT(condition)                                                       \
    do {                                                                        \
        if (!(condition)) {                                                     \
            std::printf("  FAIL (line %d): %s\n", __LINE__, #condition);        \
            ++failures;                                                         \
        }                                                                       \
    } while (0)

static void test_empty_buffer_no_ops()
{
    std::printf("empty-buffer transfers are no-ops\n");

    harness::DeviceBuffer<int> buffer;
    harness::upload(buffer, static_cast<const int *>(nullptr));
    harness::download(buffer, static_cast<int *>(nullptr));
    harness::fill_zero(buffer);

    std::vector<int> output(5, -1);
    harness::download(buffer, output);
    EXPECT(output.empty());
}

static void test_pointer_transfers()
{
    std::printf("raw-pointer upload and download\n");

    const int input[] = {1, 2, 3, 4, 5};
    harness::DeviceBuffer<int> buffer(5);
    harness::upload(buffer, input);

    int output[5] = {};
    harness::download(buffer, output);
    for (std::size_t i = 0; i < 5; ++i) {
        EXPECT(output[i] == input[i]);
    }
}

static void test_vector_transfers()
{
    std::printf("vector upload and download\n");

    const std::vector<int> input = {10, 20, 30, 40};
    harness::DeviceBuffer<int> buffer(input.size());
    harness::upload(buffer, input);

    std::vector<int> output;
    harness::download(buffer, output);
    EXPECT(output == input);

    bool threw = false;
    try {
        harness::upload(buffer, std::vector<int>(3));
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    EXPECT(threw);
}

static void test_null_host_pointers()
{
    std::printf("null pointers are rejected for non-empty buffers\n");

    harness::DeviceBuffer<int> buffer(4);
    bool upload_threw = false;
    bool download_threw = false;

    try {
        harness::upload(buffer, static_cast<const int *>(nullptr));
    } catch (const std::invalid_argument &) {
        upload_threw = true;
    }

    try {
        harness::download(buffer, static_cast<int *>(nullptr));
    } catch (const std::invalid_argument &) {
        download_threw = true;
    }

    EXPECT(upload_threw);
    EXPECT(download_threw);
}

static void test_fill_zero()
{
    std::printf("fill_zero clears the device buffer\n");

    const std::vector<int> input = {7, 8, 9};
    harness::DeviceBuffer<int> buffer(input.size());
    harness::upload(buffer, input);
    harness::fill_zero(buffer);

    std::vector<int> output;
    harness::download(buffer, output);
    EXPECT(output == std::vector<int>(input.size(), 0));
}

int main()
{
    test_empty_buffer_no_ops();
    test_pointer_transfers();
    test_vector_transfers();
    test_null_host_pointers();
    test_fill_zero();

    if (failures == 0) {
        std::printf("all tests passed\n");
        return 0;
    }
    std::printf("%d test(s) failed\n", failures);
    return 1;
}
