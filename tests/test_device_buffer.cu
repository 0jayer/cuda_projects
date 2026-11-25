#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <utility>
#include <vector>

#include <harness/check.cuh>
#include <harness/device_buffer.cuh>
#include <numeric>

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

static harness::DeviceBuffer<int> make_filled(int n)
{
    std::vector<int> host(n);
    std::iota(host.begin(), host.end(), 0);
    harness::DeviceBuffer<int> buffer(n);
    buffer.upload(host.data());
    return buffer;
}

static void test_return_and_container()
{
    std::printf("buffers can be returned and stored in a vector\n");

    harness::DeviceBuffer<int> returned = make_filled(100);
    std::vector<int> out(100, -1);
    returned.download(out.data());
    EXPECT(out[0] == 0);
    EXPECT(out[99] == 99);

    std::vector<harness::DeviceBuffer<int>> buffers;
    for (int i = 0; i < 8; ++i) {      // enough pushes to force the vector to regrow and move
        buffers.emplace_back(100);
    }
    EXPECT(buffers.size() == 8);
    for (const auto &b : buffers) {
        EXPECT(b.data() != nullptr);
    }
    
}

static void test_size_overflow()
{
    std::printf("a size whose byte count would wrap around throws\n");

    bool threw = false;
    try {
        harness::DeviceBuffer<double> huge(SIZE_MAX / 2);
    } catch (const std::overflow_error &) {
        threw = true;
    }
    EXPECT(threw);
}

static std::size_t free_bytes()
{
    std::size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    return free_b;
}

static void test_memory_is_freed()
{
    std::printf("memory is returned when a buffer goes out of scope\n");

    const std::size_t mib = 1024 * 1024;
    const std::size_t before = free_bytes();
    std::size_t during = 0;
    {
        harness::DeviceBuffer<char> buffer(256 * mib);
        during = free_bytes();
    }
    const std::size_t after = free_bytes();

    EXPECT(during + 200 * mib <= before);   // loose margins: the driver may hold back a little
    EXPECT(after + 64 * mib >= before);
}

static void test_vector_overloads()
{
    std::printf("vector upload and download\n");

    const std::vector<int> input = {10, 20, 30, 40};
    harness::DeviceBuffer<int> buffer(input.size());
    buffer.upload(input);

    std::vector<int> output;          // starts empty: download must resize it
    buffer.download(output);
    EXPECT(output == input);

    bool threw = false;
    try {
        buffer.upload(std::vector<int>(3));    // wrong size
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    EXPECT(threw);

    harness::DeviceBuffer<int> empty;
    std::vector<int> empty_out(5, -1);
    empty.download(empty_out);
    EXPECT(empty_out.empty());
}

int main()
{
    test_empty_buffer();
    test_upload_download_and_size();
    test_fill_zero();
    test_move_constructor();
    test_move_assignment();
    test_return_and_container();
    test_memory_is_freed();
    test_null_host_pointers();
    test_size_overflow();
    test_vector_overloads();
    test_out_of_memory_exception();

    if (failures == 0) {
        std::printf("all tests passed\n");
        return 0;
    }

    std::printf("%d test(s) failed\n", failures);
    return 1;
}