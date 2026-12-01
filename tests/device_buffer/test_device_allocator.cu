#include <cstddef>
#include <cstdint>
#include <cstdio>

#include <harness/buffer/device_allocator.cuh>
#include <harness/check/check.cuh>

static int failures = 0;

#define EXPECT(condition)                                                       \
    do {                                                                        \
        if (!(condition)) {                                                     \
            std::printf("  FAIL (line %d): %s\n", __LINE__, #condition);        \
            ++failures;                                                         \
        }                                                                       \
    } while (0)

static void test_allocate_and_release()
{
    std::printf("CUDA allocator allocates and releases device memory\n");

    void *ptr = harness::CudaMallocAllocator::allocate(1024);
    EXPECT(ptr != nullptr);
    harness::CudaMallocAllocator::release(ptr);
}

static void test_out_of_memory_exception()
{
    std::printf("allocation failure throws CudaError and is marked as OOM\n");

    bool threw = false;
    bool out_of_memory = false;

    try {
        (void)harness::CudaMallocAllocator::allocate(std::size_t(1) << 50);
    } catch (const harness::CudaError &error) {
        threw = true;
        out_of_memory = error.out_of_memory();
    }

    EXPECT(threw);
    EXPECT(out_of_memory);
}

int main()
{
    test_allocate_and_release();
    test_out_of_memory_exception();

    if (failures == 0) {
        std::printf("all tests passed\n");
        return 0;
    }

    std::printf("%d test(s) failed\n", failures);
    return 1;
}
