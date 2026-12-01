#include <cstddef>
#include <cstdio>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <harness/buffer/device_buffer.cuh>

static int failures = 0;

#define EXPECT(condition)                                                       \
    do {                                                                        \
        if (!(condition)) {                                                     \
            std::printf("  FAIL (line %d): %s\n", __LINE__, #condition);        \
            ++failures;                                                         \
        }                                                                       \
    } while (0)

struct TrackingAllocator {
    static inline std::size_t allocation_count = 0;
    static inline std::size_t release_count = 0;
    static inline std::size_t last_allocation_size = 0;

    static void *allocate(std::size_t bytes)
    {
        ++allocation_count;
        last_allocation_size = bytes;
        return ::operator new(bytes);
    }

    static void release(void *ptr) noexcept
    {
        ++release_count;
        ::operator delete(ptr);
    }

    static void reset()
    {
        allocation_count = 0;
        release_count = 0;
        last_allocation_size = 0;
    }
};

using TestBuffer = harness::DeviceBuffer<int, TrackingAllocator>;

static_assert(!std::is_copy_constructible_v<TestBuffer>);
static_assert(!std::is_copy_assignable_v<TestBuffer>);
static_assert(std::is_move_constructible_v<TestBuffer>);
static_assert(std::is_move_assignable_v<TestBuffer>);

static void test_empty_buffer()
{
    std::printf("default buffer is empty and does not allocate\n");
    TrackingAllocator::reset();

    TestBuffer buffer;

    EXPECT(buffer.data() == nullptr);
    EXPECT(buffer.size() == 0);
    EXPECT(buffer.bytes() == 0);
    EXPECT(TrackingAllocator::allocation_count == 0);
}

static void test_size_and_allocation()
{
    std::printf("buffer stores its element count and allocation size\n");
    TrackingAllocator::reset();

    {
        TestBuffer buffer(5);
        EXPECT(buffer.data() != nullptr);
        EXPECT(buffer.size() == 5);
        EXPECT(buffer.bytes() == 5 * sizeof(int));
        EXPECT(TrackingAllocator::allocation_count == 1);
        EXPECT(TrackingAllocator::last_allocation_size == 5 * sizeof(int));
    }

    EXPECT(TrackingAllocator::release_count == 1);
}

static void test_move_constructor()
{
    std::printf("move constructor transfers ownership\n");
    TrackingAllocator::reset();

    {
        TestBuffer source(3);
        int *source_pointer = source.data();

        TestBuffer destination(std::move(source));

        EXPECT(destination.data() == source_pointer);
        EXPECT(destination.size() == 3);
        EXPECT(source.data() == nullptr);
        EXPECT(source.size() == 0);
        EXPECT(TrackingAllocator::release_count == 0);
    }

    EXPECT(TrackingAllocator::release_count == 1);
}

static void test_move_assignment()
{
    std::printf("move assignment releases the previous allocation\n");
    TrackingAllocator::reset();

    {
        TestBuffer source(2);
        TestBuffer destination(5);
        int *source_pointer = source.data();

        destination = std::move(source);

        EXPECT(destination.data() == source_pointer);
        EXPECT(destination.size() == 2);
        EXPECT(source.data() == nullptr);
        EXPECT(source.size() == 0);
        EXPECT(TrackingAllocator::release_count == 1);
    }

    EXPECT(TrackingAllocator::release_count == 2);
}

static TestBuffer make_buffer(std::size_t size)
{
    return TestBuffer(size);
}

static void test_return_and_container()
{
    std::printf("buffers can be returned and stored in a vector\n");
    TrackingAllocator::reset();

    {
        TestBuffer returned = make_buffer(100);
        EXPECT(returned.size() == 100);

        std::vector<TestBuffer> buffers;
        for (int i = 0; i < 8; ++i) {
            buffers.emplace_back(100);
        }

        EXPECT(buffers.size() == 8);
        for (const auto &buffer : buffers) {
            EXPECT(buffer.data() != nullptr);
            EXPECT(buffer.size() == 100);
        }
        EXPECT(TrackingAllocator::allocation_count == 9);
    }

    EXPECT(TrackingAllocator::release_count == 9);
}

static void test_size_overflow()
{
    std::printf("byte-size overflow is rejected before allocation\n");
    TrackingAllocator::reset();

    bool threw = false;
    try {
        TestBuffer huge(SIZE_MAX / sizeof(int) + 1);
    } catch (const std::overflow_error &) {
        threw = true;
    }

    EXPECT(threw);
    EXPECT(TrackingAllocator::allocation_count == 0);
}

int main()
{
    test_empty_buffer();
    test_size_and_allocation();
    test_move_constructor();
    test_move_assignment();
    test_return_and_container();
    test_size_overflow();

    if (failures == 0) {
        std::printf("all tests passed\n");
        return 0;
    }
    std::printf("%d test(s) failed\n", failures);
    return 1;
}
