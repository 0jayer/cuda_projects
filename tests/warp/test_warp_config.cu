#include <cstdio>

#include <harness/warp/warp_config.cuh>

namespace {

int failures = 0;

#define EXPECT(condition)                                                       \
    do {                                                                        \
        if (!(condition)) {                                                     \
            std::printf("  FAIL (line %d): %s\n", __LINE__, #condition);        \
            ++failures;                                                         \
        }                                                                       \
    } while (0)

void test_warp_constants()
{
    std::printf("warp size and full mask constants\n");
    EXPECT(harness::kWarpSize == 32);
    EXPECT(harness::kFullWarpMask == 0xffffffffu);
}

void test_valid_widths()
{
    std::printf("valid widths are powers of two from 2 through 32\n");
    for (int width = 2; width <= harness::kWarpSize; width *= 2) {
        EXPECT(harness::is_valid_width(width));
    }

    EXPECT(!harness::is_valid_width(-2));
    EXPECT(!harness::is_valid_width(0));
    EXPECT(!harness::is_valid_width(1));
    EXPECT(!harness::is_valid_width(3));
    EXPECT(!harness::is_valid_width(6));
    EXPECT(!harness::is_valid_width(31));
    EXPECT(!harness::is_valid_width(33));
    EXPECT(!harness::is_valid_width(64));
}

}  // namespace

int main()
{
    test_warp_constants();
    test_valid_widths();

    if (failures == 0) {
        std::printf("all tests passed\n");
        return 0;
    }
    std::printf("%d test(s) failed\n", failures);
    return 1;
}
