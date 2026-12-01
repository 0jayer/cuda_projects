#include <cstdio>
#include <string>
#include <type_traits>

#include <harness/profiling/nvtx_range.cuh>

static_assert(!std::is_copy_constructible<harness::NvtxRange>::value,
    "NVTX ranges must not be copied");
static_assert(!std::is_move_constructible<harness::NvtxRange>::value,
    "NVTX ranges must remain on the thread where they were pushed");

namespace {

void test_nested_ranges()
{
    harness::NvtxRange phase("harness.nvtx_range.phase");
    {
        harness::NvtxRange operation("harness.nvtx_range.operation");
    }
}

void test_dynamic_name()
{
    const std::string name = "harness.nvtx_range.dynamic";
    harness::NvtxRange range(name);
}

}  // namespace

int main()
{
    test_nested_ranges();
    test_dynamic_name();
    std::printf("NVTX range smoke test passed\n");
    return 0;
}