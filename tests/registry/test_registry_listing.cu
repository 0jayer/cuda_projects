#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include <harness/registry/registry.hpp>
#include <harness/registry/registry_listing.hpp>

namespace {

struct ListingInterface {
    virtual ~ListingInterface() = default;
};

struct ListingImplementation final : ListingInterface {};

struct EmptyListingInterface {
    virtual ~EmptyListingInterface() = default;
};

int failures = 0;

#define EXPECT(condition)                                                       \
    do {                                                                        \
        if (!(condition)) {                                                     \
            std::printf("  FAIL (line %d): %s\n", __LINE__, #condition);        \
            ++failures;                                                         \
        }                                                                       \
    } while (0)

void test_default_order_is_alphabetical()
{
    std::printf("ordered_names sorts names alphabetically by default\n");

    auto &registry = harness::Registry<ListingInterface>::instance();
    EXPECT(registry.register_factory(
        "zeta", [] { return std::make_unique<ListingImplementation>(); }));
    EXPECT(registry.register_factory(
        "Alpha", [] { return std::make_unique<ListingImplementation>(); }));
    EXPECT(registry.register_factory(
        "beta", [] { return std::make_unique<ListingImplementation>(); }));

    const std::vector<std::string> names = harness::ordered_names(registry);
    EXPECT(names.size() == 3);
    EXPECT(names[0] == "Alpha");
    EXPECT(names[1] == "beta");
    EXPECT(names[2] == "zeta");
}

void test_custom_order()
{
    std::printf("ordered_names accepts a custom comparator\n");

    const auto names = harness::ordered_names(
        harness::Registry<ListingInterface>::instance(),
        std::greater<std::string>{});

    EXPECT(names.size() == 3);
    EXPECT(names[0] == "zeta");
    EXPECT(names[1] == "beta");
    EXPECT(names[2] == "Alpha");
}

void test_empty_registry()
{
    std::printf("an empty registry produces an empty listing\n");

    const auto names =
        harness::ordered_names(harness::Registry<EmptyListingInterface>::instance());
    EXPECT(names.empty());
}

}  // namespace

int main()
{
    test_default_order_is_alphabetical();
    test_custom_order();
    test_empty_registry();

    if (failures == 0) {
        std::printf("all tests passed\n");
        return 0;
    }
    std::printf("%d test(s) failed\n", failures);
    return 1;
}
