#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <harness/registry.cuh>

namespace {

struct SpmvKernel {
    virtual ~SpmvKernel() = default;
    virtual int apply(int value) const = 0;
};

struct CsrScalarKernel final : SpmvKernel {
    int apply(int value) const override { return value + 1; }
};

struct CsrVectorKernel final : SpmvKernel {
    int apply(int value) const override { return value + 2; }
};

struct KvCacheKernel {
    virtual ~KvCacheKernel() = default;
    virtual int apply(int value) const = 0;
};

struct UniformKvKernel final : KvCacheKernel {
    int apply(int value) const override { return value * 2; }
};

struct ConfiguredKernel {
    virtual ~ConfiguredKernel() = default;
    virtual int value() const = 0;
};

struct AddConfiguredKernel final : ConfiguredKernel {
    explicit AddConfiguredKernel(int value) : value_(value) {}
    int value() const override { return value_; }

private:
    int value_;
};

struct DuplicateKernel {
    virtual ~DuplicateKernel() = default;
};

struct FirstDuplicate final : DuplicateKernel {};
struct SecondDuplicate final : DuplicateKernel {};

struct EmptyNameInterface {
    virtual ~EmptyNameInterface() = default;
};

struct EmptyFactoryInterface {
    virtual ~EmptyFactoryInterface() = default;
};

const bool empty_name_registration_succeeded =
    harness::Registry<EmptyNameInterface>::instance().register_factory(
        "",
        [] { return std::unique_ptr<EmptyNameInterface>{}; });
const bool empty_factory_registration_succeeded =
    harness::Registry<EmptyFactoryInterface>::instance().register_factory(
        "empty-factory",
        harness::Registry<EmptyFactoryInterface>::Factory{});

REGISTER_KERNEL(SpmvKernel, CsrScalarKernel);
REGISTER_KERNEL_NAMED(SpmvKernel, "csr-vector", CsrVectorKernel);
REGISTER_KERNEL(KvCacheKernel, UniformKvKernel);
REGISTER_KERNEL(DuplicateKernel, FirstDuplicate);

int failures = 0;

#define EXPECT(condition)                                                       \
    do {                                                                        \
        if (!(condition)) {                                                     \
            std::printf("  FAIL (line %d): %s\n", __LINE__, #condition);       \
            ++failures;                                                         \
        }                                                                       \
    } while (0)

void test_registration_and_creation()
{
    std::printf("register and create kernels by name\n");

    auto &registry = harness::Registry<SpmvKernel>::instance();
    const std::vector<std::string> names = registry.names();

    EXPECT(names.size() == 2);
    EXPECT(names[0] == "CsrScalarKernel");
    EXPECT(names[1] == "csr-vector");

    const std::unique_ptr<SpmvKernel> scalar =
        registry.create("CsrScalarKernel");
    const std::unique_ptr<SpmvKernel> vector =
        registry.create("csr-vector");
    EXPECT(scalar->apply(10) == 11);
    EXPECT(vector->apply(10) == 12);
}

void test_kernel_families_are_isolated()
{
    std::printf("different interfaces have independent registries\n");

    auto &registry = harness::Registry<KvCacheKernel>::instance();
    const std::vector<std::string> names = registry.names();

    EXPECT(names.size() == 1);
    EXPECT(names[0] == "UniformKvKernel");
    EXPECT(registry.create("UniformKvKernel")->apply(7) == 14);
}

void test_configured_factory()
{
    std::printf("configured kernels can use custom factories\n");

    auto &registry = harness::Registry<ConfiguredKernel>::instance();
    EXPECT(registry.register_factory(
        "add-42",
        [] { return std::make_unique<AddConfiguredKernel>(42); }));

    const std::unique_ptr<ConfiguredKernel> kernel = registry.create("add-42");
    EXPECT(kernel->value() == 42);
}

void test_unknown_name_reports_error()
{
    std::printf("unknown kernel names throw\n");

    bool threw = false;
    try {
        harness::Registry<SpmvKernel>::instance().create("missing");
    } catch (const std::out_of_range &error) {
        threw = true;
        EXPECT(std::string(error.what()).find("missing") != std::string::npos);
        EXPECT(std::string(error.what()).find("csr-vector") != std::string::npos);
    }
    EXPECT(threw);
}

void test_duplicate_registration_is_reported()
{
    std::printf("duplicate names invalidate the registry explicitly\n");

    auto &registry = harness::Registry<DuplicateKernel>::instance();
    EXPECT(!registry.register_factory(
        "FirstDuplicate",
        [] { return std::make_unique<SecondDuplicate>(); }));

    bool threw = false;
    try {
        registry.validate();
    } catch (const std::logic_error &error) {
        threw = true;
        EXPECT(std::string(error.what()).find("duplicate") != std::string::npos);
        EXPECT(std::string(error.what()).find("FirstDuplicate") != std::string::npos);
    }
    EXPECT(threw);
}

void test_registry_interfaces_have_virtual_destructors()
{
    std::printf("registered interface types have virtual destructors\n");

    static_assert(std::has_virtual_destructor<SpmvKernel>::value,
                  "SpMV registry interfaces must have virtual destructors");
    static_assert(std::has_virtual_destructor<KvCacheKernel>::value,
                  "KV-cache registry interfaces must have virtual destructors");
    EXPECT(std::has_virtual_destructor<SpmvKernel>::value);
    EXPECT(std::has_virtual_destructor<KvCacheKernel>::value);
}

void test_invalid_static_registrations_are_deferred()
{
    std::printf("invalid static registrations are deferred until registry use\n");

    using EmptyNameRegistry = harness::Registry<EmptyNameInterface>;
    auto &empty_name_registry = EmptyNameRegistry::instance();
    EXPECT(!empty_name_registration_succeeded);

    bool empty_name_reported = false;
    try {
        empty_name_registry.validate();
    } catch (const std::logic_error &error) {
        empty_name_reported =
            std::string(error.what()).find("name cannot be empty") !=
            std::string::npos;
    }
    EXPECT(empty_name_reported);

    using EmptyFactoryRegistry = harness::Registry<EmptyFactoryInterface>;
    auto &empty_factory_registry = EmptyFactoryRegistry::instance();
    EXPECT(!empty_factory_registration_succeeded);

    bool empty_factory_reported = false;
    try {
        empty_factory_registry.names();
    } catch (const std::logic_error &error) {
        empty_factory_reported =
            std::string(error.what()).find("factory cannot be empty") !=
            std::string::npos;
    }
    EXPECT(empty_factory_reported);
}

}  // namespace

int main()
{
    test_registration_and_creation();
    test_kernel_families_are_isolated();
    test_configured_factory();
    test_unknown_name_reports_error();
    test_duplicate_registration_is_reported();
    test_registry_interfaces_have_virtual_destructors();
    test_invalid_static_registrations_are_deferred();

    if (failures == 0) {
        std::printf("all tests passed\n");
        return 0;
    }

    std::printf("%d test(s) failed\n", failures);
    return 1;
}
