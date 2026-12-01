#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

#include <harness/registry/registry.hpp>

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

struct EmptyRegistryInterface {
    virtual ~EmptyRegistryInterface() = default;
};

struct NullFactoryInterface {
    virtual ~NullFactoryInterface() = default;
};

template <typename Interface, typename Implementation>
bool register_kernel(const char *name)
{
    using Registry = harness::Registry<Interface>;
    return Registry::instance().register_factory(
        name,
        []() -> typename Registry::Pointer {
            return std::make_unique<Implementation>();
        });
}

const bool spmv_scalar_registration_succeeded =
    register_kernel<SpmvKernel, CsrScalarKernel>("CsrScalarKernel");
const bool spmv_vector_registration_succeeded =
    register_kernel<SpmvKernel, CsrVectorKernel>("csr-vector");
const bool kv_cache_registration_succeeded =
    register_kernel<KvCacheKernel, UniformKvKernel>("UniformKvKernel");
const bool duplicate_registration_succeeded =
    register_kernel<DuplicateKernel, FirstDuplicate>("FirstDuplicate");
const bool empty_name_registration_succeeded =
    harness::Registry<EmptyNameInterface>::instance().register_factory(
        "",
        [] { return std::unique_ptr<EmptyNameInterface>{}; });
const bool empty_factory_registration_succeeded =
    harness::Registry<EmptyFactoryInterface>::instance().register_factory(
        "empty-factory",
        harness::Registry<EmptyFactoryInterface>::Factory{});

int failures = 0;

#define EXPECT(condition)                                                       \
    do {                                                                        \
        if (!(condition)) {                                                     \
            std::printf("  FAIL (line %d): %s\n", __LINE__, #condition);        \
            ++failures;                                                         \
        }                                                                       \
    } while (0)

void test_registration_and_creation()
{
    std::printf("registered factories create the requested implementation\n");

    auto &registry = harness::Registry<SpmvKernel>::instance();
    registry.require_nonempty();

    EXPECT(spmv_scalar_registration_succeeded);
    EXPECT(spmv_vector_registration_succeeded);
    EXPECT(registry.size() == 2);
    EXPECT(registry.contains("CsrScalarKernel"));
    EXPECT(registry.contains("csr-vector"));
    EXPECT(!registry.contains("missing"));

    const std::unique_ptr<SpmvKernel> scalar =
        registry.create("CsrScalarKernel");
    const std::unique_ptr<SpmvKernel> vector =
        registry.create("csr-vector");
    EXPECT(scalar->apply(10) == 11);
    EXPECT(vector->apply(10) == 12);
}

void test_registries_are_isolated_by_interface()
{
    std::printf("different interfaces have independent registries\n");

    auto &registry = harness::Registry<KvCacheKernel>::instance();
    EXPECT(kv_cache_registration_succeeded);
    EXPECT(registry.size() == 1);
    EXPECT(registry.create("UniformKvKernel")->apply(7) == 14);
    EXPECT(!harness::Registry<SpmvKernel>::instance().contains(
        "UniformKvKernel"));
}

void test_configured_factory()
{
    std::printf("factories can capture configuration\n");

    auto &registry = harness::Registry<ConfiguredKernel>::instance();
    EXPECT(registry.register_factory(
        "add-42",
        [] { return std::make_unique<AddConfiguredKernel>(42); }));

    const std::unique_ptr<ConfiguredKernel> kernel = registry.create("add-42");
    EXPECT(kernel->value() == 42);
}

void test_unknown_name_throws()
{
    std::printf("creating an unknown name throws\n");

    bool threw = false;
    try {
        harness::Registry<SpmvKernel>::instance().create("missing");
    } catch (const std::out_of_range &error) {
        threw = true;
        EXPECT(std::string(error.what()).find("missing") != std::string::npos);
    }
    EXPECT(threw);
}

void test_duplicate_registration_is_reported()
{
    std::printf("duplicate names invalidate the registry\n");

    auto &registry = harness::Registry<DuplicateKernel>::instance();
    EXPECT(duplicate_registration_succeeded);
    EXPECT(!registry.register_factory(
        "FirstDuplicate",
        [] { return std::make_unique<SecondDuplicate>(); }));

    bool threw = false;
    try {
        registry.validate();
    } catch (const std::logic_error &error) {
        threw = true;
        EXPECT(std::string(error.what()).find("duplicate") != std::string::npos);
        EXPECT(std::string(error.what()).find("FirstDuplicate") !=
               std::string::npos);
    }
    EXPECT(threw);
}

void test_invalid_static_registrations_are_deferred()
{
    std::printf("invalid static registrations are reported on registry use\n");

    EXPECT(!empty_name_registration_succeeded);
    bool empty_name_reported = false;
    try {
        harness::Registry<EmptyNameInterface>::instance().validate();
    } catch (const std::logic_error &error) {
        empty_name_reported =
            std::string(error.what()).find("name cannot be empty") !=
            std::string::npos;
    }
    EXPECT(empty_name_reported);

    EXPECT(!empty_factory_registration_succeeded);
    bool empty_factory_reported = false;
    try {
        harness::Registry<EmptyFactoryInterface>::instance().validate();
    } catch (const std::logic_error &error) {
        empty_factory_reported =
            std::string(error.what()).find(
                "factory for 'empty-factory' cannot be empty") !=
            std::string::npos;
    }
    EXPECT(empty_factory_reported);
}

void test_empty_registry_requires_registration()
{
    std::printf("empty registries fail require_nonempty\n");

    bool threw = false;
    try {
        harness::Registry<EmptyRegistryInterface>::instance().require_nonempty();
    } catch (const std::logic_error &error) {
        threw = true;
        EXPECT(std::string(error.what()).find("registry is empty") !=
               std::string::npos);
    }
    EXPECT(threw);
}

void test_null_factory_result_throws()
{
    std::printf("a factory returning nullptr is rejected\n");

    auto &registry = harness::Registry<NullFactoryInterface>::instance();
    EXPECT(registry.register_factory(
        "null",
        [] { return std::unique_ptr<NullFactoryInterface>{}; }));

    bool threw = false;
    try {
        registry.create("null");
    } catch (const std::logic_error &error) {
        threw = true;
        EXPECT(std::string(error.what()).find("returned nullptr") !=
               std::string::npos);
    }
    EXPECT(threw);
}

void test_interfaces_have_virtual_destructors()
{
    std::printf("registry interfaces have virtual destructors\n");

    static_assert(std::has_virtual_destructor<SpmvKernel>::value);
    static_assert(std::has_virtual_destructor<KvCacheKernel>::value);
    EXPECT(std::has_virtual_destructor<SpmvKernel>::value);
    EXPECT(std::has_virtual_destructor<KvCacheKernel>::value);
}

}  // namespace

int main()
{
    test_registration_and_creation();
    test_registries_are_isolated_by_interface();
    test_configured_factory();
    test_unknown_name_throws();
    test_duplicate_registration_is_reported();
    test_invalid_static_registrations_are_deferred();
    test_empty_registry_requires_registration();
    test_null_factory_result_throws();
    test_interfaces_have_virtual_destructors();

    if (failures == 0) {
        std::printf("all tests passed\n");
        return 0;
    }
    std::printf("%d test(s) failed\n", failures);
    return 1;
}
