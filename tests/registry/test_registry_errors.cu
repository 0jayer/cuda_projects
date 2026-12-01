#include <cstdio>
#include <stdexcept>
#include <string>

#include <harness/registry/registry_errors.hpp>

namespace {

int failures = 0;

#define EXPECT(condition)                                                       \
    do {                                                                        \
        if (!(condition)) {                                                     \
            std::printf("  FAIL (line %d): %s\n", __LINE__, #condition);        \
            ++failures;                                                         \
        }                                                                       \
    } while (0)

void test_empty_log_does_not_throw()
{
    std::printf("an empty error log remains empty and does not throw\n");

    harness::ErrorLog errors;
    EXPECT(errors.empty());

    bool threw = false;
    try {
        errors.throw_if_any("test context");
    } catch (const std::logic_error &) {
        threw = true;
    }
    EXPECT(!threw);
    EXPECT(errors.empty());
}

void test_errors_are_aggregated()
{
    std::printf("all logged errors are reported with their context\n");

    harness::ErrorLog errors;
    errors.add("first problem");
    errors.add("second problem");
    EXPECT(!errors.empty());

    bool threw = false;
    try {
        errors.throw_if_any("validation failed");
    } catch (const std::logic_error &error) {
        threw = true;
        const std::string message = error.what();
        EXPECT(message.find("validation failed") != std::string::npos);
        EXPECT(message.find("first problem") != std::string::npos);
        EXPECT(message.find("second problem") != std::string::npos);
        EXPECT(message.find("first problem") < message.find("second problem"));
    }
    EXPECT(threw);
    EXPECT(!errors.empty());
}

}  // namespace

int main()
{
    test_empty_log_does_not_throw();
    test_errors_are_aggregated();

    if (failures == 0) {
        std::printf("all tests passed\n");
        return 0;
    }
    std::printf("%d test(s) failed\n", failures);
    return 1;
}
