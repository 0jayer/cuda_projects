#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <stdexcept>

#include <harness/compare/compare_cuda_types.cuh>

namespace {

int failures = 0;

#define EXPECT(condition)                                                       \
    do {                                                                        \
        if (!(condition)) {                                                     \
            std::printf("  FAIL (line %d): %s\n", __LINE__, #condition);        \
            ++failures;                                                         \
        }                                                                       \
    } while (0)

void test_mixed_precision_and_tolerances()
{
    const float actual[] = {1.0001f, 1000.5f, 3.0f};
    const double reference[] = {1.0, 1000.0, 3.0};

    const harness::ComparisonResult result = harness::compare_ranges(
        actual, reference, 3, harness::CompareOptions{0.001, 0.0005});

    EXPECT(result.passed);
    EXPECT(result.size == 3);
    EXPECT(result.mismatch_count == 0);
    EXPECT(!result.has_first_mismatch);
    EXPECT(result.max_absolute_error >= 0.5);
    EXPECT(result.relative_l2_error > 0.0);
}

void test_mismatch_metrics()
{
    const float actual[] = {1.0f, 2.25f, 4.0f};
    const double reference[] = {1.0, 2.0, 4.5};

    const harness::ComparisonResult result = harness::compare_ranges(
        actual, reference, 3, harness::CompareOptions{0.0, 0.0});

    EXPECT(!result.passed);
    EXPECT(result.mismatch_count == 2);
    EXPECT(result.has_first_mismatch);
    EXPECT(result.first_mismatch == 1);
    EXPECT(std::fabs(result.max_absolute_error - 0.5) < 1e-12);

    const double expected_relative_l2 = std::sqrt(0.3125 / 25.25);
    EXPECT(std::fabs(result.relative_l2_error - expected_relative_l2) < 1e-12);
}

void test_empty_and_zero_reference_ranges()
{
    const harness::ComparisonResult empty = harness::compare_ranges<float, double>(
        nullptr, nullptr, 0, harness::CompareOptions{0.0, 0.0});
    EXPECT(empty.passed);
    EXPECT(empty.size == 0);
    EXPECT(empty.relative_l2_error == 0.0);

    const double actual[] = {0.0005};
    const double reference[] = {0.0};
    const harness::ComparisonResult within_absolute_tolerance =
        harness::compare_ranges(
            actual, reference, 1, harness::CompareOptions{0.001, 0.0});
    EXPECT(within_absolute_tolerance.passed);
    EXPECT(std::isinf(within_absolute_tolerance.relative_l2_error));

    const double zeros[] = {0.0, 0.0};
    const harness::ComparisonResult zero_norm =
        harness::compare_ranges(zeros, zeros, 2, harness::CompareOptions{0.0, 0.0});
    EXPECT(zero_norm.passed);
    EXPECT(zero_norm.relative_l2_error == 0.0);
}

void test_non_finite_values_are_mismatches()
{
    const double actual[] = {
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity()};
    const double reference[] = {
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity()};

    const harness::ComparisonResult result = harness::compare_ranges(
        actual, reference, 2, harness::CompareOptions{0.0, 0.0});

    EXPECT(!result.passed);
    EXPECT(result.mismatch_count == 2);
    EXPECT(result.first_mismatch == 0);
    EXPECT(std::isinf(result.max_absolute_error));
    EXPECT(std::isinf(result.relative_l2_error));
}

void test_invalid_inputs_throw()
{
    const double value[] = {1.0};

    bool null_threw = false;
    try {
        (void)harness::compare_ranges(
            static_cast<const double *>(nullptr),
            value,
            1,
            harness::CompareOptions{0.0, 0.0});
    } catch (const std::invalid_argument &) {
        null_threw = true;
    }
    EXPECT(null_threw);

    bool negative_tolerance_threw = false;
    try {
        (void)harness::compare_ranges(
            value, value, 1, harness::CompareOptions{-1.0, 0.0});
    } catch (const std::invalid_argument &) {
        negative_tolerance_threw = true;
    }
    EXPECT(negative_tolerance_threw);

    bool non_finite_tolerance_threw = false;
    try {
        (void)harness::compare_ranges(
            value,
            value,
            1,
            harness::CompareOptions{0.0, std::numeric_limits<double>::infinity()});
    } catch (const std::invalid_argument &) {
        non_finite_tolerance_threw = true;
    }
    EXPECT(non_finite_tolerance_threw);
}

void test_cuda_low_precision_values()
{
    const __half half_values[] = {
        __float2half(1.0f),
        __float2half(2.5f)};
    const __nv_bfloat16 bfloat_values[] = {
        __float2bfloat16(1.0f),
        __float2bfloat16(2.5f)};
    const float reference[] = {1.0f, 2.5f};

    const harness::ComparisonResult half_result = harness::compare_ranges(
        half_values, reference, 2, harness::CompareOptions{0.0, 0.0});
    const harness::ComparisonResult bfloat_result = harness::compare_ranges(
        bfloat_values, reference, 2, harness::CompareOptions{0.0, 0.0});

    EXPECT(half_result.passed);
    EXPECT(bfloat_result.passed);
}

}  // namespace

int main()
{
    test_mixed_precision_and_tolerances();
    test_mismatch_metrics();
    test_empty_and_zero_reference_ranges();
    test_non_finite_values_are_mismatches();
    test_invalid_inputs_throw();
    test_cuda_low_precision_values();

    if (failures == 0) {
        std::printf("all comparison tests passed\n");
        return 0;
    }
    std::printf("%d comparison check(s) failed\n", failures);
    return 1;
}
