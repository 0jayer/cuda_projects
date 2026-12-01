#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

#include <harness/compare/compare_traits.hpp>

namespace harness {

struct CompareOptions {
    // Per-element pass condition: |actual-reference| <= atol + rtol*|reference|.
    double atol = 0.0;
    double rtol = 0.0;
};

struct ComparisonResult {
    bool passed = true;
    std::size_t size = 0;
    std::size_t mismatch_count = 0;
    // first_mismatch is meaningful only when has_first_mismatch is true.
    bool has_first_mismatch = false;
    std::size_t first_mismatch = 0;
    double max_absolute_error = 0.0;
    // ||actual-reference||_2 / ||reference||_2; infinity for non-finite
    // inputs or a nonzero difference against a zero reference norm.
    double relative_l2_error = 0.0;
};

namespace detail {

inline double comparison_metric(long double value) noexcept
{
    if (!std::isfinite(value) ||
        value > static_cast<long double>(std::numeric_limits<double>::max())) {
        return std::numeric_limits<double>::infinity();
    }
    return static_cast<double>(value);
}

}  // namespace detail

// Compares host-accessible real-valued ranges. Non-finite values mismatch;
// device data must be copied to host memory by the caller before this call.
template <typename Actual, typename Reference>
ComparisonResult compare_ranges(
    const Actual *actual,
    const Reference *reference,
    std::size_t size,
    const CompareOptions &options)
{
    if (!std::isfinite(options.atol) || options.atol < 0.0 ||
        !std::isfinite(options.rtol) || options.rtol < 0.0) {
        throw std::invalid_argument("comparison tolerances must be finite and non-negative");
    }
    if (size != 0 && (actual == nullptr || reference == nullptr)) {
        throw std::invalid_argument("non-empty comparison ranges cannot be null");
    }

    ComparisonResult result;
    result.size = size;

    long double error_norm = 0.0L;
    long double reference_norm = 0.0L;
    bool has_non_finite_value = false;

    for (std::size_t i = 0; i < size; ++i) {
        const long double actual_value =
            CompareValueTraits<Actual>::to_long_double(actual[i]);
        const long double reference_value =
            CompareValueTraits<Reference>::to_long_double(reference[i]);

        if (!std::isfinite(actual_value) || !std::isfinite(reference_value)) {
            has_non_finite_value = true;
            result.max_absolute_error = std::numeric_limits<double>::infinity();
            if (!result.has_first_mismatch) {
                result.has_first_mismatch = true;
                result.first_mismatch = i;
            }
            ++result.mismatch_count;
            continue;
        }

        const long double absolute_error =
            std::fabs(actual_value - reference_value);
        if (!std::isfinite(absolute_error)) {
            has_non_finite_value = true;
            result.max_absolute_error = std::numeric_limits<double>::infinity();
            if (!result.has_first_mismatch) {
                result.has_first_mismatch = true;
                result.first_mismatch = i;
            }
            ++result.mismatch_count;
            continue;
        }

        result.max_absolute_error = std::max(
            result.max_absolute_error,
            detail::comparison_metric(absolute_error));

        const long double tolerance =
            static_cast<long double>(options.atol) +
            static_cast<long double>(options.rtol) * std::fabs(reference_value);
        if (absolute_error > tolerance) {
            if (!result.has_first_mismatch) {
                result.has_first_mismatch = true;
                result.first_mismatch = i;
            }
            ++result.mismatch_count;
        }

        error_norm = std::hypot(error_norm, absolute_error);
        reference_norm = std::hypot(reference_norm, std::fabs(reference_value));
    }

    result.passed = result.mismatch_count == 0;
    if (has_non_finite_value) {
        result.relative_l2_error = std::numeric_limits<double>::infinity();
    } else if (reference_norm == 0.0L) {
        result.relative_l2_error =
            error_norm == 0.0L ? 0.0 : std::numeric_limits<double>::infinity();
    } else {
        result.relative_l2_error =
            detail::comparison_metric(error_norm / reference_norm);
    }

    return result;
}

}  // namespace harness