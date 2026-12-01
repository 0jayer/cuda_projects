#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace harness {

// Specialize for sample types that are not directly convertible to long double.
template <typename T>
struct StatsValueTraits {
    static long double to_long_double(const T &value)
    {
        return static_cast<long double>(value);
    }
};

struct StatisticsSummary {
    std::size_t count = 0;
    double min = 0.0;
    double max = 0.0;
    double mean = 0.0;
    double median = 0.0;
    double p95 = 0.0;
    std::optional<double> sample_variance;
};

namespace detail {

template <typename InputIt>
std::vector<long double> collect_statistics_values(InputIt first, InputIt last)
{
    using Value = typename std::iterator_traits<InputIt>::value_type;
    std::vector<long double> values;

    for (; first != last; ++first) {
        const long double value =
            StatsValueTraits<typename std::remove_cv<Value>::type>::to_long_double(*first);
        if (!std::isfinite(value)) {
            throw std::invalid_argument("statistics samples must be finite");
        }
        values.push_back(value);
    }

    if (values.empty()) {
        throw std::invalid_argument("statistics require at least one sample");
    }
    return values;
}

inline double statistics_metric(long double value)
{
    if (!std::isfinite(value) ||
        value > static_cast<long double>(std::numeric_limits<double>::max()) ||
        value < -static_cast<long double>(std::numeric_limits<double>::max())) {
        throw std::overflow_error("statistic cannot be represented as a finite double");
    }
    return static_cast<double>(value);
}

inline void validate_percentile(double probability)
{
    if (!std::isfinite(probability) || probability < 0.0 || probability > 1.0) {
        throw std::invalid_argument("percentile must be finite and between 0 and 1");
    }
}

inline std::size_t nearest_rank_index(std::size_t count, double probability)
{
    if (probability == 0.0) {
        return 0;
    }
    const long double rank = std::ceil(
        static_cast<long double>(probability) * static_cast<long double>(count));
    return static_cast<std::size_t>(rank) - 1;
}

inline long double midpoint(long double lower, long double upper)
{
    if (lower < 0.0L && upper > 0.0L) {
        return (lower + upper) / 2.0L;
    }
    return lower + (upper - lower) / 2.0L;
}

}  // namespace detail

// Uses the nearest-rank convention: rank = ceil(probability * count), with
// probabilities 0 and 1 selecting the minimum and maximum respectively.
template <typename InputIt>
double percentile(InputIt first, InputIt last, double probability)
{
    detail::validate_percentile(probability);
    std::vector<long double> values =
        detail::collect_statistics_values(first, last);
    std::sort(values.begin(), values.end());
    return detail::statistics_metric(
        values[detail::nearest_rank_index(values.size(), probability)]);
}

template <typename Range>
double percentile(const Range &values, double probability)
{
    using std::begin;
    using std::end;
    return percentile(begin(values), end(values), probability);
}

template <typename InputIt>
StatisticsSummary summarize_statistics(InputIt first, InputIt last)
{
    std::vector<long double> values =
        detail::collect_statistics_values(first, last);

    long double mean = 0.0L;
    long double sum_squared_deviations = 0.0L;
    std::size_t count = 0;
    for (const long double value : values) {
        ++count;
        const long double delta = value - mean;
        mean += delta / static_cast<long double>(count);
        sum_squared_deviations += delta * (value - mean);

        if (!std::isfinite(mean) || !std::isfinite(sum_squared_deviations)) {
            throw std::overflow_error("statistics accumulation overflowed");
        }
    }

    std::sort(values.begin(), values.end());
    const std::size_t middle = values.size() / 2;
    const long double median = values.size() % 2 == 0
        ? detail::midpoint(values[middle - 1], values[middle])
        : values[middle];

    StatisticsSummary result;
    result.count = values.size();
    result.min = detail::statistics_metric(values.front());
    result.max = detail::statistics_metric(values.back());
    result.mean = detail::statistics_metric(mean);
    result.median = detail::statistics_metric(median);
    result.p95 = detail::statistics_metric(
        values[detail::nearest_rank_index(values.size(), 0.95)]);
    if (result.count > 1) {
        const long double variance =
            sum_squared_deviations / static_cast<long double>(result.count - 1);
        result.sample_variance = detail::statistics_metric(std::max(variance, 0.0L));
    }
    return result;
}

template <typename Range>
StatisticsSummary summarize_statistics(const Range &values)
{
    using std::begin;
    using std::end;
    return summarize_statistics(begin(values), end(values));
}

}  // namespace harness