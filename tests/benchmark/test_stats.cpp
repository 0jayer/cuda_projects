#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

#include <harness/benchmark/stats.hpp>

struct WrappedSample {
    double value;
};

namespace harness {

template <>
struct StatsValueTraits<WrappedSample> {
    static long double to_long_double(const WrappedSample &value)
    {
        return static_cast<long double>(value.value);
    }
};

}  // namespace harness

namespace {

int failures = 0;

#define EXPECT(condition)                                                       \
    do {                                                                        \
        if (!(condition)) {                                                     \
            std::printf("  FAIL (line %d): %s\n", __LINE__, #condition);        \
            ++failures;                                                         \
        }                                                                       \
    } while (0)

void test_summary_and_variance()
{
    const std::vector<double> samples{1.0, 2.0, 3.0, 4.0, 5.0};
    const harness::StatisticsSummary summary =
        harness::summarize_statistics(samples);

    EXPECT(summary.count == 5);
    EXPECT(summary.min == 1.0);
    EXPECT(summary.max == 5.0);
    EXPECT(summary.mean == 3.0);
    EXPECT(summary.median == 3.0);
    EXPECT(summary.p95 == 5.0);
    EXPECT(summary.sample_variance.has_value());
    EXPECT(std::fabs(*summary.sample_variance - 2.5) < 1e-12);
}

void test_median_and_nearest_rank_percentile()
{
    const std::vector<int> even_samples{1, 2, 3, 4};
    const harness::StatisticsSummary summary =
        harness::summarize_statistics(even_samples.begin(), even_samples.end());
    EXPECT(summary.median == 2.5);

    std::vector<int> ordered_samples(20);
    for (int i = 0; i < 20; ++i) {
        ordered_samples[static_cast<std::size_t>(i)] = i + 1;
    }
    EXPECT(harness::percentile(ordered_samples, 0.0) == 1.0);
    EXPECT(harness::percentile(ordered_samples, 0.95) == 19.0);
    EXPECT(harness::percentile(ordered_samples, 1.0) == 20.0);
}

void test_single_sample_and_custom_sample_type()
{
    const std::vector<float> one_sample{4.5f};
    const harness::StatisticsSummary one =
        harness::summarize_statistics(one_sample);
    EXPECT(one.count == 1);
    EXPECT(one.median == 4.5);
    EXPECT(one.p95 == 4.5);
    EXPECT(!one.sample_variance.has_value());

    const std::vector<WrappedSample> wrapped{{2.0}, {4.0}};
    const harness::StatisticsSummary custom =
        harness::summarize_statistics(wrapped);
    EXPECT(custom.mean == 3.0);
    EXPECT(custom.sample_variance.has_value());
    EXPECT(*custom.sample_variance == 2.0);
}

void test_empty_and_non_finite_samples_throw()
{
    bool empty_threw = false;
    try {
        (void)harness::summarize_statistics(std::vector<double>{});
    } catch (const std::invalid_argument &) {
        empty_threw = true;
    }
    EXPECT(empty_threw);

    const std::vector<double> non_finite{
        1.0, std::numeric_limits<double>::quiet_NaN()};
    bool non_finite_threw = false;
    try {
        (void)harness::summarize_statistics(non_finite);
    } catch (const std::invalid_argument &) {
        non_finite_threw = true;
    }
    EXPECT(non_finite_threw);
}

void test_invalid_percentile_throws()
{
    const std::vector<double> samples{1.0, 2.0};
    bool probability_threw = false;
    try {
        (void)harness::percentile(samples, 1.1);
    } catch (const std::invalid_argument &) {
        probability_threw = true;
    }
    EXPECT(probability_threw);

    bool empty_threw = false;
    try {
        (void)harness::percentile(std::vector<double>{}, 0.95);
    } catch (const std::invalid_argument &) {
        empty_threw = true;
    }
    EXPECT(empty_threw);
}

}  // namespace

int main()
{
    test_summary_and_variance();
    test_median_and_nearest_rank_percentile();
    test_single_sample_and_custom_sample_type();
    test_empty_and_non_finite_samples_throw();
    test_invalid_percentile_throws();

    if (failures == 0) {
        std::printf("all statistics tests passed\n");
        return 0;
    }
    std::printf("%d statistics check(s) failed\n", failures);
    return 1;
}
