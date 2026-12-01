#pragma once

#include <cstddef>
#include <functional>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>

#include <harness/benchmark/stats.hpp>
#include <harness/check/check.cuh>
#include <harness/timer/gpu_timer.cuh>

namespace harness {

struct BenchmarkOptions {
    std::size_t warmup_runs = 5;
    std::size_t repetitions = 30;
    cudaStream_t stream = 0;
};

struct BenchmarkResult {
    std::vector<double> samples_ms;
    StatisticsSummary timing;
};

struct NoOpBenchmarkSetup {
    void operator()(cudaStream_t) const noexcept {}
};

struct NoOpBenchmarkHook {
    void operator()(cudaStream_t, std::size_t) const noexcept {}
};

namespace detail {

inline void validate_benchmark_options(const BenchmarkOptions &options)
{
    if (options.repetitions == 0) {
        throw std::invalid_argument("benchmark repetitions must be greater than zero");
    }
}

template <typename Prepare, typename Run, typename BeforeSample>
BenchmarkResult run_benchmark_impl(
    Prepare &prepare,
    Run &run,
    BeforeSample &before_sample,
    const BenchmarkOptions &options)
{
    validate_benchmark_options(options);
    const cudaStream_t stream = options.stream;

    std::invoke(prepare, stream);
    CUDA_CHECK_LAST();

    for (std::size_t i = 0; i < options.warmup_runs; ++i) {
        std::invoke(run, stream);
        CUDA_CHECK_LAST();
    }

    GpuTimer timer;
    BenchmarkResult result;
    result.samples_ms.reserve(options.repetitions);

    for (std::size_t i = 0; i < options.repetitions; ++i) {
        std::invoke(before_sample, stream, i);
        CUDA_CHECK_LAST();

        timer.start(stream);
        std::invoke(run, stream);
        CUDA_CHECK_LAST();
        timer.stop(stream);
        result.samples_ms.push_back(static_cast<double>(timer.elapsed_ms()));
    }

    result.timing = summarize_statistics(result.samples_ms);
    return result;
}

}  // namespace detail

// prepare(stream) runs once, before warmups. run(stream) runs once per warmup
// and timed repetition. before_sample(stream, index) runs outside the timer for
// each timed repetition, for caller-provided policies such as cache eviction.
// Measured work must use the provided stream. Do not define HARNESS_DEBUG_SYNC
// for timing runs; that option synchronizes each launch check.
template <typename Prepare, typename Run, typename BeforeSample>
BenchmarkResult run_benchmark(
    Prepare &&prepare,
    Run &&run,
    const BenchmarkOptions &options,
    BeforeSample &&before_sample)
{
    return detail::run_benchmark_impl(
        prepare, run, before_sample, options);
}

template <typename Prepare, typename Run>
BenchmarkResult run_benchmark(
    Prepare &&prepare,
    Run &&run,
    const BenchmarkOptions &options)
{
    NoOpBenchmarkHook before_sample;
    return detail::run_benchmark_impl(
        prepare, run, before_sample, options);
}

template <typename Run>
BenchmarkResult run_benchmark(
    Run &&run,
    const BenchmarkOptions &options = {})
{
    NoOpBenchmarkSetup prepare;
    NoOpBenchmarkHook before_sample;
    return detail::run_benchmark_impl(
        prepare, run, before_sample, options);
}

}  // namespace harness