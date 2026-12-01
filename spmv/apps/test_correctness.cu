#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include <harness/check/check.cuh>
#include <harness/buffer/device_buffer.cuh>
#include <harness/buffer/device_transfer.cuh>
#include <harness/registry/registry.hpp>
#include <harness/registry/registry_listing.hpp>
#include <spmv/kernel.hpp>

namespace {

bool run_kernel_test(
    const std::string &name,
    const spmv::SpmvKernel<float> &kernel,
    const std::vector<float> &expected,
    harness::DeviceBuffer<int> &device_row_offsets,
    harness::DeviceBuffer<int> &device_column_indices,
    harness::DeviceBuffer<float> &device_values,
    harness::DeviceBuffer<float> &device_x,
    harness::DeviceBuffer<float> &device_y)
{
    kernel.multiply(
        static_cast<int>(expected.size()),
        device_row_offsets.data(),
        device_column_indices.data(),
        device_values.data(),
        device_x.data(),
        device_y.data(),
        0);

    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> actual;
    harness::download(device_y, actual);
    for (std::size_t row = 0; row < expected.size(); ++row) {
        if (std::fabs(actual[row] - expected[row]) > 1e-5f) {
            std::fprintf(
                stderr,
                "%s mismatch at row %zu: expected %.6f, got %.6f\n",
                name.c_str(),
                row,
                expected[row],
                actual[row]);
            return false;
        }
    }

    return true;
}

}  // namespace

int main()
{
    try {
        auto &registry = harness::Registry<spmv::SpmvKernel<float>>::instance();
        registry.require_nonempty();
        const auto names = harness::ordered_names(registry);

        std::puts("Registered SpMV kernels:");
        for (const std::string &name : names) {
            std::printf("  %s\n", name.c_str());
        }

        const std::vector<int> row_offsets = {0, 2, 4};
        const std::vector<int> column_indices = {0, 1, 1, 2};
        const std::vector<float> values = {1.0f, 2.0f, 3.0f, 4.0f};
        const std::vector<float> x = {2.0f, 5.0f, 7.0f};
        const std::vector<float> expected = {12.0f, 43.0f};

        harness::DeviceBuffer<int> device_row_offsets(row_offsets.size());
        harness::DeviceBuffer<int> device_column_indices(column_indices.size());
        harness::DeviceBuffer<float> device_values(values.size());
        harness::DeviceBuffer<float> device_x(x.size());
        harness::DeviceBuffer<float> device_y(expected.size());

        harness::upload(device_row_offsets, row_offsets);
        harness::upload(device_column_indices, column_indices);
        harness::upload(device_values, values);
        harness::upload(device_x, x);

        bool all_passed = true;
        for (const std::string &name : names) {
            const std::unique_ptr<spmv::SpmvKernel<float>> kernel =
                registry.create(name);
            if (run_kernel_test(
                    name,
                    *kernel,
                    expected,
                    device_row_offsets,
                    device_column_indices,
                    device_values,
                    device_x,
                    device_y)) {
                std::printf("%s correctness test passed\n", name.c_str());
            } else {
                all_passed = false;
            }
        }

        return all_passed ? 0 : 1;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "test_correctness failed: %s\n", error.what());
        return 1;
    }
}
