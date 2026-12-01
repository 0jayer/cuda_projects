#include <memory>
#include <stdexcept>

#include <harness/check/check.cuh>
#include <harness/registry/registry.hpp>
#include <spmv/kernel.hpp>

namespace spmv {
namespace {

constexpr int kThreadsPerBlock = 128;

__global__ void csr_scalar_kernel(
    int rows,
    const int *row_offsets,
    const int *column_indices,
    const float *values,
    const float *x,
    float *y)
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }

    float sum = 0.0f;
    for (int entry = row_offsets[row]; entry < row_offsets[row + 1]; ++entry) {
        sum += values[entry] * x[column_indices[entry]];
    }
    y[row] = sum;
}

}  // namespace

class CsrScalarKernel final : public SpmvKernel<float> {
public:
    void multiply(
        int rows,
        const int *row_offsets,
        const int *column_indices,
        const float *values,
        const float *x,
        float *y,
        cudaStream_t stream) const override
    {
        if (rows < 0) {
            throw std::invalid_argument("CSR row count cannot be negative");
        }
        if (rows == 0) {
            return;
        }
        if (row_offsets == nullptr || column_indices == nullptr ||
            values == nullptr || x == nullptr || y == nullptr) {
            throw std::invalid_argument("CSR SpMV received a null device pointer");
        }

        const int blocks = (rows - 1) / kThreadsPerBlock + 1;
        csr_scalar_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
            rows, row_offsets, column_indices, values, x, y);
        CUDA_CHECK(cudaGetLastError());
    }
};

}  // namespace spmv

namespace {

[[maybe_unused]] const bool csr_scalar_registered =
    harness::Registry<spmv::SpmvKernel<float>>::instance().register_factory(
        "csr_scalar",
        []() -> std::unique_ptr<spmv::SpmvKernel<float>> {
            return std::make_unique<spmv::CsrScalarKernel>();
        });

}  // namespace
