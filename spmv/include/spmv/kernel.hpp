#pragma once

#include <cuda_runtime.h>

namespace spmv {

template <typename T>
class SpmvKernel {
public:
    virtual ~SpmvKernel() = default;

    virtual void multiply(
        int rows,
        const int *row_offsets,
        const int *column_indices,
        const T *values,
        const T *x,
        T *y,
        cudaStream_t stream) const = 0;
};

}  // namespace spmv
