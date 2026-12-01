#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <harness/compare/compare.hpp>

namespace harness {

template <>
struct CompareValueTraits<__half> {
    static long double to_long_double(const __half &value)
    {
        return static_cast<long double>(__half2float(value));
    }
};

template <>
struct CompareValueTraits<__nv_bfloat16> {
    static long double to_long_double(const __nv_bfloat16 &value)
    {
        return static_cast<long double>(__bfloat162float(value));
    }
};

}  // namespace harness
