#pragma once

namespace harness {

// Specialize for real scalar types that are not directly convertible to long double.
template <typename T>
struct CompareValueTraits {
    static long double to_long_double(const T &value)
    {
        return static_cast<long double>(value);
    }
};

}  // namespace harness
