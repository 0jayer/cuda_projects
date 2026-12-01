#pragma once

namespace harness {

constexpr int kWarpSize = 32;
constexpr unsigned kFullWarpMask = 0xffffffffu;

constexpr bool is_valid_width(int w)
{
    return w >= 2 && w <= kWarpSize && (w & (w - 1)) == 0;
}

}  // namespace harness