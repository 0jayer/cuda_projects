#pragma once

#include <string>

#include <nvtx3/nvtx3.hpp>

namespace harness {

class NvtxRange final {
public:
    explicit NvtxRange(const char *name) noexcept
        : range_(name)
    {
    }

    explicit NvtxRange(const std::string &name) noexcept
        : range_(name)
    {
    }

    NvtxRange(const NvtxRange &) = delete;
    NvtxRange &operator=(const NvtxRange &) = delete;
    NvtxRange(NvtxRange &&) = delete;
    NvtxRange &operator=(NvtxRange &&) = delete;

private:
    nvtx3::v1::scoped_range range_;
};

}  // namespace harness