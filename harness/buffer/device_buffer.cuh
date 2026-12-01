#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include <harness/buffer/device_allocator.cuh>

namespace harness {

template <typename T, typename Allocator = CudaMallocAllocator>
class DeviceBuffer {
    static_assert(std::is_trivially_copyable_v<T>,
                  "DeviceBuffer<T> needs a trivially copyable T");

public:
    explicit DeviceBuffer(std::size_t size = 0) : size_(size)
    {
        if (size_ > SIZE_MAX / sizeof(T)) {
            throw std::overflow_error("DeviceBuffer size overflow");
        }
        if (size_ != 0) {
            data_ = static_cast<T *>(Allocator::allocate(bytes()));
        }
    }

    ~DeviceBuffer() { reset(); }

    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;

    DeviceBuffer(DeviceBuffer &&other) noexcept
        : data_(other.data_), size_(other.size_)
    {
        other.data_ = nullptr;
        other.size_ = 0;
    }

    DeviceBuffer &operator=(DeviceBuffer &&other) noexcept
    {
        if (this != &other) {
            reset();
            data_ = other.data_;
            size_ = other.size_;
            other.data_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    T *data() noexcept { return data_; }
    const T *data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
    std::size_t bytes() const noexcept { return size_ * sizeof(T); }

private:
    void reset() noexcept
    {
        if (data_) Allocator::release(data_);
        data_ = nullptr;
        size_ = 0;
    }

    T *data_ = nullptr;
    std::size_t size_ = 0;
};

}  // namespace harness