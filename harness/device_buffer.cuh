#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <cuda_runtime.h>
#include <vector>

#include <harness/check.cuh>

namespace harness {

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t size = 0)
        : size_(size)
    {
        if (size_ > SIZE_MAX / sizeof(T)) {
            throw std::overflow_error("DeviceBuffer size overflow");
        }

        if (size_ != 0) {
            CUDA_CHECK(cudaMalloc(&data_, bytes()));
        }
    }

    ~DeviceBuffer()
    {
        if (data_) {
            cudaFree(data_);
        }
    }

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
            cudaFree(data_);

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

    void upload(const T *host_data)
    {
        if (size_ == 0) return;
        if (host_data == nullptr) {
            throw std::invalid_argument("upload host pointer is null");
        }

        CUDA_CHECK(cudaMemcpy(
            data_, host_data, bytes(), cudaMemcpyHostToDevice));
    }

    void upload(const std::vector<T> &host)
    {
        if (host.size() != size_)
            throw std::invalid_argument("upload: host vector size does not match buffer size");
        upload(host.data());
    }

    void download(T *host_data) const
    {
        if (size_ == 0) return;
        if (host_data == nullptr) {
            throw std::invalid_argument("download host pointer is null");
        }

        CUDA_CHECK(cudaMemcpy(
            host_data, data_, bytes(), cudaMemcpyDeviceToHost));
    }

    void download(std::vector<T> &host) const
    {
        host.resize(size_);
        download(host.data());
    }

    void fill_zero()
    {
        if (size_ != 0) {
            CUDA_CHECK(cudaMemset(data_, 0, bytes()));
        }
    }

private:
    T *data_ = nullptr;
    std::size_t size_ = 0;
};

} // namespace harness