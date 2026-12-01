#pragma once

#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>

#include <harness/check/check.cuh>
#include <harness/buffer/device_buffer.cuh>

namespace harness {

// Synchronous transfers. Async or device-to-device versions go in new headers
// as new overloads, so this file never changes.

template <typename T, typename A>
void upload(DeviceBuffer<T, A> &dst, const T *src)
{
    if (dst.size() == 0) return;
    if (src == nullptr) throw std::invalid_argument("upload: host pointer is null");
    CUDA_CHECK(cudaMemcpy(dst.data(), src, dst.bytes(), cudaMemcpyHostToDevice));
}

template <typename T, typename A>
void upload(DeviceBuffer<T, A> &dst, const std::vector<T> &src)
{
    if (src.size() != dst.size())
        throw std::invalid_argument("upload: host vector size does not match buffer size");
    upload(dst, src.data());
}

template <typename T, typename A>
void download(const DeviceBuffer<T, A> &src, T *dst)
{
    if (src.size() == 0) return;
    if (dst == nullptr) throw std::invalid_argument("download: host pointer is null");
    CUDA_CHECK(cudaMemcpy(dst, src.data(), src.bytes(), cudaMemcpyDeviceToHost));
}

template <typename T, typename A>
void download(const DeviceBuffer<T, A> &src, std::vector<T> &dst)
{
    dst.resize(src.size());
    download(src, dst.data());
}

template <typename T, typename A>
void fill_zero(DeviceBuffer<T, A> &buf)
{
    if (buf.size() == 0) return;
    CUDA_CHECK(cudaMemset(buf.data(), 0, buf.bytes()));
}

}  // namespace harness