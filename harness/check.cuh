#pragma once

#include <cstdio>
#include <stdexcept>
#include <string>
#include <cuda_runtime.h>
#include <cusparse.h>
#include <cublas_v2.h>


namespace harness {

    // The error type thrown by every check below.
    class CudaError : public std::runtime_error {
    public:
        CudaError(const std::string &message, bool out_of_memory)
            : std::runtime_error(message), out_of_memory_(out_of_memory) {}

        bool out_of_memory() const noexcept { return out_of_memory_; }

    private:
        bool out_of_memory_;
    };

    namespace detail {

        // Builds the message once and throws. [[noreturn]] tells the compiler
        // this function never returns normally.
        [[noreturn]] inline void throw_error(const char *library, int code, const char *description,
                                            const char *expr, const char *file, int line,
                                            bool out_of_memory)
        {
            char buffer[512];
            snprintf(buffer, sizeof(buffer), "%s error %d (%s) in `%s` at %s:%d",
                    library, code, description, expr, file, line);
            throw CudaError(buffer, out_of_memory);
        }

        //inline : inline allows multiple identical definitions across different files to be merged into one, 
        //static: restricts visibility so each file gets its own private copy.
        // we are using inline for our work

        // One overload per library. The compiler picks the right one from the type
        // of the value returned by the call being checked.
        inline void check(cudaError_t status, const char *expr, const char *file, int line)
        {
            if (status != cudaSuccess)
            {
                throw_error("CUDA", (int)status, cudaGetErrorString(status), expr, file, line,
                        status == cudaErrorMemoryAllocation);
            }
        }

        inline void check(cusparseStatus_t status, const char *expr, const char *file, int line)
        {
            if(status != CUSPARSE_STATUS_SUCCESS)
            {
                throw_error("cuSPARSE", (int)status, cusparseGetErrorString(status), expr, file, line,
                            status == CUSPARSE_STATUS_ALLOC_FAILED);
            }
        }




        inline void check(cublasStatus_t status, const char *expr, const char *file, int line) 
        {
            if (status != CUBLAS_STATUS_SUCCESS)
            {
                throw_error("cuBLAS", (int)status, cublasGetStatusString(status), expr, file, line,
                            status == CUBLAS_STATUS_ALLOC_FAILED);  
            }
        }

    }  // namespace detail
}  // namespace harness

// The macros only add the call text, file and line.
#define CUDA_CHECK(expr)                                                   \
    do {                                                                   \
        ::harness::detail::check((expr), #expr, __FILE__, __LINE__);       \
    } while (0)
#define CUSPARSE_CHECK(expr)                                               \
    do {                                                                   \
        ::harness::detail::check((expr), #expr, __FILE__, __LINE__);       \
    } while (0)
#define CUBLAS_CHECK(expr)                                                 \
    do {                                                                   \
        ::harness::detail::check((expr), #expr, __FILE__, __LINE__);       \
    } while (0)

// Call right after a kernel launch. Launch errors are not reported by the
// launch statement itself, so without this they go unnoticed.
// Compile with -DHARNESS_DEBUG_SYNC to also wait for the kernel to finish,
// which pins an in-kernel fault to the launch that caused it.
// Leave it off for benchmarking: the extra sync changes timing.
#ifdef HARNESS_DEBUG_SYNC
#define CUDA_CHECK_LAST()                    \
    do {                                     \
        CUDA_CHECK(cudaGetLastError());      \
        CUDA_CHECK(cudaDeviceSynchronize()); \
    } while (0)
#else
#define CUDA_CHECK_LAST() CUDA_CHECK(cudaGetLastError())
#endif