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

        bool out_of_memory() const { return out_of_memory_; }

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

    }
}
// The macros only add the call text, file and line.
#define CUDA_CHECK(expr)     ::harness::detail::check((expr), #expr, __FILE__, __LINE__)
#define CUSPARSE_CHECK(expr) ::harness::detail::check((expr), #expr, __FILE__, __LINE__)
#define CUBLAS_CHECK(expr)   ::harness::detail::check((expr), #expr, __FILE__, __LINE__)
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










// #define CUDA_CHECK(call) do { \
//     cudaError_t err = (call); \
//     if (err != cudaSuccess) { \
//         fprintf(stderr, "CUDA Error at %s:%d - %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
//         exit(EXIT_FAILURE); \
//     } \
// } while (0)

// #define CUSPARSE_CHECK(func)                                                   \
// {                                                                              \
//     cusparseStatus_t status = (func);                                          \
//     if (status != CUSPARSE_STATUS_SUCCESS) {                                   \
//         printf("cuSPARSE API failed at line %d with error: %s (%d)\n",         \
//                __LINE__, cusparseGetErrorString(status), status);              \
//         exit(EXIT_FAILURE);                                                    \
//     }                                                                          \
// }
// #pragma once

// #include <cuda_runtime.h>
// #include <cusparse.h>
// #include <cublas_v2.h>

// #include <sstream>
// #include <stdexcept>
// #include <string>

// namespace harness {

// enum class ErrorKind { Other, OutOfMemory };

// class CudaError : public std::runtime_error {
// public:
//     CudaError(const std::string& message, ErrorKind kind)
//         : std::runtime_error(message), kind_(kind) {}

//     ErrorKind kind() const noexcept { return kind_; }
//     bool out_of_memory() const noexcept { return kind_ == ErrorKind::OutOfMemory; }

// private:
//     ErrorKind kind_;
// };

// namespace detail {

// // Builds the message and throws. Shared by every library's check().
// [[noreturn]] inline void fail(const char* library, int code, const char* description,
//                               const char* expr, const char* file, int line,
//                               ErrorKind kind) {
//     std::ostringstream msg;
//     msg << library << " error " << code << " (" << description << ") in `" << expr
//         << "` at " << file << ":" << line;
//     throw CudaError(msg.str(), kind);
// }

// // One overload per library. The compiler picks the right one from the type
// // of the value returned by the call being checked.
// inline void check(cudaError_t status, const char* expr, const char* file, int line) {
//     if (status != cudaSuccess) {
//         fail("CUDA", static_cast<int>(status), cudaGetErrorString(status), expr, file, line,
//              status == cudaErrorMemoryAllocation ? ErrorKind::OutOfMemory : ErrorKind::Other);
//     }
// }

// inline void check(cusparseStatus_t status, const char* expr, const char* file, int line) {
//     if (status != CUSPARSE_STATUS_SUCCESS) {
//         fail("cuSPARSE", static_cast<int>(status), cusparseGetErrorString(status), expr, file,
//              line,
//              status == CUSPARSE_STATUS_ALLOC_FAILED ? ErrorKind::OutOfMemory : ErrorKind::Other);
//     }
// }

// inline void check(cublasStatus_t status, const char* expr, const char* file, int line) {
//     if (status != CUBLAS_STATUS_SUCCESS) {
//         fail("cuBLAS", static_cast<int>(status), cublasGetStatusString(status), expr, file,
//              line,
//              status == CUBLAS_STATUS_ALLOC_FAILED ? ErrorKind::OutOfMemory : ErrorKind::Other);
//     }
// }

// }  // namespace detail
// }  // namespace harness

// // The macros are thin: they only add the expression text, file and line.
// // All three expand the same way; separate names just make call sites readable.
// #define CUDA_CHECK(expr)     ::harness::detail::check((expr), #expr, __FILE__, __LINE__)
// #define CUSPARSE_CHECK(expr) ::harness::detail::check((expr), #expr, __FILE__, __LINE__)
// #define CUBLAS_CHECK(expr)   ::harness::detail::check((expr), #expr, __FILE__, __LINE__)

// // Call right after a kernel launch. Launch errors are not reported by the
// // launch statement itself, so without this they go unnoticed.
// // Define HARNESS_DEBUG_SYNC (e.g. -DHARNESS_DEBUG_SYNC) to also wait for the
// // kernel to finish, which pins an in-kernel fault to the launch that caused it.
// // Leave it off for benchmarking: the extra sync changes timing.
// #ifdef HARNESS_DEBUG_SYNC
// #define CUDA_CHECK_LAST()                     \
//     do {                                      \
//         CUDA_CHECK(cudaGetLastError());       \
//         CUDA_CHECK(cudaDeviceSynchronize());  \
//     } while (0)
// #else
// #define CUDA_CHECK_LAST() CUDA_CHECK(cudaGetLastError())
// #endif