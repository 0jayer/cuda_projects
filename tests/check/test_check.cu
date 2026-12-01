// test_check.cu
#include <cstdio>
#include <string>

#include <harness/check/check.cuh>

#define EXPECT(cond)                                                    \
    do {                                                                \
        if (!(cond)) {                                                  \
            printf("  FAIL (line %d): %s\n", __LINE__, #cond);          \
            ++failures;                                                 \
        }                                                               \
    } while (0)

static int failures = 0;

// What happened when we ran a piece of code that might throw.
struct Outcome {
    bool threw = false;
    bool oom = false;
    std::string message;
};

template <typename F>
Outcome run(F &&fn)
{
    Outcome out;
    try {
        fn();
    } catch (const harness::CudaError &e) {
        out.threw = true;
        out.oom = e.out_of_memory();
        out.message = e.what();
    }
    return out;
}

static void test_success_paths()
{
    printf("success paths\n");
    Outcome o = run([] {
        void *p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, 1024));
        CUDA_CHECK(cudaFree(p));

        cusparseHandle_t sp;
        CUSPARSE_CHECK(cusparseCreate(&sp));
        CUSPARSE_CHECK(cusparseDestroy(sp));

        cublasHandle_t bl;
        CUBLAS_CHECK(cublasCreate(&bl));
        CUBLAS_CHECK(cublasDestroy(bl));
    });
    EXPECT(!o.threw);
}

static void test_out_of_memory()
{
    printf("out of memory is flagged\n");
    Outcome o = run([] {
        void *p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, size_t(1) << 50));   // 1 PiB: impossible
    });
    EXPECT(o.threw);
    EXPECT(o.oom);
}

static void test_other_errors_not_flagged_as_oom()
{
    printf("other errors are not flagged as out of memory\n");

    Outcome cuda = run([] { CUDA_CHECK(cudaSetDevice(9999)); });   // no such GPU
    cudaGetLastError();                                            // clear the recorded error
    EXPECT(cuda.threw);
    EXPECT(!cuda.oom);

    Outcome sparse = run([] { CUSPARSE_CHECK(cusparseSetStream(nullptr, 0)); });
    EXPECT(sparse.threw);
    EXPECT(!sparse.oom);

    Outcome blas = run([] { CUBLAS_CHECK(cublasDestroy(nullptr)); });
    EXPECT(blas.threw);
    EXPECT(!blas.oom);
}

static void test_message_contents()
{
    printf("message names the library, the call and the file\n");

    Outcome o = run([] { CUDA_CHECK(cudaSetDevice(9999)); });
    cudaGetLastError();
    printf("  message: %s\n", o.message.c_str());
    EXPECT(o.message.find("CUDA error") != std::string::npos);
    EXPECT(o.message.find("cudaSetDevice(9999)") != std::string::npos);
    EXPECT(o.message.find("test_check.cu") != std::string::npos);

    Outcome s = run([] { CUSPARSE_CHECK(cusparseSetStream(nullptr, 0)); });
    EXPECT(s.message.find("cuSPARSE error") != std::string::npos);

    Outcome b = run([] { CUBLAS_CHECK(cublasDestroy(nullptr)); });
    EXPECT(b.message.find("cuBLAS error") != std::string::npos);
}

static void test_macro_behaviour()
{
    printf("macros evaluate once and work in unbraced if/else\n");

    int calls = 0;
    auto once = [&]() { ++calls; return cudaSuccess; };
    CUDA_CHECK(once());
    EXPECT(calls == 1);

    int branch = 0;
    if (branch == 0) CUDA_CHECK(cudaSuccess); else branch = 1;
    EXPECT(branch == 0);
}

__global__ void empty_kernel() {}

static void test_check_last()
{
    printf("CUDA_CHECK_LAST catches launch errors\n");

    Outcome ok = run([] {
        empty_kernel<<<1, 32>>>();
        CUDA_CHECK_LAST();
    });
    EXPECT(!ok.threw);

    Outcome bad = run([] {
        empty_kernel<<<1, 4096>>>();      // the limit is 1024 threads per block
        CUDA_CHECK_LAST();
    });
    EXPECT(bad.threw);
    EXPECT(!bad.oom);
    EXPECT(bad.message.find("cudaGetLastError()") != std::string::npos);
}

int main()
{
    test_success_paths();
    test_out_of_memory();
    test_other_errors_not_flagged_as_oom();
    test_message_contents();
    test_macro_behaviour();
    test_check_last();

    if (failures == 0) {
        printf("all tests passed\n");
        return 0;
    }
    printf("%d check(s) failed\n", failures);
    return 1;
}