file(GLOB_RECURSE SPMV_KERNEL_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/*.cu"
)

add_library(spmv_kernels OBJECT ${SPMV_KERNEL_SOURCES})
target_include_directories(spmv_kernels PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(spmv_kernels PUBLIC harness)

add_executable(test_correctness apps/test_correctness.cu)
target_link_libraries(test_correctness PRIVATE spmv_kernels)

enable_testing()
add_test(NAME spmv_correctness COMMAND test_correctness)