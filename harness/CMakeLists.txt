add_library(harness INTERFACE)

target_include_directories(harness INTERFACE
  "${CMAKE_CURRENT_SOURCE_DIR}/.."
)

target_link_libraries(harness INTERFACE
  CUDA::cudart
  CUDA::cusparse
  CUDA::cublas
)
