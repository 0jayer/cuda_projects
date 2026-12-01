add_executable(test_check check/test_check.cu)
target_link_libraries(test_check PRIVATE harness)

enable_testing()
add_test(NAME check_harness COMMAND test_check)

add_executable(test_compare compare/test_compare.cu)
target_link_libraries(test_compare PRIVATE harness)
add_test(NAME compare_harness COMMAND test_compare)

add_executable(test_stats benchmark/test_stats.cpp)
target_link_libraries(test_stats PRIVATE harness)
add_test(NAME stats_harness COMMAND test_stats)

add_executable(test_bench_runner benchmark/test_bench_runner.cu)
target_link_libraries(test_bench_runner PRIVATE harness)
add_test(NAME bench_runner_harness COMMAND test_bench_runner)

add_executable(test_csv_writer output/test_csv_writer.cpp)
target_link_libraries(test_csv_writer PRIVATE harness)
add_test(NAME csv_writer_harness COMMAND test_csv_writer)

add_executable(test_nvtx_range profiling/test_nvtx_range.cpp)
target_link_libraries(test_nvtx_range PRIVATE harness)
add_test(NAME nvtx_range_harness COMMAND test_nvtx_range)

add_executable(test_l2_flush cache/test_l2_flush.cu)
target_link_libraries(test_l2_flush PRIVATE harness)
add_test(NAME l2_flush_harness COMMAND test_l2_flush)

add_executable(test_peak_bandwidth bandwidth/test_peak_bandwidth.cu)
target_link_libraries(test_peak_bandwidth PRIVATE harness)
add_test(NAME peak_bandwidth_harness COMMAND test_peak_bandwidth)

add_executable(test_device_allocator device_buffer/test_device_allocator.cu)
target_link_libraries(test_device_allocator PRIVATE harness)
add_test(NAME device_allocator_harness COMMAND test_device_allocator)

add_executable(test_device_buffer device_buffer/test_device_buffer.cu)
target_link_libraries(test_device_buffer PRIVATE harness)
add_test(NAME device_buffer_harness COMMAND test_device_buffer)

add_executable(test_device_transfer device_buffer/test_device_transfer.cu)
target_link_libraries(test_device_transfer PRIVATE harness)
add_test(NAME device_transfer_harness COMMAND test_device_transfer)

add_executable(test_warp_config warp/test_warp_config.cu)
target_link_libraries(test_warp_config PRIVATE harness)
add_test(NAME warp_config_harness COMMAND test_warp_config)

add_executable(test_warp_index warp/test_warp_index.cu)
target_link_libraries(test_warp_index PRIVATE harness)
add_test(NAME warp_index_harness COMMAND test_warp_index)

add_executable(test_warp_ops warp/test_warp_ops.cu)
target_link_libraries(test_warp_ops PRIVATE harness)
add_test(NAME warp_ops_harness COMMAND test_warp_ops)

add_executable(test_warp_reduce warp/test_warp_reduce.cu)
target_link_libraries(test_warp_reduce PRIVATE harness)
add_test(NAME warp_reduce_harness COMMAND test_warp_reduce)

add_executable(test_registry registry/test_registry.cu)
target_link_libraries(test_registry PRIVATE harness)
add_test(NAME registry_harness COMMAND test_registry)

add_executable(test_registry_errors registry/test_registry_errors.cu)
target_link_libraries(test_registry_errors PRIVATE harness)
add_test(NAME registry_errors_harness COMMAND test_registry_errors)

add_executable(test_registry_listing registry/test_registry_listing.cu)
target_link_libraries(test_registry_listing PRIVATE harness)
add_test(NAME registry_listing_harness COMMAND test_registry_listing)

add_executable(test_device_info device_info/test_device_info.cu)
target_link_libraries(test_device_info PRIVATE harness)
add_test(NAME device_info_harness COMMAND test_device_info)

add_executable(test_gpu_timer timer/test_gpu_timer.cu)
target_link_libraries(test_gpu_timer PRIVATE harness)
add_test(NAME gpu_timer_harness COMMAND test_gpu_timer)
