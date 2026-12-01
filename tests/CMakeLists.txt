add_executable(test_check test_check.cu)
target_link_libraries(test_check PRIVATE harness)

enable_testing()
add_test(NAME check_harness COMMAND test_check)

add_executable(test_device_buffer test_device_buffer.cu)
target_link_libraries(test_device_buffer PRIVATE harness)
add_test(NAME device_buffer_harness COMMAND test_device_buffer)

add_executable(test_warp test_warp.cu)
target_link_libraries(test_warp PRIVATE harness)
add_test(NAME warp_harness COMMAND test_warp)

add_executable(test_registry test_registry.cu)
target_link_libraries(test_registry PRIVATE harness)
add_test(NAME registry_harness COMMAND test_registry)

add_executable(test_device_info test_device_info.cu)
target_link_libraries(test_device_info PRIVATE harness)
add_test(NAME device_info_harness COMMAND test_device_info)

add_executable(test_gpu_timer test_gpu_timer.cu)
target_link_libraries(test_gpu_timer PRIVATE harness)
add_test(NAME gpu_timer_harness COMMAND test_gpu_timer)
