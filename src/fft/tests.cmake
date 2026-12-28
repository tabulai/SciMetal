# FFT tests: the planner (no device needed) and the GPU transforms against a
# double-precision reference, also under Metal API and shader validation.
add_executable(sm_fft_plan_test tests/native/fft_plan_test.cpp)
target_include_directories(sm_fft_plan_test PRIVATE src)
target_link_libraries(sm_fft_plan_test PRIVATE mscore_test)
sm_add_gpu_test(fft_plan sm_fft_plan_test PLAIN)

if(SM_ENABLE_METAL)
  add_executable(sm_fft_gpu_test tests/native/fft_gpu_test.cpp)
  target_include_directories(sm_fft_gpu_test PRIVATE src)
  target_link_libraries(sm_fft_gpu_test PRIVATE mscore_test Threads::Threads)
  sm_add_gpu_test(fft_gpu sm_fft_gpu_test PLAIN VALIDATED)
  add_executable(sm_fft_stream_test tests/native/fft_stream_test.cpp)
  target_include_directories(sm_fft_stream_test PRIVATE src src/runtime)
  target_include_directories(sm_fft_stream_test SYSTEM PRIVATE "${SM_METAL_CPP_DIR}")
  target_compile_definitions(sm_fft_stream_test PRIVATE METALCPP_SYMBOL_VISIBILITY_HIDDEN=1)
  target_link_libraries(sm_fft_stream_test PRIVATE mscore_test Threads::Threads)
  sm_add_gpu_test(fft_stream sm_fft_stream_test PLAIN VALIDATED)
  # The same with the CPU-GPU handshake, which is off by default (runtime/rendezvous.hpp).
  add_test(NAME fft_gpu_gated COMMAND sm_fft_gpu_test)
  add_test(NAME fft_stream_gated COMMAND sm_fft_stream_test)
  set_tests_properties(fft_gpu_gated fft_stream_gated PROPERTIES ENVIRONMENT "SCIMETAL_GPU_SYNC=gate")
  set_tests_properties(fft_gpu fft_gpu_validated fft_gpu_gated fft_stream fft_stream_validated fft_stream_gated PROPERTIES TIMEOUT 600)
endif()
