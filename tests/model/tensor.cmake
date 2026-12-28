# The committed subjects of the tensor pipe. This fragment is written by one
# plan only; see the note in tests/model/CMakeLists.txt.

function(nvarchsim_tensor_test name source)
  add_executable(${name} ${source})
  target_link_libraries(${name} PRIVATE nvarchsim_model)
  # check.h is the project's test harness. tensor_test_support.h is this
  # directory's fixture reader and it uses sm_test_support.h's row builder, so
  # both are reached by include path and neither is copied.
  target_include_directories(${name} PRIVATE
    "${PROJECT_SOURCE_DIR}/tests/support"
    "${CMAKE_CURRENT_SOURCE_DIR}")
  nvarchsim_apply_warnings(${name})
endfunction()

set(tensor_scratch "${CMAKE_CURRENT_BINARY_DIR}/scratch/tensor")
file(MAKE_DIRECTORY "${tensor_scratch}")

# The disassembly scans are arguments rather than transcriptions: a check that
# carried its own copy of what cuobjdump printed would agree with itself while
# the scan changed underneath it.
nvarchsim_tensor_test(model_tensor_taxonomy_test tensor_taxonomy_test.cpp)
add_test(NAME model-tensor-taxonomy
         COMMAND model_tensor_taxonomy_test "${PROJECT_SOURCE_DIR}/tests/fixtures/probe")

# The layer's own parameter file is an argument for the same reason the SM
# core's is: a rate added to the loader and forgotten there fails this test.
nvarchsim_tensor_test(model_tensor_params_test tensor_params_test.cpp)
add_test(NAME model-tensor-params
         COMMAND model_tensor_params_test
                 "${PROJECT_SOURCE_DIR}/config/tensor_pipe.txt" "${tensor_scratch}")

nvarchsim_tensor_test(model_tensor_pipe_test tensor_pipe_test.cpp)
add_test(NAME model-tensor-pipe
         COMMAND model_tensor_pipe_test
                 "${PROJECT_SOURCE_DIR}/config/tensor_pipe.txt"
                 "${PROJECT_SOURCE_DIR}/tests/fixtures/probe" "${tensor_scratch}")
