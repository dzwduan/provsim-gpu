# The committed subjects of the SM core.

function(nvarchsim_sm_test name source)
  add_executable(${name} ${source})
  target_link_libraries(${name} PRIVATE nvarchsim_model)
  # check.h is the project's test harness; sm_test_support.h is this directory's
  # row builder, reached by include path so a fixture never copies one.
  target_include_directories(${name} PRIVATE
    "${PROJECT_SOURCE_DIR}/tests/support"
    "${CMAKE_CURRENT_SOURCE_DIR}")
  nvarchsim_apply_warnings(${name})
endfunction()

set(sm_scratch "${CMAKE_CURRENT_BINARY_DIR}/scratch/sm")
file(MAKE_DIRECTORY "${sm_scratch}")

nvarchsim_sm_test(model_sm_dependence_test sm_dependence_test.cpp)
add_test(NAME model-sm-dependence COMMAND model_sm_dependence_test)

nvarchsim_sm_test(model_sm_register_file_test sm_register_file_test.cpp)
add_test(NAME model-sm-register-file COMMAND model_sm_register_file_test)

# The layer's own parameter files are arguments rather than copies, so a
# parameter added to the loader and forgotten there fails this test. The SM
# builds the tensor pipe, so config/tensor_pipe.txt is one of its bases.
nvarchsim_sm_test(model_sm_issue_test sm_issue_test.cpp)
add_test(NAME model-sm-issue
         COMMAND model_sm_issue_test "${PROJECT_SOURCE_DIR}/config/sm_core.txt"
                 "${PROJECT_SOURCE_DIR}/config/tensor_pipe.txt" "${sm_scratch}")

nvarchsim_sm_test(model_sm_memory_test sm_memory_test.cpp)
add_test(NAME model-sm-memory
         COMMAND model_sm_memory_test "${PROJECT_SOURCE_DIR}/config/sm_core.txt"
                 "${PROJECT_SOURCE_DIR}/config/tensor_pipe.txt" "${sm_scratch}")

nvarchsim_sm_test(model_sm_spinloop_test sm_spinloop_test.cpp)
add_test(NAME model-sm-spinloop
         COMMAND model_sm_spinloop_test "${PROJECT_SOURCE_DIR}/config/sm_core.txt"
                 "${PROJECT_SOURCE_DIR}/config/tensor_pipe.txt" "${sm_scratch}")
