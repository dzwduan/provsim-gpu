# The committed subjects of the replay driver. This fragment is included by
# tests/model/CMakeLists.txt and registers only this plan's tests.

set(replay_scratch "${CMAKE_CURRENT_BINARY_DIR}/scratch/replay")
file(MAKE_DIRECTORY "${replay_scratch}")

add_executable(model_gpu_replay_driver_test gpu_replay_driver_test.cpp)
target_link_libraries(model_gpu_replay_driver_test PRIVATE nvas_sim_run
                                                            nvarchsim_trace_test_support)
target_include_directories(model_gpu_replay_driver_test PRIVATE
  "${PROJECT_SOURCE_DIR}/tests/support"
  "${PROJECT_SOURCE_DIR}/tests/trace"
  "${PROJECT_SOURCE_DIR}/tests/trace/v2")
nvarchsim_apply_warnings(model_gpu_replay_driver_test)
add_test(NAME model-gpu-replay-driver
         COMMAND model_gpu_replay_driver_test
                 "${PROJECT_SOURCE_DIR}/config" "${replay_scratch}")
set_tests_properties(model-gpu-replay-driver PROPERTIES TIMEOUT 10)

add_executable(model_gpu_task_engine_test gpu_task_engine_test.cpp)
target_link_libraries(model_gpu_task_engine_test PRIVATE nvarchsim_model)
target_include_directories(model_gpu_task_engine_test PRIVATE
  "${PROJECT_SOURCE_DIR}/tests/support")
nvarchsim_apply_warnings(model_gpu_task_engine_test)
add_test(NAME model-gpu-task-engine
         COMMAND model_gpu_task_engine_test
                 "${PROJECT_SOURCE_DIR}/config/target_rtx4090.txt"
                 "${PROJECT_SOURCE_DIR}/config/target_rtx5090.txt")

add_executable(model_target_identity_test target_identity_test.cpp)
target_link_libraries(model_target_identity_test PRIVATE nvarchsim_model)
target_include_directories(model_target_identity_test PRIVATE
  "${PROJECT_SOURCE_DIR}/tests/support")
nvarchsim_apply_warnings(model_target_identity_test)
add_test(NAME model-target-identity
         COMMAND model_target_identity_test "${replay_scratch}")

add_executable(model_runtime_dependency_graph_test runtime_dependency_graph_test.cpp)
target_link_libraries(model_runtime_dependency_graph_test PRIVATE nvarchsim_model)
target_include_directories(model_runtime_dependency_graph_test PRIVATE
  "${PROJECT_SOURCE_DIR}/tests/support")
nvarchsim_apply_warnings(model_runtime_dependency_graph_test)
add_test(NAME model-runtime-dependency-graph
         COMMAND model_runtime_dependency_graph_test)

add_executable(model_sm80_config_test sm80_config_test.cpp)
target_link_libraries(model_sm80_config_test PRIVATE nvarchsim_model)
target_include_directories(model_sm80_config_test PRIVATE
  "${PROJECT_SOURCE_DIR}/tests/support")
nvarchsim_apply_warnings(model_sm80_config_test)
add_test(NAME model-sm80-config
         COMMAND model_sm80_config_test
                 "${PROJECT_SOURCE_DIR}/config/target_a800.txt"
                 "${PROJECT_SOURCE_DIR}/config/memory_structure.txt"
                 "${PROJECT_SOURCE_DIR}/config/memory_latency.txt"
                 "${PROJECT_SOURCE_DIR}/config/sm_core_sm80.txt"
                 "${PROJECT_SOURCE_DIR}/config/sm_replay.txt"
                 "${PROJECT_SOURCE_DIR}/config/tensor_pipe.txt"
                 "${PROJECT_SOURCE_DIR}/config/run_sm80_smoke.txt")

add_executable(model_replay_driver_test replay_driver_test.cpp)
target_link_libraries(model_replay_driver_test PRIVATE nvarchsim_model)
# check.h is the project's test harness; sm_test_support.h is this directory's
# row builder, and the driver's rows are built with the same one the SM's are.
target_include_directories(model_replay_driver_test PRIVATE
  "${PROJECT_SOURCE_DIR}/tests/support"
  "${CMAKE_CURRENT_SOURCE_DIR}")
nvarchsim_apply_warnings(model_replay_driver_test)

# The shipped files are arguments rather than compiled-in paths: the subject is
# the configuration this project ships, and a driver that read its own copy of
# the batch sizes would agree with itself while config/sm_replay.txt drifted.
add_test(NAME model-replay-driver
         COMMAND model_replay_driver_test
                 "${PROJECT_SOURCE_DIR}/config/sm_core.txt"
                 "${PROJECT_SOURCE_DIR}/config/sm_replay.txt"
                 "${PROJECT_SOURCE_DIR}/config/tensor_pipe.txt"
                 "${replay_scratch}")

# The two access modes of spec-01 s.3.8 over one run. It is a second executable
# rather than a row of the one above because it needs both encodings and the
# conformance procedure that decides two containers are one run, and the subject
# above is deliberately independent of every encoding.
#
# sample_program.cpp and conformance.cpp come from nvarchsim_trace_test_support.
# A comparison of two encodings that built a separate program would be comparing
# that program against itself rather than the trace layer's shared fixture.
add_executable(model_replay_access_mode_test replay_access_mode_test.cpp)
target_link_libraries(model_replay_access_mode_test PRIVATE nvas_sim_run
                                                            nvarchsim_trace_test_support)
target_include_directories(model_replay_access_mode_test PRIVATE
  "${PROJECT_SOURCE_DIR}/tests/support"
  "${PROJECT_SOURCE_DIR}/tests/trace"
  "${CMAKE_CURRENT_SOURCE_DIR}")
nvarchsim_apply_warnings(model_replay_access_mode_test)

add_test(NAME model-replay-access-mode
         COMMAND model_replay_access_mode_test
                 "${PROJECT_SOURCE_DIR}/config/sm_core.txt"
                 "${PROJECT_SOURCE_DIR}/config/sm_replay.txt"
                 "${PROJECT_SOURCE_DIR}/config/tensor_pipe.txt"
                 "${PROJECT_SOURCE_DIR}/config/trace_reader.txt"
                 "${PROJECT_SOURCE_DIR}/config/trace_v2_writer.txt"
                 "${replay_scratch}")
