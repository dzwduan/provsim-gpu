# Four tests read the support primitives; the CUDA test reads the configure-time
# verdict because CUDA directories are optional on the development host.

set(scratch "${CMAKE_CURRENT_BINARY_DIR}/scratch")
file(MAKE_DIRECTORY "${scratch}")

function(nvarchsim_support_test name source)
  add_executable(${name} ${source})
  target_link_libraries(${name} PRIVATE nvarchsim_support)
  target_include_directories(${name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  nvarchsim_apply_warnings(${name})
endfunction()

nvarchsim_support_test(support_status_diagnostic_test status_diagnostic_test.cpp)
add_test(NAME support-status-diagnostic COMMAND support_status_diagnostic_test)

nvarchsim_support_test(support_config_tree_test config_tree_test.cpp)
add_test(NAME support-config-tree COMMAND support_config_tree_test "${scratch}")

# The request the caller made, as distinct from what CMake resolved. A dash
# rather than an empty string, because an empty argument and a missing one are
# the same thing on a command line and the test has to tell them apart.
set(requested_compiler "$ENV{NVARCHSIM_CXX_COMPILER}")
if(NOT requested_compiler)
  set(requested_compiler "-")
endif()

nvarchsim_support_test(support_provenance_test provenance_test.cpp)
add_test(NAME support-provenance
         COMMAND support_provenance_test
                 "${CMAKE_BINARY_DIR}/toolchain-identity.txt"
                 "${requested_compiler}"
                 "${scratch}")

# The parameter-provenance vocabulary is read here rather than in tests/validate
# because it is this layer's: the model and the validation harness both tag their
# parameters through it, and a subject held by one of them would be a subject the
# other's failures do not reach.
nvarchsim_support_test(support_parameter_provenance_test parameter_provenance_test.cpp)
add_test(NAME support-parameter-provenance
         COMMAND support_parameter_provenance_test "${scratch}")

add_test(NAME cuda-guard
         COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/cuda_guard_test.py"
                 --verdict "${CMAKE_BINARY_DIR}/cuda-guard.txt")

add_test(NAME l1-mapping-experiment
         COMMAND ${Python3_EXECUTABLE}
                 "${CMAKE_CURRENT_SOURCE_DIR}/l1_mapping_experiment_test.py"
                 --script "${PROJECT_SOURCE_DIR}/scripts/l1-mapping-experiment.py"
                 --duplicate-sm89-sass
                 "${PROJECT_SOURCE_DIR}/tests/fixtures/validate/l1_mapping_duplicate_sm89.sass"
                 --branch-gate-sm89-sass
                 "${PROJECT_SOURCE_DIR}/tests/fixtures/validate/l1_mapping_branch_gate_sm89.sass"
                 --ncu-fatal-stderr
                 "${PROJECT_SOURCE_DIR}/tests/fixtures/validate/ncu_zero_exit_lock_error.stderr"
                 --scratch "${scratch}")

add_test(NAME workload-report
         COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/workload_report_test.py"
                 --report "${PROJECT_SOURCE_DIR}/scripts/workload-report.py"
                 --campaign-script "${PROJECT_SOURCE_DIR}/scripts/workload-campaign.py"
                 --scratch "${scratch}/workload-report")

add_test(NAME workload-campaign
         COMMAND ${Python3_EXECUTABLE}
                 "${CMAKE_CURRENT_SOURCE_DIR}/workload_campaign_test.py"
                 "${PROJECT_SOURCE_DIR}/scripts/workload-campaign.py"
                 "${PROJECT_SOURCE_DIR}/config/lanes"
                 "${scratch}/workload-campaign")

add_test(NAME inference-campaign
         COMMAND ${Python3_EXECUTABLE}
                 "${CMAKE_CURRENT_SOURCE_DIR}/inference_campaign_test.py"
                 --script "${PROJECT_SOURCE_DIR}/scripts/inference-campaign.py"
                 --manifest "${PROJECT_SOURCE_DIR}/config/inference_workloads.json"
                 --scratch "${scratch}/inference-campaign")

add_test(NAME target-identity
         COMMAND ${Python3_EXECUTABLE}
                 "${CMAKE_CURRENT_SOURCE_DIR}/target_identity_test.py"
                 --manifest "${PROJECT_SOURCE_DIR}/config/accel_sim_workloads.json"
                 --target-config "${PROJECT_SOURCE_DIR}/config/target_rtx4090.txt"
                 --remote-script "${PROJECT_SOURCE_DIR}/scripts/remote.sh"
                 --inventory-script "${PROJECT_SOURCE_DIR}/scripts/accel-sim-inventory.sh")
