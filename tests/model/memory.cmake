# plan-l3-memory's committed subjects. This fragment is included by
# tests/model/CMakeLists.txt and registers only this plan's tests, for the same
# reason src/model/memory.cmake exists.

set(nvarchsim_memory_scratch "${CMAKE_CURRENT_BINARY_DIR}/memory-scratch")
file(MAKE_DIRECTORY "${nvarchsim_memory_scratch}")

function(nvarchsim_memory_test name source)
  add_executable(${name} ${source})
  target_link_libraries(${name} PRIVATE nvarchsim_model)
  # check.h is the project's test harness and lives with the layer that first
  # needed it. Reaching it by include path rather than by copy keeps one
  # definition of what a recorded failure prints.
  target_include_directories(${name} PRIVATE "${PROJECT_SOURCE_DIR}/tests/support")
  nvarchsim_apply_warnings(${name})
endfunction()

# The shipped table is an argument rather than a compiled-in path: the subject
# is the file this project ships, and a test that carried its own copy of the
# numbers would agree with itself while the shipped configuration drifted.
nvarchsim_memory_test(model_memory_latency_test memory_latency_test.cpp)
add_test(NAME model-memory-latency
         COMMAND model_memory_latency_test
                 "${PROJECT_SOURCE_DIR}/config/memory_latency.txt"
                 "${nvarchsim_memory_scratch}")

nvarchsim_memory_test(model_memory_params_test memory_params_test.cpp)
add_test(NAME model-memory-params
         COMMAND model_memory_params_test
                 "${PROJECT_SOURCE_DIR}/config/memory_structure.txt"
                 "${nvarchsim_memory_scratch}")

nvarchsim_memory_test(model_memory_translation_test memory_translation_test.cpp)
add_test(NAME model-memory-translation
         COMMAND model_memory_translation_test
                 "${PROJECT_SOURCE_DIR}/config/run_sm80_translation.txt"
                 "${PROJECT_SOURCE_DIR}/config/target_rtx4090.txt")

# No configuration argument: the coalescer takes its line size and bank geometry
# as arguments, so the subject is the arithmetic and the addresses are the
# test's own.
nvarchsim_memory_test(model_memory_coalescer_test memory_coalescer_test.cpp)
add_test(NAME model-memory-coalescer COMMAND model_memory_coalescer_test)

# The shipped structure alone: the two penalties and the two capacities are what
# the experiment in spec-05 section 7 is expressed in, and the section 4 table
# decides nothing here.
nvarchsim_memory_test(model_memory_constant_test memory_constant_test.cpp)
add_test(NAME model-memory-constant
         COMMAND model_memory_constant_test
                 "${PROJECT_SOURCE_DIR}/config/memory_structure.txt"
                 "${nvarchsim_memory_scratch}")

# Both shipped files, because the environment composes them: the structure
# decides the port and the table decides the latency, and the completion cycle
# this checks is a consequence of the two together.
nvarchsim_memory_test(model_memory_environment_test memory_environment_test.cpp)
add_test(NAME model-memory-environment
         COMMAND model_memory_environment_test
                 "${PROJECT_SOURCE_DIR}/config/target_rtx4090.txt"
                 "${PROJECT_SOURCE_DIR}/config/memory_structure.txt"
                 "${PROJECT_SOURCE_DIR}/config/memory_latency.txt"
                 "${nvarchsim_memory_scratch}")
