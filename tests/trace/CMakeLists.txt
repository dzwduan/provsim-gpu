# Shared fixtures are compiled once. They are used by trace, replay, and validate
# tests; compiling copies into every executable was the largest avoidable part
# of a clean test build.
add_library(nvarchsim_trace_test_support STATIC
            sample_program.cpp conformance.cpp v2/v2_sample.cpp)
target_link_libraries(nvarchsim_trace_test_support PUBLIC nvarchsim_trace)
target_include_directories(nvarchsim_trace_test_support
  PUBLIC "${PROJECT_SOURCE_DIR}/tests/support"
         "${CMAKE_CURRENT_SOURCE_DIR}"
         "${CMAKE_CURRENT_SOURCE_DIR}/v2")
nvarchsim_apply_warnings(nvarchsim_trace_test_support)

function(nvarchsim_trace_test name)
  add_executable(${name} ${ARGN})
  target_link_libraries(${name} PRIVATE nvarchsim_trace_test_support)
  nvarchsim_apply_warnings(${name})
endfunction()

nvarchsim_trace_test(trace_sm89_control_test sm89_control_test.cpp)
add_test(NAME trace-sm89-control COMMAND trace_sm89_control_test)

nvarchsim_trace_test(trace_sm120_control_test sm120_control_test.cpp)
add_test(NAME trace-sm120-control COMMAND trace_sm120_control_test)

nvarchsim_trace_test(trace_target_round_trip_test target_round_trip_test.cpp)
add_test(NAME trace-target-round-trip
         COMMAND trace_target_round_trip_test
                 "${PROJECT_SOURCE_DIR}/config/trace_reader_sm80.txt")

nvarchsim_trace_test(trace_static_tables_test static_tables_test.cpp)
add_test(NAME trace-static-tables COMMAND trace_static_tables_test)

nvarchsim_trace_test(trace_semantic_validation_test semantic_validation_test.cpp)
add_test(NAME trace-semantic-validation COMMAND trace_semantic_validation_test)

nvarchsim_trace_test(trace_v1_writer_test v1_writer_test.cpp)
add_test(NAME trace-v1-writer COMMAND trace_v1_writer_test)

# The reader reads the bounds it enforces from the file the project ships, which
# is why the path is an argument: a copy of those numbers written here would let
# config/trace_reader.txt drift below what this project's own sample needs
# without anything failing.
set(trace_scratch "${CMAKE_CURRENT_BINARY_DIR}/scratch")
file(MAKE_DIRECTORY "${trace_scratch}")

nvarchsim_trace_test(trace_v1_reader_test v1_reader_test.cpp)
add_test(NAME trace-v1-reader
         COMMAND trace_v1_reader_test "${PROJECT_SOURCE_DIR}/config/trace_reader.txt"
                 "${trace_scratch}")

# The twelve rejections. It takes the same shipped configuration as the reader
# test, because a fixture about a configured bound has to be about the bound the
# project ships rather than one written beside the fixture.
nvarchsim_trace_test(trace_v1_fixtures_test v1_fixtures_test.cpp)
add_test(NAME trace-v1-fixtures
         COMMAND trace_v1_fixtures_test "${PROJECT_SOURCE_DIR}/config/trace_reader.txt")

# The inspector's report. It links the report library from tools/ rather than
# running the built binary, so the subject is what the report says about a
# container and not a redirection.
add_executable(trace_inspect_report_test inspect_report_test.cpp)
target_link_libraries(trace_inspect_report_test PRIVATE nvtrc_inspect_report
                                                        nvarchsim_trace_test_support)
nvarchsim_apply_warnings(trace_inspect_report_test)
add_test(NAME trace-inspect-report
         COMMAND trace_inspect_report_test "${PROJECT_SOURCE_DIR}/config/trace_reader.txt"
                 "${trace_scratch}")

# The conformance procedure over containers on disk, plan-l1-v2-stages AC-5.
# It is built only when its campaign requests it and is not registered with add_test: the
# containers it decides over come from a trace campaign on a GPU host and exist
# in no build tree, so a registered check would have nothing to compare and would
# either fail everywhere or pass by comparing nothing. Its driver is
# microbench/conformance-campaign.sh and the reasoning is in the subject's own
# header. What is registered instead, and stays registered, is trace-v2-container,
# which runs the same procedure over containers it builds itself.
add_executable(trace_conformance_corpus EXCLUDE_FROM_ALL conformance_corpus.cpp)
target_link_libraries(trace_conformance_corpus PRIVATE nvarchsim_trace_test_support)
nvarchsim_apply_warnings(trace_conformance_corpus)

# The v2 encoding's subjects. They belong to another plan and are added there,
# after trace_scratch exists, since they use the same scratch directory.
add_subdirectory(v2)
