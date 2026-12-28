# Tests for the tracer layer.
#
# tests/ is configured before tracer/ and tracer/ is configured only on a host
# with a CUDA toolkit, so the library the subjects below link cannot be assumed
# to exist yet. Both this file and tracer/CMakeLists.txt add tracer/host/ under
# the same guard, which defines it exactly once whichever of the two is reached
# first and keeps the subjects buildable on a host with no GPU. That is what the
# split is for: every check here runs in the local lane.

if(NOT TARGET nvarchsim_tracer_host)
  add_subdirectory("${PROJECT_SOURCE_DIR}/tracer/host" "${CMAKE_CURRENT_BINARY_DIR}/host")
endif()

function(nvarchsim_tracer_test name)
  add_executable(${name} ${ARGN})
  target_link_libraries(${name} PRIVATE nvarchsim_tracer_host)
  target_include_directories(${name} PRIVATE "${PROJECT_SOURCE_DIR}/tests/support"
                                             "${CMAKE_CURRENT_SOURCE_DIR}")
  nvarchsim_apply_warnings(${name})
endfunction()

nvarchsim_tracer_test(tracer_opcode_table_test opcode_table_test.cpp)
add_test(NAME tracer-opcode-table COMMAND tracer_opcode_table_test)

nvarchsim_tracer_test(tracer_control_decode_test control_decode_test.cpp)
add_test(NAME tracer-control-decode COMMAND tracer_control_decode_test)

nvarchsim_tracer_test(tracer_cubin_target_test cubin_target_test.cpp)
add_test(NAME tracer-cubin-target COMMAND tracer_cubin_target_test)

nvarchsim_tracer_test(tracer_allocation_layout_test allocation_layout_test.cpp)
add_test(NAME tracer-allocation-layout COMMAND tracer_allocation_layout_test)

nvarchsim_tracer_test(tracer_vmm_capture_test vmm_capture_test.cpp)
add_test(NAME tracer-vmm-capture COMMAND tracer_vmm_capture_test)

# The encoder writes a container and reads it back through the shipped reader,
# so it takes the same configuration the reader's own subjects take: the bounds
# a container is accepted under come from config/ and never from beside a test.
set(tracer_scratch "${CMAKE_CURRENT_BINARY_DIR}/scratch")
file(MAKE_DIRECTORY "${tracer_scratch}")

nvarchsim_tracer_test(tracer_encoder_test encoder_test.cpp)
add_test(NAME tracer-encoder
         COMMAND tracer_encoder_test "${PROJECT_SOURCE_DIR}/config/trace_reader.txt"
                 "${tracer_scratch}")

# The spinloop rule of spec-02 section 7 spans the producer and the encode
# stage, so its subject writes both halves of the fixture and reads the
# container back through the shipped reader for the same reason the encoder's
# does. It takes a second file because the operand record the rule produces is
# only legal in a v2 container: the writer's stage selection is what decides
# what a run emits, it comes from config/ and never from beside a test, and the
# shipped selection with every stage on is the one an encode has to survive.
nvarchsim_tracer_test(tracer_spinloop_test spinloop_test.cpp)
add_test(NAME tracer-spinloop
         COMMAND tracer_spinloop_test "${PROJECT_SOURCE_DIR}/config/trace_reader.txt"
                 "${PROJECT_SOURCE_DIR}/config/trace_v2_stage5.txt" "${tracer_scratch}")

nvarchsim_tracer_test(tracer_block_check_test block_check_test.cpp)
add_test(NAME tracer-block-check COMMAND tracer_block_check_test "${tracer_scratch}")
