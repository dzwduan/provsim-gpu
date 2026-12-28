# The half of the tracer that is not CUDA: the opcode mapping, the producer's
# own control extraction, the cubin target read, the spool format and the encode
# stage of spec-02 section 6.
#
# It is a separate target from the NVBit tool for one reason. The root
# CMakeLists.txt adds tracer/ only when a CUDA toolkit was found, so everything
# under it is unreachable on a host without one; the encode stage is where every
# decision this tool makes about a container's contents is taken, and a stage
# that could only be compiled on the machine that has the GPU could only be
# checked there too. Nothing here includes a CUDA or NVBit header.
#
# The include path reaches the project root as well as include/, because the
# device-side sources include tracer/host/spool_record.h by the same path the
# host sources use it and a second spelling of one header is how two copies of a
# layout start.

add_library(nvarchsim_tracer_host STATIC
  block_check.cpp
  capture.cpp
  control_decode.cpp
  cubin_target.cpp
  encoder.cpp
  opcode_table.cpp
  spinloop.cpp
  spool_file.cpp
  vmm_capture.cpp)
target_include_directories(nvarchsim_tracer_host PUBLIC "${PROJECT_SOURCE_DIR}"
                                                        "${PROJECT_SOURCE_DIR}/include")
target_link_libraries(nvarchsim_tracer_host PUBLIC nvarchsim_trace)
nvarchsim_apply_warnings(nvarchsim_tracer_host)
