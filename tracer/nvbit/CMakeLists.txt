# The tracer, spec-02. Two host translation units and one injected one.
#
# The static libraries on the LIBRARIES line are the whole of the encode path:
# nvarchsim_tracer_host holds the spool, the opcode table, the producer's
# control extractor and the encode stage, and nvarchsim_trace holds the one v1
# writer and the one v2 writer this project has, the second of which reaches the
# encoding stages of spec-01 section 7. Linking them is what spec-02 section 6
# means by the tool not having an encoder of its own, and it is also what
# plan-t-tracer AC-6 means by the compressor being linked rather than
# reimplemented: two bindings would put this writer and the reader on different
# code for a stage whose whole obligation is that its inverse is exact.
#
# LZ4 and zstd arrive on SYSTEM_LIBRARIES because nvarchsim_trace links them
# privately and this link line is written out rather than composed by CMake, so
# a private dependency of an archive does not come with the archive. The paths
# are the ones src/trace/v2/CMakeLists.txt found; they are cache entries, and
# src/ is configured before tracer/, so they are set by the time this is read.
# Finding them a second time here would be a second place the two codecs could
# be resolved from and a second place they could disagree.
nvarchsim_nvbit_tool(
  NAME nvtrc_trace
  INJECT inject_funcs.cu
  HOST_SOURCES
    nvtrc_trace.cu
    static_pass.cu
  TOOL_FUNC
    tool_func/flush_channel.cu
  LIBRARIES
    nvarchsim_tracer_host
    nvarchsim_trace
    nvarchsim_support
  SYSTEM_LIBRARIES
    "${NVARCHSIM_LZ4_LIBRARY}"
    "${NVARCHSIM_ZSTD_LIBRARY}")
