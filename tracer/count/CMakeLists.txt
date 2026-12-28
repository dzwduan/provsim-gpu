# The independent count, plan-t-tracer AC-1.
#
# No LIBRARIES line, and that is the point of the target rather than an
# omission: this tool links nothing of the tracer, so the number it produces
# cannot have come from the code that produced the number it is compared with.
nvarchsim_nvbit_tool(
  NAME nvtrc_count
  INJECT inject_funcs.cu
  HOST_SOURCES
    nvtrc_count.cu)

if(NVARCHSIM_ENABLE_SM120_COMPAT)
  nvarchsim_nvbit_tool(
    NAME nvtrc_count_sm120
    ARCH 120
    INJECT inject_funcs.cu
    HOST_SOURCES
      nvtrc_count.cu)
endif()
