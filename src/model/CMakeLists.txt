# The model layer is the one layer three plans write at the same time, so this
# file names no source. Each fragment belongs to exactly one plan and appends to
# NVARCHSIM_MODEL_SOURCES; without the split the three worktrees would all add
# sources to this file and conflict on every merge.
set(NVARCHSIM_MODEL_SOURCES "")

include(${CMAKE_CURRENT_SOURCE_DIR}/sm.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/replay.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/memory.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/tensor.cmake)

nvarchsim_layer_library(
  TARGET nvarchsim_model
  SEAM_HEADER model/model_seam.h
  SOURCES ${NVARCHSIM_MODEL_SOURCES}
  LINK nvarchsim_support nvarchsim_engine nvarchsim_trace)
