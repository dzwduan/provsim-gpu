# The tensor pipe. This fragment is written by one plan only; see the note in
# src/model/CMakeLists.txt for why the layer's sources are split this way.
list(APPEND NVARCHSIM_MODEL_SOURCES
  ${CMAKE_CURRENT_SOURCE_DIR}/tensor_opcode.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/tensor_params.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/tensor_pipe.cpp)
