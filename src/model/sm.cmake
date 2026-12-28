# The SM core. This fragment is written by one plan only; see the note in
# src/model/CMakeLists.txt for why the layer's sources are split this way.
list(APPEND NVARCHSIM_MODEL_SOURCES
  ${CMAKE_CURRENT_SOURCE_DIR}/sm_arbiter.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/sm_cta_barrier.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/sm_core.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/sm_dependence.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/sm_divergence.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/sm_instruction_supply.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/sm_mechanisms.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/sm_memory_queue.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/sm_parameters.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/sm_pipes.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/sm_register_file.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/sm_spinloop.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/sm_stats.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/sm_sub_core.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/sm_warp_slot.cpp)
