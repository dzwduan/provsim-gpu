# The Stage 4 replay driver and the trace-supply mechanism. This fragment is
# written by one plan only; see the note in src/model/CMakeLists.txt for why the
# layer's sources are split this way.
#
# These sources live under model/ and not under engine/ because every one of
# them names a trace type -- the event, the batch, the warp handle -- and
# spec-03 section 1 requires engine/ to compile with no model/ or trace/ header.
list(APPEND NVARCHSIM_MODEL_SOURCES
  ${CMAKE_CURRENT_SOURCE_DIR}/gpu_replay_driver.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/gpu_task_engine.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/replay_delivery.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/replay_driver.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/replay_sm_core.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/replay_supply.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/runtime_dependency_graph.cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/target_identity.cpp)
list(APPEND NVARCHSIM_MODEL_SOURCES
  ${CMAKE_CURRENT_SOURCE_DIR}/target_tiers.cpp)
