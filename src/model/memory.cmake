# plan-l3-memory's sources. They are appended to the variable that
# src/model/CMakeLists.txt declares, because three plans write this layer at the
# same time and each names its own files in its own fragment rather than in the
# shared file.
list(APPEND NVARCHSIM_MODEL_SOURCES
     "${CMAKE_CURRENT_SOURCE_DIR}/memory_latency.cpp"
     "${CMAKE_CURRENT_SOURCE_DIR}/memory_params.cpp"
     "${CMAKE_CURRENT_SOURCE_DIR}/memory_translation.cpp"
     "${CMAKE_CURRENT_SOURCE_DIR}/memory_coalescer.cpp"
     "${CMAKE_CURRENT_SOURCE_DIR}/memory_stats.cpp"
     "${CMAKE_CURRENT_SOURCE_DIR}/memory_prt.cpp"
     "${CMAKE_CURRENT_SOURCE_DIR}/memory_fidelity.cpp"
     "${CMAKE_CURRENT_SOURCE_DIR}/memory_two_level.cpp"
     "${CMAKE_CURRENT_SOURCE_DIR}/memory_constant.cpp"
     "${CMAKE_CURRENT_SOURCE_DIR}/memory_environment.cpp")
