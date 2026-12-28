# The same split as src/model/CMakeLists.txt, for the same reason. Each fragment
# is written by exactly one plan and registers that plan's tests.
include(${CMAKE_CURRENT_SOURCE_DIR}/sm.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/replay.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/memory.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/tensor.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/integration.cmake)
