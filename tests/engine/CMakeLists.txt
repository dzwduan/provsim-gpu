# The committed engine subjects. The abort check uses a Python parent because a
# process cannot assert what happens after it aborts.

function(nvarchsim_engine_test name source)
  add_executable(${name} ${source})
  target_link_libraries(${name} PRIVATE nvarchsim_engine)
  # check.h is the project's test harness and lives with the layer that first
  # needed it. Reaching it by include path rather than by copy keeps one
  # definition of what a recorded failure prints.
  target_include_directories(${name} PRIVATE "${PROJECT_SOURCE_DIR}/tests/support")
  nvarchsim_apply_warnings(${name})
endfunction()

nvarchsim_engine_test(engine_queue_test queue_test.cpp)
add_test(NAME engine-queue COMMAND engine_queue_test)

# The same binary in the mode that schedules into the past, run by a driver
# rather than directly. ctest classifies a child killed by a signal as an
# exception and never consults PASS_REGULAR_EXPRESSION for it, so a pass regex
# here would fail whatever the binary printed; the driver's own header records
# that measurement.
add_test(NAME engine-schedule-in-past
         COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/hard_failure_test.py"
                 --binary "$<TARGET_FILE:engine_queue_test>")

nvarchsim_engine_test(engine_channel_test channel_test.cpp)
add_test(NAME engine-channel COMMAND engine_channel_test)

nvarchsim_engine_test(engine_registry_test registry_test.cpp)
add_test(NAME engine-registry COMMAND engine_registry_test)

nvarchsim_engine_test(engine_graph_test graph_test.cpp)
add_test(NAME engine-synthetic-graph COMMAND engine_graph_test)
