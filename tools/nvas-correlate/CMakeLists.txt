# The correlation reporter.
#
# The run is a library and the executable is its main, for the reason
# nvtrc-inspect states: the subject of a check is then the run and not a
# subprocess plus a shell.
#
add_library(nvas_correlate_run STATIC correlate_run.cpp)
target_link_libraries(nvas_correlate_run PUBLIC nvarchsim_validate)
target_include_directories(nvas_correlate_run PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
nvarchsim_apply_warnings(nvas_correlate_run)

add_executable(nvas-correlate main.cpp)
target_link_libraries(nvas-correlate PRIVATE nvas_correlate_run)
nvarchsim_apply_warnings(nvas-correlate)
