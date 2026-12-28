# The simulator driver.
#
# The run is a library and the executable is its main, for the reason
# nvtrc-inspect states: the subject of a check is then the run and not a
# subprocess plus a shell.
#
add_library(nvas_sim_run STATIC replay_run.cpp region_reader.cpp)
target_link_libraries(nvas_sim_run PUBLIC nvarchsim_model nvarchsim_trace)
target_include_directories(nvas_sim_run PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
nvarchsim_apply_warnings(nvas_sim_run)

add_executable(nvas-sim main.cpp)
target_link_libraries(nvas-sim PRIVATE nvas_sim_run)
nvarchsim_apply_warnings(nvas-sim)
