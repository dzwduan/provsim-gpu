# The second counter of the size figure.
#
# Library plus main, for the reason nvtrc-inspect is built that way: the
# committed check of spec-07 section 11 links the counter and calls it, so its
# subject is what the counter counted and not a subprocess and a redirection.
add_library(nvas_size_report STATIC size_report.cpp)
target_link_libraries(nvas_size_report PUBLIC nvarchsim_trace)
target_include_directories(nvas_size_report PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
nvarchsim_apply_warnings(nvas_size_report)

add_executable(nvas-size main.cpp)
target_link_libraries(nvas-size PRIVATE nvas_size_report)
nvarchsim_apply_warnings(nvas-size)
