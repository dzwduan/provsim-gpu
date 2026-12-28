# The container inspector.
#
# The report is a library and the executable is its main, so that the test links
# the report and calls it with a string stream. Driving the built binary as a
# subprocess instead would test the same code plus a shell, and would put the
# report's text behind a redirection on two hosts whose shells this project does
# not otherwise depend on.
add_library(nvtrc_inspect_report STATIC inspect_report.cpp)
target_link_libraries(nvtrc_inspect_report PUBLIC nvarchsim_trace)
target_include_directories(nvtrc_inspect_report PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
nvarchsim_apply_warnings(nvtrc_inspect_report)

add_executable(nvtrc-inspect main.cpp)
target_link_libraries(nvtrc-inspect PRIVATE nvtrc_inspect_report)
nvarchsim_apply_warnings(nvtrc-inspect)
