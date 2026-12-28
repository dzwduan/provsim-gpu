# The committed subjects of the v2 encoding.
#
nvarchsim_trace_test(trace_v2_container_test v2_container_test.cpp)
add_test(NAME trace-v2-container
         COMMAND trace_v2_container_test "${PROJECT_SOURCE_DIR}/config/trace_reader.txt"
                 "${PROJECT_SOURCE_DIR}/config/trace_reader_sm80.txt"
                 "${PROJECT_SOURCE_DIR}/config/trace_v2_writer.txt"
                 "${PROJECT_SOURCE_DIR}/config/trace_reader_sm120.txt"
                 "${trace_scratch}")

# The rejections a v2 container can produce and a v1 one cannot. It takes the
# shipped reader configuration for the reason the v1 fixtures do: a fixture
# about a configured bound has to be about the bound the project ships.
nvarchsim_trace_test(trace_v2_fixtures_test v2_fixtures_test.cpp)
add_test(NAME trace-v2-fixtures
         COMMAND trace_v2_fixtures_test "${PROJECT_SOURCE_DIR}/config/trace_reader.txt")
