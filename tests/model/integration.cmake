# The committed subjects of Stage 4's composition.
#
# A fifth fragment beside sm, replay, memory and tensor, and not a test added to
# one of them: every row here needs both the SM core and the memory hierarchy,
# so putting it in either plan's fragment would make that plan's tests depend on
# the other plan's structures.

add_executable(model_sm_environment_test sm_environment_test.cpp)
target_link_libraries(model_sm_environment_test PRIVATE nvarchsim_model)
target_include_directories(model_sm_environment_test PRIVATE
  "${PROJECT_SOURCE_DIR}/tests/support"
  "${CMAKE_CURRENT_SOURCE_DIR}")
nvarchsim_apply_warnings(model_sm_environment_test)

# The shipped directory and not a composed copy: this row's subject is that the
# six files a run composes load together and cover every key the loaders read,
# so a scratch file assembled here would be checking the fixture.
add_test(NAME model-sm-environment
         COMMAND model_sm_environment_test "${PROJECT_SOURCE_DIR}/config"
                 "${PROJECT_SOURCE_DIR}/tests/fixtures/probe")
