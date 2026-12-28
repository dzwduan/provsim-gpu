# The committed subjects of the validate layer, which are spec-07 section 11's
# committed table for the parts of it this layer answers: region elimination and
# the two residency rows. That table's provenance-completeness row is answered in
# tests/support, beside the vocabulary it reads, and its trace-size denominator
# row is answered at the bottom of this file, beside the counter that row
# commits. Residual decomposition and rate dispersion belong to code that does
# not exist yet and are added beside these when it does.
#
# All three run on the host with no CUDA, which is the point: what they check is
# the harness's reasoning about a listing, a manifest and a container, and none
# needs a GPU. What does need one -- that a region really held the recorded
# instructions on this part, and that the CTA really was alone on its SM -- runs
# in the microbench-ground-truth test on the GPU host.

function(nvarchsim_validate_test name)
  add_executable(${name} ${ARGN})
  target_link_libraries(${name} PRIVATE nvarchsim_validate)
  target_include_directories(${name} PRIVATE "${PROJECT_SOURCE_DIR}/tests/support"
                                             "${CMAKE_CURRENT_SOURCE_DIR}")
  nvarchsim_apply_warnings(${name})
endfunction()

set(validate_scratch "${CMAKE_CURRENT_BINARY_DIR}/scratch")
file(MAKE_DIRECTORY "${validate_scratch}")

# The listing is a file rather than a string in the source because it is a
# recording of what a toolkit emitted, and a recording is read, not written.
nvarchsim_validate_test(validate_region_elimination_test region_elimination_test.cpp)
add_test(NAME validate-region-elimination
         COMMAND validate_region_elimination_test
                 "${PROJECT_SOURCE_DIR}/tests/fixtures/validate/region.sass")

# The row directory is the one the harness reads, not a copy: a row added there
# without the fields the contract requires fails here, on the host that has no
# GPU, rather than on the GPU host after a build.
nvarchsim_validate_test(validate_bench_manifest_test bench_manifest_test.cpp)
add_test(NAME validate-bench-manifest
         COMMAND validate_bench_manifest_test "${PROJECT_SOURCE_DIR}/microbench/rows"
                 "${validate_scratch}")

# The trace-size denominator links the counter from tools/ and the shared trace
# fixtures, rather than the validation layer used by the function above. The sample comes from
# tests/trace, because the container this counts has to be one the reader's own
# subjects already accept; a sample written here would be a second opinion about
# the format.
#
# The three configuration files are the shipped ones. A writer selection that
# changed the bytes without the project noticing is exactly what this row is
# against, so the selections it runs under are the ones the project ships rather
# than copies made beside the test.
set(trace_tests_dir "${PROJECT_SOURCE_DIR}/tests/trace")
add_executable(validate_size_report_test size_report_test.cpp)
target_link_libraries(validate_size_report_test PRIVATE nvas_size_report
                                                        nvarchsim_trace_test_support)
target_include_directories(validate_size_report_test
                           PRIVATE "${PROJECT_SOURCE_DIR}/tests/support" "${trace_tests_dir}"
                                   "${trace_tests_dir}/v2")
nvarchsim_apply_warnings(validate_size_report_test)
add_test(NAME validate-size-report
         COMMAND validate_size_report_test "${PROJECT_SOURCE_DIR}/config/trace_reader.txt"
                 "${PROJECT_SOURCE_DIR}/config/trace_v2_writer.txt"
                 "${PROJECT_SOURCE_DIR}/config/trace_v2_stage5.txt" "${validate_scratch}")

# Hardware collection is separate, but exact-base scoping, the prediction-first
# held-out gate, per-opcode independence, and fatal NCU output handling are all
# deterministic host-side decisions and remain executable without CUDA.
add_test(NAME validate-uniform-fallback-campaign
         COMMAND ${Python3_EXECUTABLE}
                 "${CMAKE_CURRENT_SOURCE_DIR}/uniform_fallback_campaign_test.py"
                 "${PROJECT_SOURCE_DIR}/scripts/uniform-fallback-campaign.py"
                 "${PROJECT_SOURCE_DIR}/microbench/uniform_fallback_scope.json")

# The PRT experiment is a hardware campaign, but its evidence gate is host-only:
# timing may never qualify a capacity by itself, the retained cache scopes must
# match, and a throttled L1-hit control means the known front queue confounded
# the result. Keep those refusal rules executable on every development host.
add_test(NAME validate-prt-capacity-campaign
         COMMAND ${Python3_EXECUTABLE}
                 "${CMAKE_CURRENT_SOURCE_DIR}/prt_capacity_campaign_test.py"
                 "${PROJECT_SOURCE_DIR}/scripts/prt-capacity-campaign.py")

add_test(NAME validate-l2-mapping-campaign
         COMMAND ${Python3_EXECUTABLE}
                 "${CMAKE_CURRENT_SOURCE_DIR}/l2_mapping_campaign_test.py"
                 --subject "${PROJECT_SOURCE_DIR}/scripts/l2-mapping-campaign.py")

add_test(NAME validate-cta-mapping-campaign
         COMMAND ${Python3_EXECUTABLE}
                 "${CMAKE_CURRENT_SOURCE_DIR}/cta_mapping_campaign_test.py"
                 --subject "${PROJECT_SOURCE_DIR}/scripts/cta-mapping-campaign.py"
                 --sass
                 "${PROJECT_SOURCE_DIR}/tests/fixtures/validate/cta_mapping_cuda12_6.sass"
                 --source-order-sass
                 "${PROJECT_SOURCE_DIR}/tests/fixtures/validate/cta_mapping_source_order.sass")

add_test(NAME validate-cta-completion-feedback-campaign
         COMMAND ${Python3_EXECUTABLE}
                 "${CMAKE_CURRENT_SOURCE_DIR}/cta_completion_feedback_campaign_test.py"
                 --subject
                 "${PROJECT_SOURCE_DIR}/scripts/cta-completion-feedback-campaign.py"
                 --sass
                 "${PROJECT_SOURCE_DIR}/tests/fixtures/validate/cta_completion_feedback_cuda12_6.sass")

add_test(NAME validate-tlb-translation-campaign
         COMMAND ${Python3_EXECUTABLE}
                 "${CMAKE_CURRENT_SOURCE_DIR}/tlb_translation_campaign_test.py"
                 --subject "${PROJECT_SOURCE_DIR}/scripts/tlb-translation-campaign.py")

add_test(NAME validate-tlb-pmu-report
         COMMAND ${Python3_EXECUTABLE}
                 "${CMAKE_CURRENT_SOURCE_DIR}/tlb_pmu_report_test.py"
                 --subject "${PROJECT_SOURCE_DIR}/scripts/tlb-pmu-report.py")

add_test(NAME validate-pmu-compare
         COMMAND ${Python3_EXECUTABLE}
                 "${CMAKE_CURRENT_SOURCE_DIR}/pmu_compare_test.py"
                 --subject "${PROJECT_SOURCE_DIR}/scripts/pmu-compare.py")

add_test(NAME validate-tlb-microarchitecture-campaign
         COMMAND ${Python3_EXECUTABLE}
                 "${CMAKE_CURRENT_SOURCE_DIR}/tlb_microarchitecture_campaign_test.py"
                 --subject
                 "${PROJECT_SOURCE_DIR}/scripts/tlb-microarchitecture-campaign.py")

add_test(NAME validate-behavior-fingerprint
         COMMAND ${Python3_EXECUTABLE}
                 "${CMAKE_CURRENT_SOURCE_DIR}/behavior_fingerprint_test.py"
                 "${PROJECT_SOURCE_DIR}/scripts/behavior-fingerprint.py"
                 "${validate_scratch}")

add_test(NAME validate-trace-throughput-report
         COMMAND ${Python3_EXECUTABLE}
                 "${CMAKE_CURRENT_SOURCE_DIR}/trace_throughput_report_test.py"
                 "${PROJECT_SOURCE_DIR}/scripts/trace-throughput-report.py")
