# The traced programs, spec-02 section 12.
#
# These are ordinary CUDA executables and are built as such: nothing about a
# traced program is special, which is the property being relied on. The warning
# set is not applied, because it is a set of host-compiler flags nvcc rejects.
#
# They are built for the selected tracer target and for nothing else, so the
# module's EF_CUDA_SM is deterministic rather than chosen from a fatbin.

foreach(program vector_add divergent spinloop irregular bert_attention)
  add_executable(nvtrc_corpus_${program} ${program}.cu)
  set_target_properties(nvtrc_corpus_${program} PROPERTIES
                        CUDA_ARCHITECTURES ${NVARCHSIM_TRACER_SM_VERSION}
                        CUDA_STANDARD 17
                        CUDA_STANDARD_REQUIRED ON
                        OUTPUT_NAME ${program}
                        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/corpus")
endforeach()

add_executable(nvtrc_corpus_vmm_page vmm_page.cu)
set_target_properties(nvtrc_corpus_vmm_page PROPERTIES
                      CUDA_ARCHITECTURES ${NVARCHSIM_TRACER_SM_VERSION}
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON
                      OUTPUT_NAME vmm_page
                      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/corpus")
target_link_libraries(nvtrc_corpus_vmm_page PRIVATE cuda)

if(NVARCHSIM_ENABLE_SM120_COMPAT)
  add_executable(nvtrc_corpus_vector_add_sm120 vector_add.cu)
  set_target_properties(nvtrc_corpus_vector_add_sm120 PROPERTIES
                        CUDA_ARCHITECTURES 120
                        CUDA_STANDARD 17
                        CUDA_STANDARD_REQUIRED ON
                        OUTPUT_NAME vector_add-sm120
                        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/corpus")
  target_compile_definitions(nvtrc_corpus_vector_add_sm120 PRIVATE
                             NVARCHSIM_EXPECTED_COMPUTE_CAPABILITY=120)
endif()

# gemm is the one corpus program that is also a measurement, so it differs from
# the three above in the two ways that follow from that and in no others.
#
# It carries the two historical comparison architectures plus the selected
# tracer architecture. This preserves the same-toolkit SM80/SM89 measurement
# lane while giving an SM120 build a native image instead of a binary that
# cannot launch on its target device. The program records no SM120 region count
# yet, so that image is trace/workload bring-up rather than ground truth.
#
# It links nvarchsim_validate because it reads its own SASS: the region it
# publishes an interval over is delimited by the two clock reads in the stored
# listing, and validate::extract_sass_region is what finds them. A second copy
# of that reader living in a corpus program is the thing worth avoiding here.
add_executable(nvtrc_corpus_gemm gemm.cu)
set(nvtrc_gemm_architectures 80 89 ${NVARCHSIM_TRACER_SM_VERSION})
list(REMOVE_DUPLICATES nvtrc_gemm_architectures)
set_target_properties(nvtrc_corpus_gemm PROPERTIES
                      CUDA_ARCHITECTURES "${nvtrc_gemm_architectures}"
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON
                      OUTPUT_NAME gemm
                      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/corpus")
target_link_libraries(nvtrc_corpus_gemm PRIVATE nvarchsim_validate)

# The listing is produced by the build that produced the binary, so a run cannot
# read a listing that describes different code. Same script and same reason as
# microbench/CMakeLists.txt; the SASS of a measured region is stored either way.
get_filename_component(NVARCHSIM_CORPUS_CUDA_BIN "${CMAKE_CUDA_COMPILER}" DIRECTORY)
find_program(NVARCHSIM_CUOBJDUMP NAMES cuobjdump HINTS "${NVARCHSIM_CORPUS_CUDA_BIN}")
if(NOT NVARCHSIM_CUOBJDUMP)
  message(FATAL_ERROR
          "cuobjdump was not found beside ${CMAKE_CUDA_COMPILER}. gemm publishes an interval "
          "over a region delimited by two clock reads in its own listing, so a build that "
          "cannot produce the listing cannot produce the measurement either")
endif()
add_custom_command(TARGET nvtrc_corpus_gemm POST_BUILD
                   COMMAND "${CMAKE_COMMAND}"
                           "-DCUOBJDUMP=${NVARCHSIM_CUOBJDUMP}"
                           "-DBINARY=$<TARGET_FILE:nvtrc_corpus_gemm>"
                           "-DLISTING=${CMAKE_BINARY_DIR}/corpus/gemm.sass"
                           -P "${PROJECT_SOURCE_DIR}/microbench/dump-sass.cmake"
                   BYPRODUCTS "${CMAKE_BINARY_DIR}/corpus/gemm.sass"
                   COMMENT "storing the SASS of the gemm corpus program")
