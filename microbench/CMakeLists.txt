# Same guard as tracer/. The ground-truth kernels of spec-07 live here.
enable_language(CUDA)
nvarchsim_record_cuda_directory(microbench)

# One binary holding both architectures, because the working agreement of
# spec-07 section 10 runs every row first on the Ampere host and only then on the
# correlation target, and a row is only the same row on the two if the same
# source went through the same toolkit. The run reads the section matching the
# device it found, so the listing that is checked is the code that executed.
add_executable(microbench-run
  main.cu
  rows.cu
  rows/control_bits.cu
  rows/subcore_memory.cu
  rows/mma_interval.cu
  rows/alu_latency.cu
  rows/alu_throughput.cu
  rows/barrier_dependence.cu
  rows/shared_bank_conflict.cu
  rows/coalescing.cu
  rows/divergence.cu
  rows/constant_l0.cu
  rows/constant_set.cu
  rows/ldsm.cu
  rows/ldgsts.cu
  rows/async_group.cu
  rows/rf_bank_conflict.cu
  rows/rf_cache.cu
  rows/warp_scheduling.cu
  rows/co_issue.cu
  rows/interval_source.cu
  rows/spinloop.cu
  rows/instruction_supply.cu)
set_target_properties(microbench-run PROPERTIES
                      CUDA_ARCHITECTURES "80;89"
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON)
target_include_directories(microbench-run PRIVATE
                           "${CMAKE_CURRENT_SOURCE_DIR}"
                           "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(microbench-run PRIVATE nvarchsim_validate)

# The nvcc command line is a field of every measurement record (spec-07 section
# 3), so it is composed here from what CMake will actually pass and handed to the
# binary as a generated header. A string typed into the source instead would be a
# record of an intention rather than of a build.
string(TOUPPER "${CMAKE_BUILD_TYPE}" NVARCHSIM_BUILD_CONFIG)
set(NVARCHSIM_NVCC_COMMAND
    "${CMAKE_CUDA_COMPILER} -std=c++17 ${CMAKE_CUDA_FLAGS} ${CMAKE_CUDA_FLAGS_${NVARCHSIM_BUILD_CONFIG}} -gencode arch=compute_80,code=sm_80 -gencode arch=compute_89,code=sm_89 -c <source>")
string(REGEX REPLACE " +" " " NVARCHSIM_NVCC_COMMAND "${NVARCHSIM_NVCC_COMMAND}")
configure_file(nvcc_command_line.h.in "${CMAKE_CURRENT_BINARY_DIR}/nvcc_command_line.h" @ONLY)

# The SASS listing is produced by the build that produced the binary, so a run
# cannot read a listing that describes different code.
get_filename_component(NVARCHSIM_CUDA_BIN "${CMAKE_CUDA_COMPILER}" DIRECTORY)
find_program(NVARCHSIM_CUOBJDUMP NAMES cuobjdump HINTS "${NVARCHSIM_CUDA_BIN}")
if(NOT NVARCHSIM_CUOBJDUMP)
  message(FATAL_ERROR
          "cuobjdump was not found beside ${CMAKE_CUDA_COMPILER}. spec-07 section 2 validates "
          "every microbenchmark by reading its SASS, so a build that cannot produce the listing "
          "cannot produce a measurement either")
endif()
set(NVARCHSIM_SASS_LISTING "${CMAKE_CURRENT_BINARY_DIR}/microbench-run.sass")
add_custom_command(TARGET microbench-run POST_BUILD
                   COMMAND "${CMAKE_COMMAND}"
                           "-DCUOBJDUMP=${NVARCHSIM_CUOBJDUMP}"
                           "-DBINARY=$<TARGET_FILE:microbench-run>"
                           "-DLISTING=${NVARCHSIM_SASS_LISTING}"
                           -P "${CMAKE_CURRENT_SOURCE_DIR}/dump-sass.cmake"
                   BYPRODUCTS "${NVARCHSIM_SASS_LISTING}"
                   COMMENT "storing the SASS of microbench-run")

# This probe is counter-based rather than latency-based, so it is deliberately
# not a microbench-ground-truth test. Nsight Compute runs its two entry points
# separately and the stored SASS establishes the exact two-load/five-store
# sequence, including the L2 path's device-scope fence, whose L1, L2 and DRAM
# sector counts identify the write policy.
add_executable(store-policy-probe store_policy_probe.cu)
set_target_properties(store-policy-probe PROPERTIES
                      CUDA_ARCHITECTURES "80;89"
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON)
set(NVARCHSIM_STORE_POLICY_SASS
    "${CMAKE_CURRENT_BINARY_DIR}/store-policy-probe.sass")
add_custom_command(TARGET store-policy-probe POST_BUILD
                   COMMAND "${CMAKE_COMMAND}"
                           "-DCUOBJDUMP=${NVARCHSIM_CUOBJDUMP}"
                           "-DBINARY=$<TARGET_FILE:store-policy-probe>"
                           "-DLISTING=${NVARCHSIM_STORE_POLICY_SASS}"
                           -P "${CMAKE_CURRENT_SOURCE_DIR}/dump-sass.cmake"
                   BYPRODUCTS "${NVARCHSIM_STORE_POLICY_SASS}"
                   COMMENT "storing the SASS of store-policy-probe")

# This counter probe separates 32-byte sector traffic from the cache tag and
# LTS request granularity. The stored SASS verifies that aligned/crossed entries
# differ only by the four-byte load offset and that .ca/.cg retain their scopes.
add_executable(cache-line-probe cache_line_probe.cu)
set_target_properties(cache-line-probe PROPERTIES
                      CUDA_ARCHITECTURES "80;89"
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON)
set(NVARCHSIM_CACHE_LINE_SASS
    "${CMAKE_CURRENT_BINARY_DIR}/cache-line-probe.sass")
add_custom_command(TARGET cache-line-probe POST_BUILD
                   COMMAND "${CMAKE_COMMAND}"
                           "-DCUOBJDUMP=${NVARCHSIM_CUOBJDUMP}"
                           "-DBINARY=$<TARGET_FILE:cache-line-probe>"
                           "-DLISTING=${NVARCHSIM_CACHE_LINE_SASS}"
                           -P "${CMAKE_CURRENT_SOURCE_DIR}/dump-sass.cmake"
                   BYPRODUCTS "${NVARCHSIM_CACHE_LINE_SASS}"
                   COMMENT "storing the SASS of cache-line-probe")

# This build-only probe uses a dependent .ca ring and a fixed, previously
# measured L1/shared carveout. Stride and line count isolate whole-cache and
# same-set eviction boundaries; NCU hit/miss counters decide the result.
set(NVARCHSIM_MICROBENCH_SM_VERSION "89" CACHE STRING
    "CUDA architecture used by target-specific L1 microbench probes")
set_property(CACHE NVARCHSIM_MICROBENCH_SM_VERSION PROPERTY STRINGS 80 89)
if(NOT NVARCHSIM_MICROBENCH_SM_VERSION STREQUAL "80" AND
   NOT NVARCHSIM_MICROBENCH_SM_VERSION STREQUAL "89")
  message(FATAL_ERROR
          "NVARCHSIM_MICROBENCH_SM_VERSION must be 80 or 89 for L1 probes")
endif()
add_executable(l1-set-probe l1_set_probe.cu)
set_target_properties(l1-set-probe PROPERTIES
                      CUDA_ARCHITECTURES "${NVARCHSIM_MICROBENCH_SM_VERSION}"
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON)
set(NVARCHSIM_L1_SET_SASS
    "${CMAKE_CURRENT_BINARY_DIR}/l1-set-probe.sass")
add_custom_command(TARGET l1-set-probe POST_BUILD
                   COMMAND "${CMAKE_COMMAND}"
                           "-DCUOBJDUMP=${NVARCHSIM_CUOBJDUMP}"
                           "-DBINARY=$<TARGET_FILE:l1-set-probe>"
                           "-DLISTING=${NVARCHSIM_L1_SET_SASS}"
                           -P "${CMAKE_CURRENT_SOURCE_DIR}/dump-sass.cmake"
                   BYPRODUCTS "${NVARCHSIM_L1_SET_SASS}"
                   COMMENT "storing the SASS of l1-set-probe")

# The warm-only entry is the PMU baseline for the measured entry. Their
# difference isolates 8192 dependent .ca loads in one resident 128-byte line.
add_executable(l1-hit-latency-probe l1_hit_latency_probe.cu)
set_target_properties(l1-hit-latency-probe PROPERTIES
                      CUDA_ARCHITECTURES "${NVARCHSIM_MICROBENCH_SM_VERSION}"
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON)
set(NVARCHSIM_L1_HIT_LATENCY_SASS
    "${CMAKE_CURRENT_BINARY_DIR}/l1-hit-latency-probe.sass")
add_custom_command(TARGET l1-hit-latency-probe POST_BUILD
                   COMMAND "${CMAKE_COMMAND}"
                           "-DCUOBJDUMP=${NVARCHSIM_CUOBJDUMP}"
                           "-DBINARY=$<TARGET_FILE:l1-hit-latency-probe>"
                           "-DLISTING=${NVARCHSIM_L1_HIT_LATENCY_SASS}"
                           -P "${CMAKE_CURRENT_SOURCE_DIR}/dump-sass.cmake"
                   BYPRODUCTS "${NVARCHSIM_L1_HIT_LATENCY_SASS}"
                   COMMENT "storing the SASS of l1-hit-latency-probe")

# A dependent ATOMS.ADD chain with one lane per shared bank measures the
# returned-value latency needed by production attention kernels.
add_executable(shared-atomic-latency-probe shared_atomic_latency_probe.cu)
set_target_properties(shared-atomic-latency-probe PROPERTIES
                      CUDA_ARCHITECTURES "89"
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON)
set(NVARCHSIM_SHARED_ATOMIC_LATENCY_SASS
    "${CMAKE_CURRENT_BINARY_DIR}/shared-atomic-latency-probe.sass")
add_custom_command(TARGET shared-atomic-latency-probe POST_BUILD
                   COMMAND "${CMAKE_COMMAND}"
                           "-DCUOBJDUMP=${NVARCHSIM_CUOBJDUMP}"
                           "-DBINARY=$<TARGET_FILE:shared-atomic-latency-probe>"
                           "-DLISTING=${NVARCHSIM_SHARED_ATOMIC_LATENCY_SASS}"
                           -P "${CMAKE_CURRENT_SOURCE_DIR}/dump-sass.cmake"
                   BYPRODUCTS "${NVARCHSIM_SHARED_ATOMIC_LATENCY_SASS}"
                   COMMENT "storing the SASS of shared-atomic-latency-probe")

# The two address ranges name identical VMM backing lines. The measured pass
# switches only the virtual name, distinguishing translated L1 identity from a
# virtual-address alias without relying on an application timing error.
add_executable(l1-alias-probe l1_alias_probe.cu)
set_target_properties(l1-alias-probe PROPERTIES
                      CUDA_ARCHITECTURES "${NVARCHSIM_MICROBENCH_SM_VERSION}"
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON)
target_link_libraries(l1-alias-probe PRIVATE cuda)
set(NVARCHSIM_L1_ALIAS_SASS
    "${CMAKE_CURRENT_BINARY_DIR}/l1-alias-probe.sass")
add_custom_command(TARGET l1-alias-probe POST_BUILD
                   COMMAND "${CMAKE_COMMAND}"
                           "-DCUOBJDUMP=${NVARCHSIM_CUOBJDUMP}"
                           "-DBINARY=$<TARGET_FILE:l1-alias-probe>"
                           "-DLISTING=${NVARCHSIM_L1_ALIAS_SASS}"
                           -P "${CMAKE_CURRENT_SOURCE_DIR}/dump-sass.cmake"
                   BYPRODUCTS "${NVARCHSIM_L1_ALIAS_SASS}"
                   COMMENT "storing the SASS of l1-alias-probe")

# This focused prime/probe target observes one target after a controlled dense
# or VMM-alias candidate group. The runner refuses its measurements unless the
# retained target SASS makes the prior walk gate the opening clock, keeps one .SM
# load between the clock reads, makes that result gate the closing clock,
# retains the .GPU address-table and other prime/probe sites, and has no spill.
add_executable(l1-mapping-probe l1_mapping_probe.cu)
set_target_properties(l1-mapping-probe PROPERTIES
                      CUDA_ARCHITECTURES "${NVARCHSIM_MICROBENCH_SM_VERSION}"
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON)
target_link_libraries(l1-mapping-probe PRIVATE cuda)
set(NVARCHSIM_L1_MAPPING_SASS
    "${CMAKE_CURRENT_BINARY_DIR}/l1-mapping-probe.sass")
add_custom_command(TARGET l1-mapping-probe POST_BUILD
                   COMMAND "${CMAKE_COMMAND}"
                           "-DCUOBJDUMP=${NVARCHSIM_CUOBJDUMP}"
                           "-DBINARY=$<TARGET_FILE:l1-mapping-probe>"
                           "-DLISTING=${NVARCHSIM_L1_MAPPING_SASS}"
                           -P "${CMAKE_CURRENT_SOURCE_DIR}/dump-sass.cmake"
                   BYPRODUCTS "${NVARCHSIM_L1_MAPPING_SASS}"
                   COMMENT "storing the SASS of l1-mapping-probe")

# One active lane per warp issues K separate one-line .ca instructions after a
# .cg warm-up. This removes the coalesced-sector ambiguity from the earlier L1
# miss-status feasibility sweep; a capacity claim still requires a discrete wave.
add_executable(l1-mshr-instruction-probe l1_mshr_instruction_probe.cu)
set_target_properties(l1-mshr-instruction-probe PROPERTIES
                      CUDA_ARCHITECTURES "${NVARCHSIM_MICROBENCH_SM_VERSION}"
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON)
set(NVARCHSIM_L1_MSHR_INSTRUCTION_SASS
    "${CMAKE_CURRENT_BINARY_DIR}/l1-mshr-instruction-probe.sass")
add_custom_command(TARGET l1-mshr-instruction-probe POST_BUILD
                   COMMAND "${CMAKE_COMMAND}"
                           "-DCUOBJDUMP=${NVARCHSIM_CUOBJDUMP}"
                           "-DBINARY=$<TARGET_FILE:l1-mshr-instruction-probe>"
                           "-DLISTING=${NVARCHSIM_L1_MSHR_INSTRUCTION_SASS}"
                           -P "${CMAKE_CURRENT_SOURCE_DIR}/dump-sass.cmake"
                   BYPRODUCTS "${NVARCHSIM_L1_MSHR_INSTRUCTION_SASS}"
                   COMMENT "storing the SASS of l1-mshr-instruction-probe")

# This target is intentionally excluded from the normal build. It compiles a
# device-only cubin so scripts/patch-sass-stall.py can remove ptxas's static
# memory-instruction spacing, then launches that exact image through the Driver
# API. The experiment measures the RTX 4090 address/LSU front-end boundary; it
# does not change any simulator parameter by itself.
set(NVARCHSIM_LSU_FRONTEND_CUBIN
    "${CMAKE_CURRENT_BINARY_DIR}/lsu-frontend-probe.cubin")
set(NVARCHSIM_LSU_FRONTEND_SASS
    "${CMAKE_CURRENT_BINARY_DIR}/lsu-frontend-probe.sass")
add_custom_command(
  OUTPUT "${NVARCHSIM_LSU_FRONTEND_CUBIN}" "${NVARCHSIM_LSU_FRONTEND_SASS}"
  COMMAND "${CMAKE_CUDA_COMPILER}" -cubin -arch=sm_89 -std=c++17 -O3
          "${CMAKE_CURRENT_SOURCE_DIR}/lsu_frontend_probe.cu"
          -o "${NVARCHSIM_LSU_FRONTEND_CUBIN}"
  COMMAND "${CMAKE_COMMAND}"
          "-DCUOBJDUMP=${NVARCHSIM_CUOBJDUMP}"
          "-DBINARY=${NVARCHSIM_LSU_FRONTEND_CUBIN}"
          "-DLISTING=${NVARCHSIM_LSU_FRONTEND_SASS}"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/dump-sass.cmake"
  DEPENDS lsu_frontend_probe.cu dump-sass.cmake
  COMMENT "building and disassembling the LSU front-end cubin")
add_custom_target(lsu-frontend-cubin
                  DEPENDS "${NVARCHSIM_LSU_FRONTEND_CUBIN}"
                          "${NVARCHSIM_LSU_FRONTEND_SASS}")

add_executable(lsu-frontend-launcher EXCLUDE_FROM_ALL
               lsu_frontend_launcher.cu)
set_target_properties(lsu-frontend-launcher PROPERTIES
                      CUDA_ARCHITECTURES "89"
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON)
target_link_libraries(lsu-frontend-launcher PRIVATE cuda)
add_dependencies(lsu-frontend-launcher lsu-frontend-cubin)
# The two entries issue one LTS request for every 128-byte line in the same
# warmed working set. Sending each lane to a separate line transfers one sector
# per request; sending a warp to one line transfers four, separating the
# request and sector service ceilings in NCU.
add_executable(l2-service-probe l2_service_probe.cu)
set_target_properties(l2-service-probe PROPERTIES
                      CUDA_ARCHITECTURES "89"
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON)
set(NVARCHSIM_L2_SERVICE_SASS
    "${CMAKE_CURRENT_BINARY_DIR}/l2-service-probe.sass")
add_custom_command(TARGET l2-service-probe POST_BUILD
                   COMMAND "${CMAKE_COMMAND}"
                           "-DCUOBJDUMP=${NVARCHSIM_CUOBJDUMP}"
                           "-DBINARY=$<TARGET_FILE:l2-service-probe>"
                           "-DLISTING=${NVARCHSIM_L2_SERVICE_SASS}"
                           -P "${CMAKE_CURRENT_SOURCE_DIR}/dump-sass.cmake"
                   BYPRODUCTS "${NVARCHSIM_L2_SERVICE_SASS}"
                   COMMENT "storing the SASS of l2-service-probe")

# A single dependent .cg pointer ring bypasses L1 and stays inside L2. The
# stored SASS and NCU hit/miss counters make this a measurement of the complete
# observable load interval; they do not assign it to internal tag/data stages.
add_executable(l2-hit-latency-probe l2_hit_latency_probe.cu)
set_target_properties(l2-hit-latency-probe PROPERTIES
                      CUDA_ARCHITECTURES "89"
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON)
set(NVARCHSIM_L2_HIT_LATENCY_SASS
    "${CMAKE_CURRENT_BINARY_DIR}/l2-hit-latency-probe.sass")
add_custom_command(TARGET l2-hit-latency-probe POST_BUILD
                   COMMAND "${CMAKE_COMMAND}"
                           "-DCUOBJDUMP=${NVARCHSIM_CUOBJDUMP}"
                           "-DBINARY=$<TARGET_FILE:l2-hit-latency-probe>"
                           "-DLISTING=${NVARCHSIM_L2_HIT_LATENCY_SASS}"
                           -P "${CMAKE_CURRENT_SOURCE_DIR}/dump-sass.cmake"
                   BYPRODUCTS "${NVARCHSIM_L2_HIT_LATENCY_SASS}"
                   COMMENT "storing the SASS of l2-hit-latency-probe")

# One active thread issues two one-line .cg loads per launch. With an LTS
# request sum of two, the per-instance maximum is two when both addresses use
# one LTS instance and one when they use different instances.
add_executable(l2-mapping-probe l2_mapping_probe.cu)
set_target_properties(l2-mapping-probe PROPERTIES
                      CUDA_ARCHITECTURES "89"
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON)
set(NVARCHSIM_L2_MAPPING_SASS
    "${CMAKE_CURRENT_BINARY_DIR}/l2-mapping-probe.sass")
add_custom_command(TARGET l2-mapping-probe POST_BUILD
                   COMMAND "${CMAKE_COMMAND}"
                           "-DCUOBJDUMP=${NVARCHSIM_CUOBJDUMP}"
                           "-DBINARY=$<TARGET_FILE:l2-mapping-probe>"
                           "-DLISTING=${NVARCHSIM_L2_MAPPING_SASS}"
                           -P "${CMAKE_CURRENT_SOURCE_DIR}/dump-sass.cmake"
                   BYPRODUCTS "${NVARCHSIM_L2_MAPPING_SASS}"
                   COMMENT "storing the SASS of l2-mapping-probe")

# Each launch retains exactly one .cg load.  Low bits select a line inside one
# 2 MiB VMM backing, while high-bit aliases map that same backing line at a
# different virtual address.  NCU instance values, when the metric exports
# them, identify the selected LTS instance instead of only pairwise equality.
add_executable(l2-mapping-identity-probe l2_mapping_identity_probe.cu)
set_target_properties(l2-mapping-identity-probe PROPERTIES
                      CUDA_ARCHITECTURES "89"
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON)
target_link_libraries(l2-mapping-identity-probe PRIVATE cuda)
set(NVARCHSIM_L2_MAPPING_IDENTITY_SASS
    "${CMAKE_CURRENT_BINARY_DIR}/l2-mapping-identity-probe.sass")
add_custom_command(TARGET l2-mapping-identity-probe POST_BUILD
                   COMMAND "${CMAKE_COMMAND}"
                           "-DCUOBJDUMP=${NVARCHSIM_CUOBJDUMP}"
                           "-DBINARY=$<TARGET_FILE:l2-mapping-identity-probe>"
                           "-DLISTING=${NVARCHSIM_L2_MAPPING_IDENTITY_SASS}"
                           -P "${CMAKE_CURRENT_SOURCE_DIR}/dump-sass.cmake"
                   BYPRODUCTS "${NVARCHSIM_L2_MAPPING_IDENTITY_SASS}"
                   COMMENT "storing the SASS of l2-mapping-identity-probe")

# Equal-length FFMA and IMAD streams select from the same live physical source
# set. The stored sm_89 SASS, rather than PTX register names, classifies each
# stream under candidate register-index modulo-two and modulo-four bank maps.
add_executable(rf-bank-count-probe rf_bank_count_probe.cu)
set_target_properties(rf-bank-count-probe PROPERTIES
                      CUDA_ARCHITECTURES "89"
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON)
set(NVARCHSIM_RF_BANK_COUNT_SASS
    "${CMAKE_CURRENT_BINARY_DIR}/rf-bank-count-probe.sass")
add_custom_command(TARGET rf-bank-count-probe POST_BUILD
                   COMMAND "${CMAKE_COMMAND}"
                           "-DCUOBJDUMP=${NVARCHSIM_CUOBJDUMP}"
                           "-DBINARY=$<TARGET_FILE:rf-bank-count-probe>"
                           "-DLISTING=${NVARCHSIM_RF_BANK_COUNT_SASS}"
                           -P "${CMAKE_CURRENT_SOURCE_DIR}/dump-sass.cmake"
                   BYPRODUCTS "${NVARCHSIM_RF_BANK_COUNT_SASS}"
                   COMMENT "storing the SASS of rf-bank-count-probe")

# Target warp ids 0,4,... place 1..8 rows on one SMSP. The LG form warms each
# line serially before its final burst; the MIO form uses conflict-free LDS.
add_executable(memory-queue-domains-probe memory_queue_domains_probe.cu)
set_target_properties(memory-queue-domains-probe PROPERTIES
                      CUDA_ARCHITECTURES "89"
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON)
set(NVARCHSIM_MEMORY_QUEUE_DOMAINS_SASS
    "${CMAKE_CURRENT_BINARY_DIR}/memory-queue-domains-probe.sass")
add_custom_command(TARGET memory-queue-domains-probe POST_BUILD
                   COMMAND "${CMAKE_COMMAND}"
                           "-DCUOBJDUMP=${NVARCHSIM_CUOBJDUMP}"
                           "-DBINARY=$<TARGET_FILE:memory-queue-domains-probe>"
                           "-DLISTING=${NVARCHSIM_MEMORY_QUEUE_DOMAINS_SASS}"
                           -P "${CMAKE_CURRENT_SOURCE_DIR}/dump-sass.cmake"
                   BYPRODUCTS "${NVARCHSIM_MEMORY_QUEUE_DOMAINS_SASS}"
                   COMMENT "storing the SASS of memory-queue-domains-probe")

# Eight target warps on one SMSP run equal-sized pure LG, pure MIO, and mixed
# streams. The listing fixes the eight-load loop body and the clock boundaries.
add_executable(memory-queue-overlap-probe memory_queue_overlap_probe.cu)
set_target_properties(memory-queue-overlap-probe PROPERTIES
                      CUDA_ARCHITECTURES "89"
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON)
set(NVARCHSIM_MEMORY_QUEUE_OVERLAP_SASS
    "${CMAKE_CURRENT_BINARY_DIR}/memory-queue-overlap-probe.sass")
add_custom_command(TARGET memory-queue-overlap-probe POST_BUILD
                   COMMAND "${CMAKE_COMMAND}"
                           "-DCUOBJDUMP=${NVARCHSIM_CUOBJDUMP}"
                           "-DBINARY=$<TARGET_FILE:memory-queue-overlap-probe>"
                           "-DLISTING=${NVARCHSIM_MEMORY_QUEUE_OVERLAP_SASS}"
                           -P "${CMAKE_CURRENT_SOURCE_DIR}/dump-sass.cmake"
                   BYPRODUCTS "${NVARCHSIM_MEMORY_QUEUE_OVERLAP_SASS}"
                   COMMENT "storing the SASS of memory-queue-overlap-probe")

# One 20-warp CTA builds 60..68 independent one-line warp accesses in four
# waves of five requests per SMSP. The three full gaps each request four
# dependent integer additions. CUDA 12.6 optimized ptxas folds those gaps and
# makes the current build ineligible. O0 retains their opcodes but encodes a
# 15-cycle control stall, which is not an equivalent instrument and is rejected
# too. The target stays buildable so this boundary remains directly observable;
# it is not weakened until a source shape satisfies the retained-SASS gate.
add_executable(prt-capacity-probe prt_capacity_probe.cu)
set_target_properties(prt-capacity-probe PROPERTIES
                      CUDA_ARCHITECTURES "89"
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON)
set(NVARCHSIM_PRT_CAPACITY_SASS
    "${CMAKE_CURRENT_BINARY_DIR}/prt-capacity-probe.sass")
add_custom_command(TARGET prt-capacity-probe POST_BUILD
                   COMMAND "${CMAKE_COMMAND}"
                           "-DCUOBJDUMP=${NVARCHSIM_CUOBJDUMP}"
                           "-DBINARY=$<TARGET_FILE:prt-capacity-probe>"
                           "-DLISTING=${NVARCHSIM_PRT_CAPACITY_SASS}"
                           -P "${CMAKE_CURRENT_SOURCE_DIR}/dump-sass.cmake"
                   BYPRODUCTS "${NVARCHSIM_PRT_CAPACITY_SASS}"
                   COMMENT "storing the SASS of prt-capacity-probe")

# Driver-API entry point for an extracted or SASS-patched PRT cubin. It is
# excluded from normal builds because the standard runtime executable remains
# the unmodified control; an experiment opts into the patched image explicitly.
add_executable(prt-cubin-launcher EXCLUDE_FROM_ALL prt_cubin_launcher.cu)
set_target_properties(prt-cubin-launcher PROPERTIES
                      CUDA_ARCHITECTURES "89"
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON)
target_link_libraries(prt-cubin-launcher PRIVATE cuda)

# Two branch-free, fully unrolled dependency chains differ by exactly 64 UPOPC
# instructions. The stored SASS is the gate that makes their cycle difference a
# uniform-result latency measurement rather than a source-level assumption.
add_executable(uniform-pipe-probe uniform_pipe_probe.cu)
set_target_properties(uniform-pipe-probe PROPERTIES
                      CUDA_ARCHITECTURES "89"
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON)
set(NVARCHSIM_UNIFORM_PIPE_SASS
    "${CMAKE_CURRENT_BINARY_DIR}/uniform-pipe-probe.sass")
add_custom_command(TARGET uniform-pipe-probe POST_BUILD
                   COMMAND "${CMAKE_COMMAND}"
                           "-DCUOBJDUMP=${NVARCHSIM_CUOBJDUMP}"
                           "-DBINARY=$<TARGET_FILE:uniform-pipe-probe>"
                           "-DLISTING=${NVARCHSIM_UNIFORM_PIPE_SASS}"
                           -P "${CMAKE_CURRENT_SOURCE_DIR}/dump-sass.cmake"
                   BYPRODUCTS "${NVARCHSIM_UNIFORM_PIPE_SASS}"
                   COMMENT "storing the SASS of uniform-pipe-probe")

# Eight fallback base opcodes each get dependency and throughput entries at the
# three compile-time pass counts. Every retained loop body must add exactly
# eight instances of that base opcode and match its paired control region in
# every non-target opcode spelling; source expressions are not evidence.
add_executable(uniform-fallback-probe EXCLUDE_FROM_ALL uniform_fallback_probe.cu)
set_target_properties(uniform-fallback-probe PROPERTIES
                      CUDA_ARCHITECTURES "89"
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON)
set(NVARCHSIM_UNIFORM_FALLBACK_SASS
    "${CMAKE_CURRENT_BINARY_DIR}/uniform-fallback-probe.sass")
add_custom_command(TARGET uniform-fallback-probe POST_BUILD
                   COMMAND "${CMAKE_COMMAND}"
                           "-DCUOBJDUMP=${NVARCHSIM_CUOBJDUMP}"
                           "-DBINARY=$<TARGET_FILE:uniform-fallback-probe>"
                           "-DLISTING=${NVARCHSIM_UNIFORM_FALLBACK_SASS}"
                           -P "${CMAKE_CURRENT_SOURCE_DIR}/dump-sass.cmake"
                   BYPRODUCTS "${NVARCHSIM_UNIFORM_FALLBACK_SASS}"
                   COMMENT "storing the SASS of uniform-fallback-probe")

# This focused target is excluded from the default build because it is a
# one-time architecture measurement, not a product gate. Its stored SASS is
# required when attributing the UIADD3 differential and the ULDC cold/warm
# pairs; source shape alone is not evidence that ptxas retained those opcodes.
add_executable(uniform-variants-probe EXCLUDE_FROM_ALL uniform_variants_probe.cu)
set_target_properties(uniform-variants-probe PROPERTIES
                      CUDA_ARCHITECTURES "89"
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON)
set(NVARCHSIM_UNIFORM_VARIANTS_SASS
    "${CMAKE_CURRENT_BINARY_DIR}/uniform-variants-probe.sass")
add_custom_command(TARGET uniform-variants-probe POST_BUILD
                   COMMAND "${CMAKE_COMMAND}"
                           "-DCUOBJDUMP=${NVARCHSIM_CUOBJDUMP}"
                           "-DBINARY=$<TARGET_FILE:uniform-variants-probe>"
                           "-DLISTING=${NVARCHSIM_UNIFORM_VARIANTS_SASS}"
                           -P "${CMAKE_CURRENT_SOURCE_DIR}/dump-sass.cmake"
                   BYPRODUCTS "${NVARCHSIM_UNIFORM_VARIANTS_SASS}"
                   COMMENT "storing the SASS of uniform-variants-probe")

# A warm immediate constant is followed by one timed immediate reference at a
# fixed SASS offset. Forward and reverse controls identify the fill/tag boundary
# independently of the existing constant-cache capacity sweep.
add_executable(constant-line-probe constant_line_probe.cu)
set_target_properties(constant-line-probe PROPERTIES
                      CUDA_ARCHITECTURES "89"
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON)
set(NVARCHSIM_CONSTANT_LINE_SASS
    "${CMAKE_CURRENT_BINARY_DIR}/constant-line-probe.sass")
add_custom_command(TARGET constant-line-probe POST_BUILD
                   COMMAND "${CMAKE_COMMAND}"
                           "-DCUOBJDUMP=${NVARCHSIM_CUOBJDUMP}"
                           "-DBINARY=$<TARGET_FILE:constant-line-probe>"
                           "-DLISTING=${NVARCHSIM_CONSTANT_LINE_SASS}"
                           -P "${CMAKE_CURRENT_SOURCE_DIR}/dump-sass.cmake"
                   BYPRODUCTS "${NVARCHSIM_CONSTANT_LINE_SASS}"
                   COMMENT "storing the SASS of constant-line-probe")

# The existing constant_set row brackets the immediate-constant L0 between 32
# and 96 lines. This focused probe checks the 32/33 boundary and carries an
# equal-instruction-footprint control so a capacity claim cannot be an I-cache
# step caused by adding the 33rd reference site.
add_executable(constant-l0-capacity-probe constant_l0_capacity_probe.cu)
set_target_properties(constant-l0-capacity-probe PROPERTIES
                      CUDA_ARCHITECTURES "89"
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON)
set(NVARCHSIM_CONSTANT_L0_CAPACITY_SASS
    "${CMAKE_CURRENT_BINARY_DIR}/constant-l0-capacity-probe.sass")
add_custom_command(TARGET constant-l0-capacity-probe POST_BUILD
                   COMMAND "${CMAKE_COMMAND}"
                           "-DCUOBJDUMP=${NVARCHSIM_CUOBJDUMP}"
                           "-DBINARY=$<TARGET_FILE:constant-l0-capacity-probe>"
                           "-DLISTING=${NVARCHSIM_CONSTANT_L0_CAPACITY_SASS}"
                           -P "${CMAKE_CURRENT_SOURCE_DIR}/dump-sass.cmake"
                   BYPRODUCTS "${NVARCHSIM_CONSTANT_L0_CAPACITY_SASS}"
                   COMMENT "storing the SASS of constant-l0-capacity-probe")

# One runtime-uniform BRA selects between two SASS paths whose ALU body, store
# count and EXIT must match. NCU's branch-resolving stall counter then isolates
# taken redirect without timing a loop or a divergent warp.
add_executable(branch-pipe-probe branch_pipe_probe.cu)
set_target_properties(branch-pipe-probe PROPERTIES
                      CUDA_ARCHITECTURES "89"
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON)
target_compile_options(branch-pipe-probe PRIVATE
                       $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-O0>)
set(NVARCHSIM_BRANCH_PIPE_SASS
    "${CMAKE_CURRENT_BINARY_DIR}/branch-pipe-probe.sass")
add_custom_command(TARGET branch-pipe-probe POST_BUILD
                   COMMAND "${CMAKE_COMMAND}"
                           "-DCUOBJDUMP=${NVARCHSIM_CUOBJDUMP}"
                           "-DBINARY=$<TARGET_FILE:branch-pipe-probe>"
                           "-DLISTING=${NVARCHSIM_BRANCH_PIPE_SASS}"
                           -P "${CMAKE_CURRENT_SOURCE_DIR}/dump-sass.cmake"
                   BYPRODUCTS "${NVARCHSIM_BRANCH_PIPE_SASS}"
                   COMMENT "storing the SASS of branch-pipe-probe")

# The same runtime-uniform BRA is bracketed by one pre-branch clock read and a
# path-entry clock read. The two target paths must remain instruction-for-
# instruction symmetric before their intervals can be interpreted.
add_executable(branch-target-clock-probe branch_target_clock_probe.cu)
set_target_properties(branch-target-clock-probe PROPERTIES
                      CUDA_ARCHITECTURES "89"
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON)
target_compile_options(branch-target-clock-probe PRIVATE
                       $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-O0>)
set(NVARCHSIM_BRANCH_TARGET_CLOCK_SASS
    "${CMAKE_CURRENT_BINARY_DIR}/branch-target-clock-probe.sass")
add_custom_command(TARGET branch-target-clock-probe POST_BUILD
                   COMMAND "${CMAKE_COMMAND}"
                           "-DCUOBJDUMP=${NVARCHSIM_CUOBJDUMP}"
                           "-DBINARY=$<TARGET_FILE:branch-target-clock-probe>"
                           "-DLISTING=${NVARCHSIM_BRANCH_TARGET_CLOCK_SASS}"
                           -P "${CMAKE_CURRENT_SOURCE_DIR}/dump-sass.cmake"
                   BYPRODUCTS "${NVARCHSIM_BRANCH_TARGET_CLOCK_SASS}"
                   COMMENT "storing the SASS of branch-target-clock-probe")

# The same 2 MiB physical allocation is visible once through a dense mapping
# and through many sparse aliases. Both paths chase identical physical L2 lines;
# only the number of virtual translations changes. The selected target
# architecture is shared with the other target-specific probes.
add_executable(tlb-alias-probe tlb_probe.cu)
set_target_properties(tlb-alias-probe PROPERTIES
                      CUDA_ARCHITECTURES "${NVARCHSIM_MICROBENCH_SM_VERSION}"
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON)
target_link_libraries(tlb-alias-probe PRIVATE cuda)
set(NVARCHSIM_TLB_ALIAS_SASS
    "${CMAKE_CURRENT_BINARY_DIR}/tlb-alias-probe.sass")
add_custom_command(TARGET tlb-alias-probe POST_BUILD
                   COMMAND "${CMAKE_COMMAND}"
                           "-DCUOBJDUMP=${NVARCHSIM_CUOBJDUMP}"
                           "-DBINARY=$<TARGET_FILE:tlb-alias-probe>"
                           "-DLISTING=${NVARCHSIM_TLB_ALIAS_SASS}"
                           -P "${CMAKE_CURRENT_SOURCE_DIR}/dump-sass.cmake"
                   BYPRODUCTS "${NVARCHSIM_TLB_ALIAS_SASS}"
                   COMMENT "storing the SASS of tlb-alias-probe")

# Replacement-policy probe for the same VMM translation path. It uses a
# dependent flush/prime/refresh/insert sequence and times one target load after
# each sequence; the retained SASS is required before the result is evidence.
add_executable(tlb-policy-probe tlb_policy_probe.cu)
set_target_properties(tlb-policy-probe PROPERTIES
                      CUDA_ARCHITECTURES "${NVARCHSIM_MICROBENCH_SM_VERSION}"
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON)
target_link_libraries(tlb-policy-probe PRIVATE cuda)
set(NVARCHSIM_TLB_POLICY_SASS
    "${CMAKE_CURRENT_BINARY_DIR}/tlb-policy-probe.sass")
add_custom_command(TARGET tlb-policy-probe POST_BUILD
                   COMMAND "${CMAKE_COMMAND}"
                           "-DCUOBJDUMP=${NVARCHSIM_CUOBJDUMP}"
                           "-DBINARY=$<TARGET_FILE:tlb-policy-probe>"
                           "-DLISTING=${NVARCHSIM_TLB_POLICY_SASS}"
                           -P "${CMAKE_CURRENT_SOURCE_DIR}/dump-sass.cmake"
                   BYPRODUCTS "${NVARCHSIM_TLB_POLICY_SASS}"
                   COMMENT "storing the SASS of tlb-policy-probe")

# Topology probe for the Ampere driver-visible LTP uTLB clients. Placement is
# validated from retained SMIDs before same-SM or consecutive-SM timing is admitted.
add_executable(tlb-topology-probe tlb_topology_probe.cu)
set_target_properties(tlb-topology-probe PROPERTIES
                      CUDA_ARCHITECTURES "${NVARCHSIM_MICROBENCH_SM_VERSION}"
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON)
target_link_libraries(tlb-topology-probe PRIVATE cuda)
set(NVARCHSIM_TLB_TOPOLOGY_SASS
    "${CMAKE_CURRENT_BINARY_DIR}/tlb-topology-probe.sass")
add_custom_command(TARGET tlb-topology-probe POST_BUILD
                   COMMAND "${CMAKE_COMMAND}"
                           "-DCUOBJDUMP=${NVARCHSIM_CUOBJDUMP}"
                           "-DBINARY=$<TARGET_FILE:tlb-topology-probe>"
                           "-DLISTING=${NVARCHSIM_TLB_TOPOLOGY_SASS}"
                           -P "${CMAKE_CURRENT_SOURCE_DIR}/dump-sass.cmake"
                   BYPRODUCTS "${NVARCHSIM_TLB_TOPOLOGY_SASS}"
                   COMMENT "storing the SASS of tlb-topology-probe")

# CTA placement is not a PTX guarantee. This is a build-only hardware probe;
# its entry/exit SMID and 3D CTA-coordinate reads must be checked in the stored
# target SASS before a mapping CSV can be used as evidence. The same selected
# architecture is used by the L1 and CTA campaign binaries so a target run
# cannot accidentally execute a different code image.
add_executable(cta-mapping-probe cta_mapping_probe.cu)
set_target_properties(cta-mapping-probe PROPERTIES
                      CUDA_ARCHITECTURES "${NVARCHSIM_MICROBENCH_SM_VERSION}"
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON)
set(NVARCHSIM_CTA_MAPPING_SASS
    "${CMAKE_CURRENT_BINARY_DIR}/cta-mapping-probe.sass")
add_custom_command(TARGET cta-mapping-probe POST_BUILD
                   COMMAND "${CMAKE_COMMAND}"
                           "-DCUOBJDUMP=${NVARCHSIM_CUOBJDUMP}"
                           "-DBINARY=$<TARGET_FILE:cta-mapping-probe>"
                           "-DLISTING=${NVARCHSIM_CTA_MAPPING_SASS}"
                           -P "${CMAKE_CURRENT_SOURCE_DIR}/dump-sass.cmake"
                   BYPRODUCTS "${NVARCHSIM_CTA_MAPPING_SASS}"
                   COMMENT "storing the SASS of cta-mapping-probe")

# The mapping sweep observes complete CTA-to-SM arrays but does not control the
# completion that makes a later CTA admissible. This separate probe fills one
# resident wave, releases selected CTAs in declared batches, and records the
# entering CTA after each release. Its retained SASS is part of the evidence.
add_executable(cta-completion-feedback-probe
               cta_completion_feedback_probe.cu)
set_target_properties(cta-completion-feedback-probe PROPERTIES
                      CUDA_ARCHITECTURES "${NVARCHSIM_MICROBENCH_SM_VERSION}"
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON)
set(NVARCHSIM_CTA_COMPLETION_FEEDBACK_SASS
    "${CMAKE_CURRENT_BINARY_DIR}/cta-completion-feedback-probe.sass")
add_custom_command(TARGET cta-completion-feedback-probe POST_BUILD
                   COMMAND "${CMAKE_COMMAND}"
                           "-DCUOBJDUMP=${NVARCHSIM_CUOBJDUMP}"
                           "-DBINARY=$<TARGET_FILE:cta-completion-feedback-probe>"
                           "-DLISTING=${NVARCHSIM_CTA_COMPLETION_FEEDBACK_SASS}"
                           -P "${CMAKE_CURRENT_SOURCE_DIR}/dump-sass.cmake"
                   BYPRODUCTS "${NVARCHSIM_CTA_COMPLETION_FEEDBACK_SASS}"
                   COMMENT "storing the SASS of cta-completion-feedback-probe")

# A backward call reaches one fixed target after warming a higher-address tiny
# function. The retained linked SASS classifies whether the two entry PCs share
# a candidate 32/64/128-byte instruction line; a 265 KiB call footprint before
# every sample supplies the cold and same-target controls.
add_executable(icache-line-probe icache_line_probe.cu)
set_target_properties(icache-line-probe PROPERTIES
                      CUDA_ARCHITECTURES "89"
                      CUDA_STANDARD 17
                      CUDA_STANDARD_REQUIRED ON)
set(NVARCHSIM_ICACHE_LINE_SASS
    "${CMAKE_CURRENT_BINARY_DIR}/icache-line-probe.sass")
add_custom_command(TARGET icache-line-probe POST_BUILD
                   COMMAND "${CMAKE_COMMAND}"
                           "-DCUOBJDUMP=${NVARCHSIM_CUOBJDUMP}"
                           "-DBINARY=$<TARGET_FILE:icache-line-probe>"
                           "-DLISTING=${NVARCHSIM_ICACHE_LINE_SASS}"
                           -P "${CMAKE_CURRENT_SOURCE_DIR}/dump-sass.cmake"
                   BYPRODUCTS "${NVARCHSIM_ICACHE_LINE_SASS}"
                   COMMENT "storing the SASS of icache-line-probe")

# spec-07 section 11 commits two of this harness's checks and this registers the
# hardware one. It runs the whole harness over every row, and what makes it a
# test rather than a measurement campaign is what it refuses: a region whose
# instruction count moved, and a CTA that was not alone on its SM. Both of those
# invalidate every DR-0006 figure this project holds, so they are re-checked on
# every hardware run rather than recorded once.
#
# It exists only where CUDA does, which is the same condition that adds this
# directory at all, so the development host neither runs it nor reports it
# missing.
add_test(NAME microbench-ground-truth
         COMMAND microbench-run
                 --manifests "${CMAKE_CURRENT_SOURCE_DIR}/rows"
                 --sass "${NVARCHSIM_SASS_LISTING}"
                 --config "${PROJECT_SOURCE_DIR}/config/microbench.txt"
                 --record "${CMAKE_CURRENT_BINARY_DIR}/measurements.md")
set_tests_properties(microbench-ground-truth PROPERTIES
                     LABELS "hardware-sm89"
                     TIMEOUT 900
                     SKIP_RETURN_CODE 77)
