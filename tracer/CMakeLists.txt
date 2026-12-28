# Reached only when cmake/cuda-guard.cmake found a toolkit, so enabling the
# language here cannot fail a configure on a host that has none.
enable_language(CUDA)
nvarchsim_record_cuda_directory(tracer)

# The CUDA-free half, under the same guard tests/tracer/ uses. tests/ is
# configured first, so on this host the target already exists and this is a no
# operation; the guard is what lets either directory be the one that defines it.
if(NOT TARGET nvarchsim_tracer_host)
  add_subdirectory(host)
endif()

set(NVARCHSIM_NVBIT_PATH "/opt/nvbit/v1.8" CACHE PATH
    "the NVBit release whose core/ holds nvbit.h and libnvbit.a")
set(NVARCHSIM_TRACER_SM_VERSION "89" CACHE STRING
    "SM version used for the NVBit tool's injected device code (80, 89 or 120)")
set_property(CACHE NVARCHSIM_TRACER_SM_VERSION PROPERTY STRINGS 80 89 120)
if(NOT NVARCHSIM_TRACER_SM_VERSION STREQUAL "80" AND
   NOT NVARCHSIM_TRACER_SM_VERSION STREQUAL "89" AND
   NOT NVARCHSIM_TRACER_SM_VERSION STREQUAL "120")
  message(FATAL_ERROR
          "NVARCHSIM_TRACER_SM_VERSION=${NVARCHSIM_TRACER_SM_VERSION}; registered targets are 80, 89 and 120")
endif()

# An NVBit tool is not an ordinary CUDA target and is not built as one.
#
# Three of its compiler flags have no CMake property behind them and each is
# required rather than preferred. The injected device functions are compiled
# with -Xptxas -astoolspatch --keep-device-functions, which is what makes them
# patchable code NVBit can splice into another module's SASS instead of a
# kernel; the tool's own translation units are compiled with -Xptxas
# -cloning=no, without which ptxas may duplicate a function and the
# instrumentation lands in one copy while the program runs the other; and the
# kernel that flushes the channel is compiled to a fatbin and turned into a byte
# array by bin2c, because it is loaded into the traced program's context at run
# time rather than linked into anything.
#
# So the recipe below is NVBit's own, taken from tools/mem_trace/Makefile of the
# release named above and expressed as custom commands. Where it differs from
# that Makefile it is stated: the standard is C++17 rather than C++11, because
# the host half of this tracer is C++17 and one language version across a link
# is not a preference; one registered architecture is selected rather than
# "all", because injected code must match the GPU running the tool; and
# -maxrregcount is absent, which NVBit's Makefile
# also omits for a ptxas of 12.3 or later.
function(nvarchsim_nvbit_tool)
  cmake_parse_arguments(TOOL "" "NAME;INJECT;ARCH"
                        "HOST_SOURCES;TOOL_FUNC;LIBRARIES;SYSTEM_LIBRARIES" ${ARGN})

  if(NOT TOOL_ARCH)
    set(TOOL_ARCH ${NVARCHSIM_TRACER_SM_VERSION})
  endif()

  get_filename_component(cuda_bin "${CMAKE_CUDA_COMPILER}" DIRECTORY)
  set(nvcc "${CMAKE_CUDA_COMPILER}" -ccbin "${CMAKE_CXX_COMPILER}" -D_FORCE_INLINES)
  set(arch -arch=compute_${TOOL_ARCH} -code=sm_${TOOL_ARCH})
  set(includes -I${NVARCHSIM_NVBIT_PATH}/core -I${PROJECT_SOURCE_DIR}
               -I${PROJECT_SOURCE_DIR}/include -I${CMAKE_CURRENT_BINARY_DIR})
  set(object_dir "${CMAKE_CURRENT_BINARY_DIR}/${TOOL_NAME}")

  set(objects "")
  set(generated_sources "")

  foreach(source ${TOOL_TOOL_FUNC})
    get_filename_component(base "${source}" NAME_WE)
    set(fatbin "${CMAKE_CURRENT_BINARY_DIR}/tool_func/${base}.fatbin")
    set(embedded "${CMAKE_CURRENT_BINARY_DIR}/tool_func/${base}.c")
    add_custom_command(
      OUTPUT "${fatbin}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/tool_func"
      COMMAND ${nvcc} ${arch} ${includes} -O3 -fatbin
              "${CMAKE_CURRENT_SOURCE_DIR}/${source}" -o "${fatbin}"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${source}"
      COMMENT "nvcc -fatbin ${source}"
      VERBATIM)
    add_custom_command(
      OUTPUT "${embedded}"
      COMMAND "${cuda_bin}/bin2c" -c --name ${base}_bin "${fatbin}" > "${embedded}"
      DEPENDS "${fatbin}"
      COMMENT "bin2c ${base}.fatbin"
      VERBATIM)
    list(APPEND generated_sources "${embedded}")
  endforeach()

  if(TOOL_INJECT)
    set(object "${object_dir}/inject_funcs.o")
    set(depfile "${object_dir}/inject_funcs.d")
    add_custom_command(
      OUTPUT "${object}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${object_dir}"
      COMMAND ${nvcc} ${includes} -std=c++17 -Xptxas -astoolspatch --keep-device-functions
              ${arch} -Xcompiler -Wall -Xcompiler -fPIC -MMD -MF "${depfile}" -MT "${object}" -c
              "${CMAKE_CURRENT_SOURCE_DIR}/${TOOL_INJECT}" -o "${object}"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${TOOL_INJECT}"
      DEPFILE "${depfile}"
      COMMENT "nvcc --keep-device-functions ${TOOL_INJECT}"
      VERBATIM)
    list(APPEND objects "${object}")
  endif()

  foreach(source ${TOOL_HOST_SOURCES})
    get_filename_component(base "${source}" NAME_WE)
    set(object "${object_dir}/${base}.o")
    set(depfile "${object_dir}/${base}.d")
    add_custom_command(
      OUTPUT "${object}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${object_dir}"
      COMMAND ${nvcc} -dc -c -std=c++17 ${includes} -Xptxas -cloning=no ${arch} -O3
              -Xcompiler -Wall -Xcompiler -fPIC -MMD -MF "${depfile}" -MT "${object}"
              "${CMAKE_CURRENT_SOURCE_DIR}/${source}" -o "${object}"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${source}" ${generated_sources}
      DEPFILE "${depfile}"
      COMMENT "nvcc -dc ${source}"
      VERBATIM)
    list(APPEND objects "${object}")
  endforeach()

  # The link line is written out here rather than taken from CMake's link
  # interface, so a library a target on LIBRARIES links privately does not
  # arrive with it. SYSTEM_LIBRARIES is where those are named: full paths, and
  # after the archives, because they satisfy symbols the archives reference.
  set(archives "")
  foreach(library ${TOOL_LIBRARIES})
    list(APPEND archives "$<TARGET_FILE:${library}>")
  endforeach()
  foreach(library ${TOOL_SYSTEM_LIBRARIES})
    list(APPEND archives "${library}")
  endforeach()

  set(shared_object "${CMAKE_BINARY_DIR}/${TOOL_NAME}.so")
  add_custom_command(
    OUTPUT "${shared_object}"
    COMMAND ${nvcc} ${arch} -O3 ${objects} ${archives}
            -L${NVARCHSIM_NVBIT_PATH}/core -lnvbit -L${cuda_bin}/../lib64
            -lcuda -lcudart_static -shared -o "${shared_object}"
    DEPENDS ${objects} ${TOOL_LIBRARIES}
    COMMENT "linking ${TOOL_NAME}.so"
    COMMAND_EXPAND_LISTS
    VERBATIM)
  add_custom_target(${TOOL_NAME} ALL DEPENDS "${shared_object}")
endfunction()

if(EXISTS "${NVARCHSIM_NVBIT_PATH}/core/nvbit.h")
  # The static libraries the tool links are ordinary CMake targets and are
  # linked into a shared object, which on this platform requires them to hold
  # position independent code. The property is set here rather than in their own
  # directories because it is this directory's requirement: nothing else in the
  # project links them into anything but an executable.
  set_property(TARGET nvarchsim_tracer_host nvarchsim_trace nvarchsim_support
               PROPERTY POSITION_INDEPENDENT_CODE ON)
  add_subdirectory(nvbit)
  add_subdirectory(count)
else()
  message(STATUS "NVBit: no core/nvbit.h under ${NVARCHSIM_NVBIT_PATH}; "
                 "the two NVBit tools are omitted from this configure")
endif()

add_subdirectory(corpus)

if(NVARCHSIM_ENABLE_SM120_COMPAT)
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.8)
    message(FATAL_ERROR
            "the sm_120 compatibility lane requires CUDA 12.8 or newer; found "
            "${CMAKE_CUDA_COMPILER_VERSION}")
  endif()
  if(NOT EXISTS "${NVARCHSIM_NVBIT_PATH}/core/nvbit.h")
    message(FATAL_ERROR
            "the sm_120 compatibility lane requires NVBit under "
            "${NVARCHSIM_NVBIT_PATH}")
  endif()

  set(sm120_scratch "${CMAKE_BINARY_DIR}/tests/hardware-sm120")
  file(MAKE_DIRECTORY "${sm120_scratch}")
  add_test(NAME hardware-sm120-nvbit
           COMMAND ${Python3_EXECUTABLE}
                   "${PROJECT_SOURCE_DIR}/tests/support/hardware_sm120_test.py"
                   --count-tool "${CMAKE_BINARY_DIR}/nvtrc_count_sm120.so"
                   --program "$<TARGET_FILE:nvtrc_corpus_vector_add_sm120>"
                   --scratch "${sm120_scratch}")
  set_tests_properties(hardware-sm120-nvbit PROPERTIES
                       LABELS "hardware-sm120"
                       TIMEOUT 60)
endif()
