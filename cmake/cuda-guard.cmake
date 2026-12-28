# Decide whether tracer/ and microbench/ are part of this configure.
#
# find_package(CUDA) is not used and must not be: it is deprecated, it fails the
# whole configure when no toolkit is present, and a development host without an
# NVIDIA GPU must configure successfully with the two CUDA directories omitted
# rather than fail. The language itself is enabled by enable_language(CUDA)
# inside those two directories and nowhere else, so a host that never adds them
# never asks CMake for a CUDA compiler.
#
# The verdict is written to the build tree because a guard that silently skips
# and a guard that silently fails produce the same tree. tracer/ and microbench/
# append their own names, so the record says what was actually configured.

function(nvarchsim_configure_cuda_guard)
  set(verdict_file "${CMAKE_BINARY_DIR}/cuda-guard.txt")
  string(TOUPPER "${NVARCHSIM_CUDA_MODE}" cuda_mode)
  if(NOT cuda_mode STREQUAL "AUTO" AND
     NOT cuda_mode STREQUAL "ON" AND
     NOT cuda_mode STREQUAL "OFF")
    message(FATAL_ERROR
            "NVARCHSIM_CUDA_MODE is '${NVARCHSIM_CUDA_MODE}', expected AUTO, ON, or OFF")
  endif()

  if(cuda_mode STREQUAL "OFF")
    set(NVARCHSIM_CUDA_AVAILABLE OFF PARENT_SCOPE)
    file(WRITE "${verdict_file}"
"# Written by cmake/cuda-guard.cmake at configure time.
cuda-available: no
reason: NVARCHSIM_CUDA_MODE=OFF, so this is the portable core lane
nvcc-path: -
nvcc-release: -
")
    message(STATUS "CUDA guard: disabled by NVARCHSIM_CUDA_MODE=OFF")
    return()
  endif()

  unset(NVARCHSIM_NVCC CACHE)
  if(CMAKE_CUDA_COMPILER)
    set(NVARCHSIM_NVCC "${CMAKE_CUDA_COMPILER}")
  else()
    find_program(NVARCHSIM_NVCC
                 NAMES nvcc
                 PATHS /usr/local/cuda/bin
                 DOC "the CUDA compiler driver, when this host has one"
                 NO_CACHE)
  endif()

  if(NVARCHSIM_NVCC)
    execute_process(COMMAND "${NVARCHSIM_NVCC}" --version
                    OUTPUT_VARIABLE nvcc_banner
                    ERROR_VARIABLE nvcc_banner
                    OUTPUT_STRIP_TRAILING_WHITESPACE)
    string(REGEX MATCH "release [0-9]+\\.[0-9]+" nvcc_release "${nvcc_banner}")
    if(NOT nvcc_release)
      set(nvcc_release "release unreported")
    endif()
    set(NVARCHSIM_CUDA_AVAILABLE ON PARENT_SCOPE)
    file(WRITE "${verdict_file}"
"# Written by cmake/cuda-guard.cmake at configure time.
cuda-available: yes
reason: nvcc found, so tracer/ and microbench/ are part of this configure
nvcc-path: ${NVARCHSIM_NVCC}
nvcc-release: ${nvcc_release}
")
    message(STATUS "CUDA guard: ${NVARCHSIM_NVCC} (${nvcc_release}); tracer/ and microbench/ are added")
  elseif(cuda_mode STREQUAL "ON")
    message(FATAL_ERROR
            "NVARCHSIM_CUDA_MODE=ON, but nvcc is not on PATH or under /usr/local/cuda/bin")
  else()
    set(NVARCHSIM_CUDA_AVAILABLE OFF PARENT_SCOPE)
    file(WRITE "${verdict_file}"
"# Written by cmake/cuda-guard.cmake at configure time.
cuda-available: no
reason: no nvcc on PATH or under /usr/local/cuda/bin, so tracer/ and microbench/ are omitted from this configure rather than failing it
nvcc-path: -
nvcc-release: -
")
    message(STATUS "CUDA guard: no nvcc on PATH or under /usr/local/cuda/bin; "
                   "tracer/ and microbench/ are omitted from this configure")
  endif()
endfunction()

# Called from tracer/ and microbench/ once each has enabled the CUDA language,
# so that the verdict file records the directories that were actually
# configured instead of the ones the guard intended to add.
function(nvarchsim_record_cuda_directory name)
  file(APPEND "${CMAKE_BINARY_DIR}/cuda-guard.txt" "guarded-directory: ${name}\n")
endfunction()
