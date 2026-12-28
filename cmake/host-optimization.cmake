# Explicit host-performance build options. The portable lanes leave all four
# disabled; scripts/build-and-test.sh selects them only for named performance
# lanes so a normal configure never inherits host-specific code generation.

option(NVARCHSIM_ENABLE_IPO "Enable CMake interprocedural optimization" OFF)
option(NVARCHSIM_PGO_GENERATE "Instrument the C++ build to generate GCC profiles" OFF)
option(NVARCHSIM_PGO_USE "Use an existing GCC profile directory" OFF)
option(NVARCHSIM_NATIVE_HOST "Tune C++ code for the build host" OFF)
set(NVARCHSIM_PGO_DIR "" CACHE PATH
    "Profile data directory used by NVARCHSIM_PGO_GENERATE or NVARCHSIM_PGO_USE")

function(nvarchsim_configure_host_optimization)
  if(NVARCHSIM_PGO_GENERATE AND NVARCHSIM_PGO_USE)
    message(FATAL_ERROR
            "NVARCHSIM_PGO_GENERATE and NVARCHSIM_PGO_USE are mutually exclusive")
  endif()

  set(pgo_mode "off")
  set(pgo_directory "none")
  set(pgo_options "")
  if(NVARCHSIM_PGO_GENERATE OR NVARCHSIM_PGO_USE)
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
      message(FATAL_ERROR
              "the PGO lanes currently require GCC; ${CMAKE_CXX_COMPILER_ID} was selected")
    endif()
    if(NOT NVARCHSIM_PGO_DIR)
      message(FATAL_ERROR
              "NVARCHSIM_PGO_DIR is required when a PGO mode is enabled")
    endif()
    get_filename_component(pgo_directory "${NVARCHSIM_PGO_DIR}" ABSOLUTE
                           BASE_DIR "${CMAKE_BINARY_DIR}")
    set(NVARCHSIM_PGO_DIR "${pgo_directory}" CACHE PATH
        "Profile data directory used by NVARCHSIM_PGO_GENERATE or NVARCHSIM_PGO_USE" FORCE)
  endif()

  if(NVARCHSIM_PGO_GENERATE)
    set(pgo_mode "generate")
    file(MAKE_DIRECTORY "${pgo_directory}")
    list(APPEND pgo_options "-fprofile-generate=${pgo_directory}")
  elseif(NVARCHSIM_PGO_USE)
    set(pgo_mode "use")
    file(GLOB_RECURSE profile_data LIST_DIRECTORIES FALSE
         "${pgo_directory}/*.gcda")
    if(NOT profile_data)
      message(FATAL_ERROR
              "NVARCHSIM_PGO_USE found no .gcda files under ${pgo_directory}")
    endif()
    list(APPEND pgo_options
         "-fprofile-use=${pgo_directory}"
         "-fprofile-correction"
         "-fprofile-partial-training"
         "-Wno-missing-profile")
  endif()

  set(native_option "none")
  if(NVARCHSIM_NATIVE_HOST)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
      message(FATAL_ERROR
              "NVARCHSIM_NATIVE_HOST is unsupported by ${CMAKE_CXX_COMPILER_ID}")
    endif()
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
      set(native_option "-mcpu=native")
    else()
      set(native_option "-march=native")
    endif()
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:${native_option}>")
  endif()

  foreach(option IN LISTS pgo_options)
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:${option}>")
    add_link_options("$<$<LINK_LANGUAGE:CXX>:${option}>")
  endforeach()

  if(NVARCHSIM_ENABLE_IPO)
    include(CheckIPOSupported)
    check_ipo_supported(RESULT ipo_supported OUTPUT ipo_error LANGUAGES CXX)
    if(NOT ipo_supported)
      message(FATAL_ERROR "NVARCHSIM_ENABLE_IPO is unsupported: ${ipo_error}")
    endif()
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION TRUE PARENT_SCOPE)
  endif()

  if(pgo_options)
    string(JOIN " " pgo_option_text ${pgo_options})
  else()
    set(pgo_option_text "none")
  endif()
  set(NVARCHSIM_PGO_MODE "${pgo_mode}" PARENT_SCOPE)
  set(NVARCHSIM_RESOLVED_PGO_DIR "${pgo_directory}" PARENT_SCOPE)
  set(NVARCHSIM_PGO_OPTION_TEXT "${pgo_option_text}" PARENT_SCOPE)
  set(NVARCHSIM_NATIVE_OPTION "${native_option}" PARENT_SCOPE)

  message(STATUS
          "host optimization: IPO=${NVARCHSIM_ENABLE_IPO}, native=${NVARCHSIM_NATIVE_HOST}, "
          "PGO=${pgo_mode}")
endfunction()
