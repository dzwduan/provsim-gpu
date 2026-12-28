# Write the identity of the compiler this configure resolved, at configure time.
#
# scripts/build-and-test.sh reads this file by name and exits 3 when it is
# absent, so it is an interface between CMake and the lane rather than a
# convenience. It exists because CMakeCache.txt carries the compiler path but
# not the identity or the version, and because a caller that imposed a compiler
# through NVARCHSIM_CXX_COMPILER can only tell an honoured request from an
# overridden one by comparing the path it asked for against the path CMake
# reports here.
#
# compiler-path is CMAKE_CXX_COMPILER verbatim and is deliberately not resolved
# to a real path: the remote lane compares it against the string its own probe
# ruled on, and normalising one side of that comparison would break it.

function(nvarchsim_write_toolchain_identity)
  file(WRITE "${CMAKE_BINARY_DIR}/toolchain-identity.txt"
"# Written by cmake/toolchain-identity.cmake at configure time.
# Read by scripts/build-and-test.sh and by tests/support/provenance_test.cpp.
compiler-identity: ${CMAKE_CXX_COMPILER_ID}
compiler-version: ${CMAKE_CXX_COMPILER_VERSION}
compiler-path: ${CMAKE_CXX_COMPILER}
cxx-standard: ${CMAKE_CXX_STANDARD}
host-ipo: ${NVARCHSIM_ENABLE_IPO}
host-native: ${NVARCHSIM_NATIVE_HOST}
host-native-option: ${NVARCHSIM_NATIVE_OPTION}
host-pgo-mode: ${NVARCHSIM_PGO_MODE}
host-pgo-directory: ${NVARCHSIM_RESOLVED_PGO_DIR}
host-pgo-options: ${NVARCHSIM_PGO_OPTION_TEXT}
")
  message(STATUS "toolchain identity: ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} at ${CMAKE_CXX_COMPILER}")
endfunction()
