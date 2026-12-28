# The v2 encoding family of spec-01 section 7: four selectable stages, all four
# null here except the block index. The same pipeline also carries schema 3's
# extended memcpy record.
#
# It joins the trace layer's own target rather than making a second one. Two
# encodings behind one seam is what spec-01 s.7.5 and DR-0025 state, and a
# separate library would let a consumer link one encoding and not the other,
# which is a choice nothing above this layer is allowed to make.
target_sources(nvarchsim_trace PRIVATE v2_writer.cpp v2_reader.cpp stage.cpp)

# Frame encoding is independent and uses a bounded set of host workers. Keep
# the thread runtime on the trace target so every static-library consumer gets
# the same link contract on both host toolchains.
find_package(Threads REQUIRED)
target_link_libraries(nvarchsim_trace PUBLIC Threads::Threads)

# The generic compressor stage of spec-01 s.7.2. Both codecs are required, not
# optional: a container names its compressor in its header, so a build that
# omitted one would read some containers and not others while claiming the same
# schema version, and plan-l1-v2-stages AC-4 asks for both behind one interface.
#
# find_path and find_library rather than pkg-config, which the development host
# does not have, and rather than a bundled copy. HINTS covers the two prefixes
# the three lanes use -- Homebrew on the development host, /usr on a800 and
# 4090d -- and does not replace the default search, so a lane that installs
# either codec somewhere else is still found.
find_path(NVARCHSIM_LZ4_INCLUDE_DIR lz4.h HINTS /opt/homebrew/include /usr/include)
find_library(NVARCHSIM_LZ4_LIBRARY NAMES lz4 HINTS /opt/homebrew/lib /usr/lib)
find_path(NVARCHSIM_ZSTD_INCLUDE_DIR zstd.h HINTS /opt/homebrew/include /usr/include)
find_library(NVARCHSIM_ZSTD_LIBRARY NAMES zstd HINTS /opt/homebrew/lib /usr/lib)
foreach(found
        NVARCHSIM_LZ4_INCLUDE_DIR NVARCHSIM_LZ4_LIBRARY
        NVARCHSIM_ZSTD_INCLUDE_DIR NVARCHSIM_ZSTD_LIBRARY)
  if(NOT ${found})
    message(FATAL_ERROR "${found} was not found, and the v2 generic compressor needs both LZ4 and "
                        "zstd. Install them rather than disabling a stage: a container names its "
                        "compressor in its header and a build missing one cannot read it.")
  endif()
endforeach()
target_include_directories(nvarchsim_trace SYSTEM PRIVATE
                           "${NVARCHSIM_LZ4_INCLUDE_DIR}" "${NVARCHSIM_ZSTD_INCLUDE_DIR}")
target_link_libraries(nvarchsim_trace PRIVATE
                      "${NVARCHSIM_LZ4_LIBRARY}" "${NVARCHSIM_ZSTD_LIBRARY}")

# src/ on the include path, so that stage.h is reachable as "trace/v2/stage.h".
# The stage interface is not in include/: include/ is the seam every layer above
# the trace layer compiles against, and a stage is internal to one encoding of
# one container. The plans that add a stage or measure one read it from here,
# which is why the directory is PUBLIC rather than PRIVATE.
target_include_directories(nvarchsim_trace PUBLIC "${PROJECT_SOURCE_DIR}/src")
