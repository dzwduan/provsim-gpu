# The trace layer: the sm_89 control extractor, the four static tables, the v1
# encoding and its reader. src/trace/v2/ holds the v2 encoding and belongs to
# another plan, so it is added there and not here.
nvarchsim_layer_library(
  TARGET nvarchsim_trace
  SEAM_HEADER trace/trace_seam.h
  SOURCES
    semantic_validation.cpp
    sm89_control.cpp
    sm120_control.cpp
    target.cpp
    static_tables.cpp
    v1_layout.cpp
    v1_reader.cpp
    v1_writer.cpp
  LINK nvarchsim_support)

add_subdirectory(v2)
