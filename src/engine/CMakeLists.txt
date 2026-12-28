nvarchsim_layer_library(
  TARGET nvarchsim_engine
  SEAM_HEADER engine/engine_seam.h
  SOURCES
    hard_failure.cpp
    event_queue.cpp
    engine.cpp
    channel.cpp
    registry.cpp
    statistics.cpp
  LINK nvarchsim_support)
