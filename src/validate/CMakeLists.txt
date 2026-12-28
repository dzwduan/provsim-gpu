nvarchsim_layer_library(
  TARGET nvarchsim_validate
  SOURCES
    sass_region.cpp
    bench_manifest.cpp
    measurement_record.cpp
  # nvarchsim_trace for the sm_89 control decode and nvarchsim_model for the
  # effective-stall rule of spec-04 section 5. The expected value of a
  # dependent-chain row is the compiler's own stall counters read through the
  # one decoder and the one rule this project has; a second copy of either here
  # would be a second answer to a question the model already answers.
  LINK nvarchsim_support nvarchsim_trace nvarchsim_model)
