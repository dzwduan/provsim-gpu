# The warning set used by the supported AppleClang and GCC build lanes, applied
# as errors.
#
# -Wconversion and -Wsign-conversion are in the set rather than left out as
# noise, because every width and signedness decision in a timing model is a
# modelling decision and an implicit narrowing is the one class of defect that
# produces a plausible wrong number rather than a crash.

set(NVARCHSIM_WARNINGS
    -Wall
    -Wextra
    -Wpedantic
    -Wshadow
    -Wnon-virtual-dtor
    -Woverloaded-virtual
    -Wold-style-cast
    -Wcast-qual
    -Wformat=2
    -Wundef
    -Wconversion
    -Wsign-conversion
    -Werror)

function(nvarchsim_apply_warnings target)
  target_compile_options(${target} PRIVATE ${NVARCHSIM_WARNINGS})
endfunction()
