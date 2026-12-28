# Store the SASS of the harness binary beside it, at build time.
#
# spec-07 section 2 requires the SASS of every microbenchmark to be stored and
# inspected, and the harness reads the listing rather than the binary: the region
# it measures is delimited by the two clock reads in that listing. Producing it
# here rather than by hand is what makes the stored listing the one the run
# executed -- a listing dumped separately can be one toolkit old and still parse.
#
# This is a script and not a COMMAND in the custom command because cuobjdump
# writes to standard output and add_custom_command runs without a shell, so
# there is no redirection available to it.
#
# Invoked as:
#   cmake -DCUOBJDUMP=... -DBINARY=... -DLISTING=... -P dump-sass.cmake

execute_process(COMMAND "${CUOBJDUMP}" -sass "${BINARY}"
                OUTPUT_FILE "${LISTING}"
                ERROR_VARIABLE stderr_text
                RESULT_VARIABLE status)
if(NOT status EQUAL 0)
  message(FATAL_ERROR "cuobjdump -sass ${BINARY} failed with ${status}: ${stderr_text}")
endif()
