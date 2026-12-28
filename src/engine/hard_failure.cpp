#include "hard_failure.h"

#include <cstdio>
#include <cstdlib>

namespace nvarchsim {
namespace engine {

void fail_hard(const char* identifier, const std::string& detail) {
  // stderr and not stdout: the cross-run determinism check of spec-03 section 9
  // compares the event trace a run writes to stdout, and a failure report on
  // that stream would be compared as if it were part of the trace.
  std::fprintf(stderr, "%s: %s\n", identifier, detail.c_str());
  std::fflush(stderr);
  std::abort();
}

}  // namespace engine
}  // namespace nvarchsim
