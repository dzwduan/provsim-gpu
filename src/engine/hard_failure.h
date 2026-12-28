#ifndef NVARCHSIM_SRC_ENGINE_HARD_FAILURE_H
#define NVARCHSIM_SRC_ENGINE_HARD_FAILURE_H

#include <string>

namespace nvarchsim {
namespace engine {

// Ends the process, naming the identifier and the detail on stderr.
//
// Two members of the engine seam are declared with no way to report a failure:
// schedule returns void and Channel's constructor returns nothing. spec-03
// section 3 calls a past schedule a programming error and a hard failure rather
// than a clamp, and the same reasoning covers a bandwidth of zero, which makes
// offer divide by zero. Neither has a caller that could act on a Status, so the
// process ends where the error is made rather than continuing to a plausible
// wrong number or to undefined behaviour further away.
//
// This header is internal to src/engine/. It is not under include/ because
// nothing above this layer calls it: a component that wants to fail reports a
// support::Status to its own caller.
void fail_hard(const char* identifier, const std::string& detail);

}  // namespace engine
}  // namespace nvarchsim

#endif  // NVARCHSIM_SRC_ENGINE_HARD_FAILURE_H
