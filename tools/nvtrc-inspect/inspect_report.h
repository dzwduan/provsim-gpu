#ifndef NVARCHSIM_TOOLS_NVTRC_INSPECT_INSPECT_REPORT_H
#define NVARCHSIM_TOOLS_NVTRC_INSPECT_INSPECT_REPORT_H

#include <iosfwd>
#include <string>

#include "support/config_tree.h"

// The container inspector's report, separated from its entry point so that the
// subject of the test is the report and not a subprocess. main() is the two
// lines that parse the command line and return what this returns, which is the
// only part a subprocess test would additionally cover.

namespace nvarchsim {
namespace tools {

// Exit codes. The distinction is between a container the reader rejected and a
// tool that could not be run as asked: a caller driving the twelve rejections
// needs the second not to be mistaken for the first, because a mistyped
// configuration path would otherwise read as twelve successful rejections.
inline constexpr int kExitAccepted = 0;
inline constexpr int kExitRejected = 1;
inline constexpr int kExitNotRunnable = 2;

// Opens the container under the configuration's bounds and writes what it
// states about itself. It reports and does not judge: every line is either a
// field the container carries, a count the reader established, or the
// diagnostic the reader returned with its detail.
//
// A container that fails still states things about itself, so the report covers
// what the open reached and stops there rather than falling silent. That is
// plan-l1-container AC-5's partial artefact, and it is why the return value and
// not the presence of output is what says whether the container was accepted.
int inspect_container(const support::ConfigTree& config, const std::string& reader_kind,
                      const std::string& path, std::ostream& out);

}  // namespace tools
}  // namespace nvarchsim

#endif  // NVARCHSIM_TOOLS_NVTRC_INSPECT_INSPECT_REPORT_H
