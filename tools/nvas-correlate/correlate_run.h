#ifndef NVARCHSIM_TOOLS_NVAS_CORRELATE_CORRELATE_RUN_H
#define NVARCHSIM_TOOLS_NVAS_CORRELATE_CORRELATE_RUN_H

#include <iosfwd>
#include <string>
#include <vector>

// The correlation reporter.
//
// It reads what the hardware charged and what the model charged for the same
// region, and produces the two things spec-07 requires of every correlation
// figure this project publishes: a per-mechanism table in which each row names
// the one mechanism it isolates, and a residual decomposition into spec-07
// section 5's closed list of classes.
//
//     docs/validation/measurements-sm89.md  ---.
//     docs/validation/measurements-sm80.md  ---+--> nvas-correlate --> report
//     trace-out/<row>.<point>.sim.txt       ---'
//     the composed configuration            ---'
//
// The decomposition is computed here and not asserted anywhere. Each class is
// an amount derived from evidence about that class, capped by what is left of
// the point's own error, and `unattributed` is what remains after every class
// with evidence has taken what its evidence supports. The check is the last
// line of the table: the classes are summed and compared against the total, and
// a run whose sum does not reconstruct the total exits non-zero, because a
// decomposition that does not sum is a decomposition that is not one.
//
// No class is a remainder except `unattributed`, and no class is allowed to
// absorb an amount its evidence does not reach. That is the whole discipline:
// spec-07 section 5 says the size of `unattributed` is the honest measure of
// how much the model does not understand, so a large `unattributed` is a
// result of this tool and never a defect in it.

namespace nvarchsim {
namespace tools {

constexpr int kCorrelateExitOk = 0;
constexpr int kCorrelateExitFailed = 1;
constexpr int kCorrelateExitNotRunnable = 2;

struct CorrelateOptions {
  CorrelateOptions();

  // The hardware record for the correlation target. Every figure the report
  // quotes as hardware comes from this file.
  std::string record_path;

  // The other host's record of the same rows. It is not a second correlation:
  // it is the only measured statement this project has about how far a number
  // taken on the Ampere part can be from the same kernel on Ada, and that is
  // what bounds the latency-provenance class. Optional; without it that class
  // has no evidence and its amount stays in `unattributed`.
  std::string cross_record_path;

  // The directory microbench/trace-campaign.sh wrote, holding one
  // <row>.<point>.sim.txt per point and a campaign.txt naming what failed.
  std::string sim_dir;

  // The same directory produced under the second declared A1 hash, for the
  // address-mapping procedure of spec-07 section 5. Optional.
  std::string sim_a1_dir;

  // The configuration the replay composed, so the report can state which
  // parameters are weaker than a measurement on the selected target.
  std::vector<std::string> config_paths;
};

// Writes the report to `report` and diagnostics to `errors`.
int correlate(const CorrelateOptions& options, std::ostream& report, std::ostream& errors);

}  // namespace tools
}  // namespace nvarchsim

#endif  // NVARCHSIM_TOOLS_NVAS_CORRELATE_CORRELATE_RUN_H
