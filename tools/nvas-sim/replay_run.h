#ifndef NVARCHSIM_TOOLS_NVAS_SIM_REPLAY_RUN_H
#define NVARCHSIM_TOOLS_NVAS_SIM_REPLAY_RUN_H

#include <cstdint>
#include <iosfwd>
#include <string>
#include <vector>

#include "support/status.h"

// The Stage 4 driver as an executable: one container and one composed
// configuration in, one cycle count and the statistics behind it out.
//
//     .nvtrc container ----+
//                          +---> ReplayDriver ---> cycles, SmStats,
//     config/*.txt --------+                       delivery and supply stats
//
// The report is a support::ConfigTree file -- `key = value`, one per line -- and
// that is the whole of the format decision. nvas-correlate reads it back with
// support::load_config, so the consumer has no parser of its own, and the keys
// under `sm.` and under the environment's own name are written by
// SmStats::emit and MemoryStats::emit through engine::StatisticsReport, so the
// statistic names in a report are the model's own strings rather than a second
// list this tool would have to keep in step.

namespace nvarchsim {
namespace tools {

inline constexpr int kSimExitOk = 0;
inline constexpr int kSimExitRunFailed = 1;
inline constexpr int kSimExitNotRunnable = 2;

struct ReplayOptions {
  ReplayOptions();

  std::vector<std::string> config_paths;
  std::string container;
  std::string reader_kind;  // "v1" or "v2"
  std::uint32_t sm_id;
  bool full_gpu;
  // Zero uses target.sm_count. A positive value runs complete launch/CTA
  // scheduling over only this many modeled SMs.
  std::uint32_t modeled_sm_count;

  // The region declaration that comes with a container, or empty to replay the
  // whole of it. It is a `key = value` file holding
  //
  //     region.function  = <a substring of the kernel's name>
  //     region.open_pc   = <byte offset of the clock read that opens the region>
  //     region.close_pc  = <byte offset of the one that closes it>
  //
  // written by whatever produced the container, because that is the only place
  // that knows where the measured region is: the two clock reads are visible in
  // a SASS listing and not in a container, for the reason
  // tools/nvas-sim/region_reader.h states. microbench-run --trace writes one
  // beside every container it produces.
  std::string region_path;

  // Where the provenance census list goes, or empty to write none. One line per
  // hardware parameter of the composed configuration: key, value, tag and
  // file:line, tab-separated, so an audit of what a run quoted does not have to
  // reconstruct the composition to find where a number was set.
  std::string provenance_list_path;
};

// Runs it and writes the report. The return is one of the three exit codes
// above: a run that ended on a fault still writes its report, because the
// counters up to the fault are what say where it stopped, and the fault is a
// field of the report rather than the absence of one.
int replay_container(const ReplayOptions& options, std::ostream& report, std::ostream& errors);

}  // namespace tools
}  // namespace nvarchsim

#endif  // NVARCHSIM_TOOLS_NVAS_SIM_REPLAY_RUN_H
