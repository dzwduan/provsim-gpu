#ifndef NVARCHSIM_TOOLS_NVAS_SIZE_SIZE_REPORT_H
#define NVARCHSIM_TOOLS_NVAS_SIZE_SIZE_REPORT_H

#include <cstdint>
#include <iosfwd>
#include <string>

#include "support/config_tree.h"
#include "support/status.h"
#include "trace/static_tables.h"

// The second counter of spec-07 section 7's size figure.
//
// The figure is mean stored bytes per dynamic warp-level instruction: the
// numerator is the whole container including header and footer, the denominator
// is dynamic warp-level instructions, and both are stated with every figure
// because the same collection reported per thread instruction is thirty-two
// times more flattering and the two are indistinguishable once the units are
// dropped.
//
// The tracer already reports both halves from tracer::EncodeReport, counted as
// the records are emitted. This is the other counter, and spec-07 section 11
// commits the comparison: "the figure recomputed by an independent counter over
// the same container agrees. Two counters of one quantity is the point; sharing
// one would make the check vacuous."
//
// So neither half here comes from where the tracer's half came from:
//
//   numerator     the length of the file on disk, from the filesystem. Not
//                 facts.file_bytes and not the header's geometry, which are
//                 fields the writer stamped: a writer that stamped the wrong
//                 length would agree with itself.
//   denominator   Instruction events counted as the reader delivers them, from
//                 a drain of the event stream. Not the header's
//                 instruction_record_count, which is the same writer's claim.
//
// What the two share is the format, which they must: two counters of one
// quantity over one container are the two ends of the encoding and not two
// copies of one end.

namespace nvarchsim {
namespace tools {

// Exit codes, on the same distinction nvtrc-inspect draws: a container the
// reader rejected is not a tool that could not be run as asked.
inline constexpr int kSizeExitReported = 0;
inline constexpr int kSizeExitRejected = 1;
inline constexpr int kSizeExitNotRunnable = 2;

// Whether the S3 stride hit rate could be established for a container, and when
// it could not, which of the three reasons it was. plan-l1-v2-stages AC-6 asks
// for the rate beside the byte figure, and a rate reported as zero where none
// was measured would be the one reading of it that is worse than none.
enum class StridePrediction {
  NotMeasured,    // a v1 container, or a v2 one the drain did not get through
  NotSelected,    // this container's selection leaves the S3 transformation off
  FramesUnknown,  // S3 selected with no block index: see the comment below
  Measured,
};

// What one drain of one container established. Published as a struct because
// the committed check of spec-07 section 11 compares these counts against the
// write request that produced the container, and a check that parsed the report
// text would be a check on the formatting.
struct SizeCounts {
  std::uint64_t file_bytes;                 // the numerator, from the filesystem
  std::uint64_t dynamic_warp_instructions;  // the denominator, from the stream
  std::uint64_t lane_addresses;             // delivered with those instructions
  std::uint64_t allocation_addressed_lane_executions;
  std::uint64_t missing_allocation_lane_addresses;
  std::uint64_t missing_global_lane_addresses;
  std::uint64_t missing_generic_lane_addresses;
  std::uint64_t launch_events;
  std::uint64_t launches;
  std::uint64_t stream_zero_launches;
  std::uint64_t distinct_streams;
  std::uint64_t memcpy_events;
  std::uint64_t spinloop_operand_events;
  std::uint64_t warps;
  trace::AllocationStatistics allocations;

  // The two costs of reading this container, separated because spec-07 asks two
  // different questions of them.
  //
  // open_seconds is everything V2Reader::open does: the file read, the header,
  // the inverse of the three byte-changing stages over the whole image, the
  // static tables and the index.
  //
  // drain_seconds is what follows: every event delivered from the image open
  // produced. This tool drains with no model attached, so the two together are
  // the trace load and decode cost that section 6 requires be reported apart
  // from a simulation rate rather than folded into it.
  double open_seconds;
  double drain_seconds;

  // The S3 substream's stride predictor, over this container. Not from the
  // drain: a reader inverts the stages and never learns what the predictor did,
  // and spec-01 s.7.2 is entitled to keep it that way, since a prediction
  // outcome is not part of what a container is. It is recovered the way
  // src/trace/v2/stage.h prescribes -- invert the stored image to the canonical
  // one, then run stage_forward over it once with the selection the file
  // carries at header offset 84 -- so the counts below belong to this
  // container's own encode and not to a re-encode under a selection of this
  // tool's choosing.
  //
  // stride_records counts the instruction records that carried at least one
  // lane address, which is the denominator AC-6 states; an instruction with no
  // address neither hits nor misses. stride_hits counts those the predictor
  // reproduced exactly.
  //
  // FramesUnknown is the one case that cannot be recovered. The predictor's
  // state restarts at every frame, a frame is a block when the container has an
  // index, and when it has none the frame boundary is the writer's
  // warps_per_block, which the file does not carry. Measuring against a guessed
  // boundary would produce a number that is not this container's.
  StridePrediction stride;
  std::uint64_t stride_records;
  std::uint64_t stride_hits;
};

// Drains the container and fills counts. The status is the reader's: a rejected
// container leaves the counts at what the drain reached, which is what makes a
// partial result readable rather than silent.
support::Status count_container(const support::ConfigTree& config, const std::string& reader_kind,
                                const std::string& path, SizeCounts* counts);

// count_container plus the report spec-07 section 7 requires the figure to be
// quoted with. Returns one of the three exit codes above.
int report_size(const support::ConfigTree& config, const std::string& reader_kind,
                const std::string& path, std::ostream& out);

}  // namespace tools
}  // namespace nvarchsim

#endif  // NVARCHSIM_TOOLS_NVAS_SIZE_SIZE_REPORT_H
