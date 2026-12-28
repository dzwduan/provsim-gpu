#ifndef NVARCHSIM_TOOLS_NVAS_SIM_REGION_READER_H
#define NVARCHSIM_TOOLS_NVAS_SIM_REGION_READER_H

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "support/status.h"
#include "trace/trace_seam.h"

// The reader that makes the model's number and the hardware's number the same
// quantity.
//
// DR-0006's ground truth is a difference of two in-kernel clock64() reads, so
// what the hardware reports is the interval between two instructions and not
// the kernel. A container holds the kernel: the prologue that loads the values
// the compiler cannot fold, the region, and the epilogue that stores the result
// so the region is not eliminated. Replaying the container and comparing its
// cycle count with the hardware's interval would compare a kernel against a
// region, and the difference would land in the residual as a quantity nothing
// measured.
//
//     container   [ prologue ][ ==== region ==== ][ epilogue ]
//                            ^                   ^
//                          CS2R                CS2R          the same two
//                                                            instructions the
//                                                            hardware timed
//     replayed                [ ==== region ==== ]
//
// So this wraps a reader and passes through exactly the rows a warp ran between
// the two clock reads.
//
// Between them in execution order, not in address order. The two are the same
// interval only for a region that does not call: microbench/rows/
// instruction_supply.cu measures a footprint built out of __noinline__ blocks,
// the toolchain places those blocks after the kernel's straight-line code, and
// their byte offsets are therefore past the second clock read even though the
// warp runs them between the two. Keeping the rows whose offset lies inside the
// listed region drops the called body entirely: instruction_supply_32_blocks
// ran 545950 rows between the two reads and only 2177 of them are in the
// interval the listing spans, so the comparison would put a hardware interval
// over 265 KB of walked code against a model interval over the loop that called
// it, and the residual would carry the difference as a quantity nothing
// measured.
//
//     address order                     execution order
//     [ CS2R ][ loop ][ CS2R ][ blocks ]   CS2R loop block loop block .. CS2R
//              ^^^^^^                           ^^^^^^^^^^^^^^^^^^^^^
//              what the listing spans           what the clock difference
//                                               charged for
//
// The delimiters are the reads' own offsets, and the filter is a per-warp state
// machine over them: a warp is outside until it runs the row at `open_pc`,
// inside until it runs the row at `close_pc`, and outside after. Everything in
// between is kept whatever its offset, because that is what the hardware
// charged. The two reads are dropped at both ends, for the same reason they are
// excluded from the manifest's instruction count.
//
// By offset and not by opcode. The obvious filter is to recognise the two CS2R
// rows and pass what lies between them, and it does not work on this project's
// containers: the static pass of tracer/nvbit declines an operand NVBit reports
// as a generic string unless it parses as a barrier index, and a special
// register is one of those, so `CS2R R2, SR_CLOCKLO` and the `CS2R R14, SRZ` a
// compiler emits to zero a register pair reach the container as the same row
// with no source operand to tell them apart. Nine of the sixty-nine
// microbenchmark points carry such a zero idiom, and
// microbench/rows/coalescing.cu carries nineteen of them inside the region
// itself. An opcode filter reads those as region delimiters. The listing does
// distinguish them, because SR_CLOCKLO is in its text, so the producer of a
// container states the two offsets and this filter matches on them.

namespace nvarchsim {
namespace tools {

// What the producer of a container says the measured region is. The three
// values travel with the container as `region.function`, `region.open_pc` and
// `region.close_pc`; see tools/nvas-sim/replay_run.h for where they are read
// from.
struct RegionBounds {
  std::string function;    // a substring of the container's function name
  std::uint32_t open_pc;   // byte offset of the clock read that opens the region
  std::uint32_t close_pc;  // byte offset of the clock read that closes it
};

// What the filter did, so that a report can state the slice it measured rather
// than assert it.
struct RegionFilterStats {
  RegionFilterStats();

  std::uint64_t warps_seen;
  std::uint64_t warps_with_region;   // warps that ran the row at open_pc
  std::uint64_t warps_unclosed;      // warps that entered the region and never left it
  std::uint64_t rows_in_region;      // passed through
  std::uint64_t rows_outside_region; // dropped: prologue, epilogue, the reads themselves
  std::uint64_t operands_in_region;
  std::uint64_t operands_dropped;
};

class RegionReader final : public trace::TraceReader {
 public:
  // The inner reader is already open: this resolves the named function against
  // its static tables at construction, and a reader that has not opened a
  // container has none. A name matching no function or more than one leaves
  // fault() set and every batch empty.
  RegionReader(trace::TraceReader* inner, const RegionBounds& bounds);

  // Refused: this reader is a filter over an open container and has no path of
  // its own to a file. Named rather than silently accepted, because a caller
  // that opened the wrong object would otherwise replay an empty stream.
  support::Status open(const std::string& path) override;

  const trace::StaticTables& statics() const override;
  std::size_t warp_count() const override;
  trace::WarpKey warp_key(trace::WarpHandle handle) const override;

  support::Status next(trace::EventBatch* batch) override;

  // Preserves indexed access when the inner reader has it. seek_warp advances
  // that warp's cursor through the opening clock read, and next_in_warp stops at
  // the closing one, so each cursor carries an independent region phase.
  bool supports_warp_access() const override;
  support::Status seek_warp(trace::WarpHandle handle, trace::WarpCursor* out) override;
  support::Status next_in_warp(trace::WarpCursor* cursor, trace::EventBatch* batch) override;

  bool supports_global_event_access() const override;
  trace::GlobalEventRange global_events() const override;

  support::Status status() const override;

  const RegionFilterStats& stats() const { return stats_; }

  // Ok until the region could not be resolved against the container. The run
  // ends on it: a container this cannot slice has no region to compare.
  const support::Status& fault() const { return fault_; }

  // What a warp is doing at the point the filter has read to.
  enum class Phase : unsigned char {
    kBefore,  // has not run the row at open_pc yet
    kInside,  // has, and has not run the row at close_pc
    kAfter,   // has run both
  };

 private:
  // kBefore -> kInside on open_pc, kInside -> kAfter on close_pc; the row that
  // moves the phase is itself dropped at both ends. Returns whether the row
  // belongs to the region.
  bool step(trace::WarpHandle warp, std::uint32_t static_id);
  Phase& phase_of(trace::WarpHandle handle);
  bool row_at(std::uint32_t static_id, std::uint32_t pc) const;
  support::Status drain_indexed_tail(trace::WarpCursor* cursor);
  Phase indexed_phase(const trace::WarpCursor* cursor) const;
  void set_indexed_phase(const trace::WarpCursor* cursor, Phase phase);

  trace::TraceReader* inner_;
  RegionBounds bounds_;
  std::uint32_t function_id_;

  // The inner reader's batch. Owned here because the caller's batch holds only
  // what survives the filter, and the two sizes are unrelated: a batch of
  // prologue rows produces no output at all.
  std::vector<trace::TraceEvent> inner_events_;
  std::vector<trace::LaneAddress> inner_addrs_;
  std::vector<trace::LaneOperand> inner_operands_;
  std::size_t inner_next_;  // the first event of inner_events_ not yet filtered
  std::size_t inner_count_;

  std::vector<Phase> phase_;  // by warp handle
  RegionFilterStats stats_;
  support::Status fault_;
  bool inner_ended_;
  bool indexed_started_;
  std::map<const trace::WarpCursor*, Phase> indexed_phases_;
};

}  // namespace tools
}  // namespace nvarchsim

#endif  // NVARCHSIM_TOOLS_NVAS_SIM_REGION_READER_H
