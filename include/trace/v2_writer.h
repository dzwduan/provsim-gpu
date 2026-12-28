#ifndef NVARCHSIM_TRACE_V2_WRITER_H
#define NVARCHSIM_TRACE_V2_WRITER_H

#include <cstdint>
#include <vector>

#include "support/config_tree.h"
#include "support/status.h"
#include "trace/static_tables.h"
#include "trace/trace_seam.h"
#include "trace/v1_writer.h"

// The v2 writer. It takes the schema of spec-01 section 3 -- the same schema the
// v1 writer takes -- and produces the bytes of section 7 under a stage
// selection.
//
// Two things separate it from the v1 writer and nothing else does. It admits the
// SpinloopOperand record, which DR-0016 permits in v2 and only at spinloop roles
// 2 and 5, and it groups each warp's records contiguously so that the block
// index of s.7.2 can name them. Every record it emits is a v1 record, framed the
// way s.4.4 frames it.
//
// The stage selection is a parameter and not a constant, because spec-01 section
// 7 requires each of the four stages to be selectable with a null selection.
// This build implements the null selection for all four and the flat sorted
// array for the block index; a request naming anything else is refused here
// rather than written and refused on read.

namespace nvarchsim {
namespace trace {

// One selection per stage of spec-01 s.7.2, in that section's order. Zero is
// null in all four. Stage 4 ships {0, 0, 0, kBlockIndexSorted}: the index is
// selected because plan-l3-smcore AC-9 compares a reader answering
// supports_warp_access true against one answering false, and this is the only
// producer of the true side.
struct V2StageSelection {
  std::uint8_t substream_decomposition;
  std::uint8_t substream_transformation;
  std::uint8_t generic_compressor;
  std::uint8_t block_index;
};

// The event type is v1's. It is one TraceEvent and its two side arrays, which is
// an encoding-independent bundle of what spec-01 s.3.6 defines, and a second
// struct with the same three members would make a caller holding a stream
// convert it to hand the same stream to the other encoding.
struct V2WriteRequest {
  const StaticTableStorage* statics;
  std::uint32_t target_id = v1::kTargetSm89;
  std::uint64_t producer_id;
  std::uint64_t producer_version;

  // Indexed by WarpHandle, as in v1. A warp with no event in the stream gets no
  // run and no index entry: v1 learns a warp exists from a ContextSelect record,
  // so a warp that v2 alone reported would fail step 5 of the s.7.5 conformance
  // procedure, which compares the two readers' key sets.
  std::vector<WarpKey> warp_keys;

  std::vector<V1Event> events;

  V2StageSelection stages;

  // Warp runs per block. Ignored when the index stage is null, since a container
  // without an index carries no block headers. It bounds a block rather than
  // fixing one: the last block of a container holds what is left.
  std::uint32_t warps_per_block;
};

// Reads the five keys under "trace.v2." A missing key is an error and not a
// default, for the reason load_v1_reader_limits gives: a selection that does not
// appear in the composed configuration cannot take effect in the run.
support::Status load_v2_write_options(const support::ConfigTree& config, V2StageSelection* stages,
                                      std::uint32_t* warps_per_block);

support::Status write_v2_container(const V2WriteRequest& request, std::vector<std::uint8_t>* out);

}  // namespace trace
}  // namespace nvarchsim

#endif  // NVARCHSIM_TRACE_V2_WRITER_H
