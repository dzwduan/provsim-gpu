#ifndef NVARCHSIM_MODEL_MEMORY_COALESCER_H
#define NVARCHSIM_MODEL_MEMORY_COALESCER_H

#include <cstddef>
#include <cstdint>

#include "model/memory_params.h"
#include "trace/trace_seam.h"

// spec-05 section 3's coalescing arithmetic and section 6's bank-conflict
// computation.
//
// Both are computed from the trace's exact per-lane offsets and neither is
// estimated. This is one of the few places in the model where the container
// supplies enough to compute rather than assume, and plan-l3-memory AC-1 and
// AC-5 both make an average a review failure rather than an approximation.
//
// Neither function allocates and neither holds state. They are free functions
// over the caller's lane array because the coalescer is a computation and not a
// structure: there is nothing for it to remember between two accesses, and an
// object here would be a place for something to accumulate.

namespace nvarchsim {
namespace model {

// One distinct line, identified as spec-05 section 9 identifies a request.
//
// The pair is the line identity, not a linear address. Under assumption A1's
// line_aligned_allocation mapping, (allocation_base + offset) / line_bytes and
// the pair (allocation_id, offset / line_bytes) group lanes identically, and
// the pair is the one this layer can evaluate: MemoryAccess carries an
// allocation identifier and an offset, and spec-00 section 5.4 puts no
// allocation table below the seam.
struct CoalescedLine {
  std::uint32_t allocation_id;
  std::uint64_t offset;  // of the line, in bytes, within the allocation
  std::uint8_t sector_mask;
};

// The distinct lines the lanes touch, ascending by allocation and then by
// offset, which is the order spec-05 section 3 requires the requests to be
// issued in.
//
// The arithmetic is assumption A1's line_aligned_allocation mapping and there
// is no second one to select between here: load_memory_params is where the
// declared mapping is read, and it refuses the other name with its reason
// rather than admitting a name this arithmetic would silently serve.
//
// lanes is the active, predicated-true set. The container records one address
// per active lane and the SM applies the predicate mask before submitting, so
// the filtering spec-05 section 3 describes has already happened by the time an
// access reaches this layer; a second filter here would need a mask the seam
// does not carry.
//
// out must have room for 2 * lane_count entries: one lane can straddle at most
// two lines at the supported access widths. Returns the number written.
std::size_t coalesce_lines(std::uint32_t line_bytes, std::uint32_t sector_bytes,
                           std::uint32_t access_bytes, const trace::LaneAddress* lanes,
                           std::size_t lane_count, CoalescedLine* out);

// The shared-memory conflict degree: lanes are grouped by
// (offset / bank_bytes) % bank_count and the access serialises by the largest
// group, with the broadcast exception for lanes reading an identical address.
//
// The broadcast exception is not a special case in the code. A bank's cost is
// the number of distinct words it must supply, so lanes at one address are one
// word and cost one cycle by the same arithmetic that makes 32 lanes at 32
// different words in one bank cost 32. Counting lanes instead of distinct words
// is the implementation that loses the exception.
//
// Returns 0 for an empty lane set, which is the only way to read "no bank
// cycles" out of this and is what an access with no active lanes costs.
std::uint32_t shared_conflict_degree(std::uint32_t bank_count, std::uint32_t bank_bytes,
                                     const trace::LaneAddress* lanes, std::size_t lane_count);

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_MEMORY_COALESCER_H
