#ifndef NVARCHSIM_MODEL_SM_WARP_SLOT_H
#define NVARCHSIM_MODEL_SM_WARP_SLOT_H

#include <cstdint>
#include <deque>
#include <vector>

#include "engine/engine_seam.h"
#include "model/sm_dependence.h"
#include "trace/trace_seam.h"

// One resident warp, as a sub-core holds it. Everything per-warp lives here:
// the 41 bits of section 5 state, the issue timing those bits imply, the
// instruction buffer of section 3, and the async-copy groups of spec-05
// section 5 whose per-warp state spec-04 owns.

namespace nvarchsim {
namespace model {

// Eight groups, as the encoding names them. kNoAsyncGroup of model_seam.h is
// the value outside the range that says an access belongs to none.
inline constexpr std::uint8_t kAsyncGroupCount = 8;

// spec-05 section 5's transitions over per-warp state. LDGSTS joins the open
// group, LDGDEPBAR closes it, a completion decrements the group its token names
// and pops from the front while the front is at zero. The closed groups are a
// queue and not a set: a later group draining first must not release a wait on
// an earlier one.
struct AsyncCopyState {
  std::uint8_t open_group;
  std::uint32_t outstanding[kAsyncGroupCount];
  std::uint8_t closed[kAsyncGroupCount];  // ring of group indices, oldest first
  std::uint8_t closed_first;
  std::uint8_t closed_count;
};

void reset_async_copy_state(AsyncCopyState* state);

// LDGSTS. Returns the group the access joins.
std::uint8_t async_copy_open(AsyncCopyState* state);

// LDGDEPBAR. Returns false when all eight groups are already closed and in
// flight, which the hardware cannot reach because the compiler emits the
// matching wait; the caller counts it rather than losing the group.
bool async_copy_close(AsyncCopyState* state);

// A completion for one access of the named group.
void async_copy_complete(AsyncCopyState* state, std::uint8_t group);

// The operand of DEPBAR.LE SBx, N on the async-copy side: the warp waits while
// more than N closed groups remain.
inline std::uint8_t async_copy_closed_groups(const AsyncCopyState& state) {
  return state.closed_count;
}

// One dynamic instruction as it travels the sub-core. The static row is looked
// up once, at delivery, and carried by pointer: the tables are immutable for
// the run, and the alternative is an indexed load in every stage.
struct WarpInstruction {
  const trace::StaticInstruction* row;
  std::uint32_t static_id;
  std::uint32_t warp_ordinal;
  std::uint32_t active_mask;
  std::uint32_t predicate_mask;
  std::uint32_t lane_first;  // index into the warp's own lane-address store
  std::uint16_t lane_count;
};

// One instruction between its fetch request and its decode.
struct FetchedInstruction {
  WarpInstruction instruction;
  engine::Cycle ready;  // the cycle the line reaches the sub-core
};

struct WarpSlot {
  WarpSlot();

  void bind_issue_dirty(std::uint64_t* mask, std::uint64_t bit) {
    issue_dirty_mask = mask;
    issue_dirty_bit = bit;
  }
  void bind_supply_wait_dirty(std::uint64_t* mask, std::uint64_t bit) {
    supply_wait_dirty_mask = mask;
    supply_wait_dirty_bit = bit;
  }
  void mark_issue_dirty() {
    if (issue_dirty_mask != nullptr) *issue_dirty_mask |= issue_dirty_bit;
  }
  void mark_supply_wait_dirty() {
    if (supply_wait_dirty_mask != nullptr) *supply_wait_dirty_mask |= supply_wait_dirty_bit;
  }

  bool active;
  trace::WarpHandle handle;
  std::uint32_t warp_id_within_cta;  // spec-04 section 2 assigns the sub-core

  // The hardware warp slot on this SM. It is the identifier the scheduler
  // orders by, and it is not warp_id_within_cta: a sub-core holds warps of
  // several CTAs and those repeat their within-CTA identifiers, while the
  // scheduler's tie-break has to be total.
  std::uint32_t identifier;

  DependenceState dependence;

  // spec-04 section 5 decrements the stall counter every cycle. It is held as
  // the cycle at which it reaches zero because a sub-core with nothing to do
  // does not wake every cycle, and a counter decremented only on wake would
  // stop while the warp is blocked on memory.
  engine::Cycle stall_zero_at;
  engine::Cycle yield_release_at;

  AsyncCopyState async_copy;

  // The last matrix-unit row this warp issued, or null. spec-06 section 6's
  // operand charge is relative to the previous MMA and not to the previous
  // instruction: address arithmetic and LDSM rows are scheduled between two
  // MMAs of a GEMM main loop, and a compiler does not set a reuse flag that the
  // next instruction would discard. It points into the static tables, which
  // outlive every warp.
  const trace::StaticInstruction* previous_mma;

  // Delivered but not yet fetched: this warp's remaining stream. The bound on
  // it is the driver's supply budget and not this structure's.
  std::deque<WarpInstruction> stream;
  std::vector<trace::LaneAddress> lanes;  // lane_first indexes this
  std::uint32_t lanes_base;               // absolute index represented by lanes[0]
  std::size_t lanes_consumed;             // reclaimable prefix within lanes

  // The spinloop stage examines the row at the front of the stream once, in the
  // cycle before the fetch stage takes it. One warp per sub-core is fetched per
  // cycle and a full instruction buffer skips the stage entirely, so the row it
  // examined is often still there the next cycle; this is what stops it being
  // recorded into the loop body twice and its back edge counted twice.
  bool stream_front_shaped;

  // Fetched and decoded, waiting to issue. spec-04 section 3: three entries.
  // A fetch in flight holds one of them, which is what the fetch stage's switch
  // condition tests: three is the smallest depth at which a warp with a fetch
  // outstanding still holds a decoded row for the greedy scheduler to pick.
  std::deque<FetchedInstruction> fetched;
  std::deque<WarpInstruction> buffer;

  std::size_t buffer_occupancy() const { return fetched.size() + buffer.size(); }

  bool exited;  // the stream reached its end and the warp drained
  bool barrier_waiting;  // parked at a registered CTA BAR.SYNC
  engine::Cycle barrier_release_at;  // all participants resume together on the next cycle
  bool deferred_barrier_pending;

  // Bound by the owning sub-core. Cross-warp units such as CTA barriers can
  // dirty this slot without depending on SubCore.
  std::uint64_t* issue_dirty_mask;
  std::uint64_t issue_dirty_bit;
  std::uint64_t* supply_wait_dirty_mask;
  std::uint64_t supply_wait_dirty_bit;

  // The 41-bit state as of this cycle. Reading it refreshes the stall counter
  // from stall_zero_at, which is the representation choice above made visible
  // at exactly one place.
  const DependenceState& state_at(engine::Cycle now);

  // Earliest cycle at which the yield rule and the stall counter both allow
  // this warp to issue again.
  engine::Cycle issue_ready_at() const;

  // Records what issuing this row does to the two timers. The stall counter
  // takes the effective value of section 5, and the yield bit excludes the warp
  // from the next cycle; one instruction per sub-core per cycle already
  // excludes it from the issuing cycle, so the two interact only at stall
  // counter zero and one.
  void note_issue(engine::Cycle now, const trace::StaticInstruction& row);
};

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_SM_WARP_SLOT_H
