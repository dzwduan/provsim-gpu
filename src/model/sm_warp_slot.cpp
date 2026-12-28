#include "model/sm_warp_slot.h"

namespace nvarchsim {
namespace model {

namespace {

void retire_complete_groups(AsyncCopyState* state) {
  while (state->closed_count != 0 &&
         state->outstanding[state->closed[state->closed_first]] == 0) {
    state->closed_first = static_cast<std::uint8_t>(
        (state->closed_first + 1) % kAsyncGroupCount);
    state->closed_count -= 1;
  }
}

}  // namespace

void reset_async_copy_state(AsyncCopyState* state) {
  state->open_group = 0;
  for (std::uint8_t i = 0; i < kAsyncGroupCount; ++i) {
    state->outstanding[i] = 0;
    state->closed[i] = 0;
  }
  state->closed_first = 0;
  state->closed_count = 0;
}

std::uint8_t async_copy_open(AsyncCopyState* state) {
  const std::uint8_t group = state->open_group;
  state->outstanding[group] += 1;
  return group;
}

bool async_copy_close(AsyncCopyState* state) {
  if (state->closed_count == kAsyncGroupCount) {
    return false;
  }
  const std::uint8_t at =
      static_cast<std::uint8_t>((state->closed_first + state->closed_count) % kAsyncGroupCount);
  state->closed[at] = state->open_group;
  state->closed_count += 1;
  state->open_group = static_cast<std::uint8_t>((state->open_group + 1) % kAsyncGroupCount);
  // The copies can complete before LDGDEPBAR reaches Control, and a compiler
  // path can close a group that received no copy. Neither case has a later
  // completion to retire the group.
  retire_complete_groups(state);
  return true;
}

void async_copy_complete(AsyncCopyState* state, std::uint8_t group) {
  if (group >= kAsyncGroupCount) {
    return;
  }
  if (state->outstanding[group] != 0) {
    state->outstanding[group] -= 1;
  }
  // In-order retirement. A later group draining first leaves the front where it
  // is, so a wait on the earlier group is not released by it.
  retire_complete_groups(state);
}

WarpSlot::WarpSlot()
    : active(false),
      handle(0),
      warp_id_within_cta(0),
      identifier(0),
      dependence(),
      stall_zero_at(0),
      yield_release_at(0),
      async_copy(),
      previous_mma(nullptr),
      stream(),
      lanes(),
      lanes_base(0),
      lanes_consumed(0),
      stream_front_shaped(false),
      fetched(),
      buffer(),
      exited(false),
      barrier_waiting(false),
      barrier_release_at(0),
      deferred_barrier_pending(false),
      issue_dirty_mask(nullptr),
      issue_dirty_bit(0),
      supply_wait_dirty_mask(nullptr),
      supply_wait_dirty_bit(0) {
  reset_dependence_state(&dependence);
  reset_async_copy_state(&async_copy);
}

const DependenceState& WarpSlot::state_at(engine::Cycle now) {
  const engine::Cycle remaining = now >= stall_zero_at ? 0 : stall_zero_at - now;
  dependence.stall = remaining > kStallCounterMax ? kStallCounterMax
                                                  : static_cast<std::uint8_t>(remaining);
  return dependence;
}

engine::Cycle WarpSlot::issue_ready_at() const {
  return stall_zero_at > yield_release_at ? stall_zero_at : yield_release_at;
}

void WarpSlot::note_issue(engine::Cycle now, const trace::StaticInstruction& row) {
  dependence.yield_encoded = row.yield_encoded;
  stall_zero_at = now + effective_stall(row);
  // One instruction per sub-core per cycle already excludes this warp from the
  // cycle it issued in, so the floor is now + 1 whatever the fields say; the
  // yield bit pushes it to now + 2. That is why the two interact only at stall
  // counter zero and one.
  // The YIELD instruction asks for the same pass-over explicitly. The compiler
  // emits it where it knows the warp is about to wait, and a model that read
  // only bit 109 would let that warp keep the sub-core.
  const bool yields = row_yields(row) || row_is_yield_instruction(row);
  yield_release_at = yields ? now + 2 : now + 1;
  mark_issue_dirty();
  mark_supply_wait_dirty();
}

}  // namespace model
}  // namespace nvarchsim
