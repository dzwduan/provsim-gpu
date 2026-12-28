#include "model/sm_sub_core.h"

#include <algorithm>
#include <limits>
#include <utility>

#include "support/diagnostic.h"
#include "warp_mask.h"

namespace nvarchsim {
namespace model {
namespace {

constexpr std::uint32_t kOpcodeBra = 7;

// A single cycle normally expires at a time. Take ownership of its storage
// before processing entries, which can enqueue their next transition. A retry
// can put older entries behind newer ones, even within a single bucket.
template <typename Entry>
std::vector<Entry> take_due(
    std::map<engine::Cycle, std::vector<Entry>>& queue, engine::Cycle now) {
  std::vector<Entry> due;
  if (queue.empty() || queue.begin()->first > now) return due;
  due.swap(queue.begin()->second);
  queue.erase(queue.begin());
  while (!queue.empty() && queue.begin()->first <= now) {
    const auto& bucket = queue.begin()->second;
    due.insert(due.end(), bucket.begin(), bucket.end());
    queue.erase(queue.begin());
  }
  if (due.size() > 1) {
    std::sort(due.begin(), due.end(), [](const Entry& a, const Entry& b) {
      return a.sequence < b.sequence;
    });
  }
  return due;
}

bool is_fixed_latency(const trace::StaticInstruction& row) {
  return row.klass == trace::InstructionClass::FixedLatency;
}

bool is_taken_immediate_branch(const trace::StaticInstruction& row,
                               const WarpInstruction& instruction) {
  return row.base_opcode == kOpcodeBra && row.branch_target_pc != 0xFFFFFFFFu &&
         (instruction.active_mask & instruction.predicate_mask) != 0;
}

// The rows that leave the pipeline through the memory queue. It is the class
// and not the negation of fixed latency: a MUFU, a branch and a DEPBAR are all
// non-fixed-latency in the section 3 taxonomy and none of them presents an
// address.
bool is_memory(const trace::StaticInstruction& row) {
  return row.klass == trace::InstructionClass::Memory;
}

bool blocks_deferred_barrier(const trace::StaticInstruction& row) {
  if (row.base_opcode == trace::kBaseOpcodeDeferredBarrier) return false;
  if (row.base_opcode == 4) return true;  // B2R.RESULT
  const ExecPipe pipe = pipe_of(row);
  return pipe != ExecPipe::Alu && pipe != ExecPipe::Fma &&
         pipe != ExecPipe::Tensor && pipe != ExecPipe::Uniform &&
         pipe != ExecPipe::UniformMove;
}

// The constant source a fixed-latency row reads, if it has one. spec-01
// section 3.4 puts the bank in index and the byte offset in value.
const trace::Operand* constant_source(const trace::StaticInstruction& row) {
  for (std::uint8_t i = 0; i < row.src_count && i < 6; ++i) {
    if (row.src[i].kind == trace::OperandKind::ConstBank) {
      return &row.src[i];
    }
  }
  return nullptr;
}

}  // namespace

SubCore::Context::Context()
    : parameters(nullptr),
      layout(nullptr),
      icache(nullptr),
      constant_tags(nullptr),
      arbiter(nullptr),
      resolver(nullptr),
      divergence(nullptr),
      spinloop(nullptr),
      cta_barriers(nullptr),
      shared_pipe(nullptr),
      tensor(nullptr),
      stats(nullptr),
      environment(nullptr),
      tokens(nullptr),
      memory_port(nullptr),
      supplied_depth(nullptr),
      supply_generation(nullptr),
      drain_candidate_mask(nullptr),
      sm_id(0),
      fault(nullptr) {}

SubCore::SubCore(std::uint32_t index, const Context& context,
                 std::unique_ptr<RegisterFile> register_file, std::size_t warp_capacity)
    : index_(index),
      context_(context),
      register_file_(std::move(register_file)),
      supply_(*context.parameters, context.icache, context.stats),
      warps_(warp_capacity),
      pipes_(),
      control_(),
      pending_control_(),
      execution_due_(),
      in_flight_count_(0),
      next_inflight_sequence_(0),
      memory_queue_(),
      last_memory_admission_(),
      spinloops_(),
      completion_due_(),
      completion_count_(0),
      next_completion_sequence_(0),
      outstanding_(warp_capacity, 0),
      pending_instructions_(warp_capacity, 0),
      supply_wait_dirty_mask_(0),
      supply_wait_progress_mask_(0),
      supply_waiting_mask_(0),
      last_issued_(kNoWarpSlot),
      constant_miss_warp_(kNoWarpSlot),
      constant_miss_since_(0),
      row_generation_(warp_capacity, 0),
      row_issue_cache_(warp_capacity),
      issue_row_cache_hits_(0),
      issue_row_cache_misses_(0),
      issue_class_(warp_capacity),
      issue_dirty_mask_(0),
      issue_active_mask_(0),
      issue_eligible_mask_(0),
      shared_pipe_user_mask_(0),
      pipe_user_mask_(),
      memory_user_mask_(),
      issue_class_count_(),
      tensor_pipe_blocked_count_(0),
      issue_recheck_mask_(0),
      next_issue_recheck_(0),
      next_issue_recheck_warp_timer_(false),
      issue_cycles_(0),
      issue_slot_reclassifications_(0),
      issue_candidate_materializations_(0),
      issue_class_account_run_length_(0),
      fetch_candidate_materializations_(0),
      decode_candidate_materializations_(0),
      fetch_candidate_mask_(0),
      spinloop_candidate_mask_(0),
      spinloop_waiting_mask_(0),
      decode_ready_mask_(0),
      decode_pending_mask_(0),
      next_decode_ready_(0),
      inflight_records_visited_(0),
      completion_records_visited_(0),
      inflight_max_size_(0),
      completion_max_size_(0) {
  register_file_->configure(*context.parameters);
  memory_queue_.configure(context.parameters->memory_lg_queue_capacity,
                          context.parameters->memory_mio_queue_capacity,
                          context.parameters->address_calculation_period,
                          context.parameters->address_calculation_latency);
  spinloops_.configure(context.parameters, nullptr, context.spinloop, context.environment,
                       context.stats, warp_capacity);
  control_.warp_local = 0;
  control_.issued_at = 0;
  control_.counters_incremented = false;
  control_.occupied = false;
  control_.tensor_timed = false;
  control_.tensor_write_back = 0;
  pending_control_.valid = false;
  pending_control_.warp_local = 0;
  pending_control_.row = nullptr;
  for (RowIssueState& state : row_issue_cache_) {
    state.valid = false;
    state.row_generation = 0;
    state.queue_generation = 0;
    state.pipe_generation = 0;
    state.recheck_at = 0;
    state.early_queue_full = false;
    state.blockers = 0;
    state.sole = SmStats::kIdCount;
    state.tensor_seat_busy = false;
  }
  for (SlotIssueClass& state : issue_class_) {
    state.value = IssueClass::Inactive;
    state.tensor_seat_busy = false;
    state.pipe = ExecPipe::None;
    state.memory_domain = -1;
    state.recheck_at = 0;
    state.recheck_warp_timer = false;
  }
  last_memory_admission_.accepted = true;
  last_memory_admission_.block = MemoryAdmissionBlock::None;
  last_memory_admission_.has_ready_cycle = false;
  last_memory_admission_.ready_cycle = 0;
}

std::size_t SubCore::free_slot() const {
  for (std::size_t local = 0; local < warps_.size(); ++local) {
    if (!warps_[local].active) {
      return local;
    }
  }
  return warps_.size();
}

void SubCore::activate_slot(std::size_t local) {
  WarpSlot& slot = warps_[local];
  const std::uint64_t bit = std::uint64_t{1} << local;
  slot.bind_issue_dirty(&issue_dirty_mask_, bit);
  slot.bind_supply_wait_dirty(&supply_wait_dirty_mask_, bit);
  issue_active_mask_ |= bit;
  issue_dirty_mask_ |= bit;
  supply_wait_dirty_mask_ |= bit;
  supply_wait_progress_mask_ &= ~bit;
  supply_waiting_mask_ &= ~bit;
  pending_instructions_[local] = 0;
  if (context_.drain_candidate_mask != nullptr) {
    *context_.drain_candidate_mask &= ~bit;
  }
  mark_frontend_dirty(local);
}

void SubCore::deactivate_slot(std::size_t local) {
  flush_issue_class_accounting();
  const std::uint64_t bit = std::uint64_t{1} << local;
  issue_active_mask_ &= ~bit;
  issue_dirty_mask_ |= bit;
  fetch_candidate_mask_ &= ~bit;
  spinloop_candidate_mask_ &= ~bit;
  spinloop_waiting_mask_ &= ~bit;
  supply_wait_dirty_mask_ &= ~bit;
  supply_wait_progress_mask_ &= ~bit;
  supply_waiting_mask_ &= ~bit;
  decode_ready_mask_ &= ~bit;
  decode_pending_mask_ &= ~bit;
  pending_instructions_[local] = 0;
  if (context_.drain_candidate_mask != nullptr) {
    *context_.drain_candidate_mask &= ~bit;
  }
}

void SubCore::mark_drain_candidate(std::size_t local) {
  if (context_.drain_candidate_mask != nullptr) {
    *context_.drain_candidate_mask |= std::uint64_t{1} << local;
  }
}

void SubCore::mark_frontend_dirty(std::size_t local) {
  const std::uint64_t bit = std::uint64_t{1} << local;
  const WarpSlot& slot = warps_[local];
  if (slot.active && !slot.stream.empty() &&
      slot.buffer_occupancy() < context_.parameters->ib_entries_per_warp) {
    fetch_candidate_mask_ |= bit;
  } else {
    fetch_candidate_mask_ &= ~bit;
  }
  const bool has_unshaped_front =
      slot.active && !slot.stream.empty() && !slot.stream_front_shaped;
  const bool closes_ended_region =
      slot.active && slot.stream.empty() && slot.exited &&
      spinloops_.warp_has_active_region(local);
  if (spinloops_.has_regions() &&
      (has_unshaped_front || closes_ended_region)) {
    spinloop_candidate_mask_ |= bit;
  } else {
    spinloop_candidate_mask_ &= ~bit;
  }
  warps_[local].mark_supply_wait_dirty();
}

void SubCore::refresh_supply_wait_slot(std::size_t local) const {
  const std::uint64_t bit = std::uint64_t{1} << local;
  const WarpSlot& slot = warps_[local];
  if (!slot.active) {
    supply_wait_progress_mask_ &= ~bit;
    supply_waiting_mask_ &= ~bit;
    return;
  }
  const bool waiting = (spinloop_waiting_mask_ & bit) != 0 || slot.barrier_waiting;
  const bool has_work = !slot.stream.empty() || slot.buffer_occupancy() != 0 ||
                        pending_instructions_[local] != 0;
  if (waiting) {
    supply_waiting_mask_ |= bit;
    supply_wait_progress_mask_ &= ~bit;
  } else {
    supply_waiting_mask_ &= ~bit;
    if (has_work) {
      supply_wait_progress_mask_ |= bit;
    } else {
      supply_wait_progress_mask_ &= ~bit;
    }
  }
}

void SubCore::refresh_supply_wait_masks() const {
  std::uint64_t dirty = supply_wait_dirty_mask_;
  supply_wait_dirty_mask_ = 0;
  while (dirty != 0) {
    refresh_supply_wait_slot(warp_mask::pop_first(dirty));
  }
}

bool SubCore::warp_in_flight(std::size_t local) const {
  return pending_instructions_[local] != 0;
}

bool SubCore::warp_waits_for_release(std::size_t local) const {
  return spinloop_waiting_for_release(local);
}

bool SubCore::busy() const {
  if (control_.occupied || in_flight_count_ != 0) {
    return true;
  }
  if (!memory_queue_.empty() || completion_count_ != 0) {
    return true;
  }
  for (std::size_t local = 0; local < warps_.size(); ++local) {
    const WarpSlot& slot = warps_[local];
    if (outstanding_[local] != 0) {
      return true;
    }
    if (slot.active && (!slot.stream.empty() || slot.buffer_occupancy() != 0)) {
      return true;
    }
  }
  return false;
}

engine::Cycle SubCore::next_local_tick(engine::Cycle now) const {
  // The parent SM still arbitrates shared ports every cycle. Keep contenders
  // runnable, including FP64 users whose pipe can change in a sibling's tick.
  if ((issue_eligible_mask_ | shared_pipe_user_mask_ | fetch_candidate_mask_ |
       decode_ready_mask_ | spinloop_candidate_mask_) != 0 ||
      spinloops_.has_active_regions() || !memory_queue_.empty()) {
    return 0;
  }
  engine::Cycle next = std::numeric_limits<engine::Cycle>::max();
  if (next_issue_recheck_ != 0) next = next_issue_recheck_;
  if (decode_pending_mask_ != 0) next = std::min(next, next_decode_ready_);
  engine::Cycle execution = 0;
  if (next_execution_transition_after(now, &execution)) {
    next = std::min(next, execution);
  }
  return next;
}

void SubCore::tick(engine::Cycle now) {
  last_memory_admission_.accepted = true;
  last_memory_admission_.block = MemoryAdmissionBlock::None;
  last_memory_admission_.has_ready_cycle = false;
  last_memory_admission_.ready_cycle = now;
  // Reverse pipeline order: a row fetched this cycle must not also decode this
  // cycle, and a row issued this cycle must not also pass Control. The memory
  // queue sits between the write-backs and Control, so a row that Control puts
  // in the queue this cycle does not also have its address calculated in it,
  // and the entry a submission frees is visible to the issue below, which is
  // what makes room at issue imply room at Control.
  retire(now);
  memory(now);
  advance_control(now);
  issue(now);
  decode(now);
  spinloop(now);
  fetch(now);

  // Last, and after issue on purpose: the increment Control made this cycle is
  // not visible to this cycle's issue decision.
  apply_control();
  next_tick_ = (control_.occupied || issue_dirty_mask_ != 0) ? 0 : next_local_tick(now);
}

bool SubCore::internal_transition_pending() const {
  // Queried only after tick() has applied pending_control_.
  return control_.occupied || in_flight_count_ != 0 || !memory_queue_.empty() ||
         completion_count_ != 0;
}

bool SubCore::memory_wait_state(engine::Cycle now,
                                MemoryWaitState* state) const {
  *state = MemoryWaitState{};
  if (control_.occupied) {
    return false;
  }
  state->queued = memory_queue_.waiting();
  state->ready = state->queued && memory_queue_.ready(now);
  state->address_stall = state->queued && !state->ready;
  state->has_local_wake =
      memory_queue_.next_transition_after(now, &state->local_wake);
  state->address_local_wake = state->has_local_wake;
  engine::Cycle execution_wake = 0;
  if (next_execution_transition_after(now, &execution_wake)) {
    if (!state->has_local_wake || execution_wake < state->local_wake) {
      state->has_local_wake = true;
      state->local_wake = execution_wake;
      state->address_local_wake = false;
      state->execution_local_wake = true;
    } else if (execution_wake == state->local_wake) {
      state->execution_local_wake = true;
    }
  }
  return true;
}

bool SubCore::next_execution_transition_after(engine::Cycle now,
                                              engine::Cycle* at) const {
  bool found = false;
  engine::Cycle next = 0;
  if (!execution_due_.empty()) {
    next = execution_due_.begin()->first;
    if (next <= now) next = now + 1;
    found = true;
  }
  if (!completion_due_.empty()) {
    engine::Cycle candidate = completion_due_.begin()->first;
    if (candidate <= now) candidate = now + 1;
    if (!found || candidate < next) next = candidate;
    found = true;
  }
  if (found) *at = next;
  return found;
}

bool SubCore::quiescent_profile(engine::Cycle now,
                                QuiescentProfile* profile) const {
  if (control_.occupied || pending_control_.valid || issue_dirty_mask_ != 0 ||
      issue_eligible_mask_ != 0 || decode_ready_mask_ != 0 ||
      fetch_candidate_mask_ != 0 || spinloops_.has_active_regions()) {
    return false;
  }
  *profile = QuiescentProfile{};

  profile->active = issue_active_mask_ == 0 ? 0 : 1;
  profile->buffer_empty =
      issue_class_count_[static_cast<std::uint8_t>(IssueClass::BufferEmpty)];
  profile->cta_barrier =
      issue_class_count_[static_cast<std::uint8_t>(IssueClass::CtaBarrier)];
  profile->stall_counter =
      issue_class_count_[static_cast<std::uint8_t>(IssueClass::StallCounter)];
  profile->yield_rule =
      issue_class_count_[static_cast<std::uint8_t>(IssueClass::YieldRule)];
  profile->wait_mask =
      issue_class_count_[static_cast<std::uint8_t>(IssueClass::WaitMask)];
  profile->async_copy =
      issue_class_count_[static_cast<std::uint8_t>(IssueClass::AsyncCopy)];
  profile->pipe_busy =
      issue_class_count_[static_cast<std::uint8_t>(IssueClass::PipeBusy)];
  profile->memory_queue_full =
      issue_class_count_[static_cast<std::uint8_t>(IssueClass::MemoryQueueFull)];
  profile->tensor_pipe_busy = tensor_pipe_blocked_count_;

  const auto note_wake = [profile](engine::Cycle at, bool issue,
                                   bool decode, bool warp_timer) {
    if (!profile->has_local_wake || at < profile->local_wake) {
      profile->has_local_wake = true;
      profile->local_wake = at;
      profile->issue_local_wake = issue;
      profile->decode_local_wake = decode;
      profile->warp_timer_local_wake = warp_timer;
    } else if (at == profile->local_wake) {
      profile->issue_local_wake = profile->issue_local_wake || issue;
      profile->decode_local_wake = profile->decode_local_wake || decode;
      profile->warp_timer_local_wake =
          profile->warp_timer_local_wake || warp_timer;
    }
  };

  if (next_issue_recheck_ != 0) {
    if (next_issue_recheck_ <= now) return false;
    note_wake(next_issue_recheck_, true, false,
              next_issue_recheck_warp_timer_);
  }
  if (decode_pending_mask_ != 0) {
    if (next_decode_ready_ == 0 || next_decode_ready_ <= now) return false;
    note_wake(next_decode_ready_, false, true, false);
  }
  return true;
}

void SubCore::account_quiescent_wait(
    engine::Cycle cycles, const QuiescentProfile& profile) {
  context_.stats->add(SmStats::kIssueCyclesNoEligibleWarp,
                      cycles * profile.active);
  context_.stats->add(SmStats::kBlockedBufferEmpty,
                      cycles * profile.buffer_empty);
  context_.stats->add(SmStats::kBlockedCtaBarrier,
                      cycles * profile.cta_barrier);
  context_.stats->add(SmStats::kBlockedStallCounter,
                      cycles * profile.stall_counter);
  context_.stats->add(SmStats::kBlockedYieldRule,
                      cycles * profile.yield_rule);
  context_.stats->add(SmStats::kBlockedWaitMask,
                      cycles * profile.wait_mask);
  context_.stats->add(SmStats::kAsyncCopyWaitCycles,
                      cycles * profile.async_copy);
  context_.stats->add(SmStats::kBlockedPipeBusy,
                      cycles * profile.pipe_busy);
  context_.stats->add(SmStats::kBlockedMemoryQueueFull,
                      cycles * profile.memory_queue_full);
  context_.stats->add(SmStats::kTensorPipeBlockedCycles,
                      cycles * profile.tensor_pipe_busy);
}

void SubCore::retire(engine::Cycle now) {
  // spec-04 section 8: when a load and a fixed-latency instruction would write
  // back in the same cycle the load is delayed by one, so the fixed-latency
  // results are taken first and a variable-latency result that collides moves.
  const auto due = take_due(execution_due_, now);
  bool fixed_wrote = false;
  for (std::size_t i = 0; i < due.size(); ++i) {
    inflight_records_visited_ += 1;
    if (due[i].fixed_latency && due[i].write_back <= now) {
      fixed_wrote = true;
      break;
    }
  }

  for (std::size_t i = 0; i < due.size(); ++i) {
    inflight_records_visited_ += 1;
    InFlight entry = due[i];
    WarpSlot& slot = warps_[entry.warp_local];
    if (!entry.sources_read && entry.read_end <= now) {
      context_.resolver->on_sources_read(&slot.dependence, entry.instruction.row->read_barrier);
      mark_issue_row_dirty(entry.warp_local);
      entry.sources_read = true;
    }
    if (!entry.fixed_latency && fixed_wrote && entry.write_back <= now) {
      entry.write_back = now + 1;
    }
    if (entry.sources_read && entry.write_back <= now) {
      context_.resolver->on_write_back(&slot.dependence, entry.instruction.row->write_barrier);
      mark_issue_row_dirty(entry.warp_local);
      if (pending_instructions_[entry.warp_local] != 0) {
        pending_instructions_[entry.warp_local] -= 1;
      }
      slot.mark_supply_wait_dirty();
      mark_drain_candidate(entry.warp_local);
      in_flight_count_ -= 1;
      continue;
    }
    const engine::Cycle transition =
        entry.sources_read ? entry.write_back : entry.read_end;
    execution_due_[transition].push_back(entry);
  }

  // The completions are the other side of the same rule. A variable-latency
  // result whose write-back cycle a fixed-latency result already took moves to
  // the next cycle, and it moves again if that cycle is taken too, which is
  // what one write port does rather than a bound to give up at.
  const auto due_completions = take_due(completion_due_, now);
  for (std::size_t i = 0; i < due_completions.size(); ++i) {
    completion_records_visited_ += 1;
    PendingCompletion pending = due_completions[i];
    if (fixed_wrote) {
      pending.due = now + 1;
      completion_due_[pending.due].push_back(pending);
      continue;
    }
    apply_completion(now, pending.access);
    completion_count_ -= 1;
  }
}

void SubCore::on_completion(engine::Cycle now, const OutstandingAccess& access) {
  PendingCompletion pending;
  // spec-04 section 8: a variable-latency result needs one write-back cycle
  // more than a fixed-latency one. The extra is charged here, where the result
  // arrives, rather than at issue, where the latency is not yet known.
  pending.due = now + context_.parameters->variable_latency_writeback_extra;
  next_tick_ = std::min(next_tick_, pending.due);
  pending.sequence = next_completion_sequence_++;
  pending.access = access;
  completion_due_[pending.due].push_back(pending);
  completion_count_ += 1;
  completion_max_size_ = std::max<std::uint64_t>(completion_max_size_,
                                                 completion_count_);
}

void SubCore::apply_completion(engine::Cycle now, const OutstandingAccess& access) {
  WarpSlot& slot = warps_[access.warp_local];
  context_.resolver->on_write_back(&slot.dependence, access.row->write_barrier);
  if (access.release) {
    // spec-04 section 10.4. The release becomes visible at the cycle its store
    // completed and not at the cycle it issued, which is what makes a waiting
    // warp's exit depend on the simulated memory hierarchy.
    context_.environment->publish_release(now, access.release_allocation, access.release_offset,
                                          access.release_value);
    context_.stats->count(SmStats::kSpinloopReleasesPublished);
    if (!context_.environment->fault().is_ok() &&
        context_.fault->is_ok()) {
      *context_.fault = context_.environment->fault();
    }
  }
  if (access.async_group != kNoAsyncGroup) {
    async_copy_complete(&slot.async_copy, access.async_group);
  }
  mark_issue_row_dirty(access.warp_local);
  if (outstanding_[access.warp_local] != 0) {
    outstanding_[access.warp_local] -= 1;
  }
  if (pending_instructions_[access.warp_local] != 0) {
    pending_instructions_[access.warp_local] -= 1;
  }
  slot.mark_supply_wait_dirty();
  mark_drain_candidate(access.warp_local);
  context_.stats->count(SmStats::kMemoryCompletions);
}

bool SubCore::wants_memory_port(engine::Cycle now) const { return memory_queue_.ready(now); }

void SubCore::memory(engine::Cycle now) {
  // What the address calculation unit has finished with. spec-04 section 9:
  // the sources of a memory instruction are read by the calculation, so its
  // WAR counter falls when the unit lets go of it and its queue entry with it.
  // Releasing either at Control would let a writer of the address register run
  // ahead of the calculation that still has to read it, and would make the
  // section 9 table's fifth-to-sixth stall the unit's period instead of the
  // depth it measures.
  const MemoryQueueEntry* done = memory_queue_.take_released(now);
  while (done != nullptr) {
    context_.resolver->on_sources_read(&warps_[done->warp_local].dependence,
                                       done->instruction.row->read_barrier);
    mark_issue_row_dirty(done->warp_local);
    mark_memory_users_dirty(memory_queue_domain_of(*done->instruction.row));
    done = memory_queue_.take_released(now);
  }

  if (!memory_queue_.waiting()) {
    return;
  }
  if (!memory_queue_.ready(now)) {
    context_.stats->count(SmStats::kAddressCalculationStalls);
    return;
  }
  if (!context_.memory_port->granted(index_)) {
    // Another sub-core has the shared port this cycle. This is contention with
    // the three siblings and is separate from the stall below, which is the
    // memory hierarchy refusing all four.
    context_.stats->count(SmStats::kMemoryQueueStructuralStalls);
    return;
  }
  const MemoryAdmission admission =
      context_.environment->admission(context_.sm_id);
  if (!admission.accepted) {
    // Back pressure is a query and never a rejection to resend, so the request
    // keeps its queue entry and the address calculation does not start.
    context_.stats->count(SmStats::kMemoryEnvironmentStructuralStalls);
    last_memory_admission_ = admission;
    return;
  }

  const MemoryQueueEntry* ready = memory_queue_.begin_calculation(now);
  WarpSlot& slot = warps_[ready->warp_local];
  const trace::StaticInstruction& row = *ready->instruction.row;

  OutstandingAccess outstanding;
  outstanding.sub_core = index_;
  outstanding.warp_local = ready->warp_local;
  outstanding.row = &row;
  outstanding.async_group = ready->async_group;
  outstanding.issued = now;
  outstanding.release = false;
  outstanding.release_allocation = 0;
  outstanding.release_offset = 0;
  outstanding.release_value = 0;
  if (row.spinloop_role == kSpinloopRoleReleaseSite && ready->instruction.lane_count > 0) {
    std::uint64_t value = 0;
    if (spinloops_.take_release_value(ready->warp_local, ready->instruction.static_id, &value)) {
      const trace::LaneAddress& lane =
          slot.lanes[ready->instruction.lane_first - slot.lanes_base];
      outstanding.release = true;
      outstanding.release_allocation = lane.allocation_id;
      outstanding.release_offset = lane.offset;
      outstanding.release_value = value;
    }
  }

  MemoryAccess access;
  access.token = context_.tokens->allocate(outstanding);
  access.sm_id = context_.sm_id;
  access.sub_core = index_;
  access.static_id = ready->instruction.static_id;
  access.space = row.space;
  access.kind = row.access;
  access.width_log2 = row.access_width_log2;
  access.async_group = ready->async_group;
  access.address_register = address_register_of(row);
  access.executing_mask = ready->instruction.active_mask & ready->instruction.predicate_mask;
  // The lane addresses are the warp's own storage and the access borrows them
  // for the duration of the call, which is what the seam states.
  access.lanes = ready->instruction.lane_count == 0
                     ? nullptr
                     : &slot.lanes[ready->instruction.lane_first - slot.lanes_base];
  access.lane_count = ready->instruction.lane_count;

  const support::Status status = context_.environment->submit(access);
  context_.memory_port->consume();
  if (!status.is_ok()) {
    // An accepted access promises exactly one completion; a refused one
    // promises none, so the record is taken back here or the warp waits for a
    // decrement that will never come. The run ends on the fault rather than
    // continuing with a barrier this sub-core released itself.
    OutstandingAccess reclaimed;
    context_.tokens->take(access.token, &reclaimed);
    if (context_.fault->is_ok()) {
      *context_.fault = status;
    }
    return;
  }
  outstanding_[ready->warp_local] += 1;
  context_.stats->count(SmStats::kMemorySubmitted);

  if (ready->instruction.lane_count != 0) {
    const std::size_t consumed =
        static_cast<std::size_t>(ready->instruction.lane_first - slot.lanes_base) +
        ready->instruction.lane_count;
    if (consumed > slot.lanes_consumed) {
      slot.lanes_consumed = consumed;
    }
    const SpinloopWarpState& spinloop = spinloops_.state(ready->warp_local);
    constexpr std::size_t kLaneCompactionChunk = 8192;
    if (slot.lanes_consumed >= kLaneCompactionChunk &&
        spinloop.region == kNoSpinloopRegion && spinloop.body.empty()) {
      slot.lanes.erase(
          slot.lanes.begin(),
          slot.lanes.begin() +
              static_cast<std::vector<trace::LaneAddress>::difference_type>(slot.lanes_consumed));
      slot.lanes_base += static_cast<std::uint32_t>(slot.lanes_consumed);
      slot.lanes_consumed = 0;
    }
  }
}

void SubCore::enter_execution(const Staged& staged, engine::Cycle read_end) {
  const trace::StaticInstruction& row = *staged.instruction.row;
  InFlight entry;
  entry.instruction = staged.instruction;
  entry.warp_local = staged.warp_local;
  entry.read_end = read_end;
  entry.fixed_latency = is_fixed_latency(row);

  // The configured latency is measured from issue, which is what a
  // microbenchmark reports and what the compiler's stall counter encodes; the
  // internal stages are resource occupancy rather than added latency, because
  // the result queue and the bypass of section 8 exist precisely so that a
  // consumer does not wait for the file. A result still cannot appear before
  // its own sources have been read, which is the floor below.
  // No variable-latency extra here. Everything that reaches this stage has a
  // latency the table states -- a memory row leaves through the queue instead
  // -- and charging the extra to a MUFU or a branch would make section 8's
  // write-back rule an addition to every non-arithmetic pipe.
  // A tensor row's write-back is TensorPipe::admit's answer, issue plus the
  // chain latency of spec-06 section 5, and not the pipe table's: that table
  // holds no number for the tensor seat, by construction.
  engine::Cycle write_back = staged.tensor_timed
                                 ? staged.tensor_write_back
                                 : staged.issued_at + context_.parameters->latency_of(row);
  // retire() releases the read barrier before write-back in the same cycle, so
  // equality is the measured fixed-latency bypass. Only a result scheduled
  // before its sources have been read needs to move to the read-release cycle.
  if (write_back < read_end) {
    write_back = read_end;
  }
  entry.write_back = write_back;
  entry.sequence = next_inflight_sequence_++;
  entry.sources_read = false;
  execution_due_[entry.read_end].push_back(entry);
  in_flight_count_ += 1;
  inflight_max_size_ = std::max<std::uint64_t>(inflight_max_size_,
                                               in_flight_count_);
}

void SubCore::apply_control() {
  if (!pending_control_.valid) {
    return;
  }
  context_.resolver->on_control(&warps_[pending_control_.warp_local].dependence,
                                *pending_control_.row);
  mark_issue_row_dirty(pending_control_.warp_local);
  pending_control_.valid = false;
}

void SubCore::advance_control(engine::Cycle now) {
  if (!control_.occupied) {
    return;
  }
  const trace::StaticInstruction& row = *control_.instruction.row;
  WarpSlot& slot = warps_[control_.warp_local];

  if (!control_.counters_incremented) {
    // Recorded now and applied at the end of the cycle. It happens on arrival
    // even when Allocate goes on to stall, because the hardware has updated the
    // counter by then and deferring it would let a consumer issue against a
    // counter its producer had already passed.
    pending_control_.valid = true;
    pending_control_.warp_local = control_.warp_local;
    pending_control_.row = &row;
    control_.counters_incremented = true;
  }

  if (is_memory(row)) {
    // spec-04 section 9: a variable-latency instruction skips Allocate, takes
    // no execution pipe and no register file port reservation, and enters the
    // sub-core memory queue. Issue has already refused this row while the queue
    // was full, so there is room.
    MemoryQueueEntry request;
    request.instruction = control_.instruction;
    request.warp_local = control_.warp_local;
    request.async_group = kNoAsyncGroup;
    if (row.access == trace::AccessKind::AsyncCopy) {
      request.async_group = async_copy_open(&slot.async_copy);
      mark_issue_row_dirty(control_.warp_local);
      context_.stats->count(SmStats::kAsyncGroupsOpened);
    }
    memory_queue_.push(request);
    mark_memory_users_dirty(memory_queue_domain_of(row));
    control_.occupied = false;
    return;
  }

  if (row.async_group_op == 1) {
    // LDGDEPBAR. The group it closes is the one the LDGSTS rows ahead of it
    // joined, and it is closed here rather than at issue so that it follows
    // those rows in the order Control sees them.
    if (async_copy_close(&slot.async_copy)) {
      mark_issue_row_dirty(control_.warp_local);
      context_.stats->count(SmStats::kAsyncGroupsClosed);
    } else {
      context_.stats->count(SmStats::kAsyncGroupOverflow);
    }
  }

  if (!is_fixed_latency(row)) {
    // A branch, a barrier or a transcendental. Its latency is in the table and
    // it reads its operands, but Allocate reserves ports only for the fixed
    // latency pipes, so the read here is unreserved.
    enter_execution(control_, now + context_.parameters->operand_read_cycles);
    control_.occupied = false;
    return;
  }

  OperandRead reads[kMaxOperandReads];
  const std::size_t count = collect_operand_reads(row, reads, kMaxOperandReads);
  if (!register_file_->can_reserve(now, slot.identifier, reads, count)) {
    // Allocate admits the row only when all of its reads fit in the fixed
    // window. It stays here otherwise, stalling the pipeline upward.
    context_.stats->count(SmStats::kAllocateStallCycles);
    return;
  }

  register_file_->reserve(now, slot.identifier, reads, count, context_.stats);
  enter_execution(control_, now + context_.parameters->operand_read_cycles);
  control_.occupied = false;
}

bool SubCore::admit_tensor(engine::Cycle now, const WarpInstruction& instruction, WarpSlot* slot,
                           PipeOccupancy* pipe, engine::Cycle* write_back) {
  const trace::StaticInstruction& row = *instruction.row;
  TensorOpcode opcode = TensorOpcode::HmmaM16N8K16Fp32;
  if (context_.tensor == nullptr ||
      context_.tensor->classify(row, &opcode) != TensorDecodeResult::Mma) {
    // A row on this seat that the measured taxonomy has no interval for, or one
    // this part does not implement. It takes the seat for no cycles and gets no
    // latency of its own: a default would be a throughput claim about an
    // instruction nobody timed, and spec-06 section 5 refuses to make one. The
    // counter is what says a run contains such rows.
    context_.stats->count(SmStats::kTensorRowsUnsupported);
    return false;
  }

  const engine::Cycle interval = context_.tensor->interval(opcode);
  if (pipe != nullptr) {
    // engine::Cycle is 64-bit and PipeOccupancy::take is 32. The narrowing is
    // explicit because -Wconversion requires it and because the bound is worth
    // stating: every interval spec-06 section 5's rule produces is
    // max(floor, 4 * 2MNK / rate) with a floor of 4, and the largest across
    // both shipped parts is 32. A value that did not fit would mean a rate of
    // zero, which TensorPipeParams::build refuses at load naming the key.
    pipe->take(now, static_cast<std::uint32_t>(interval));
  }
  context_.stats->count(SmStats::kTensorMmaIssued);
  context_.stats->add(SmStats::kTensorPipeOccupancyCycles, interval);

  *write_back = context_.tensor->admit(now, opcode, row, instruction.active_mask,
                                       slot->previous_mma);
  slot->previous_mma = &row;
  return true;
}

bool SubCore::pipe_accepts(engine::Cycle now, const trace::StaticInstruction& row) const {
  const ExecPipe pipe = pipe_of(row);
  if (pipe == ExecPipe::None) {
    return true;
  }
  if (is_shared_pipe(pipe)) {
    return context_.shared_pipe == nullptr || context_.shared_pipe->accepts(now);
  }
  return pipes_[static_cast<std::uint8_t>(pipe)].accepts(now);
}

PipeOccupancy* SubCore::pipe_for(const trace::StaticInstruction& row) {
  const ExecPipe pipe = pipe_of(row);
  if (pipe == ExecPipe::None) {
    return nullptr;
  }
  if (is_shared_pipe(pipe)) {
    return context_.shared_pipe;
  }
  return &pipes_[static_cast<std::uint8_t>(pipe)];
}

bool SubCore::async_copy_allows(const WarpSlot& slot, const trace::StaticInstruction& row) {
  if (!names_counter(row.depbar_barrier)) {
    return true;
  }
  return async_copy_closed_groups(slot.async_copy) <= row.depbar_threshold;
}

void SubCore::mark_issue_row_dirty(std::size_t local) {
  row_generation_[local] += 1;
  row_issue_cache_[local].valid = false;
  issue_dirty_mask_ |= std::uint64_t{1} << local;
}

const SubCore::RowIssueState& SubCore::row_issue_state(
    engine::Cycle now, std::size_t local) {
  WarpSlot& slot = warps_[local];
  const trace::StaticInstruction& row = *slot.buffer.front().row;
  PipeOccupancy* pipe = pipe_for(row);
  const std::uint64_t pipe_generation = pipe == nullptr ? 0 : pipe->generation();
  const std::uint64_t queue_generation = memory_queue_.generation();
  RowIssueState& cached = row_issue_cache_[local];
  if (cached.valid && cached.row_generation == row_generation_[local] &&
      cached.queue_generation == queue_generation &&
      cached.pipe_generation == pipe_generation &&
      (cached.recheck_at == 0 || now < cached.recheck_at)) {
    issue_row_cache_hits_ += 1;
    return cached;
  }
  issue_row_cache_misses_ += 1;

  cached.valid = true;
  cached.row_generation = row_generation_[local];
  cached.queue_generation = queue_generation;
  cached.pipe_generation = pipe_generation;
  cached.recheck_at = 0;
  cached.early_queue_full = false;
  cached.blockers = 0;
  cached.sole = SmStats::kIdCount;
  cached.tensor_seat_busy = false;

  // Preserve the existing fast-path attribution: this shape reports queue
  // pressure directly even if a warp timer is also active.
  if (is_memory(row) && !memory_queue_.accepts(row) && row.wait_mask == 0 &&
      !names_counter(row.depbar_barrier)) {
    cached.early_queue_full = true;
    return cached;
  }
  if (!context_.resolver->can_issue(slot.dependence, row)) {
    cached.sole = SmStats::kBlockedWaitMask;
    cached.blockers += 1;
  }
  if (!async_copy_allows(slot, row)) {
    cached.sole = SmStats::kAsyncCopyWaitCycles;
    cached.blockers += 1;
  }
  if (pipe != nullptr && !pipe->accepts(now)) {
    cached.sole = SmStats::kBlockedPipeBusy;
    cached.blockers += 1;
    cached.tensor_seat_busy = pipe_of(row) == ExecPipe::Tensor;
    cached.recheck_at = pipe->next_free_cycle();
  }
  if (is_memory(row) && !memory_queue_.accepts(row)) {
    cached.sole = SmStats::kBlockedMemoryQueueFull;
    cached.blockers += 1;
  }
  return cached;
}

void SubCore::remove_issue_class(std::size_t local) {
  const std::uint64_t bit = std::uint64_t{1} << local;
  const SlotIssueClass& state = issue_class_[local];
  issue_eligible_mask_ &= ~bit;
  issue_recheck_mask_ &= ~bit;
  if (state.value != IssueClass::Inactive) {
    issue_class_count_[static_cast<std::uint8_t>(state.value)] -= 1;
  }
  if (state.tensor_seat_busy) tensor_pipe_blocked_count_ -= 1;
  if (state.pipe != ExecPipe::None) {
    if (is_shared_pipe(state.pipe)) {
      shared_pipe_user_mask_ &= ~bit;
    } else {
      pipe_user_mask_[static_cast<std::uint8_t>(state.pipe)] &= ~bit;
    }
  }
  if (state.memory_domain >= 0) {
    memory_user_mask_[static_cast<std::uint8_t>(state.memory_domain)] &= ~bit;
  }
}

void SubCore::add_issue_class(std::size_t local,
                              const SlotIssueClass& state) {
  const std::uint64_t bit = std::uint64_t{1} << local;
  issue_class_[local] = state;
  if (state.recheck_at != 0) issue_recheck_mask_ |= bit;
  if (state.value == IssueClass::Inactive) return;
  issue_class_count_[static_cast<std::uint8_t>(state.value)] += 1;
  if (state.value == IssueClass::Eligible) issue_eligible_mask_ |= bit;
  if (state.tensor_seat_busy) tensor_pipe_blocked_count_ += 1;
  if (state.pipe != ExecPipe::None) {
    if (is_shared_pipe(state.pipe)) {
      shared_pipe_user_mask_ |= bit;
    } else {
      pipe_user_mask_[static_cast<std::uint8_t>(state.pipe)] |= bit;
    }
  }
  if (state.memory_domain >= 0) {
    memory_user_mask_[static_cast<std::uint8_t>(state.memory_domain)] |= bit;
  }
}

void SubCore::classify_issue_slot(engine::Cycle now, std::size_t local) {
  issue_slot_reclassifications_ += 1;
  remove_issue_class(local);
  WarpSlot& slot = warps_[local];
  SlotIssueClass state = {};
  state.value = IssueClass::Inactive;
  state.pipe = ExecPipe::None;
  state.memory_domain = -1;
  state.recheck_at = 0;
  state.recheck_warp_timer = false;
  const auto note_recheck = [&state](engine::Cycle at,
                                     bool warp_timer) {
    if (state.recheck_at == 0 || at < state.recheck_at) {
      state.recheck_at = at;
      state.recheck_warp_timer = warp_timer;
    } else if (at == state.recheck_at) {
      state.recheck_warp_timer =
          state.recheck_warp_timer || warp_timer;
    }
  };
  if (!slot.active) {
    add_issue_class(local, state);
    return;
  }

  std::uint32_t blockers = 0;
  IssueClass sole = IssueClass::Multiple;
  if (slot.buffer.empty()) {
    sole = IssueClass::BufferEmpty;
    blockers += 1;
  }
  if (slot.barrier_waiting || now < slot.barrier_release_at) {
    sole = IssueClass::CtaBarrier;
    blockers += 1;
    if (!slot.barrier_waiting && slot.barrier_release_at > now) {
      note_recheck(slot.barrier_release_at, true);
    }
  }
  if (now < slot.stall_zero_at) {
    sole = IssueClass::StallCounter;
    blockers += 1;
    note_recheck(slot.stall_zero_at, true);
  }
  if (now < slot.yield_release_at) {
    sole = IssueClass::YieldRule;
    blockers += 1;
    note_recheck(slot.yield_release_at, true);
  }

  if (!slot.buffer.empty()) {
    const trace::StaticInstruction& row = *slot.buffer.front().row;
    state.pipe = pipe_of(row);
    if (slot.deferred_barrier_pending && blocks_deferred_barrier(row)) {
      if (slot.barrier_release_at == 0) {
        sole = IssueClass::CtaBarrier;
        blockers += 1;
      } else if (now >= slot.barrier_release_at) {
        slot.deferred_barrier_pending = false;
      }
    }
    if (is_memory(row)) {
      state.memory_domain = static_cast<std::int8_t>(
          memory_queue_domain_of(row));
    }
    const RowIssueState& row_state = row_issue_state(now, local);
    if (row_state.early_queue_full) {
      state.value = IssueClass::MemoryQueueFull;
      add_issue_class(local, state);
      return;
    }
    blockers += row_state.blockers;
    state.tensor_seat_busy = row_state.tensor_seat_busy;
    if (row_state.recheck_at != 0) {
      note_recheck(row_state.recheck_at, false);
    }
    if (row_state.blockers != 0) {
      switch (row_state.sole) {
        case SmStats::kBlockedWaitMask: sole = IssueClass::WaitMask; break;
        case SmStats::kAsyncCopyWaitCycles: sole = IssueClass::AsyncCopy; break;
        case SmStats::kBlockedPipeBusy: sole = IssueClass::PipeBusy; break;
        case SmStats::kBlockedMemoryQueueFull:
          sole = IssueClass::MemoryQueueFull;
          break;
        default: sole = IssueClass::Multiple; break;
      }
    }
  }

  state.value = blockers == 0 ? IssueClass::Eligible
                              : blockers == 1 ? sole : IssueClass::Multiple;
  if (state.value != IssueClass::PipeBusy) state.tensor_seat_busy = false;
  add_issue_class(local, state);
}

void SubCore::release_issue_rechecks(engine::Cycle now) {
  if (next_issue_recheck_ == 0 || now < next_issue_recheck_) return;
  std::uint64_t pending = issue_recheck_mask_;
  while (pending != 0) {
    const std::size_t local = warp_mask::pop_first(pending);
    if (issue_class_[local].recheck_at <= now) {
      issue_dirty_mask_ |= std::uint64_t{1} << local;
    }
  }
}

void SubCore::recompute_issue_recheck() {
  next_issue_recheck_ = 0;
  next_issue_recheck_warp_timer_ = false;
  std::uint64_t pending = issue_recheck_mask_;
  while (pending != 0) {
    const SlotIssueClass& state = issue_class_[warp_mask::pop_first(pending)];
    if (next_issue_recheck_ == 0 || state.recheck_at < next_issue_recheck_) {
      next_issue_recheck_ = state.recheck_at;
      next_issue_recheck_warp_timer_ = state.recheck_warp_timer;
    } else if (state.recheck_at == next_issue_recheck_) {
      next_issue_recheck_warp_timer_ =
          next_issue_recheck_warp_timer_ || state.recheck_warp_timer;
    }
  }
}

void SubCore::mark_pipe_users_dirty(ExecPipe pipe) {
  if (pipe == ExecPipe::None) return;
  issue_dirty_mask_ |= is_shared_pipe(pipe)
                           ? shared_pipe_user_mask_
                           : pipe_user_mask_[static_cast<std::uint8_t>(pipe)];
}

void SubCore::mark_memory_users_dirty(MemoryQueueDomain domain) {
  issue_dirty_mask_ |= memory_user_mask_[static_cast<std::uint8_t>(domain)];
}

void SubCore::flush_issue_class_accounting() {
  if (issue_class_account_run_length_ == 0) return;
  struct Account {
    IssueClass issue_class;
    SmStats::Id stat;
  };
  const Account accounts[] = {
      {IssueClass::BufferEmpty, SmStats::kBlockedBufferEmpty},
      {IssueClass::CtaBarrier, SmStats::kBlockedCtaBarrier},
      {IssueClass::StallCounter, SmStats::kBlockedStallCounter},
      {IssueClass::YieldRule, SmStats::kBlockedYieldRule},
      {IssueClass::WaitMask, SmStats::kBlockedWaitMask},
      {IssueClass::AsyncCopy, SmStats::kAsyncCopyWaitCycles},
      {IssueClass::PipeBusy, SmStats::kBlockedPipeBusy},
      {IssueClass::MemoryQueueFull, SmStats::kBlockedMemoryQueueFull},
  };
  for (const Account& account : accounts) {
    const std::uint32_t count =
        issue_class_count_[static_cast<std::uint8_t>(account.issue_class)];
    if (count != 0) {
      context_.stats->add(account.stat,
                          issue_class_account_run_length_ * count);
    }
  }
  if (tensor_pipe_blocked_count_ != 0) {
    context_.stats->add(SmStats::kTensorPipeBlockedCycles,
                        issue_class_account_run_length_ *
                            tensor_pipe_blocked_count_);
  }
  issue_class_account_run_length_ = 0;
}

void SubCore::issue(engine::Cycle now) {
  if (control_.occupied) {
    // Control still holds the previous row because Allocate could not reserve.
    // The bubble is already counted at the stage that caused it.
    flush_issue_class_accounting();
    return;
  }

  issue_cycles_ += 1;
  issue_dirty_mask_ |= shared_pipe_user_mask_;
  release_issue_rechecks(now);
  std::uint64_t dirty = issue_dirty_mask_;
  issue_dirty_mask_ = 0;
  if (dirty != 0) {
    flush_issue_class_accounting();
    while (dirty != 0) {
      classify_issue_slot(now, warp_mask::pop_first(dirty));
    }
    recompute_issue_recheck();
  }
  issue_class_account_run_length_ += 1;

  std::uint64_t candidates = issue_eligible_mask_;
  while (candidates != 0) {
    const std::size_t local =
        context_.arbiter->select_slot(candidates, last_issued_);
    WarpSlot& slot = warps_[local];
    const WarpInstruction& instruction = slot.buffer.front();
    const trace::StaticInstruction& row = *instruction.row;

    // The sixth condition. It is a cache access, so it is made for the warp the
    // policy chose rather than for every warp every cycle.
    const trace::Operand* constant = reads_fixed_latency_constant(row) ? constant_source(row)
                                                                       : nullptr;
    if (constant != nullptr &&
        !context_.constant_tags->fixed_latency_tag_hit(
            now, index_, constant->index, static_cast<std::uint64_t>(constant->value))) {
      if (constant_miss_warp_ != local) {
        constant_miss_warp_ = local;
        constant_miss_since_ = now;
      }
      if (now - constant_miss_since_ < context_.parameters->constant_miss_abandon_cycles) {
        // The scheduler waits on the access rather than switching, which is
        // what makes the four-cycle window observable at all.
        context_.stats->count(SmStats::kBlockedConstantMiss);
        return;
      }
      context_.stats->count(SmStats::kConstantMissAbandoned);
      candidates &= ~(std::uint64_t{1} << local);
      continue;
    }
    if (constant_miss_warp_ == local) {
      constant_miss_warp_ = kNoWarpSlot;
    }

    PipeOccupancy* pipe = pipe_for(row);
    bool tensor_timed = false;
    engine::Cycle tensor_write_back = 0;
    if (pipe_of(row) == ExecPipe::Tensor) {
      tensor_timed = admit_tensor(now, instruction, &slot, pipe, &tensor_write_back);
      if (tensor_timed) mark_pipe_users_dirty(ExecPipe::Tensor);
    } else if (pipe != nullptr) {
      const ExecPipe selected_pipe = pipe_of(row);
      pipe->take(now, context_.parameters->interval_of(selected_pipe));
      mark_pipe_users_dirty(selected_pipe);
    }

    if (row.base_opcode == trace::kBaseOpcodeCctlIvall &&
        (instruction.active_mask & instruction.predicate_mask) != 0) {
      // This form carries no completion barrier. Its cache effect begins at
      // issue; the captured stall still delays this warp's following row.
      context_.environment->invalidate_l1(now, context_.sm_id);
    }

    // spec-04 section 7. Divergence is an observation the trace carries and not
    // a prediction: what this layer decides is what it costs, which on a
    // warp-wide unit is nothing in the pipeline and everything in the addresses
    // presented to the memory hierarchy. The mechanism is therefore the count
    // and not a mask the pipeline consults.
    const std::uint32_t lanes = lane_count_of(context_.divergence->active_lanes(instruction));
    context_.stats->add(SmStats::kActiveLanes, lanes);
    if (lanes < kLanesPerWarp) {
      context_.stats->count(SmStats::kDivergentInstructions);
    }

    // The control bit and the instruction are two ways of asking for the same
    // pass-over, and they are counted apart because a run that summed them
    // would report a yield rate that is neither. The register file cache is
    // invalidated once whichever asked: it is invalidated when the warp gives
    // up the sub-core, and both of these are that.
    if (row_yields(row)) {
      context_.stats->count(SmStats::kYieldBitSet);
    }
    if (row_is_yield_instruction(row)) {
      context_.stats->count(SmStats::kYieldInstructions);
    }
    if (row_yields(row) || row_is_yield_instruction(row)) {
      register_file_->note_yield();
    }
    if (row.yield_encoded != 0 && row.stall_count == 0) {
      context_.stats->count(SmStats::kAnomalousStallZeroWithYieldBit);
    }
    if (row.yield_encoded != 0 && row.stall_count >= 12) {
      context_.stats->count(SmStats::kAnomalousStallHighWithYieldBit);
    }

    control_.instruction = instruction;
    control_.warp_local = local;
    control_.issued_at = now;
    control_.counters_incremented = false;
    control_.occupied = true;
    control_.tensor_timed = tensor_timed;
    control_.tensor_write_back = tensor_write_back;
    pending_instructions_[local] += 1;

    slot.note_issue(now, row);
    if (is_taken_immediate_branch(row, instruction)) {
      const engine::Cycle redirect_ready =
          now + context_.parameters->taken_immediate_branch_issue_floor;
      if (slot.stall_zero_at < redirect_ready) {
        slot.stall_zero_at = redirect_ready;
      }
    }
    if ((row.base_opcode == trace::kBaseOpcodeBarSync ||
         row.base_opcode == trace::kBaseOpcodeDeferredBarrier) &&
        context_.cta_barriers != nullptr) {
      std::uint8_t barrier_id = 0;
      for (std::uint8_t source = 0; source < row.src_count; ++source) {
        if (row.src[source].kind == trace::OperandKind::BarrierIndex) {
          barrier_id = row.src[source].index;
          break;
        }
        if (row.src[source].kind == trace::OperandKind::Immediate) {
          barrier_id = static_cast<std::uint8_t>(row.src[source].value & 0xFF);
          break;
        }
      }
      const bool arrived = row.base_opcode == trace::kBaseOpcodeDeferredBarrier
                               ? context_.cta_barriers->arrive_deferred(
                                     now, &slot, barrier_id)
                               : context_.cta_barriers->arrive(now, &slot,
                                                              barrier_id);
      if (!arrived &&
          context_.fault->is_ok()) {
        *context_.fault = support::Status::error(
            support::diagnostic_id::kFidelityUnavailable,
            "CTA barrier reached on a replay path that did not register the CTA");
      }
    }
    slot.buffer.pop_front();
    mark_drain_candidate(local);
    mark_issue_row_dirty(local);
    mark_frontend_dirty(local);
    *context_.supplied_depth -= 1;
    if (!slot.exited && !slot.barrier_waiting && slot.stream.empty() &&
        slot.buffer_occupancy() == 0) {
      *context_.supply_generation += 1;
    }
    last_issued_ = local;
    context_.stats->count_issue(index_, row);
    return;
  }

  if (issue_active_mask_ != 0) {
    context_.stats->count(SmStats::kIssueCyclesNoEligibleWarp);
  }
}

std::size_t SubCore::choose_mask_slot(std::uint64_t mask) const {
  if (mask == 0) return warps_.size();
  if (last_issued_ < warps_.size() &&
      (mask & (std::uint64_t{1} << last_issued_)) != 0) {
    return last_issued_;
  }
  return warp_mask::last(mask);
}

void SubCore::refresh_decode_ready(engine::Cycle now) {
  if (next_decode_ready_ == 0 || now < next_decode_ready_) return;
  next_decode_ready_ = 0;
  std::uint64_t pending = decode_pending_mask_;
  while (pending != 0) {
    const std::size_t local = warp_mask::pop_first(pending);
    const std::uint64_t bit = std::uint64_t{1} << local;
    const WarpSlot& slot = warps_[local];
    if (!slot.active || slot.fetched.empty()) {
      decode_pending_mask_ &= ~bit;
      continue;
    }
    const engine::Cycle ready = slot.fetched.front().ready;
    if (ready <= now) {
      decode_pending_mask_ &= ~bit;
      decode_ready_mask_ |= bit;
    } else if (next_decode_ready_ == 0 || ready < next_decode_ready_) {
      next_decode_ready_ = ready;
    }
  }
}

void SubCore::decode(engine::Cycle now) {
  // One per cycle, and spec-04 states no order for it. The order is the one the
  // other two front-end stages use, so a warp the scheduler is about to prefer
  // is also the one whose line is turned into a decoded row first.
  refresh_decode_ready(now);
  const std::size_t chosen = choose_mask_slot(decode_ready_mask_);
  if (chosen == warps_.size()) {
    return;
  }
  decode_candidate_materializations_ += 1;
  WarpSlot& slot = warps_[chosen];
  slot.buffer.push_back(slot.fetched.front().instruction);
  mark_issue_row_dirty(chosen);
  slot.fetched.pop_front();
  slot.mark_supply_wait_dirty();
  const std::uint64_t bit = std::uint64_t{1} << chosen;
  decode_ready_mask_ &= ~bit;
  if (!slot.fetched.empty()) {
    if (slot.fetched.front().ready <= now) {
      decode_ready_mask_ |= bit;
    } else {
      decode_pending_mask_ |= bit;
      if (next_decode_ready_ == 0 ||
          slot.fetched.front().ready < next_decode_ready_) {
        next_decode_ready_ = slot.fetched.front().ready;
      }
    }
  }
  context_.stats->count(SmStats::kDecodedInstructions);
}

void SubCore::set_static_tables(const trace::StaticTables* tables) {
  spinloops_.set_static_tables(tables);
  spinloop_candidate_mask_ = 0;
  spinloop_waiting_mask_ = 0;
  for (std::size_t local = 0; local < warps_.size(); ++local) {
    mark_frontend_dirty(local);
  }
}

void SubCore::reset_spinloop(std::size_t local) {
  spinloops_.reset(local);
  spinloop_waiting_mask_ &= ~(std::uint64_t{1} << local);
  warps_[local].mark_supply_wait_dirty();
}

void SubCore::supply_spinloop_operand(std::size_t local, const SpinloopOperandValue& value) {
  spinloops_.supply_operand(local, value);
}

void SubCore::spinloop(engine::Cycle now) {
  if (!spinloops_.has_regions()) {
    return;
  }
  // Every active warp and not only the one fetch will choose: a decision the
  // policy took applies to the warp's stream whether or not that warp wins the
  // fetch slot this cycle, and a drained region must not wait for one.
  std::uint64_t candidates = spinloop_candidate_mask_;
  while (candidates != 0) {
    const std::size_t local = warp_mask::pop_first(candidates);
    WarpSlot& slot = warps_[local];
    if (!slot.active) continue;

    const std::ptrdiff_t change =
        spinloops_.shape(now, &slot, local, context_.fault);
    const std::uint64_t bit = std::uint64_t{1} << local;
    if (spinloops_.waiting_for_release(local)) {
      spinloop_waiting_mask_ |= bit;
    } else {
      spinloop_waiting_mask_ &= ~bit;
    }
    // Keep subtraction explicit instead of relying on unsigned wrap when a
    // signed negative delta is converted to size_t.
    if (change < 0) {
      *context_.supplied_depth -= static_cast<std::size_t>(-change);
    } else {
      *context_.supplied_depth += static_cast<std::size_t>(change);
    }
    mark_frontend_dirty(local);
    mark_drain_candidate(local);
  }
}

void SubCore::fetch(engine::Cycle now) {
  const std::size_t chosen = choose_mask_slot(fetch_candidate_mask_);
  if (chosen == warps_.size()) {
    return;
  }
  fetch_candidate_materializations_ += 1;
  WarpSlot& slot = warps_[chosen];
  const std::uint64_t line =
      context_.layout->line_of(*slot.stream.front().row, context_.parameters->icache_line_bytes);
  FetchedInstruction fetched;
  fetched.instruction = slot.stream.front();
  fetched.ready = supply_.request(now, line);
  const bool fetched_was_empty = slot.fetched.empty();
  slot.fetched.push_back(fetched);
  slot.stream.pop_front();
  mark_drain_candidate(chosen);
  slot.stream_front_shaped = false;
  if (fetched_was_empty) {
    const std::uint64_t bit = std::uint64_t{1} << chosen;
    if (fetched.ready <= now) {
      decode_ready_mask_ |= bit;
    } else {
      decode_pending_mask_ |= bit;
      if (next_decode_ready_ == 0 || fetched.ready < next_decode_ready_) {
        next_decode_ready_ = fetched.ready;
      }
    }
  }
  mark_frontend_dirty(chosen);
}

}  // namespace model
}  // namespace nvarchsim
