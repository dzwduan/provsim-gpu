#ifndef NVARCHSIM_MODEL_SM_SUB_CORE_H
#define NVARCHSIM_MODEL_SM_SUB_CORE_H

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <vector>

#include "engine/engine_seam.h"
#include "model/model_seam.h"
#include "model/sm_arbiter.h"
#include "model/sm_cta_barrier.h"
#include "model/sm_dependence.h"
#include "model/sm_divergence.h"
#include "model/sm_instruction_supply.h"
#include "model/sm_memory_queue.h"
#include "model/sm_parameters.h"
#include "model/sm_pipes.h"
#include "model/sm_register_file.h"
#include "model/sm_spinloop.h"
#include "model/sm_stats.h"
#include "model/sm_warp_slot.h"
#include "model/tensor_pipe.h"
#include "support/status.h"

// One sub-core: fetch, decode, the instruction buffer, CGGTY issue, Control,
// Allocate, the register file read and write-back. spec-04 sections 2 to 8.
//
// An SM is four of these plus a shared tail, and not one four-wide scheduler.
// The aggregate issue rate is the same either way and the contention is not:
// two warps in one sub-core compete for a fetch slot, an issue slot, a register
// file bank and a pipe, and two warps in different sub-cores compete for none
// of them.

namespace nvarchsim {
namespace model {

class SubCore {
 public:
  struct QuiescentProfile {
    std::uint32_t active;
    std::uint32_t buffer_empty;
    std::uint32_t cta_barrier;
    std::uint32_t stall_counter;
    std::uint32_t yield_rule;
    std::uint32_t wait_mask;
    std::uint32_t async_copy;
    std::uint32_t pipe_busy;
    std::uint32_t memory_queue_full;
    std::uint32_t tensor_pipe_busy;
    bool has_local_wake;
    engine::Cycle local_wake;
    bool issue_local_wake;
    bool decode_local_wake;
    bool warp_timer_local_wake;
  };

  struct MemoryWaitState {
    bool queued;
    bool ready;
    bool address_stall;
    bool has_local_wake;
    engine::Cycle local_wake;
    bool address_local_wake;
    bool execution_local_wake;
  };

  // Everything the sub-core reads and does not own. The register file is the
  // one selectable mechanism it does own, because there is one per sub-core.
  struct Context {
    Context();

    const SmParameters* parameters;
    const FunctionLayout* layout;
    SharedInstructionCache* icache;
    ConstantTagLookup* constant_tags;
    const WarpArbiter* arbiter;
    DependenceResolver* resolver;
    const DivergenceAccounting* divergence;
    SpinloopPolicy* spinloop;
    CtaBarrierUnit* cta_barriers;
    PipeOccupancy* shared_pipe;  // the double-precision unit, one per SM

    // The matrix unit, one per SM. It is the sub-core's only source of a tensor
    // row's interval and its write-back cycle: spec-06 section 5 derives both
    // per opcode from the rate table, and SmParameters carries neither for that
    // seat. A sub-core configured without one issues no tensor row.
    TensorPipe* tensor;

    SmStats* stats;

    // The memory path. The token table and the port arbiter are per SM and not
    // per sub-core: the token layout of model_seam.h has one counter per SM,
    // and spec-04 section 9's shared structures take one request every two
    // cycles from any of the four.
    SmEnvironment* environment;
    MemoryTokenTable* tokens;
    MemoryPortArbiter* memory_port;
    std::size_t* supplied_depth;
    std::uint64_t* supply_generation;
    std::uint64_t* drain_candidate_mask;
    std::uint32_t sm_id;

    // Where a failure that a cycle cannot return goes. tick() has no return
    // value and a submitted access that the environment calls malformed is a
    // defect in the trace or in this model rather than a statistic, so the
    // first one is recorded here and the driver ends the run on it. Only the
    // first is kept: the ones after it are consequences.
    support::Status* fault;
  };

  SubCore(std::uint32_t index, const Context& context, std::unique_ptr<RegisterFile> register_file,
          std::size_t warp_capacity);

  std::uint32_t index() const { return index_; }
  std::size_t warp_capacity() const { return warps_.size(); }
  WarpSlot& warp(std::size_t local) { return warps_[local]; }
  const WarpSlot& warp(std::size_t local) const { return warps_[local]; }

  // The first slot no warp occupies, or warp_capacity() when the sub-core is
  // full. The caller sets the slot up and marks it active.
  std::size_t free_slot() const;
  void activate_slot(std::size_t local);
  void deactivate_slot(std::size_t local);
  void mark_frontend_dirty(std::size_t local);
  void mark_drain_candidate(std::size_t local);

  // The supply-budget query normally needs only these masks. Refreshing the
  // few slots whose state changed preserves the exact warp-level predicate
  // without scanning every resident slot on every query.
  void refresh_supply_wait_masks() const;
  std::uint64_t supply_wait_progress_mask() const {
    return supply_wait_progress_mask_;
  }
  std::uint64_t supply_waiting_mask() const { return supply_waiting_mask_; }

  // True while a row this slot issued has not written back. A slot whose stream
  // has ended is not free until this is false: freeing it earlier would let a
  // new warp inherit the old one's dependence counters mid-decrement.
  bool warp_in_flight(std::size_t local) const;

  // Whether this warp is inside a spinloop region past its traced count, which
  // is SpinloopTracker::waiting_for_release. It is asked from outside the
  // sub-core by the supply budget, and the mechanism it reads is per sub-core,
  // so the question passes through here rather than exposing the tracker.
  bool warp_waits_for_release(std::size_t local) const;
  bool spinloop_waiting_for_release(std::size_t local) const {
    return (spinloop_waiting_mask_ & (std::uint64_t{1} << local)) != 0;
  }

  // Whether an address calculation could start this cycle. The SM asks all
  // four before any of them ticks, because the port the calculation presents to
  // is shared and the winner cannot be decided from one sub-core's view.
  bool wants_memory_port(engine::Cycle now) const;

  // Test at this sub-core's turn: a sibling may have just released a CTA
  // barrier. New trace supply can also make the front end runnable early.
  // Whole-SM sleep has its own accounting. Only charge ticks the SM delivered.
  bool skip_idle_tick(engine::Cycle now) {
    if (now >= next_tick_ ||
        (issue_dirty_mask_ | fetch_candidate_mask_ | spinloop_candidate_mask_) != 0) {
      return false;
    }
    // A queued request prevents sleep, so admission remains idle.
    last_memory_admission_.ready_cycle = now;
    ++skipped_ticks_;
    ++issue_cycles_;
    ++issue_class_account_run_length_;
    if (issue_active_mask_ != 0) {
      context_.stats->count(SmStats::kIssueCyclesNoEligibleWarp);
    }
    return true;
  }

  // One cycle of the whole sub-core, stages in reverse pipeline order so that
  // nothing advances twice in one cycle.
  void tick(engine::Cycle now);

  bool internal_transition_pending() const;
  // Describes a memory-only state after tick(). Control, execution and pending
  // completion write-back still make the state ineligible for a skip.
  bool memory_wait_state(engine::Cycle now, MemoryWaitState* state) const;
  const MemoryAdmission& last_memory_admission() const {
    return last_memory_admission_;
  }
  // True when the maintained issue/front-end state proves that this sub-core
  // has no transition on the next cycle. The profile is a snapshot because a
  // completion or CTA admission may mutate the live state before the skipped
  // interval is accounted.
  bool quiescent_profile(engine::Cycle now, QuiescentProfile* profile) const;
  void account_quiescent_wait(engine::Cycle cycles,
                              const QuiescentProfile& profile);

  // The region table reaches an SM after its configuration, so it is rebound
  // rather than passed to the constructor.
  void set_static_tables(const trace::StaticTables* tables);

  // Clears the spinloop position of a slot a new warp is about to take. The
  // dependence and async-copy state are the slot's own and are reset with it;
  // this state is the mechanism's, so it is reset here.
  void reset_spinloop(std::size_t local);

  // One trace-recorded operand value for a warp, in execution order.
  void supply_spinloop_operand(std::size_t local, const SpinloopOperandValue& value);

  // A completion the SM routed here by the token the access carried. It is
  // recorded rather than applied, because spec-04 section 8 gives the
  // fixed-latency results the write-back cycle when the two collide and that
  // comparison belongs with the rest of the write-backs.
  void on_completion(engine::Cycle now, const OutstandingAccess& access);

  // Anything in the warps, the stages or the shadow of an instruction that has
  // issued and not written back.
  bool busy() const;
  std::uint64_t issue_row_cache_hits() const { return issue_row_cache_hits_; }
  std::uint64_t issue_row_cache_misses() const { return issue_row_cache_misses_; }
  std::uint64_t issue_cycles() const { return issue_cycles_; }
  std::uint64_t skipped_ticks() const { return skipped_ticks_; }
  std::uint64_t issue_slot_reclassifications() const {
    return issue_slot_reclassifications_;
  }
  std::uint64_t issue_candidate_materializations() const {
    return issue_candidate_materializations_;
  }
  std::uint64_t fetch_candidate_materializations() const {
    return fetch_candidate_materializations_;
  }
  std::uint64_t decode_candidate_materializations() const {
    return decode_candidate_materializations_;
  }
  std::uint64_t inflight_records_visited() const {
    return inflight_records_visited_;
  }
  std::uint64_t completion_records_visited() const {
    return completion_records_visited_;
  }
  std::uint64_t inflight_max_size() const { return inflight_max_size_; }
  std::uint64_t completion_max_size() const { return completion_max_size_; }
  void flush_issue_statistics() { flush_issue_class_accounting(); }

 private:
  // A row between Issue and write-back.
  struct Staged {
    WarpInstruction instruction;
    std::size_t warp_local;
    engine::Cycle issued_at;
    bool counters_incremented;  // Control has run
    bool occupied;

    // A tensor row's write-back cycle, which TensorPipe::admit returned at
    // issue. It is carried from there rather than recomputed at Allocate
    // because admit is also where the row was classified and charged, and a
    // second classification a cycle later would count the same MMA twice.
    // False for every other row, which takes SmParameters::latency_of.
    bool tensor_timed;
    engine::Cycle tensor_write_back;
  };

  struct InFlight {
    WarpInstruction instruction;
    std::size_t warp_local;
    engine::Cycle read_end;
    engine::Cycle write_back;
    std::uint64_t sequence;
    bool sources_read;
    bool fixed_latency;
  };

  // The counter increment Control has performed this cycle and that no issue
  // decision this cycle may see. spec-04 section 6 gets its timing consequence
  // from exactly this: an increment made at Control is one cycle behind the
  // issue that would wait on it, so two consecutive instructions cannot
  // synchronise through a dependence counter at all unless the first yields or
  // stalls for more than one cycle.
  struct PendingControl {
    bool valid;
    std::size_t warp_local;
    const trace::StaticInstruction* row;
  };

  // A completion waiting for its write-back cycle.
  struct PendingCompletion {
    engine::Cycle due;
    std::uint64_t sequence;
    OutstandingAccess access;
  };

  struct RowIssueState {
    bool valid;
    std::uint64_t row_generation;
    std::uint64_t queue_generation;
    std::uint64_t pipe_generation;
    engine::Cycle recheck_at;
    bool early_queue_full;
    std::uint32_t blockers;
    SmStats::Id sole;
    bool tensor_seat_busy;
  };

  enum class IssueClass : std::uint8_t {
    Inactive = 0,
    Eligible,
    Multiple,
    BufferEmpty,
    CtaBarrier,
    StallCounter,
    YieldRule,
    WaitMask,
    AsyncCopy,
    PipeBusy,
    MemoryQueueFull,
    Count,
  };

  struct SlotIssueClass {
    IssueClass value;
    bool tensor_seat_busy;
    ExecPipe pipe;
    std::int8_t memory_domain;
    engine::Cycle recheck_at;
    bool recheck_warp_timer;
  };

  engine::Cycle next_local_tick(engine::Cycle now) const;
  void retire(engine::Cycle now);
  void memory(engine::Cycle now);
  void advance_control(engine::Cycle now);
  void issue(engine::Cycle now);
  void decode(engine::Cycle now);
  void spinloop(engine::Cycle now);
  void fetch(engine::Cycle now);
  void apply_control();
  void apply_completion(engine::Cycle now, const OutstandingAccess& access);
  bool next_execution_transition_after(engine::Cycle now,
                                       engine::Cycle* at) const;

  // The conditions the scheduler can evaluate for every warp at once. The one
  // it cannot, the constant tag look-up, is a cache access and is made only for
  // the warp the policy chose.
  void classify_issue_slot(engine::Cycle now, std::size_t local);
  void remove_issue_class(std::size_t local);
  void add_issue_class(std::size_t local, const SlotIssueClass& state);
  void flush_issue_class_accounting();
  void release_issue_rechecks(engine::Cycle now);
  void recompute_issue_recheck();
  void mark_pipe_users_dirty(ExecPipe pipe);
  void mark_memory_users_dirty(MemoryQueueDomain domain);
  const RowIssueState& row_issue_state(engine::Cycle now,
                                       std::size_t local);
  void mark_issue_row_dirty(std::size_t local);
  void refresh_supply_wait_slot(std::size_t local) const;

  // The group half of a DEPBAR, spec-05 section 5: the warp is ineligible while
  // more closed async-copy groups remain than the threshold permits. The
  // counter half is the resolver's, spec-04 section 5, and the two are separate
  // conditions on the same instruction -- a DEPBAR that no LDGDEPBAR precedes
  // has no groups to wait on and is a pure counter wait, which is why the group
  // half cannot live inside DependenceResolver, whose state is the 41 bits.
  static bool async_copy_allows(const WarpSlot& slot, const trace::StaticInstruction& row);
  // Charges one matrix-unit row to the tensor seat and returns whether the pipe
  // gave it a write-back cycle. False for a row outside the measured taxonomy,
  // which is issued with no interval and no latency of its own.
  bool admit_tensor(engine::Cycle now, const WarpInstruction& instruction, WarpSlot* slot,
                    PipeOccupancy* pipe, engine::Cycle* write_back);

  bool pipe_accepts(engine::Cycle now, const trace::StaticInstruction& row) const;
  PipeOccupancy* pipe_for(const trace::StaticInstruction& row);
  void enter_execution(const Staged& staged, engine::Cycle read_end);
  void refresh_decode_ready(engine::Cycle now);
  std::size_t choose_mask_slot(std::uint64_t mask) const;

  std::uint32_t index_;
  Context context_;
  std::unique_ptr<RegisterFile> register_file_;
  InstructionSupply supply_;
  std::vector<WarpSlot> warps_;

  PipeOccupancy pipes_[kExecPipeCount];

  // Control and Allocate share this slot because neither is a pipeline
  // register: a row spends the cycle after its issue in both, and stays only
  // when Allocate cannot reserve, which is the stall that generates bubbles
  // upward.
  Staged control_;
  PendingControl pending_control_;
  std::map<engine::Cycle, std::vector<InFlight> > execution_due_;
  std::size_t in_flight_count_;
  std::uint64_t next_inflight_sequence_;

  // The variable-latency path of spec-04 section 9. A memory row leaves the
  // pipeline after Control and takes no execution pipe, so it is not in
  // execution_due_ and its write barrier is decremented by a completion instead.
  SubCoreMemoryQueue memory_queue_;
  MemoryAdmission last_memory_admission_;
  SpinloopTracker spinloops_;
  std::map<engine::Cycle, std::vector<PendingCompletion> > completion_due_;
  std::size_t completion_count_;
  std::uint64_t next_completion_sequence_;
  std::vector<std::uint32_t> outstanding_;  // accesses submitted per warp slot
  std::vector<std::uint32_t> pending_instructions_;

  mutable std::uint64_t supply_wait_dirty_mask_;
  mutable std::uint64_t supply_wait_progress_mask_;
  mutable std::uint64_t supply_waiting_mask_;

  std::size_t last_issued_;  // local slot, kNoWarpSlot before the first issue
  std::size_t constant_miss_warp_;
  engine::Cycle constant_miss_since_;

  std::vector<std::uint64_t> row_generation_;
  std::vector<RowIssueState> row_issue_cache_;
  std::uint64_t issue_row_cache_hits_;
  std::uint64_t issue_row_cache_misses_;
  std::vector<SlotIssueClass> issue_class_;
  std::uint64_t issue_dirty_mask_;
  std::uint64_t issue_active_mask_;
  std::uint64_t issue_eligible_mask_;
  std::uint64_t shared_pipe_user_mask_;
  std::uint64_t pipe_user_mask_[kExecPipeCount];
  std::uint64_t memory_user_mask_[2];
  std::uint32_t issue_class_count_[static_cast<std::uint8_t>(IssueClass::Count)];
  std::uint32_t tensor_pipe_blocked_count_;
  std::uint64_t issue_recheck_mask_;  // slots with an outstanding timer
  engine::Cycle next_issue_recheck_;
  bool next_issue_recheck_warp_timer_;
  // Zero keeps the pipeline runnable. A future deadline can be interrupted
  // by a CTA barrier notification, new trace supply, or a memory completion.
  engine::Cycle next_tick_ = 0;
  std::uint64_t skipped_ticks_ = 0;
  std::uint64_t issue_cycles_;
  std::uint64_t issue_slot_reclassifications_;
  std::uint64_t issue_candidate_materializations_;
  std::uint64_t issue_class_account_run_length_;
  std::uint64_t fetch_candidate_materializations_;
  std::uint64_t decode_candidate_materializations_;
  std::uint64_t fetch_candidate_mask_;
  std::uint64_t spinloop_candidate_mask_;
  std::uint64_t spinloop_waiting_mask_;
  std::uint64_t decode_ready_mask_;
  std::uint64_t decode_pending_mask_;
  engine::Cycle next_decode_ready_;
  mutable std::uint64_t inflight_records_visited_;
  mutable std::uint64_t completion_records_visited_;
  std::uint64_t inflight_max_size_;
  std::uint64_t completion_max_size_;
};

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_SM_SUB_CORE_H
