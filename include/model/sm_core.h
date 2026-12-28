#ifndef NVARCHSIM_MODEL_SM_CORE_H
#define NVARCHSIM_MODEL_SM_CORE_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "engine/engine_seam.h"
#include "model/model_seam.h"
#include "model/sm_instruction_supply.h"
#include "model/sm_cta_barrier.h"
#include "model/sm_mechanisms.h"
#include "model/sm_memory_queue.h"
#include "model/sm_parameters.h"
#include "model/sm_pipes.h"
#include "model/sm_stats.h"
#include "model/sm_sub_core.h"
#include "model/tensor_params.h"
#include "model/tensor_pipe.h"
#include "support/config_tree.h"
#include "support/status.h"
#include "trace/trace_seam.h"

// One SM: four sub-cores, the instruction cache they share, the one
// double-precision pipe they share, and the warp slots. spec-04 sections 2, 3
// and 8.
//
// This is the timing model. The engine component that carries it, receives
// trace events and answers memory completions is the driver's, because the
// component seam is where the layers meet and this class is where the
// microarchitecture is.

namespace nvarchsim {
namespace model {

class SmPipeline {
 public:
  struct QuiescentProfile {
    SubCore::QuiescentProfile sub_core[kSubCoreCount];
    std::uint32_t memory_queue_stall_sub_cores;
    std::uint32_t memory_environment_stall_sub_cores;
    std::uint32_t address_calculation_stall_sub_cores;
    MemoryAdmissionBlock admission_block;
    bool supplied_rows;
    bool has_local_wake;
    engine::Cycle local_wake;
    bool issue_local_wake;
    bool decode_local_wake;
    bool address_local_wake;
    bool execution_local_wake;
    bool warp_timer_local_wake;
  };

  struct WarpSupplyState {
    bool resident;
    bool waits_at_cta_barrier;
    std::size_t supplied_depth;
  };

  SmPipeline();
  ~SmPipeline();

  // Clears all pipeline state before an engine event has been scheduled. A
  // replay driver uses this to roll back a failed configuration; resetting a
  // running pipeline would leave already queued engine events referring to the
  // old state and is therefore not permitted.
  void reset();

  // Loads the parameters and builds the mechanisms the run selected. Every
  // failure it can produce is a configuration failure, and it produces them
  // here rather than at the first cycle, because a run that starts and then
  // rejects its own configuration has already written statistics.
  //
  // The environment is a reference and not a pointer: every memory row this SM
  // issues is submitted to it, so an SM without one is not a configuration this
  // pipeline has. It is not attached here -- attach names the completion sink,
  // which is the driver's SmCore and not this class.
  support::Status configure(const support::ConfigTree& config, SmEnvironment& environment,
                            std::uint32_t sm_id,
                            std::uint32_t target_sm_version);

  // Enables CTA rendezvous for the full-GPU driver. It must be called before
  // configure(), because configure binds the resulting pointer into each
  // sub-core. Single-SM replay deliberately keeps its earlier latency-only BAR
  // behavior until that path can register every warp in its lazily admitted CTA.
  void enable_cta_barriers();

  // The tables are immutable for the run and are held by pointer: a row travels
  // the pipeline as a pointer into them, so a copy per SM would be a copy per
  // SM of the whole program.
  void set_static_tables(const trace::StaticTables* tables);

  // spec-05 section 7's constant caches, which spec-04 section 4's Issue stage
  // consults for a fixed-latency row reading c[bank][offset]. They belong to
  // the memory hierarchy and SmEnvironment declares no port to them, so the
  // caller that built the environment binds them here; there is one set per SM
  // and this SM must reach that set rather than a second one. Null, or never
  // called, leaves every look-up hitting and the blocked-issue statistic at
  // zero, which is the absence of a cache and not a perfect one.
  void bind_constant_caches(ConstantCacheGroup* caches);

  const SmParameters& parameters() const { return parameters_; }
  SmStats& stats();
  const SmStats& stats() const;
  // Returns the committed counters without changing issue-class aggregation.
  // Call finalize_statistics() first when an intermediate caller needs the
  // current run included.
  const SmStats& statistics_snapshot() const { return stats_; }
  // Flushes the currently accumulated issue-class run. This is the only
  // operation that may finalize statistics; stats() is a pure snapshot.
  void finalize_statistics();

  // What the matrix unit did, as spec-06 counts it. It is beside SmStats and
  // not merged into it: SmStats is what the SM cost, TensorStats is what the
  // rows were, and the operand counters of the second have no meaning for any
  // other pipe. Null until configure has run.
  const TensorStats* tensor_stats() const;

  // Places a warp in the sub-core spec-04 section 2's rule names. False when
  // that sub-core has no free slot, which is the caller's admission control and
  // not an error.
  bool launch_warp(trace::WarpHandle handle, std::uint32_t warp_id_within_cta);

  void register_cta(std::uint32_t slot, const std::vector<trace::WarpHandle>& warps);
  void register_cta(std::uint32_t slot, trace::WarpHandle warp_first,
                    std::size_t warp_count);
  void unregister_cta(std::uint32_t slot);

  // Hands one more decoded row to a resident warp. False when the handle names
  // no resident warp.
  bool supply(trace::WarpHandle handle, const WarpInstruction& instruction);

  // The warp's stream has ended. The slot is freed once what it issued has
  // written back.
  void end_of_stream(trace::WarpHandle handle);

  // One SpinloopOperand event's value for a resident warp, in the order the
  // warp executed the rows that carry them. spec-01 section 3.6 records them
  // for the poll load and the release site, and it is the release site's value
  // the release map carries.
  bool supply_spinloop_operand(trace::WarpHandle handle, std::uint32_t static_id,
                               std::uint64_t value);

  // Lane addresses for the rows already supplied, appended in supply order.
  std::vector<trace::LaneAddress>* lane_store(trace::WarpHandle handle);
  std::uint32_t lane_store_end(trace::WarpHandle handle) const;

  // One lookup supplies every property the replay driver needs while choosing
  // which resident warp receives the next trace chunk.
  WarpSupplyState warp_supply_state(trace::WarpHandle handle) const;
  bool warp_resident(trace::WarpHandle handle) const;
  std::size_t warp_supplied_depth(trace::WarpHandle handle) const;
  std::size_t resident_warps() const { return residents_.size(); }

  // Rows supplied to the resident warps that have not yet issued, over the
  // whole SM. This is what the driver's supply budget is measured against: the
  // per-warp streams have no bound of their own, and the one they need is a
  // property of how far ahead the driver reads rather than of the hardware.
  std::size_t supplied_depth() const { return supplied_depth_; }
  std::uint64_t supply_generation() const { return supply_generation_; }

  // Warps that became fully drained in the preceding tick. The full-GPU
  // driver consumes these retirement events to release CTAs without polling
  // every resident warp on every simulator cycle.
  void take_drained_warps(std::vector<trace::WarpHandle>* out);

  // Whether no resident warp will take a row out of that depth on its own, and
  // at least one of them is held by a release only another warp's events can
  // publish; *blocked names that warp. This is the second half of spec-03
  // section 8's supply-exhaustion condition and it is the SM's to answer,
  // because the states it reads are the warps'. The first half, the budget, is
  // the driver's and is not asked here.
  //
  // Every other reason a warp cannot issue -- a stall counter, the yield rule,
  // a dependence counter, an async-copy group, a full queue, a busy pipe -- is
  // one the SM clears by itself, so a warp holding rows for any of them says no
  // and the budget frees on a later cycle. A warp waiting for a release is the
  // one case where that is untrue, because the mechanism that would release it
  // is the arrival of another warp's row.
  //
  // CTA BAR.SYNC is the other cross-warp wait. A parked warp is waiting even if
  // rows after the barrier are already in its stream. The full-GPU supplier
  // first gives an empty, non-parked warp one chunk regardless of aggregate
  // depth; only when no such warp exists does this predicate decide whether a
  // full budget is a real supply exhaustion.
  bool waits_for_supply(trace::WarpHandle* blocked) const;

  // Describes an interval with no immediate pipeline transition. Deterministic
  // local owners publish their earliest wake, while completion/admission and
  // barrier notifications retain ownership of external wakes. The driver may
  // omit ticks and later charge the snapshotted per-cycle statistics exactly.
  bool quiescent_profile(engine::Cycle next_cycle,
                         QuiescentProfile* profile) const;
  void account_quiescent_wait(engine::Cycle cycles,
                              const QuiescentProfile& profile);

  void tick(engine::Cycle now);
  bool busy() const;
  std::uint64_t issue_row_cache_hits() const;
  std::uint64_t issue_row_cache_misses() const;
  std::uint64_t issue_cycles() const;
  // Host work avoided while the parent SM was still running.
  std::uint64_t skipped_sub_core_ticks() const;
  std::uint64_t issue_slot_reclassifications() const;
  std::uint64_t issue_candidate_materializations() const;
  std::uint64_t fetch_candidate_materializations() const;
  std::uint64_t decode_candidate_materializations() const;
  std::uint64_t resident_warp_visits() const { return resident_warp_visits_; }
  std::uint64_t inflight_records_visited() const;
  std::uint64_t completion_records_visited() const;
  std::uint64_t inflight_max_size() const;
  std::uint64_t completion_max_size() const;
  std::string pending_barrier_detail() const {
    return cta_barriers_.pending_detail();
  }

  // Routes one completion to the sub-core that submitted the access. A token
  // this SM never allocated, or allocated and already completed, is an
  // integrity fault: the seam promises exactly one completion per accepted
  // access, so continuing would produce a result from an invalid timeline.
  bool on_memory_complete(engine::Cycle now, const MemoryCompletion& completion);

  // Empty until a cycle produced a failure it could not return. The driver ends
  // the run on it rather than reporting statistics computed after it.
  const support::Status& fault() const { return fault_; }

 private:
  struct Residence {
    trace::WarpHandle handle;
    std::uint32_t sub_core;
    std::size_t local;
  };

  Residence* find_residence(trace::WarpHandle handle);
  const Residence* find_residence(trace::WarpHandle handle) const;
  WarpSlot* find(trace::WarpHandle handle);
  const WarpSlot* find(trace::WarpHandle handle) const;
  void release_drained(engine::Cycle now);

  SmParameters parameters_;
  SmStats stats_;
  SmMechanisms mechanisms_;
  FunctionLayout layout_;
  const trace::StaticTables* tables_;
  SmEnvironment* environment_;

  std::unique_ptr<WarpArbiter> arbiter_;
  std::unique_ptr<DependenceResolver> resolver_;
  std::unique_ptr<DivergenceAccounting> divergence_;
  std::unique_ptr<SpinloopPolicy> spinloop_;
  bool cta_barriers_enabled_;
  CtaBarrierUnit cta_barriers_;
  ConstantCacheTags constant_tags_;
  std::unique_ptr<SharedInstructionCache> icache_;

  // The double-precision unit is one per SM on compute capability 8.9, so its
  // busy counter is here and not in the sub-core. It is the only pipe of which
  // that is true, and it is the only way a DADD gets its rate right.
  PipeOccupancy double_precision_;

  // The matrix unit's parameters and accounting, one set per SM. The occupancy
  // counter for the tensor seat is not here: there is one tensor unit per
  // sub-core -- which is what the rate rule's division by four says -- so the
  // counter is the sub-core's, and what is per SM is the rate table and the
  // counters spec-06 section 10 defines.
  std::unique_ptr<TensorPipeParams> tensor_params_;
  std::unique_ptr<TensorPipe> tensor_;

  // One counter per SM, as the token layout of model_seam.h requires, so it is
  // here and not in the sub-core that submits.
  MemoryTokenTable tokens_;

  // Which sub-core presents an address to the shared structures this cycle.
  // Here for the same reason as the double-precision unit above: it is one
  // resource the four contend for, so its state cannot live in the contenders.
  MemoryPortArbiter memory_port_;
  std::uint32_t sm_id_;
  support::Status fault_;

  std::vector<std::unique_ptr<SubCore> > sub_cores_;
  // At most warps_per_sm entries. Keeping the vector ordered by handle preserves
  // the map's iteration order while making the replay driver's frequent lookups
  // contiguous and allocation-free.
  std::vector<Residence> residents_;
  std::vector<trace::WarpHandle> drained_warps_;
  std::uint64_t drain_candidate_masks_[kSubCoreCount];
  std::uint64_t resident_warp_visits_;
  std::size_t supplied_depth_;
  std::uint64_t supply_generation_;
};

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_SM_CORE_H
