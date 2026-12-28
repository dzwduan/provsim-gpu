#ifndef NVARCHSIM_MODEL_SM_SPINLOOP_H
#define NVARCHSIM_MODEL_SM_SPINLOOP_H

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <vector>

#include "engine/engine_seam.h"
#include "model/model_seam.h"
#include "model/sm_parameters.h"
#include "model/sm_stats.h"
#include "model/sm_warp_slot.h"
#include "support/config_tree.h"
#include "support/status.h"
#include "trace/trace_seam.h"

// Spinloop handling, spec-04 section 10.4.
//
// A trace records the iterations a spin loop ran on the hardware that produced
// it. Those iterations are a measurement of that machine's memory system and
// not a property of the program, so replaying them makes the simulated exit
// time equal to the traced one by construction, and every configuration change
// that would have shortened or lengthened the wait produces no difference. That
// is the failure this mechanism exists to make visible, so the two policies are
// exactly the replay and its alternative.
//
//   trace:      | body body test edge | body body test edge | after ...
//   simulated:  | body body test edge | after ...
//                                     ^ exit taken early: the traced rows of
//                                       the region are drained
//
//   trace:      | body body test edge | after ...
//   simulated:  | body body test edge | body body test edge | after ...
//                                     ^ exit not yet visible: the recorded
//                                       iteration is reissued ahead of the
//                                       traced rows that follow it
//
// The release the loop waits on is device-scope and reaches this layer through
// SmEnvironment: the release site publishes when its store completes in the
// simulation, and the waiting warp observes at the cycle it decides. Neither
// call reads the traced iteration count, which is the whole point.

namespace nvarchsim {
namespace model {

// spec-01 section 3.3's spinloop_role encoding, named here because three
// stages select on it.
inline constexpr std::uint16_t kNoSpinloopRegion = 0xFFFFu;
inline constexpr std::uint8_t kSpinloopRoleNone = 0;
inline constexpr std::uint8_t kSpinloopRoleBody = 1;
inline constexpr std::uint8_t kSpinloopRoleExitTest = 2;
inline constexpr std::uint8_t kSpinloopRoleBackEdge = 3;
inline constexpr std::uint8_t kSpinloopRolePollLoad = 4;
inline constexpr std::uint8_t kSpinloopRoleReleaseSite = 5;

inline constexpr const char* kSpinloopReplayTracedCount = "replay_traced_count";
inline constexpr const char* kSpinloopOperandDriven = "operand_driven";

enum class SpinloopDecision : std::uint8_t {
  Continue,  // run one more iteration, reissuing the recorded body if the trace has none left
  Exit,      // leave the region, draining the traced rows of it if any remain
};

// Everything a policy reads. It is a value and not the tracker itself so that a
// policy cannot advance the state it is deciding about.
struct SpinloopContext {
  const trace::SpinloopRegion* region;  // null when the container declared none
  std::uint16_t region_index;
  engine::Cycle now;

  // The next traced row belongs to this region, so the trace itself ran another
  // iteration. This is the whole of what the replay policy needs and it is one
  // of two inputs to the other one.
  bool traced_stream_continues;

  std::uint64_t traced_iterations;
  std::uint64_t simulated_iterations;

  // The row that decides the exit, as it passed the front end. Held rather than
  // looked up from exit_test_pc: the row has already travelled this warp, so a
  // second search of the instruction table would answer a question already
  // answered.
  const trace::StaticInstruction* exit_test;

  // Where the poll load reads. Taken from lane 0: a spin loop polls one flag
  // and the lanes of a warp poll the same one, so the first lane's address is
  // the region's address.
  bool poll_known;
  std::uint32_t poll_allocation;
  std::uint64_t poll_offset;

  const SmEnvironment* environment;
  SmStats* stats;
  std::size_t region_stat_index;  // past the end when the container declared no region
};

class SpinloopPolicy {
 public:
  virtual ~SpinloopPolicy() {}

  // Asked once per iteration, at the point where the next traced row is known
  // and the front end has therefore learnt whether the trace continued the
  // loop. Asking earlier would ask a question whose answer is not yet in the
  // stream, and asking later would have already fetched the answer.
  virtual SpinloopDecision at_back_edge(const SpinloopContext& context) = 0;
};

class SpinloopPolicyFactory {
 public:
  virtual ~SpinloopPolicyFactory() {}
  virtual std::unique_ptr<SpinloopPolicy> create(const support::ConfigTree& config) = 0;
};

// The traced count, replayed. The simulated iteration count equals the traced
// one for every region on every run, which is spec-00 section 6's replacement
// implementation for this mechanism: it is the approximation the operand-driven
// policy is measured against, and a corpus on which the two agree is a corpus
// on which the mechanism is not reaching the workload.
class ReplayTracedCountPolicyFactory : public SpinloopPolicyFactory {
 public:
  std::unique_ptr<SpinloopPolicy> create(const support::ConfigTree& config) override;
};

// The exit condition read from the simulated memory hierarchy. The loop leaves
// when the release its poll load waits on is observable at the deciding cycle,
// whatever the traced count was; a region whose shape this policy cannot read
// falls back to the traced count and says so in a counter.
class OperandDrivenPolicyFactory : public SpinloopPolicyFactory {
 public:
  std::unique_ptr<SpinloopPolicy> create(const support::ConfigTree& config) override;
};

// One SpinloopOperand event as this layer needs it: spec-01 section 3.6 records
// the values a role-4 or role-5 row read or wrote, and what the release map
// carries is the value the release site stored.
struct SpinloopOperandValue {
  std::uint32_t static_id;
  std::uint64_t value;
};

// One warp's position in the mechanism.
struct SpinloopWarpState {
  SpinloopWarpState();

  std::uint16_t region;  // kNoSpinloopRegion outside one
  std::uint64_t traced_iterations;
  std::uint64_t simulated_iterations;
  std::uint32_t extra_iterations;  // iterations past the traced count, bounded

  const trace::StaticInstruction* exit_test;
  bool poll_known;
  std::uint32_t poll_allocation;
  std::uint64_t poll_offset;

  // One iteration, recorded as it passes so that it can be run again. The rows
  // are the dynamic ones and not the static rows: a reissued iteration presents
  // the same masks and the same lane addresses the traced one did, which is the
  // only defensible value for them -- the simulation has no lane addresses of
  // its own.
  std::vector<WarpInstruction> body;
  bool recording;

  bool exiting;  // the decision was Exit and the traced rows of the region drain
  bool decided;  // the back edge of this iteration has passed and awaits its next row

  // Rows this stage pushed and the front end has not yet taken. They are not
  // traced rows: counting them as such would make the traced iteration count a
  // function of the simulation, which is the one thing it must not be.
  std::size_t reissued_pending;

  std::deque<SpinloopOperandValue> operands;
};

// The mechanism, one per sub-core, holding one state per warp slot. It edits
// the warp's stream ahead of the fetch stage rather than filtering inside it:
// draining and reissuing are stream operations, and every stage after fetch
// then treats a reissued row exactly as it treats a traced one.
class SpinloopTracker {
 public:
  SpinloopTracker();

  void configure(const SmParameters* parameters, const trace::StaticTables* tables,
                 SpinloopPolicy* policy, SmEnvironment* environment, SmStats* stats,
                 std::size_t warp_capacity);

  // The tables reach an SM after its configuration, so the region table is
  // rebound rather than passed once.
  void set_static_tables(const trace::StaticTables* tables);
  bool has_regions() const {
    return tables_ != nullptr && tables_->spinloop_region_count != 0;
  }

  // Discards everything the slot carried. Called when a warp slot is taken.
  void reset(std::size_t warp_local);

  SpinloopWarpState& state(std::size_t warp_local) { return states_[warp_local]; }

  // True while this warp is running a region past the count the trace recorded
  // for it: the policy has kept the loop alive without observing its release, so
  // what stands at the front of the warp's stream is a reissued copy of the body
  // and the traced row behind it is not consumed until another warp's release
  // site completes. It is the one state in which a warp holds rows that its own
  // progress will not remove, which is what the supply budget's decision needs
  // to tell apart from a warp that is merely slow.
  bool waiting_for_release(std::size_t warp_local) const;
  bool warp_has_active_region(std::size_t warp_local) const {
    return states_[warp_local].region != kNoSpinloopRegion;
  }
  bool has_active_regions() const { return active_regions_ != 0; }

  // Adds one trace-recorded operand value for this warp, in execution order.
  void supply_operand(std::size_t warp_local, const SpinloopOperandValue& value);

  // Takes the value a release site is about to store, or false when the trace
  // supplied none for it. Called once, when the access is submitted.
  bool take_release_value(std::size_t warp_local, std::uint32_t static_id, std::uint64_t* out);

  // Brings the warp's stream into the shape the policy asked for. Run before
  // fetch, for every active warp, because a warp the fetch stage skipped this
  // cycle still has a decision to apply.
  // Returns the signed change it made to stream depth: drained rows are
  // negative and internally reissued rows are positive.
  std::ptrdiff_t shape(engine::Cycle now, WarpSlot* slot, std::size_t warp_local,
                       support::Status* fault);

 private:
  void enter(SpinloopWarpState* state, std::uint16_t region);
  void leave(SpinloopWarpState* state);
  static void reset_region_scope(SpinloopWarpState* state);
  const trace::SpinloopRegion* region_row(std::uint16_t index) const;
  std::size_t region_stat_index(std::uint16_t index) const;

  const SmParameters* parameters_;
  const trace::StaticTables* tables_;
  SpinloopPolicy* policy_;
  SmEnvironment* environment_;
  SmStats* stats_;
  std::vector<SpinloopWarpState> states_;
  std::size_t active_regions_;
};

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_SM_SPINLOOP_H
