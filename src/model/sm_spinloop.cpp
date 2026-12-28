#include "model/sm_spinloop.h"

#include <string>

#include "support/diagnostic.h"

namespace nvarchsim {
namespace model {
namespace {

// The exit test this policy can read: a row that writes a predicate. A region
// whose exit is decided some other way is one whose waiting condition this
// policy cannot name, and naming it wrongly would be worse than replaying the
// traced count, which is why the fallback is counted rather than guessed at.
bool writes_predicate(const trace::StaticInstruction& row) {
  for (std::uint8_t i = 0; i < row.dst_count && i < 2; ++i) {
    if (row.dst[i].kind == trace::OperandKind::PredReg) {
      return true;
    }
  }
  return false;
}

typedef std::uint64_t SmStats::SpinloopRegionStats::*RegionField;

void count_region(SmStats* stats, std::size_t index, RegionField field, std::uint64_t amount) {
  if (index >= stats->region_count()) {
    return;
  }
  stats->region(index).*field += amount;
}

class ReplayTracedCountPolicy : public SpinloopPolicy {
 public:
  SpinloopDecision at_back_edge(const SpinloopContext& context) override {
    return context.traced_stream_continues ? SpinloopDecision::Continue : SpinloopDecision::Exit;
  }
};

class OperandDrivenPolicy : public SpinloopPolicy {
 public:
  SpinloopDecision at_back_edge(const SpinloopContext& context) override {
    const SpinloopDecision traced =
        context.traced_stream_continues ? SpinloopDecision::Continue : SpinloopDecision::Exit;

    if (context.exit_test == nullptr || !writes_predicate(*context.exit_test)) {
      context.stats->count(SmStats::kSpinloopFallbackUnsupportedOpcode);
      count_region(context.stats, context.region_stat_index,
                   &SmStats::SpinloopRegionStats::fallback_unsupported_opcode, 1);
      return traced;
    }
    if (!context.poll_known || context.region == nullptr || context.region->operand_count == 0) {
      // No address to observe, or a region the container declared without the
      // operands that name what it waits on. spec-01 section 3.5 makes that a
      // property of the container, so it is reported per region and the region
      // runs its traced count.
      context.stats->count(SmStats::kSpinloopFallbackNoOperands);
      count_region(context.stats, context.region_stat_index,
                   &SmStats::SpinloopRegionStats::fallback_no_operands, 1);
      return traced;
    }

    std::uint64_t value = 0;
    if (context.environment->observe_release(context.now, context.poll_allocation,
                                             context.poll_offset, &value)) {
      context.stats->count(SmStats::kSpinloopReleasesObserved);
      return SpinloopDecision::Exit;
    }
    return SpinloopDecision::Continue;
  }
};

}  // namespace

std::unique_ptr<SpinloopPolicy> ReplayTracedCountPolicyFactory::create(const support::ConfigTree&) {
  return std::unique_ptr<SpinloopPolicy>(new ReplayTracedCountPolicy());
}

std::unique_ptr<SpinloopPolicy> OperandDrivenPolicyFactory::create(const support::ConfigTree&) {
  return std::unique_ptr<SpinloopPolicy>(new OperandDrivenPolicy());
}

SpinloopWarpState::SpinloopWarpState()
    : region(kNoSpinloopRegion),
      traced_iterations(0),
      simulated_iterations(0),
      extra_iterations(0),
      exit_test(nullptr),
      poll_known(false),
      poll_allocation(0),
      poll_offset(0),
      body(),
      recording(false),
      exiting(false),
      decided(false),
      reissued_pending(0),
      operands() {}

SpinloopTracker::SpinloopTracker()
    : parameters_(nullptr),
      tables_(nullptr),
      policy_(nullptr),
      environment_(nullptr),
      stats_(nullptr),
      states_(),
      active_regions_(0) {}

void SpinloopTracker::configure(const SmParameters* parameters, const trace::StaticTables* tables,
                                SpinloopPolicy* policy, SmEnvironment* environment, SmStats* stats,
                                std::size_t warp_capacity) {
  parameters_ = parameters;
  tables_ = tables;
  policy_ = policy;
  environment_ = environment;
  stats_ = stats;
  states_.assign(warp_capacity, SpinloopWarpState());
  active_regions_ = 0;
}

void SpinloopTracker::set_static_tables(const trace::StaticTables* tables) { tables_ = tables; }

void SpinloopTracker::reset(std::size_t warp_local) {
  if (states_[warp_local].region != kNoSpinloopRegion) {
    active_regions_ -= 1;
  }
  states_[warp_local] = SpinloopWarpState();
}

bool SpinloopTracker::waiting_for_release(std::size_t warp_local) const {
  const SpinloopWarpState& state = states_[warp_local];
  // Not state.decided, which is one cycle of one iteration: a warp between its
  // back edge and its next row is deciding and not yet waiting. The extra
  // iterations are the count the policy ran past the trace, so one of them is
  // the mechanism saying that the traced exit has already been passed and the
  // simulated one has not arrived.
  return state.region != kNoSpinloopRegion && state.extra_iterations != 0 && !state.exiting;
}

void SpinloopTracker::supply_operand(std::size_t warp_local, const SpinloopOperandValue& value) {
  states_[warp_local].operands.push_back(value);
}

bool SpinloopTracker::take_release_value(std::size_t warp_local, std::uint32_t static_id,
                                         std::uint64_t* out) {
  std::deque<SpinloopOperandValue>& queue = states_[warp_local].operands;
  if (queue.empty() || queue.front().static_id != static_id) {
    return false;
  }
  *out = queue.front().value;
  queue.pop_front();
  return true;
}

const trace::SpinloopRegion* SpinloopTracker::region_row(std::uint16_t index) const {
  if (tables_ == nullptr || index >= tables_->spinloop_region_count) {
    return nullptr;
  }
  return &tables_->spinloop_regions[index];
}

std::size_t SpinloopTracker::region_stat_index(std::uint16_t index) const {
  return static_cast<std::size_t>(index);
}

// Everything scoped to one visit of one region. The operand queue is not: it is
// the trace's, it is filled ahead of the warp's position, and a release site
// outside the region draws from it too.
void SpinloopTracker::reset_region_scope(SpinloopWarpState* state) {
  state->region = kNoSpinloopRegion;
  state->traced_iterations = 0;
  state->simulated_iterations = 0;
  state->extra_iterations = 0;
  state->exit_test = nullptr;
  state->poll_known = false;
  state->poll_allocation = 0;
  state->poll_offset = 0;
  state->body.clear();
  state->recording = false;
  state->exiting = false;
  state->decided = false;
  state->reissued_pending = 0;
}

void SpinloopTracker::enter(SpinloopWarpState* state, std::uint16_t region) {
  const bool was_active = state->region != kNoSpinloopRegion;
  reset_region_scope(state);
  state->region = region;
  state->recording = true;
  if (!was_active) active_regions_ += 1;
  stats_->count(SmStats::kSpinloopRegionsEntered);
}

void SpinloopTracker::leave(SpinloopWarpState* state) {
  const std::uint16_t region = state->region;
  if (region != kNoSpinloopRegion) {
    // Summed at the exit and not per iteration, because the two counts are only
    // comparable over a whole visit: a region left early has fewer simulated
    // iterations than traced ones and a region held open has more.
    stats_->add(SmStats::kSpinloopTracedIterations, state->traced_iterations);
    stats_->add(SmStats::kSpinloopSimulatedIterations, state->simulated_iterations);
    count_region(stats_, region_stat_index(region), &SmStats::SpinloopRegionStats::traced_iterations,
                 state->traced_iterations);
    count_region(stats_, region_stat_index(region),
                 &SmStats::SpinloopRegionStats::simulated_iterations, state->simulated_iterations);
    active_regions_ -= 1;
  }
  reset_region_scope(state);
}

std::ptrdiff_t SpinloopTracker::shape(engine::Cycle now, WarpSlot* slot,
                                      std::size_t warp_local, support::Status* fault) {
  SpinloopWarpState& state = states_[warp_local];
  std::ptrdiff_t depth_change = 0;

  // Every pass either returns, consumes one traced row, or reissues one
  // iteration, and reissue is bounded by the configured extra-iteration count.
  for (;;) {
    if (slot->stream.empty()) {
      if (slot->exited && state.region != kNoSpinloopRegion) {
        // The warp's stream ended inside the region. What the loop would have
        // done next is not something the trace answers here, and reissuing for
        // a warp that has no rows left would hold a slot that never drains, so
        // the visit is closed at the counts it reached.
        leave(&state);
      }
      // Otherwise the next row is not known yet, so neither is whether the
      // trace continued the loop. A warp with nothing to fetch loses nothing by
      // waiting for it.
      return depth_change;
    }
    if (slot->stream_front_shaped) {
      // Already examined, and the fetch stage has not taken it: this sub-core
      // fetches one warp per cycle and skips a warp whose instruction buffer is
      // full. Everything below happens once per row, so this stage runs at the
      // rate the front end consumes and not once per cycle.
      return depth_change;
    }
    const WarpInstruction& front = slot->stream.front();
    const trace::StaticInstruction& row = *front.row;
    const std::uint16_t region = row.spinloop_region;

    if (state.exiting) {
      if (region == state.region) {
        if (row.spinloop_role == kSpinloopRoleBackEdge) {
          state.traced_iterations += 1;
        }
        stats_->count(SmStats::kSpinloopInstructionsDrained);
        count_region(stats_, region_stat_index(state.region),
                     &SmStats::SpinloopRegionStats::instructions_drained, 1);
        slot->stream.pop_front();
        depth_change -= 1;
        continue;
      }
      leave(&state);
    }

    if (state.decided) {
      const bool continues = region == state.region;
      SpinloopContext context;
      context.region = region_row(state.region);
      context.region_index = state.region;
      context.now = now;
      context.traced_stream_continues = continues;
      context.traced_iterations = state.traced_iterations;
      context.simulated_iterations = state.simulated_iterations;
      context.exit_test = state.exit_test;
      context.poll_known = state.poll_known;
      context.poll_allocation = state.poll_allocation;
      context.poll_offset = state.poll_offset;
      context.environment = environment_;
      context.stats = stats_;
      context.region_stat_index = region_stat_index(state.region);

      const SpinloopDecision decision = policy_->at_back_edge(context);
      state.decided = false;

      if (decision == SpinloopDecision::Exit) {
        if (continues) {
          state.exiting = true;
          continue;
        }
        leave(&state);
      } else if (!continues) {
        if (state.body.empty()) {
          // Nothing was recorded, so there is nothing to run again. A region
          // whose body never passed this stage is one the warp entered at its
          // back edge, which the container does not produce.
          leave(&state);
        } else if (state.extra_iterations >= parameters_->spinloop_extra_iteration_bound) {
          // spec-04 section 10.4: the bound exists so that a release that never
          // becomes visible ends the run instead of hanging it.
          stats_->count(SmStats::kSpinloopUnreleasedFailures);
          count_region(stats_, region_stat_index(state.region),
                       &SmStats::SpinloopRegionStats::unreleased_failures, 1);
          if (fault->is_ok()) {
            *fault = support::Status::error(support::diagnostic_id::kSpinloopUnreleased,
                                            "spinloop region " + std::to_string(state.region) +
                                                " ran " + std::to_string(state.extra_iterations) +
                                                " iterations past its traced count");
          }
          leave(&state);
        } else {
          state.extra_iterations += 1;
          for (std::size_t i = state.body.size(); i-- > 0;) {
            slot->stream.push_front(state.body[i]);
          }
          depth_change += static_cast<std::ptrdiff_t>(state.body.size());
          state.reissued_pending += state.body.size();
          stats_->add(SmStats::kSpinloopInstructionsReissued, state.body.size());
          count_region(stats_, region_stat_index(state.region),
                       &SmStats::SpinloopRegionStats::instructions_reissued, state.body.size());
          continue;
        }
      }
    }

    if (region == kNoSpinloopRegion) {
      if (state.region != kNoSpinloopRegion) {
        leave(&state);
      }
      slot->stream_front_shaped = true;
      return depth_change;
    }
    if (state.region != region) {
      enter(&state, region);
    }

    // A reissued row is one this stage pushed, so it is not a traced one and
    // must not be recorded again or counted as a traced iteration. They are
    // consumed front first and in the order they were pushed, which is what
    // makes the count exact rather than a heuristic on the ordinal.
    const bool from_trace = state.reissued_pending == 0;
    if (!from_trace) {
      state.reissued_pending -= 1;
    }

    if (row.spinloop_role == kSpinloopRolePollLoad && front.lane_count > 0 &&
        front.lane_first >= slot->lanes_base &&
        front.lane_first - slot->lanes_base < slot->lanes.size()) {
      const trace::LaneAddress& lane = slot->lanes[front.lane_first - slot->lanes_base];
      state.poll_known = true;
      state.poll_allocation = lane.allocation_id;
      state.poll_offset = lane.offset;
    }
    if (row.spinloop_role == kSpinloopRoleExitTest) {
      state.exit_test = &row;
    }
    if (state.recording && from_trace) {
      state.body.push_back(front);
    }
    if (row.spinloop_role == kSpinloopRoleBackEdge) {
      if (from_trace) {
        state.traced_iterations += 1;
      }
      state.simulated_iterations += 1;
      state.recording = false;
      state.decided = true;
    }
    slot->stream_front_shaped = true;
    return depth_change;
  }
}

}  // namespace model
}  // namespace nvarchsim
