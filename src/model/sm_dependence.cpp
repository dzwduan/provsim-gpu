#include "model/sm_dependence.h"

namespace nvarchsim {
namespace model {
namespace {

class ControlBitResolver : public DependenceResolver {
 public:
  bool can_issue(const DependenceState& state,
                 const trace::StaticInstruction& row) const override {
    if ((row.wait_mask & state.nonzero_mask) != 0) {
      return false;
    }
    if (names_counter(row.depbar_barrier)) {
      // At most N, not zero: a counter is a count of outstanding producers, so
      // a consumer can proceed while some of them are still in flight.
      return state.counter[row.depbar_barrier] <= row.depbar_threshold;
    }
    return true;
  }

  void on_control(DependenceState* state, const trace::StaticInstruction& row) override {
    // Incremented here and not at Issue. One cycle therefore separates an
    // instruction that increments a counter from one that waits on it, which is
    // the reason two adjacent instructions cannot synchronise through a
    // counter unless the first yields or stalls above one.
    increment(state, row.write_barrier);
    increment(state, row.read_barrier);
  }

  void on_sources_read(DependenceState* state, std::uint8_t read_barrier) override {
    decrement(state, read_barrier);
  }

  void on_write_back(DependenceState* state, std::uint8_t write_barrier) override {
    decrement(state, write_barrier);
  }

 private:
  static void increment(DependenceState* state, std::uint8_t barrier) {
    if (!names_counter(barrier)) {
      return;
    }
    // Six bits wide in hardware. A count that reached 63 has more outstanding
    // producers than the counter can express, and saturating keeps the wait
    // conservative where wrapping would release it early.
    if (state->counter[barrier] < kDependenceCounterMax) {
      state->counter[barrier] += 1;
      state->nonzero_mask |= static_cast<std::uint8_t>(1u << barrier);
    }
  }

  static void decrement(DependenceState* state, std::uint8_t barrier) {
    if (!names_counter(barrier)) {
      return;
    }
    if (state->counter[barrier] != 0) {
      state->counter[barrier] -= 1;
      if (state->counter[barrier] == 0) {
        state->nonzero_mask &= static_cast<std::uint8_t>(~(1u << barrier));
      }
    }
  }
};

// spec-00 section 6's replacement implementation. It still maintains the
// counters, because the same trace run under both resolvers is the measurement,
// and a resolver that also stopped counting would differ in two things at once.
class OracleResolver : public ControlBitResolver {
 public:
  bool can_issue(const DependenceState&, const trace::StaticInstruction&) const override {
    return true;
  }
};

}  // namespace

void reset_dependence_state(DependenceState* state) {
  for (std::uint8_t i = 0; i < kDependenceCounterCount; ++i) {
    state->counter[i] = 0;
  }
  state->nonzero_mask = 0;
  state->stall = 0;
  state->yield_encoded = 0;
}

std::uint8_t effective_stall(const trace::StaticInstruction& row) {
  if (row.yield_encoded == 0) {
    return row.stall_count;
  }
  if (row.stall_count == 0) {
    // Never produced by this compiler. One instruction issues per sub-core per
    // cycle, so the same warp cannot reissue sooner whatever the field says.
    return 1;
  }
  if (row.stall_count >= 12) {
    // Never produced by this compiler either. The paper reports the hardware
    // stalling one or two cycles in this range rather than the encoded twelve
    // to fifteen; two is the conservative end of the reported pair.
    return 2;
  }
  return row.stall_count;
}

std::unique_ptr<DependenceResolver> ControlBitResolverFactory::create(const support::ConfigTree&) {
  return std::unique_ptr<DependenceResolver>(new ControlBitResolver());
}

std::unique_ptr<DependenceResolver> OracleResolverFactory::create(const support::ConfigTree&) {
  return std::unique_ptr<DependenceResolver>(new OracleResolver());
}

}  // namespace model
}  // namespace nvarchsim
