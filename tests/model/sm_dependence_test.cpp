#include <cstddef>
#include <memory>
#include <string>

#include "check.h"
#include "model/sm_dependence.h"
#include "model/sm_warp_slot.h"
#include "sm_test_support.h"
#include "support/config_tree.h"

// spec-04 section 11's committed rows for the control-bit mechanism: counter
// arithmetic with several producers on one counter, DEPBAR.LE releasing at
// <= N, the read-versus-write barrier split, and the two stall encodings no
// compiler emits and which nothing else in the project holds in place.

namespace {

using nvarchsim::model::DependenceResolver;
using nvarchsim::model::DependenceState;
using nvarchsim::model::WarpSlot;
using nvarchsim::model_test::blank_row;
using nvarchsim::test::Failures;

nvarchsim::trace::StaticInstruction waits_on(std::uint8_t counter) {
  nvarchsim::trace::StaticInstruction row = blank_row();
  row.wait_mask = static_cast<std::uint8_t>(1u << counter);
  return row;
}

nvarchsim::trace::StaticInstruction produces(std::uint8_t write_barrier,
                                            std::uint8_t read_barrier) {
  nvarchsim::trace::StaticInstruction row = blank_row();
  row.write_barrier = write_barrier;
  row.read_barrier = read_barrier;
  return row;
}

void counter_arithmetic(Failures& failures) {
  nvarchsim::support::ConfigTree config;
  nvarchsim::model::ControlBitResolverFactory factory;
  std::unique_ptr<DependenceResolver> resolver = factory.create(config);

  DependenceState state;
  nvarchsim::model::reset_dependence_state(&state);

  // Three producers share counter 2. A flag would be released by the first
  // write-back; a count is not.
  const nvarchsim::trace::StaticInstruction producer = produces(2, 7);
  const nvarchsim::trace::StaticInstruction consumer = waits_on(2);
  for (int i = 0; i < 3; ++i) {
    resolver->on_control(&state, producer);
  }
  NVARCHSIM_CHECK(failures, state.counter[2] == 3);
  for (int i = 0; i < 3; ++i) {
    NVARCHSIM_CHECK(failures, !resolver->can_issue(state, consumer));
    resolver->on_write_back(&state, 2);
  }
  NVARCHSIM_CHECK(failures, resolver->can_issue(state, consumer));

  // DEPBAR.LE SB2, N releases at <= N with N from the row, which is the whole
  // reason the interface takes a row and not a wait mask.
  for (int i = 0; i < 3; ++i) {
    resolver->on_control(&state, producer);
  }
  nvarchsim::trace::StaticInstruction depbar = blank_row();
  depbar.klass = nvarchsim::trace::InstructionClass::Barrier;
  depbar.depbar_barrier = 2;
  depbar.depbar_threshold = 2;
  NVARCHSIM_CHECK(failures, !resolver->can_issue(state, depbar));
  depbar.depbar_threshold = 3;
  NVARCHSIM_CHECK(failures, resolver->can_issue(state, depbar));

  // The oracle answers the same question with true and keeps the same counters,
  // so the two resolvers over one trace differ in stalls and in nothing else.
  nvarchsim::model::OracleResolverFactory oracle_factory;
  std::unique_ptr<DependenceResolver> oracle = oracle_factory.create(config);
  NVARCHSIM_CHECK(failures, oracle->can_issue(state, waits_on(2)));
  DependenceState oracle_state;
  nvarchsim::model::reset_dependence_state(&oracle_state);
  oracle->on_control(&oracle_state, producer);
  NVARCHSIM_CHECK(failures, oracle_state.counter[2] == 1);
}

void read_and_write_barriers_are_separate(Failures& failures) {
  nvarchsim::support::ConfigTree config;
  nvarchsim::model::ControlBitResolverFactory factory;
  std::unique_ptr<DependenceResolver> resolver = factory.create(config);

  DependenceState state;
  nvarchsim::model::reset_dependence_state(&state);

  // One producer names both: counter 0 falls at write-back, counter 1 at
  // register read. Collapsing the two would hold the WAR consumer until the
  // result was produced.
  resolver->on_control(&state, produces(0, 1));
  NVARCHSIM_CHECK(failures, !resolver->can_issue(state, waits_on(1)));
  resolver->on_sources_read(&state, 1);
  NVARCHSIM_CHECK(failures, resolver->can_issue(state, waits_on(1)));
  NVARCHSIM_CHECK(failures, !resolver->can_issue(state, waits_on(0)));
  resolver->on_write_back(&state, 0);
  NVARCHSIM_CHECK(failures, resolver->can_issue(state, waits_on(0)));
}

void stall_and_yield_timing(Failures& failures) {
  struct Row {
    std::uint8_t stall;
    std::uint8_t yield_encoded;
    std::uint32_t base_opcode;
    nvarchsim::engine::Cycle ready_after;  // cycles past the issue cycle
  };
  // The combinations of spec-04 section 5, including the two that never appear
  // in compiler output and whose rules exist only here, and the section 7 case
  // where the instruction rather than the bit asks for the pass-over.
  const Row rows[] = {
      {0, 0, 0, 2},   // yield, no stall: excluded from the next cycle
      {3, 0, 0, 3},   // stall three, then yield: the stall is the binding term
      {1, 0, 0, 2},   // the yield and the stall interact only at zero and one
      {5, 1, 0, 5},   // stall five, stay on this warp
      {0, 1, 0, 1},   // effective stall one, not zero
      {13, 1, 0, 2},  // effective stall two, not thirteen
      // YIELD with the bit saying not to yield. A model reading only bit 109
      // would leave this warp eligible the very next cycle.
      {0, 1, nvarchsim::model::kOpcodeYield, 2},
  };
  for (std::size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); ++i) {
    nvarchsim::trace::StaticInstruction row = blank_row();
    row.stall_count = rows[i].stall;
    row.yield_encoded = rows[i].yield_encoded;
    row.base_opcode = rows[i].base_opcode;
    if (rows[i].base_opcode == nvarchsim::model::kOpcodeYield) {
      row.klass = nvarchsim::trace::InstructionClass::Branch;  // spec-01 section 6
    }

    WarpSlot slot;
    const nvarchsim::engine::Cycle issued_at = 100;
    slot.note_issue(issued_at, row);
    NVARCHSIM_CHECK_MSG(failures, slot.issue_ready_at() == issued_at + rows[i].ready_after,
                        std::to_string(rows[i].stall) + "/" +
                            std::to_string(rows[i].yield_encoded) + " ready at " +
                            std::to_string(slot.issue_ready_at()));
    // The architectural counter is the encoded value the rules produced, and it
    // is decremented every cycle rather than every wake.
    const std::uint8_t effective = nvarchsim::model::effective_stall(row);
    NVARCHSIM_CHECK(failures, slot.state_at(issued_at).stall == effective);
    NVARCHSIM_CHECK(failures, slot.state_at(issued_at + effective).stall == 0);
  }
}

void async_copy_groups_retire_in_order(Failures& failures) {
  nvarchsim::model::AsyncCopyState state;
  nvarchsim::model::reset_async_copy_state(&state);

  const std::uint8_t first = nvarchsim::model::async_copy_open(&state);
  NVARCHSIM_CHECK(failures, nvarchsim::model::async_copy_close(&state));
  const std::uint8_t second = nvarchsim::model::async_copy_open(&state);
  NVARCHSIM_CHECK(failures, nvarchsim::model::async_copy_close(&state));
  NVARCHSIM_CHECK(failures, first != second);
  NVARCHSIM_CHECK(failures, nvarchsim::model::async_copy_closed_groups(state) == 2);

  // The second group draining first releases nothing: a wait for "at most one
  // group outstanding" is a statement about the oldest, and a set would answer
  // it wrongly here.
  nvarchsim::model::async_copy_complete(&state, second);
  NVARCHSIM_CHECK(failures, nvarchsim::model::async_copy_closed_groups(state) == 2);
  nvarchsim::model::async_copy_complete(&state, first);
  NVARCHSIM_CHECK(failures, nvarchsim::model::async_copy_closed_groups(state) == 0);
}

void completed_and_empty_async_groups_retire_when_closed(Failures& failures) {
  nvarchsim::model::AsyncCopyState state;
  nvarchsim::model::reset_async_copy_state(&state);

  const std::uint8_t completed = nvarchsim::model::async_copy_open(&state);
  nvarchsim::model::async_copy_complete(&state, completed);
  NVARCHSIM_CHECK(failures, nvarchsim::model::async_copy_close(&state));
  NVARCHSIM_CHECK(failures,
                  nvarchsim::model::async_copy_closed_groups(state) == 0);

  NVARCHSIM_CHECK(failures, nvarchsim::model::async_copy_close(&state));
  NVARCHSIM_CHECK(failures,
                  nvarchsim::model::async_copy_closed_groups(state) == 0);
}

}  // namespace

int main() {
  Failures failures;
  counter_arithmetic(failures);
  read_and_write_barriers_are_separate(failures);
  stall_and_yield_timing(failures);
  async_copy_groups_retire_in_order(failures);
  completed_and_empty_async_groups_retire_when_closed(failures);
  return failures.report("model/sm-dependence");
}
