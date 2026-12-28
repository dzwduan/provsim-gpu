#include <cstddef>
#include <cstdint>
#include <memory>

#include "check.h"
#include "model/sm_parameters.h"
#include "model/sm_register_file.h"
#include "model/sm_stats.h"
#include "sm_test_support.h"

// spec-04 section 11's committed rows for the register file and its cache: the
// bubbles a bank conflict injects, the port count the sweep varies, the rule
// that makes the cache a bypass of the previous read rather than a small cache,
// and the counter that says a cached value survived a yield.

namespace {

using nvarchsim::model::BankedRegisterFile;
using nvarchsim::model::OperandRead;
using nvarchsim::model::SmParameters;
using nvarchsim::model::SmStats;
using nvarchsim::model_test::blank_row;
using nvarchsim::model_test::reg_operand;
using nvarchsim::test::Failures;

// Two banks and one read port each, the geometry section 7 states for compute
// capability 8.9. The port count is the one the sweep moves.
SmParameters geometry(std::uint32_t ports_per_bank) {
  SmParameters parameters;
  parameters.rf_banks = 2;
  parameters.rf_read_ports_per_bank = ports_per_bank;
  parameters.operand_read_cycles = 3;
  parameters.allocate_lookahead_cycles = 3;
  parameters.rfc_sub_entries = 3;
  return parameters;
}

// A fixed-latency row reading the named registers as its regular sources, with
// the compiler's reuse flags in operand order.
nvarchsim::trace::StaticInstruction reads(const std::uint8_t* regs, std::uint8_t count,
                                          std::uint8_t reuse_mask) {
  nvarchsim::trace::StaticInstruction row = blank_row();
  row.src_count = count;
  for (std::uint8_t i = 0; i < count; ++i) {
    row.src[i] = reg_operand(regs[i], 1);
  }
  row.reuse_mask = reuse_mask;
  return row;
}

// Reserves the row's reads at `at` and returns the bubbles the banks injected.
std::uint32_t issue_read(BankedRegisterFile& file, const nvarchsim::trace::StaticInstruction& row,
                         nvarchsim::engine::Cycle at, SmStats* stats) {
  OperandRead operands[nvarchsim::model::kMaxOperandReads];
  const std::size_t count =
      nvarchsim::model::collect_operand_reads(row, operands, nvarchsim::model::kMaxOperandReads);
  return file.reserve(at, 0, operands, count, stats);
}

void bank_conflicts_cost_one_cycle_each(Failures& failures) {
  // Registers 2 and 4 are both even and share bank 0, so one port serves them
  // in two cycles and the second is the bubble. The same row over two banks
  // costs none, which is what makes this a property of the banking rather than
  // of the operand count.
  const std::uint8_t two_same_bank[] = {2, 4};
  const std::uint8_t two_split[] = {2, 3};
  const std::uint8_t three_same_bank[] = {2, 4, 6};

  SmStats stats;
  BankedRegisterFile file;
  file.configure(geometry(1));
  NVARCHSIM_CHECK(failures, issue_read(file, reads(two_split, 2, 0), 100, &stats) == 0);
  NVARCHSIM_CHECK(failures, issue_read(file, reads(two_same_bank, 2, 0), 200, &stats) == 1);
  NVARCHSIM_CHECK(failures, issue_read(file, reads(three_same_bank, 3, 0), 300, &stats) == 2);
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kRegisterFileBankConflictBubbles) == 3);

  // Three reads fill one bank's whole fixed read window. The next row cannot
  // reserve the same window, but it can reserve once three slots are visible.
  OperandRead operands[nvarchsim::model::kMaxOperandReads];
  const nvarchsim::trace::StaticInstruction row = reads(three_same_bank, 3, 0);
  const std::size_t count =
      nvarchsim::model::collect_operand_reads(row, operands, nvarchsim::model::kMaxOperandReads);
  NVARCHSIM_CHECK(failures, !file.can_reserve(300, 0, operands, count));
  NVARCHSIM_CHECK(failures, file.can_reserve(303, 0, operands, count));

  // The second port is the sweep's other value. Two reads on one bank now
  // finish together and three still owe two cycles, so the sweep is a change in
  // the model and not in a constant nothing reads.
  SmStats wide_stats;
  BankedRegisterFile wide;
  wide.configure(geometry(2));
  NVARCHSIM_CHECK(failures, issue_read(wide, reads(two_same_bank, 2, 0), 100, &wide_stats) == 0);
  NVARCHSIM_CHECK(failures, issue_read(wide, reads(three_same_bank, 3, 0), 200, &wide_stats) == 1);
}

void duplicate_reads_and_bank_windows_match_the_measured_stream(Failures& failures) {
  SmStats duplicate_stats;
  BankedRegisterFile duplicate;
  duplicate.configure(geometry(1));
  const std::uint8_t one_register[] = {2, 2, 2};
  NVARCHSIM_CHECK(
      failures,
      issue_read(duplicate, reads(one_register, 3, 0), 100, &duplicate_stats) == 0);
  NVARCHSIM_CHECK(failures,
                  duplicate_stats.value(SmStats::kRegisterFilePortReads) == 1);

  // Consecutive 2-1 and 1-2 bank distributions overlap their reads inside the
  // three-cycle windows. Treating each row as one contiguous busiest-bank
  // reservation would make the second row start a cycle later.
  SmStats window_stats;
  BankedRegisterFile window;
  window.configure(geometry(1));
  const std::uint8_t bank_zero_heavy[] = {2, 4, 3};
  const std::uint8_t bank_one_heavy[] = {2, 3, 5};
  OperandRead first[nvarchsim::model::kMaxOperandReads];
  OperandRead second[nvarchsim::model::kMaxOperandReads];
  const nvarchsim::trace::StaticInstruction first_row = reads(bank_zero_heavy, 3, 0);
  const nvarchsim::trace::StaticInstruction second_row = reads(bank_one_heavy, 3, 0);
  const std::size_t first_count = nvarchsim::model::collect_operand_reads(
      first_row, first, nvarchsim::model::kMaxOperandReads);
  const std::size_t second_count = nvarchsim::model::collect_operand_reads(
      second_row, second, nvarchsim::model::kMaxOperandReads);
  NVARCHSIM_CHECK(failures, window.can_reserve(100, 0, first, first_count));
  window.reserve(100, 0, first, first_count, &window_stats);
  NVARCHSIM_CHECK(failures, window.can_reserve(101, 0, second, second_count));
  window.reserve(101, 0, second, second_count, &window_stats);
  NVARCHSIM_CHECK(failures, window.can_reserve(102, 0, first, first_count));
  window.reserve(102, 0, first, first_count, &window_stats);
  NVARCHSIM_CHECK(failures, window.can_reserve(103, 0, second, second_count));
  window.reserve(103, 0, second, second_count, &window_stats);
  NVARCHSIM_CHECK(failures, !window.can_reserve(104, 0, first, first_count));
  NVARCHSIM_CHECK(failures, window.can_reserve(105, 0, first, first_count));
}

void cache_is_a_bypass_and_not_a_cache(Failures& failures) {
  SmStats stats;
  BankedRegisterFile file;
  file.configure(geometry(1));

  const std::uint8_t pair_on_one_bank[] = {2, 4};
  const std::uint8_t intruder[] = {8, 4};

  // Position 0 carries the reuse flag, so register 2 stays in bank 0's first
  // sub-entry and the next read of it takes no port. The conflict against
  // register 4 disappears with it, which is the cost the cache removes and the
  // reason the whole structure is worth 8 points of MAPE.
  NVARCHSIM_CHECK(failures, issue_read(file, reads(pair_on_one_bank, 2, 0x1), 100, &stats) == 1);
  NVARCHSIM_CHECK(failures, issue_read(file, reads(pair_on_one_bank, 2, 0x1), 200, &stats) == 0);
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kRegisterFileCacheHits) == 1);

  // Any read reaching the same bank and operand position takes the value away,
  // whether or not it wanted it or hit on it. An implementation that held the
  // value until capacity evicted it would hit on the last line here, and the
  // bubble would not come back.
  NVARCHSIM_CHECK(failures, issue_read(file, reads(intruder, 2, 0x0), 300, &stats) == 1);
  NVARCHSIM_CHECK(failures, issue_read(file, reads(pair_on_one_bank, 2, 0x1), 400, &stats) == 1);
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kRegisterFileCacheHits) == 1);
  // Two entries were taken away: the one the second row hit on and refilled,
  // and the one the intruder displaced.
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kRegisterFileCacheInvalidations) == 2);

  // Sub-entries are per operand position, so the same register read at another
  // position is a different entry and does not hit the one filled at position 0.
  SmStats position_stats;
  BankedRegisterFile positions;
  positions.configure(geometry(1));
  const std::uint8_t at_position_zero[] = {2, 5};
  const std::uint8_t at_position_one[] = {5, 2};
  NVARCHSIM_CHECK(failures, issue_read(positions, reads(at_position_zero, 2, 0x1), 100,
                                       &position_stats) == 0);
  NVARCHSIM_CHECK(failures, issue_read(positions, reads(at_position_one, 2, 0x2), 200,
                                       &position_stats) == 0);
  NVARCHSIM_CHECK(failures, position_stats.value(SmStats::kRegisterFileCacheHits) == 0);

  // A 64-bit operand group is one entry wide in the file and two registers in
  // the banks, so it is never cached and it costs one cycle on each of two
  // banks rather than two on one.
  SmStats wide_stats;
  BankedRegisterFile wide;
  wide.configure(geometry(1));
  nvarchsim::trace::StaticInstruction pair = blank_row();
  pair.src_count = 1;
  pair.src[0] = reg_operand(2, 2);
  pair.reuse_mask = 0x1;
  NVARCHSIM_CHECK(failures, issue_read(wide, pair, 100, &wide_stats) == 0);
  const std::uint8_t single[] = {2};
  NVARCHSIM_CHECK(failures, issue_read(wide, reads(single, 1, 0x1), 200, &wide_stats) == 0);
  NVARCHSIM_CHECK(failures, wide_stats.value(SmStats::kRegisterFileCacheHits) == 0);
}

void a_hit_across_a_yield_is_reported(Failures& failures) {
  // Measured compiler streams do not request reuse across a yield. This
  // synthetic sequence checks both sides of the observation so the counter is
  // neither permanently zero nor charged to ordinary hits.
  SmStats stats;
  BankedRegisterFile file;
  file.configure(geometry(1));

  const std::uint8_t producer[] = {2, 5};
  const std::uint8_t consumer[] = {2, 7};
  issue_read(file, reads(producer, 2, 0x1), 100, &stats);
  issue_read(file, reads(consumer, 2, 0x1), 200, &stats);
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kRegisterFileCacheHits) == 1);
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kRegisterFileCacheHitsAcrossYield) == 0);

  file.note_yield();
  issue_read(file, reads(consumer, 2, 0x1), 300, &stats);
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kRegisterFileCacheHits) == 2);
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kRegisterFileCacheHitsAcrossYield) == 1);
}

void the_zero_cost_file_measures_the_banking(Failures& failures) {
  // The other selectable file is not a faster model of the same thing: it is
  // the port study's ideal column, and its cache counters stay at zero so a
  // report cannot read it as a cache that always hits.
  SmStats stats;
  nvarchsim::model::ZeroCostRegisterFile file;
  file.configure(geometry(1));

  const std::uint8_t three_same_bank[] = {2, 4, 6};
  const nvarchsim::trace::StaticInstruction row = reads(three_same_bank, 3, 0x7);
  OperandRead operands[nvarchsim::model::kMaxOperandReads];
  const std::size_t count =
      nvarchsim::model::collect_operand_reads(row, operands, nvarchsim::model::kMaxOperandReads);
  NVARCHSIM_CHECK(failures, file.can_reserve(100, 0, operands, count));
  NVARCHSIM_CHECK(failures, file.reserve(100, 0, operands, count, &stats) == 0);
  NVARCHSIM_CHECK(failures, file.can_reserve(100, 0, operands, count));
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kRegisterFileCacheHits) == 0);
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kRegisterFilePortReads) == 0);
}

void only_regular_registers_take_ports(Failures& failures) {
  // Uniform, predicate, immediate and constant sources are not in this file.
  // Counting them would charge a row like IMAD R0, R2, c[0][0], RZ a port it
  // never uses, and the constant source is exactly the one the issue stage
  // handles somewhere else.
  nvarchsim::trace::StaticInstruction row = blank_row();
  row.src_count = 4;
  row.src[0] = reg_operand(2, 1);
  row.src[1].kind = nvarchsim::trace::OperandKind::ConstBank;
  row.src[1].index = 0;
  row.src[1].width_regs = 0;
  row.src[1].value = 16;
  row.src[2].kind = nvarchsim::trace::OperandKind::UniformReg;
  row.src[2].index = 4;
  row.src[2].width_regs = 1;
  row.src[2].value = 0;
  row.src[3] = reg_operand(4, 1);

  OperandRead operands[nvarchsim::model::kMaxOperandReads];
  const std::size_t count =
      nvarchsim::model::collect_operand_reads(row, operands, nvarchsim::model::kMaxOperandReads);
  NVARCHSIM_CHECK(failures, count == 2);
  NVARCHSIM_CHECK(failures, operands[0].reg == 2 && operands[0].position == 0);
  // Position is the regular-source position and not the operand index, which is
  // what makes the reuse mask's bit i line up with the entry it fills.
  NVARCHSIM_CHECK(failures, operands[1].reg == 4 && operands[1].position == 1);
}

}  // namespace

int main() {
  Failures failures;
  bank_conflicts_cost_one_cycle_each(failures);
  duplicate_reads_and_bank_windows_match_the_measured_stream(failures);
  cache_is_a_bypass_and_not_a_cache(failures);
  a_hit_across_a_yield_is_reported(failures);
  the_zero_cost_file_measures_the_banking(failures);
  only_regular_registers_take_ports(failures);
  return failures.report("model/sm-register-file");
}
