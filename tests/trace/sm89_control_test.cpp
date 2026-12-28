// Subject: the sm_89 control extractor decodes and re-encodes exactly.
//
// Every word here is built bit by bit from the absolute positions spec-01
// s.6.1 states, by the composer below, which knows only "set bit n of the
// 128-bit word". encode_sm89_control is never used to build an input. A test
// that round-trips through one composer establishes that the composer is
// self-consistent and nothing else, which is the vacuity spec-01 section 8
// names for this row.
//
// The sweep is over all 2^20 regions rather than over the thirty-two low-field
// values alone. DR-0023's claim is that the six fields map one to one and onto
// the twenty bits, and onto is the half that fails silently: an encoding no
// field set reaches is an encoding a reader decodes to fields that will not
// re-encode to it.

#include <cstdint>
#include <string>
#include <vector>

#include "check.h"
#include "trace/sm89_control.h"
#include "trace/trace_seam.h"

using nvarchsim::test::Failures;
using nvarchsim::trace::ControlFields;
using nvarchsim::trace::ControlStatistics;
using nvarchsim::trace::RawWord;
using nvarchsim::trace::StaticInstruction;
using nvarchsim::trace::StaticTables;

namespace {

RawWord zero_word() {
  RawWord word;
  for (std::size_t i = 0; i < sizeof(word.byte); ++i) {
    word.byte[i] = 0;
  }
  return word;
}

void set_bit(RawWord* word, unsigned bit) {
  word->byte[bit / 8] = static_cast<std::uint8_t>(word->byte[bit / 8] | (1u << (bit % 8)));
}

bool get_bit(const RawWord& word, unsigned bit) {
  return (word.byte[bit / 8] & (1u << (bit % 8))) != 0;
}

// The whole independence of this file rests on this function and on the six
// absolute positions its callers pass it.
void place(RawWord* word, unsigned first_bit, unsigned width, std::uint32_t value) {
  for (unsigned i = 0; i < width; ++i) {
    if (((value >> i) & 1u) != 0) {
      set_bit(word, first_bit + i);
    }
  }
}

std::uint32_t gather(const RawWord& word, unsigned first_bit, unsigned width) {
  std::uint32_t value = 0;
  for (unsigned i = 0; i < width; ++i) {
    if (get_bit(word, first_bit + i)) {
      value |= 1u << i;
    }
  }
  return value;
}

// spec-01 s.6.1, read left to right off the bit diagram.
RawWord compose_by_hand(const ControlFields& fields) {
  RawWord word = zero_word();
  place(&word, 105, 4, fields.stall_count);
  place(&word, 109, 1, fields.yield_encoded);
  place(&word, 110, 3, fields.write_barrier);
  place(&word, 113, 3, fields.read_barrier);
  place(&word, 116, 6, fields.wait_mask);
  place(&word, 122, 3, fields.reuse_mask);
  return word;
}

std::string field_report(const ControlFields& fields) {
  return "stall " + std::to_string(fields.stall_count) + " yield " +
         std::to_string(fields.yield_encoded) + " wb " + std::to_string(fields.write_barrier) +
         " rb " + std::to_string(fields.read_barrier) + " wait " +
         std::to_string(fields.wait_mask) + " reuse " + std::to_string(fields.reuse_mask);
}

// Each of the twenty bits alone, so that a field moved by one position fails
// here with the position named rather than only inside the sweep.
void check_positions(Failures& failures) {
  struct Placement {
    const char* name;
    unsigned first_bit;
    unsigned width;
  };
  const Placement placements[] = {
      {"stall_count", 105, 4}, {"yield_encoded", 109, 1}, {"write_barrier", 110, 3},
      {"read_barrier", 113, 3}, {"wait_mask", 116, 6},    {"reuse_mask", 122, 3},
  };

  for (const Placement& placement : placements) {
    for (unsigned i = 0; i < placement.width; ++i) {
      RawWord word = zero_word();
      set_bit(&word, placement.first_bit + i);
      const ControlFields decoded =
          nvarchsim::trace::decode_sm89_control(nvarchsim::trace::control_region_of(word));
      const std::uint32_t expected = 1u << i;
      const std::string where =
          std::string(placement.name) + " bit " + std::to_string(placement.first_bit + i);
      std::uint32_t sum = decoded.stall_count;
      sum += decoded.yield_encoded;
      sum += decoded.write_barrier;
      sum += decoded.read_barrier;
      sum += decoded.wait_mask;
      sum += decoded.reuse_mask;
      NVARCHSIM_CHECK_MSG(failures, sum == expected, where + " reached more than its own field: " +
                                                         field_report(decoded));
    }
  }
}

// The sweep. Decode against an independent extraction of the same word, then
// re-encode and compare against the region the word was built from.
void check_round_trip(Failures& failures) {
  int reported = 0;
  for (std::uint32_t region = 0; region < (1u << 20); ++region) {
    RawWord word = zero_word();
    place(&word, 105, 20, region);

    const std::uint32_t read_back = nvarchsim::trace::control_region_of(word);
    const ControlFields decoded = nvarchsim::trace::decode_sm89_control(read_back);
    const std::uint32_t re_encoded = nvarchsim::trace::encode_sm89_control(decoded);

    const bool agrees = read_back == region && re_encoded == region &&
                        decoded.stall_count == gather(word, 105, 4) &&
                        decoded.yield_encoded == gather(word, 109, 1) &&
                        decoded.write_barrier == gather(word, 110, 3) &&
                        decoded.read_barrier == gather(word, 113, 3) &&
                        decoded.wait_mask == gather(word, 116, 6) &&
                        decoded.reuse_mask == gather(word, 122, 3);
    if (!agrees && reported < 8) {
      ++reported;
      NVARCHSIM_CHECK_MSG(failures, agrees,
                          "region 0x" + std::to_string(region) + " decoded as " +
                              field_report(decoded) + ", re-encoded to 0x" +
                              std::to_string(re_encoded));
    }
  }
}

// The thirty-two low-field values, stated on their own because they are what
// AC-1 and DR-0023 name and because the two combinations of spec-01 s.6.2 are
// among them. The upper fields carry a value that is not all-zero and not
// all-ones, so a decode that dropped the low field into a neighbour is visible.
void check_low_field_values(Failures& failures) {
  for (std::uint32_t stall = 0; stall < 16; ++stall) {
    for (std::uint32_t yield = 0; yield < 2; ++yield) {
      ControlFields fields;
      fields.stall_count = static_cast<std::uint8_t>(stall);
      fields.yield_encoded = static_cast<std::uint8_t>(yield);
      fields.write_barrier = 5;
      fields.read_barrier = 2;
      fields.wait_mask = 0x2A;
      fields.reuse_mask = 6;

      const RawWord word = compose_by_hand(fields);
      const std::uint32_t region = nvarchsim::trace::control_region_of(word);
      const ControlFields decoded = nvarchsim::trace::decode_sm89_control(region);
      NVARCHSIM_CHECK_MSG(failures,
                          decoded.stall_count == fields.stall_count &&
                              decoded.yield_encoded == fields.yield_encoded &&
                              decoded.write_barrier == fields.write_barrier &&
                              decoded.read_barrier == fields.read_barrier &&
                              decoded.wait_mask == fields.wait_mask &&
                              decoded.reuse_mask == fields.reuse_mask,
                          "low field " + std::to_string(stall) + "/" + std::to_string(yield) +
                              " decoded as " + field_report(decoded));
      NVARCHSIM_CHECK(failures, nvarchsim::trace::encode_sm89_control(decoded) == region);
    }
  }
}

// spec-01 s.6.3: bits 127-125 are outside the round trip and are checked
// separately, which is what accounts for all twenty-three bits of the region.
void check_reserved_bits(Failures& failures) {
  ControlFields fields;
  fields.stall_count = 9;
  fields.yield_encoded = 1;
  fields.write_barrier = 7;
  fields.read_barrier = 7;
  fields.wait_mask = 0;
  fields.reuse_mask = 0;
  const RawWord clean = compose_by_hand(fields);
  NVARCHSIM_CHECK(failures, nvarchsim::trace::control_reserved_of(clean) == 0);

  for (unsigned bit = 125; bit <= 127; ++bit) {
    RawWord dirty = clean;
    set_bit(&dirty, bit);
    const std::uint8_t reserved = nvarchsim::trace::control_reserved_of(dirty);
    NVARCHSIM_CHECK_MSG(failures, reserved == (1u << (bit - 125)),
                        "bit " + std::to_string(bit) + " read back as " + std::to_string(reserved));
    NVARCHSIM_CHECK_MSG(failures,
                        nvarchsim::trace::control_region_of(dirty) ==
                            nvarchsim::trace::control_region_of(clean),
                        "bit " + std::to_string(bit) + " moved the twenty-bit region");
  }
}

StaticInstruction control_row(std::uint8_t stall, std::uint8_t yield, std::uint8_t reuse) {
  StaticInstruction row;
  row.function_id = 0;
  row.pc_offset = 0;
  row.base_opcode = 0;
  row.klass = nvarchsim::trace::InstructionClass::FixedLatency;
  row.stall_count = stall;
  row.yield_encoded = yield;
  row.write_barrier = 7;
  row.read_barrier = 7;
  row.wait_mask = 0;
  row.reuse_mask = reuse;
  row.depbar_barrier = 7;
  row.depbar_threshold = 0;
  row.space = nvarchsim::trace::MemorySpace::None;
  row.access = nvarchsim::trace::AccessKind::None;
  row.access_width_log2 = 0;
  row.async_group_op = 0;
  row.predicate_register = 8;
  row.predicate_negate = 0;
  row.predicate_uniform = 0;
  row.dst_count = 0;
  row.src_count = 0;
  row.branch_target_pc = 0xFFFFFFFFu;
  row.spinloop_region = 0xFFFFu;
  row.spinloop_role = 0;
  row.subcore_rule = 1;
  for (int i = 0; i < 2; ++i) {
    row.dst[i].kind = nvarchsim::trace::OperandKind::None;
    row.dst[i].index = 0;
    row.dst[i].width_regs = 0;
    row.dst[i].value = 0;
  }
  for (int i = 0; i < 6; ++i) {
    row.src[i].kind = nvarchsim::trace::OperandKind::None;
    row.src[i].index = 0;
    row.src[i].width_regs = 0;
    row.src[i].value = 0;
  }
  return row;
}

// spec-01 s.6.2 rejects neither never-emitted combination and requires the
// count to be reported. The count has to come from a counter a container
// containing them increments, so the table below contains them.
void check_statistics(Failures& failures) {
  std::vector<StaticInstruction> rows;
  rows.push_back(control_row(0, 1, 0));   // stall 0 with the yield bit set
  rows.push_back(control_row(13, 1, 0));  // stall 12-15 with the yield bit set
  rows.push_back(control_row(15, 1, 0));
  rows.push_back(control_row(0, 0, 4));  // a reuse flag on a yielding instruction
  rows.push_back(control_row(3, 1, 2));  // neither

  StaticTables tables;
  tables.functions = nullptr;
  tables.function_count = 0;
  tables.allocations = nullptr;
  tables.allocation_count = 0;
  tables.instructions = rows.data();
  tables.instruction_count = rows.size();
  tables.spinloop_regions = nullptr;
  tables.spinloop_region_count = 0;

  const ControlStatistics stats = nvarchsim::trace::scan_control_statistics(tables);
  NVARCHSIM_CHECK(failures, stats.rows == 5);
  NVARCHSIM_CHECK_MSG(failures, stats.stall_zero_yield_set == 1,
                      "counted " + std::to_string(stats.stall_zero_yield_set));
  NVARCHSIM_CHECK_MSG(failures, stats.stall_high_yield_set == 2,
                      "counted " + std::to_string(stats.stall_high_yield_set));
  NVARCHSIM_CHECK_MSG(failures, stats.reuse_on_yielding == 1,
                      "counted " + std::to_string(stats.reuse_on_yielding));

  // The counter has to be reached by content rather than be a constant, so an
  // otherwise identical table without those rows must report zero.
  std::vector<StaticInstruction> ordinary;
  ordinary.push_back(control_row(3, 1, 2));
  tables.instructions = ordinary.data();
  tables.instruction_count = ordinary.size();
  const ControlStatistics quiet = nvarchsim::trace::scan_control_statistics(tables);
  NVARCHSIM_CHECK(failures, quiet.stall_zero_yield_set == 0 && quiet.stall_high_yield_set == 0 &&
                                quiet.reuse_on_yielding == 0);
}

void check_mismatch_detail(Failures& failures) {
  ControlFields stored;
  stored.stall_count = 4;
  stored.yield_encoded = 1;
  stored.write_barrier = 7;
  stored.read_barrier = 3;
  stored.wait_mask = 0;
  stored.reuse_mask = 0;
  ControlFields from_raw = stored;
  from_raw.read_barrier = 5;

  const std::string detail = nvarchsim::trace::describe_control_mismatch(stored, from_raw);
  NVARCHSIM_CHECK_MSG(failures, detail == "read_barrier is 3, raw word holds 5", detail);
}

}  // namespace

int main() {
  Failures failures;
  check_positions(failures);
  check_round_trip(failures);
  check_low_field_values(failures);
  check_reserved_bits(failures);
  check_statistics(failures);
  check_mismatch_detail(failures);
  return failures.report("trace-sm89-control");
}
