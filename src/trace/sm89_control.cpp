#include "trace/sm89_control.h"

#include <sstream>

namespace nvarchsim {
namespace trace {

namespace {

// Field offsets within the twenty-bit region, which is bit 105 of the word at
// position 0. Written as offsets from the region rather than from the word so
// that the widths below add to twenty in one place and the reader can see they
// tile it: 4 + 1 + 3 + 3 + 6 + 3.
constexpr unsigned kStallShift = 0;   // word bits 108-105
constexpr unsigned kYieldShift = 4;   // word bit 109
constexpr unsigned kWriteShift = 5;   // word bits 112-110
constexpr unsigned kReadShift = 8;    // word bits 115-113
constexpr unsigned kWaitShift = 11;   // word bits 121-116
constexpr unsigned kReuseShift = 17;  // word bits 124-122

constexpr std::uint32_t kStallMask = 0xFu;
constexpr std::uint32_t kYieldMask = 0x1u;
constexpr std::uint32_t kBarrierMask = 0x7u;
constexpr std::uint32_t kWaitMask = 0x3Fu;
constexpr std::uint32_t kReuseMask = 0x7u;

std::uint32_t high_three_bytes(const RawWord& word) {
  // Bits 127-104. The region and the three reserved bits are entirely inside
  // these three bytes, so the whole extraction is one shift away from here.
  return (static_cast<std::uint32_t>(word.byte[15]) << 16) |
         (static_cast<std::uint32_t>(word.byte[14]) << 8) |
         static_cast<std::uint32_t>(word.byte[13]);
}

void append_term(std::ostringstream& out, bool& first, const char* name, unsigned stored,
                 unsigned from_raw) {
  if (stored == from_raw) {
    return;
  }
  if (!first) {
    out << ", ";
  }
  first = false;
  out << name << " is " << stored << ", raw word holds " << from_raw;
}

}  // namespace

std::uint32_t control_region_of(const RawWord& word) {
  return (high_three_bytes(word) >> 1) & 0xFFFFFu;
}

std::uint8_t control_reserved_of(const RawWord& word) {
  return static_cast<std::uint8_t>((high_three_bytes(word) >> 21) & 0x7u);
}

ControlFields decode_sm89_control(std::uint32_t region) {
  ControlFields fields;
  fields.stall_count = static_cast<std::uint8_t>((region >> kStallShift) & kStallMask);
  fields.yield_encoded = static_cast<std::uint8_t>((region >> kYieldShift) & kYieldMask);
  fields.write_barrier = static_cast<std::uint8_t>((region >> kWriteShift) & kBarrierMask);
  fields.read_barrier = static_cast<std::uint8_t>((region >> kReadShift) & kBarrierMask);
  fields.wait_mask = static_cast<std::uint8_t>((region >> kWaitShift) & kWaitMask);
  fields.reuse_mask = static_cast<std::uint8_t>((region >> kReuseShift) & kReuseMask);
  return fields;
}

std::uint32_t encode_sm89_control(const ControlFields& fields) {
  std::uint32_t region = 0;
  region |= (static_cast<std::uint32_t>(fields.stall_count) & kStallMask) << kStallShift;
  region |= (static_cast<std::uint32_t>(fields.yield_encoded) & kYieldMask) << kYieldShift;
  region |= (static_cast<std::uint32_t>(fields.write_barrier) & kBarrierMask) << kWriteShift;
  region |= (static_cast<std::uint32_t>(fields.read_barrier) & kBarrierMask) << kReadShift;
  region |= (static_cast<std::uint32_t>(fields.wait_mask) & kWaitMask) << kWaitShift;
  region |= (static_cast<std::uint32_t>(fields.reuse_mask) & kReuseMask) << kReuseShift;
  return region;
}

std::string describe_control_mismatch(const ControlFields& stored, const ControlFields& from_raw) {
  std::ostringstream out;
  bool first = true;
  append_term(out, first, "stall_count", stored.stall_count, from_raw.stall_count);
  append_term(out, first, "yield_encoded", stored.yield_encoded, from_raw.yield_encoded);
  append_term(out, first, "write_barrier", stored.write_barrier, from_raw.write_barrier);
  append_term(out, first, "read_barrier", stored.read_barrier, from_raw.read_barrier);
  append_term(out, first, "wait_mask", stored.wait_mask, from_raw.wait_mask);
  append_term(out, first, "reuse_mask", stored.reuse_mask, from_raw.reuse_mask);
  if (first) {
    // Reached only when a caller asks for the detail of two equal field sets.
    // Saying so is better than an empty detail, which would read as a mismatch
    // whose terms were not computed.
    out << "no control term differs";
  }
  return out.str();
}

ControlStatistics scan_control_statistics(const StaticTables& tables) {
  ControlStatistics stats;
  stats.rows = tables.instruction_count;
  stats.stall_zero_yield_set = 0;
  stats.stall_high_yield_set = 0;
  stats.reuse_on_yielding = 0;
  for (std::size_t i = 0; i < tables.instruction_count; ++i) {
    const StaticInstruction& row = tables.instructions[i];
    if (row.yield_encoded == 1) {
      if (row.stall_count == 0) {
        ++stats.stall_zero_yield_set;
      }
      if (row.stall_count >= 12) {
        ++stats.stall_high_yield_set;
      }
    } else if (row.reuse_mask != 0) {
      ++stats.reuse_on_yielding;
    }
  }
  return stats;
}

}  // namespace trace
}  // namespace nvarchsim
