#include "trace/sm120_control.h"

namespace nvarchsim {
namespace trace {

std::uint32_t sm120_control_region_of(const RawWord& word) {
  std::uint32_t region = static_cast<std::uint32_t>((word.byte[13] >> 1) & 0x7Fu);
  region |= static_cast<std::uint32_t>(word.byte[14]) << 7;
  region |= static_cast<std::uint32_t>(word.byte[15] & 0x1Fu) << 15;
  return region;
}

std::uint8_t sm120_control_reserved_of(const RawWord& word) {
  return static_cast<std::uint8_t>((word.byte[15] >> 5) & 0x07u);
}

ControlFields decode_sm120_control(std::uint32_t region) {
  ControlFields fields;
  fields.stall_count = static_cast<std::uint8_t>(region & 0x0Fu);
  fields.yield_encoded = static_cast<std::uint8_t>((region >> 4) & 0x01u);
  fields.write_barrier = static_cast<std::uint8_t>((region >> 5) & 0x07u);
  fields.read_barrier = static_cast<std::uint8_t>((region >> 8) & 0x07u);
  fields.wait_mask = static_cast<std::uint8_t>((region >> 11) & 0x3Fu);
  fields.reuse_mask = static_cast<std::uint8_t>((region >> 17) & 0x07u);
  return fields;
}

std::uint32_t encode_sm120_control(const ControlFields& fields) {
  std::uint32_t region = static_cast<std::uint32_t>(fields.stall_count & 0x0Fu);
  region |= static_cast<std::uint32_t>(fields.yield_encoded & 0x01u) << 4;
  region |= static_cast<std::uint32_t>(fields.write_barrier & 0x07u) << 5;
  region |= static_cast<std::uint32_t>(fields.read_barrier & 0x07u) << 8;
  region |= static_cast<std::uint32_t>(fields.wait_mask & 0x3Fu) << 11;
  region |= static_cast<std::uint32_t>(fields.reuse_mask & 0x07u) << 17;
  return region;
}

}  // namespace trace
}  // namespace nvarchsim
