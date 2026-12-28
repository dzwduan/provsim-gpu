#include "tracer/host/control_decode.h"

#include <string>

#include "support/diagnostic.h"
#include "trace/target.h"

namespace nvarchsim {
namespace tracer {

namespace {

// The three bytes of the 128-bit word that carry the control region, and the
// one bit of byte 13 that does not. Naming them once keeps the four field
// extractions below readable as byte arithmetic rather than as bit indices
// that have to be divided by eight to be checked against spec-01 s.6.1.
//
//   byte 13   bit 0    belongs to the opcode field, not to the region
//             bits 1-4 stall_count            word bits 108-105
//             bit 5    yield_encoded          word bit  109
//             bits 6-7 write_barrier, low 2   word bits 111-110
//   byte 14   bit 0    write_barrier, high 1  word bit  112
//             bits 1-3 read_barrier           word bits 115-113
//             bits 4-7 wait_mask, low 4       word bits 119-116
//   byte 15   bits 0-1 wait_mask, high 2      word bits 121-120
//             bits 2-4 reuse_mask             word bits 124-122
//             bits 5-7 reserved               word bits 127-125
constexpr int kByteLow = 13;
constexpr int kByteMid = 14;
constexpr int kByteHigh = 15;

std::string decimal(unsigned value) { return std::to_string(value); }

ControlFields decode_sm120_control_word(const std::uint8_t* word) {
  ControlFields fields;
  fields.stall_count = static_cast<std::uint8_t>((word[13] >> 1) & 0x0Fu);
  fields.yield_encoded = static_cast<std::uint8_t>((word[13] >> 5) & 0x01u);
  fields.write_barrier = static_cast<std::uint8_t>(
      ((word[13] >> 6) & 0x03u) | ((word[14] & 0x01u) << 2));
  fields.read_barrier = static_cast<std::uint8_t>((word[14] >> 1) & 0x07u);
  fields.wait_mask = static_cast<std::uint8_t>(
      ((word[14] >> 4) & 0x0Fu) | ((word[15] & 0x03u) << 4));
  fields.reuse_mask = static_cast<std::uint8_t>((word[15] >> 2) & 0x07u);
  return fields;
}

std::uint32_t encode_sm120_control_word(const ControlFields& fields) {
  std::uint32_t region = static_cast<std::uint32_t>(fields.stall_count & 0x0Fu);
  region |= static_cast<std::uint32_t>(fields.yield_encoded & 0x01u) << 4;
  region |= static_cast<std::uint32_t>(fields.write_barrier & 0x07u) << 5;
  region |= static_cast<std::uint32_t>(fields.read_barrier & 0x07u) << 8;
  region |= static_cast<std::uint32_t>(fields.wait_mask & 0x3Fu) << 11;
  region |= static_cast<std::uint32_t>(fields.reuse_mask & 0x07u) << 17;
  return region;
}

std::uint32_t sm120_control_region(const std::uint8_t* word) {
  std::uint32_t region = static_cast<std::uint32_t>((word[13] >> 1) & 0x7Fu);
  region |= static_cast<std::uint32_t>(word[14]) << 7;
  region |= static_cast<std::uint32_t>(word[15] & 0x1Fu) << 15;
  return region;
}

std::uint8_t sm120_control_reserved(const std::uint8_t* word) {
  return static_cast<std::uint8_t>((word[15] >> 5) & 0x07u);
}

}  // namespace

ControlFields decode_control(const std::uint8_t* word) {
  const std::uint8_t low = word[kByteLow];
  const std::uint8_t mid = word[kByteMid];
  const std::uint8_t high = word[kByteHigh];

  ControlFields fields;
  fields.stall_count = static_cast<std::uint8_t>((low >> 1) & 0x0Fu);
  fields.yield_encoded = static_cast<std::uint8_t>((low >> 5) & 0x01u);
  fields.write_barrier = static_cast<std::uint8_t>(((low >> 6) & 0x03u) | ((mid & 0x01u) << 2));
  fields.read_barrier = static_cast<std::uint8_t>((mid >> 1) & 0x07u);
  fields.wait_mask = static_cast<std::uint8_t>(((mid >> 4) & 0x0Fu) | ((high & 0x03u) << 4));
  fields.reuse_mask = static_cast<std::uint8_t>((high >> 2) & 0x07u);
  return fields;
}

std::uint32_t encode_control(const ControlFields& fields) {
  // Field positions within the region, which is bit 105 of the word at
  // position 0. Each field is masked to its own width, so a caller holding a
  // stall of 16 in a one-byte carrier cannot overflow it into the yield bit.
  std::uint32_t region = 0;
  region |= static_cast<std::uint32_t>(fields.stall_count & 0x0Fu);
  region |= static_cast<std::uint32_t>(fields.yield_encoded & 0x01u) << 4;
  region |= static_cast<std::uint32_t>(fields.write_barrier & 0x07u) << 5;
  region |= static_cast<std::uint32_t>(fields.read_barrier & 0x07u) << 8;
  region |= static_cast<std::uint32_t>(fields.wait_mask & 0x3Fu) << 11;
  region |= static_cast<std::uint32_t>(fields.reuse_mask & 0x07u) << 17;
  return region;
}

std::uint32_t control_region(const std::uint8_t* word) {
  // Composed from the bytes rather than from the fields, so that the round
  // trip compares two paths through the same sixteen bytes instead of
  // comparing one path with itself.
  std::uint32_t region = static_cast<std::uint32_t>((word[kByteLow] >> 1) & 0x7Fu);
  region |= static_cast<std::uint32_t>(word[kByteMid]) << 7;
  region |= static_cast<std::uint32_t>(word[kByteHigh] & 0x1Fu) << 15;
  return region;
}

std::uint8_t control_reserved(const std::uint8_t* word) {
  return static_cast<std::uint8_t>((word[kByteHigh] >> 5) & 0x07u);
}

support::Status verify_control(const std::uint8_t* word, ControlFields* out) {
  const std::uint8_t reserved = control_reserved(word);
  if (reserved != 0) {
    return support::Status::error(
        support::diagnostic_id::kReservedValue,
        "bits 127-125 of the encoded word hold " + decimal(reserved) +
            "; evidence-sm89-control-bits.md property P3 found them zero over 5,893,376 sm_89 "
            "instructions, so a non-zero value is an encoding this tool does not decode");
  }

  const ControlFields fields = decode_control(word);

  // spec-01 s.6.1 reserves barrier index 6, and evidence property P5 found no
  // occurrence. The reader rejects a row carrying it with NVTRC-E-RANGE-BARRIER;
  // refusing it here means the row never reaches a container, which is where
  // spec-02 section 4 puts the decision.
  if (fields.write_barrier == 6 || fields.read_barrier == 6) {
    return support::Status::error(
        support::diagnostic_id::kRangeBarrier,
        "write_barrier is " + decimal(fields.write_barrier) + " and read_barrier is " +
            decimal(fields.read_barrier) +
            "; index 6 is reserved by spec-01 s.6.1 and 7 is the encoding for none");
  }

  const std::uint32_t stored = control_region(word);
  const std::uint32_t round_trip = encode_control(fields);
  if (stored != round_trip) {
    return support::Status::error(
        support::diagnostic_id::kRawDecodeMismatch,
        "the control region re-encodes to " + decimal(round_trip) + " from " + decimal(stored) +
            ", so the six fields do not account for all twenty bits at 124-105");
  }

  if (out != nullptr) {
    *out = fields;
  }
  return support::Status::ok();
}

support::Status verify_control(std::uint32_t sm_version,
                               const std::uint8_t* word,
                               ControlFields* out) {
  const trace::TraceTargetDescriptor* target =
      trace::trace_target_by_sm_version(sm_version);
  if (target == nullptr || !trace::has_control_decoder(target->target_id)) {
    return support::Status::error(
        support::diagnostic_id::kDecoderUnavailable,
        "sm_" + std::to_string(sm_version) +
            " is not a registered trace architecture");
  }
  switch (target->control_encoding) {
    case trace::ControlEncoding::Ampere:
      return verify_control(word, out);
    case trace::ControlEncoding::Blackwell:
      break;
  }

  const std::uint8_t reserved = sm120_control_reserved(word);
  if (reserved != 0) {
    return support::Status::error(
        support::diagnostic_id::kReservedValue,
        std::string(target->name) +
            " encoded word has non-zero reserved control bits: " +
            decimal(reserved));
  }
  const ControlFields fields = decode_sm120_control_word(word);
  if (fields.write_barrier == 6 || fields.read_barrier == 6) {
    return support::Status::error(
        support::diagnostic_id::kRangeBarrier,
        std::string(target->name) + " write_barrier is " +
            decimal(fields.write_barrier) +
            " and read_barrier is " + decimal(fields.read_barrier) +
            "; barrier index 6 is not represented by the common trace semantics");
  }
  const std::uint32_t stored = sm120_control_region(word);
  const std::uint32_t round_trip = encode_sm120_control_word(fields);
  if (stored != round_trip) {
    return support::Status::error(
        support::diagnostic_id::kRawDecodeMismatch,
        std::string(target->name) + " control region re-encodes to " +
            decimal(round_trip) +
            " from " + decimal(stored));
  }
  if (out != nullptr) {
    *out = fields;
  }
  return support::Status::ok();
}

}  // namespace tracer
}  // namespace nvarchsim
