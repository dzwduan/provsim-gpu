#include "trace/target.h"

#include <string>

#include "support/diagnostic.h"
#include "trace/sm120_control.h"
#include "trace/sm89_control.h"

namespace nvarchsim {
namespace trace {
namespace {

support::Status validate_decoded_control(
    std::uint32_t target_id, std::uint32_t region, std::uint8_t reserved,
    const ControlFields& decoded, std::uint32_t encoded,
    const ControlFields& stored, const std::string& reference) {
  if (reserved != 0) {
    return support::Status::error(
        support::diagnostic_id::kReservedValue,
        reference + ": target " + std::to_string(target_id) +
            " has non-zero reserved control bits");
  }
  if (encoded != region) {
    return support::Status::error(
        support::diagnostic_id::kRawDecodeMismatch,
        reference + ": " + describe_control_mismatch(stored, decoded));
  }
  return support::Status::ok();
}

support::Status validate_sm89(const RawWord& raw, const ControlFields& stored,
                              const std::string& reference) {
  const std::uint32_t region = control_region_of(raw);
  return validate_decoded_control(
      kTargetSm89, region, control_reserved_of(raw),
      decode_sm89_control(region), encode_sm89_control(stored), stored,
      reference);
}

support::Status validate_sm80(const RawWord& raw, const ControlFields& stored,
                              const std::string& reference) {
  const std::uint32_t region = control_region_of(raw);
  return validate_decoded_control(
      kTargetSm80, region, control_reserved_of(raw),
      decode_sm89_control(region), encode_sm89_control(stored), stored,
      reference);
}

support::Status validate_sm86(const RawWord& raw, const ControlFields& stored,
                              const std::string& reference) {
  const std::uint32_t region = control_region_of(raw);
  return validate_decoded_control(
      kTargetSm86, region, control_reserved_of(raw),
      decode_sm89_control(region), encode_sm89_control(stored), stored,
      reference);
}

support::Status validate_sm120(const RawWord& raw,
                               const ControlFields& stored,
                               const std::string& reference) {
  const std::uint32_t region = sm120_control_region_of(raw);
  return validate_decoded_control(
      kTargetSm120, region, sm120_control_reserved_of(raw),
      decode_sm120_control(region), encode_sm120_control(stored), stored,
      reference);
}

constexpr TraceTargetDescriptor kTargets[] = {
    {kTargetSm89, 89, "sm_89", ControlEncoding::Ampere, &validate_sm89},
    {kTargetSm120, 120, "sm_120", ControlEncoding::Blackwell, &validate_sm120},
    {kTargetSm80, 80, "sm_80", ControlEncoding::Ampere, &validate_sm80},
    {kTargetSm86, 86, "sm_86", ControlEncoding::Ampere, &validate_sm86},
};

}  // namespace

const TraceTargetDescriptor* trace_target_by_id(std::uint32_t target_id) {
  for (const TraceTargetDescriptor& target : kTargets) {
    if (target.target_id == target_id) return &target;
  }
  return nullptr;
}

const TraceTargetDescriptor* trace_target_by_sm_version(
    std::uint32_t sm_version) {
  for (const TraceTargetDescriptor& target : kTargets) {
    if (target.sm_version == sm_version) return &target;
  }
  return nullptr;
}

bool has_control_decoder(std::uint32_t target_id) {
  const TraceTargetDescriptor* target = trace_target_by_id(target_id);
  return target != nullptr && target->validate_control != nullptr;
}

support::Status validate_control_word(std::uint32_t target_id,
                                      const RawWord& raw,
                                      const ControlFields& stored,
                                      const std::string& reference) {
  const TraceTargetDescriptor* target = trace_target_by_id(target_id);
  if (target == nullptr || target->validate_control == nullptr) {
    return support::Status::error(
        support::diagnostic_id::kDecoderUnavailable,
        "target " + std::to_string(target_id) +
            " has no registered control decoder");
  }
  return target->validate_control(raw, stored, reference);
}

}  // namespace trace
}  // namespace nvarchsim
