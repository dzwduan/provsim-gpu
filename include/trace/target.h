#ifndef NVARCHSIM_TRACE_TARGET_H
#define NVARCHSIM_TRACE_TARGET_H

#include <cstdint>
#include <string>

#include "support/status.h"
#include "trace/control_types.h"

namespace nvarchsim {
namespace trace {

inline constexpr std::uint32_t kTargetSm89 = 1;
inline constexpr std::uint32_t kTargetSm120 = 2;
inline constexpr std::uint32_t kTargetSm80 = 3;
inline constexpr std::uint32_t kTargetSm86 = 4;

enum class ControlEncoding : std::uint8_t {
  Ampere = 0,
  Blackwell,
};

using ControlWordValidator = support::Status (*)(
    const RawWord&, const ControlFields&, const std::string&);

struct TraceTargetDescriptor {
  std::uint32_t target_id;
  std::uint32_t sm_version;
  const char* name;
  ControlEncoding control_encoding;
  ControlWordValidator validate_control;
};

const TraceTargetDescriptor* trace_target_by_id(std::uint32_t target_id);
const TraceTargetDescriptor* trace_target_by_sm_version(std::uint32_t sm_version);
bool has_control_decoder(std::uint32_t target_id);

// Validates one row using the decoder selected by the container target. The
// producer independently extracts the same fields in tracer/host.
support::Status validate_control_word(std::uint32_t target_id,
                                      const RawWord& raw,
                                      const ControlFields& stored,
                                      const std::string& row_reference);

}  // namespace trace
}  // namespace nvarchsim

#endif  // NVARCHSIM_TRACE_TARGET_H
