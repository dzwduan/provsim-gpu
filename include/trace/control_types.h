#ifndef NVARCHSIM_TRACE_CONTROL_TYPES_H
#define NVARCHSIM_TRACE_CONTROL_TYPES_H

#include <cstdint>

namespace nvarchsim {
namespace trace {

// One encoded SASS instruction in container byte order. Target decoders own
// the meaning of its bits; the container owns only the fixed 16-byte carrier.
struct RawWord {
  std::uint8_t byte[16];
};

// The scheduling fields consumed by the current loose-cycle SM model. A target
// decoder may derive them from different raw positions, but it must produce
// this common semantic form before a trace crosses into the model layer.
struct ControlFields {
  std::uint8_t stall_count;
  std::uint8_t yield_encoded;
  std::uint8_t write_barrier;
  std::uint8_t read_barrier;
  std::uint8_t wait_mask;
  std::uint8_t reuse_mask;
};

}  // namespace trace
}  // namespace nvarchsim

#endif  // NVARCHSIM_TRACE_CONTROL_TYPES_H
