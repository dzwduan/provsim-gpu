#ifndef NVARCHSIM_TRACE_SM120_CONTROL_H
#define NVARCHSIM_TRACE_SM120_CONTROL_H

#include <cstdint>

#include "trace/control_types.h"

namespace nvarchsim {
namespace trace {

// CUDA 13.3 sm_120 cubins retain the 128-bit scheduling region at bits
// 124-105. These functions remain separate from sm_89 so target evolution
// cannot silently change Ada decoding.
constexpr unsigned kSm120ControlRegionFirstBit = 105;
constexpr unsigned kSm120ControlRegionBitCount = 20;
constexpr unsigned kSm120ControlReservedFirstBit = 125;
constexpr unsigned kSm120ControlReservedBitCount = 3;

std::uint32_t sm120_control_region_of(const RawWord& word);
std::uint8_t sm120_control_reserved_of(const RawWord& word);
ControlFields decode_sm120_control(std::uint32_t region);
std::uint32_t encode_sm120_control(const ControlFields& fields);

}  // namespace trace
}  // namespace nvarchsim

#endif  // NVARCHSIM_TRACE_SM120_CONTROL_H
