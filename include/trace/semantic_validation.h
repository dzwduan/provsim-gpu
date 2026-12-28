#ifndef NVARCHSIM_TRACE_SEMANTIC_VALIDATION_H
#define NVARCHSIM_TRACE_SEMANTIC_VALIDATION_H

#include <cstddef>
#include <cstdint>
#include <string>

#include "support/status.h"
#include "trace/trace_seam.h"

namespace nvarchsim {
namespace trace {

struct LaunchGeometry {
  std::uint64_t cta_count;
  std::uint64_t block_threads;
  std::uint32_t warps_per_cta;
};

support::Status validate_launch_geometry(const TraceEvent::LaunchBegin& launch,
                                         const std::string& where,
                                         LaunchGeometry* out);

support::Status validate_memcpy_semantics(const StaticTables& tables,
                                          const TraceEvent::Memcpy& copy,
                                          const std::string& where);

support::Status validate_static_row_launch(const StaticTables& tables,
                                           const TraceEvent::LaunchBegin& launch,
                                           std::uint32_t static_id,
                                           const std::string& where);

support::Status validate_instruction_semantics(
    const StaticTables& tables, const TraceEvent::LaunchBegin& launch,
    const TraceEvent::Instruction& instruction, const std::string& where);

support::Status validate_lane_address_semantics(
    const StaticTables& tables, const TraceEvent::LaunchBegin& launch,
    const TraceEvent::Instruction& instruction, const LaneAddress& address,
    const std::string& where);

support::Status validate_complete_launch_topology(
    const TraceEvent::LaunchBegin& launch, const WarpKey* keys,
    std::size_t key_count, const std::string& where, LaunchGeometry* out);

}  // namespace trace
}  // namespace nvarchsim

#endif  // NVARCHSIM_TRACE_SEMANTIC_VALIDATION_H
