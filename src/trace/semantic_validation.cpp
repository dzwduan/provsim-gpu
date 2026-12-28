#include "trace/semantic_validation.h"

#include <array>
#include <limits>

#include "support/diagnostic.h"

namespace nvarchsim {
namespace trace {
namespace {

support::Status integrity(const std::string& detail) {
  return support::Status::error(support::diagnostic_id::kIntegrity, detail);
}

bool checked_multiply(std::uint64_t left, std::uint64_t right,
                      std::uint64_t* out) {
  if (right != 0 && left > std::numeric_limits<std::uint64_t>::max() / right) {
    return false;
  }
  *out = left * right;
  return true;
}

support::Status extent(const std::string& where, std::uint64_t offset,
                       std::uint64_t length, std::uint64_t allocation_length) {
  if (offset > allocation_length || length > allocation_length - offset) {
    return integrity(where + " covers allocation range [" +
                     std::to_string(offset) + ", " +
                     std::to_string(offset) + " + " +
                     std::to_string(length) + "), whose length is " +
                     std::to_string(allocation_length));
  }
  return support::Status::ok();
}

}  // namespace

support::Status validate_launch_geometry(const TraceEvent::LaunchBegin& launch,
                                         const std::string& where,
                                         LaunchGeometry* out) {
  std::uint64_t ctas = 1;
  std::uint64_t threads = 1;
  for (std::size_t dimension = 0; dimension < 3; ++dimension) {
    if (launch.grid[dimension] == 0) {
      return integrity(where + " has zero grid dimension " +
                       std::to_string(dimension));
    }
    if (launch.block[dimension] == 0) {
      return integrity(where + " has zero block dimension " +
                       std::to_string(dimension));
    }
    if (!checked_multiply(ctas, launch.grid[dimension], &ctas)) {
      return integrity(where + " grid dimensions overflow a 64-bit CTA count");
    }
    if (!checked_multiply(threads, launch.block[dimension], &threads)) {
      return integrity(where + " block dimensions overflow a 64-bit thread count");
    }
  }

  const std::uint64_t warps = threads / 32u + (threads % 32u == 0 ? 0u : 1u);
  const std::uint64_t representable_warps =
      static_cast<std::uint64_t>(std::numeric_limits<std::uint16_t>::max()) + 1u;
  if (warps > representable_warps) {
    return integrity(where + " needs " + std::to_string(warps) +
                     " warps per CTA, which exceeds the warp_in_cta field");
  }

  out->cta_count = ctas;
  out->block_threads = threads;
  out->warps_per_cta = static_cast<std::uint32_t>(warps);
  return support::Status::ok();
}

support::Status validate_memcpy_semantics(const StaticTables& tables,
                                          const TraceEvent::Memcpy& copy,
                                          const std::string& where) {
  if (copy.allocation_id >= tables.allocation_count) {
    return integrity(where + " names allocation " +
                     std::to_string(copy.allocation_id) +
                     ", which is not a row of the allocation table");
  }
  return extent(where, copy.offset, copy.length,
                tables.allocations[copy.allocation_id].length);
}

support::Status validate_static_row_launch(const StaticTables& tables,
                                           const TraceEvent::LaunchBegin& launch,
                                           std::uint32_t static_id,
                                           const std::string& where) {
  if (static_id >= tables.instruction_count) {
    return integrity(where + " names instruction row " +
                     std::to_string(static_id) +
                     ", which is not a row of the instruction table");
  }
  const std::uint32_t function_id = tables.instructions[static_id].function_id;
  if (function_id != launch.function_id) {
    return integrity(where + " names instruction row " +
                     std::to_string(static_id) + " of function " +
                     std::to_string(function_id) + ", while launch " +
                     std::to_string(launch.launch_seq) + " names function " +
                     std::to_string(launch.function_id));
  }
  return support::Status::ok();
}

support::Status validate_instruction_semantics(
    const StaticTables& tables, const TraceEvent::LaunchBegin& launch,
    const TraceEvent::Instruction& instruction, const std::string& where) {
  const support::Status row =
      validate_static_row_launch(tables, launch, instruction.static_id, where);
  if (!row.is_ok()) {
    return row;
  }
  if ((instruction.predicate_mask & ~instruction.active_mask) != 0) {
    return integrity(where + " has predicate lanes outside its active mask");
  }
  return support::Status::ok();
}

support::Status validate_lane_address_semantics(
    const StaticTables& tables, const TraceEvent::LaunchBegin& launch,
    const TraceEvent::Instruction& instruction, const LaneAddress& address,
    const std::string& where) {
  if (address.lane > 31) {
    return support::Status::error(
        support::diagnostic_id::kRangeLane,
        where + " is at lane " + std::to_string(address.lane));
  }
  if ((instruction.predicate_mask & (1u << address.lane)) == 0) {
    return integrity(where + " belongs to a lane that does not execute the instruction");
  }
  if (instruction.static_id >= tables.instruction_count) {
    return integrity(where + " belongs to an absent instruction row");
  }
  const StaticInstruction& row = tables.instructions[instruction.static_id];
  if (row.space == MemorySpace::None || row.access == AccessKind::None) {
    return integrity(where + " is attached to a non-memory instruction");
  }
  if (row.access_width_log2 >= 64) {
    return integrity(where + " has an access width that cannot be represented in bytes");
  }
  const std::uint64_t access_bytes = 1ull << row.access_width_log2;

  if (row.space == MemorySpace::Shared) {
    const std::uint64_t shared_bytes =
        static_cast<std::uint64_t>(tables.functions[launch.function_id].shared_bytes) +
        launch.shared_bytes;
    return extent(where, address.offset, access_bytes, shared_bytes);
  }
  if (address.allocation_id >= tables.allocation_count) {
    return integrity(where + " names allocation " +
                     std::to_string(address.allocation_id) +
                     ", which is not a row of the allocation table");
  }
  return extent(where, address.offset, access_bytes,
                tables.allocations[address.allocation_id].length);
}

support::Status validate_complete_launch_topology(
    const TraceEvent::LaunchBegin& launch, const WarpKey* keys,
    std::size_t key_count, const std::string& where, LaunchGeometry* out) {
  LaunchGeometry geometry;
  const support::Status valid_geometry =
      validate_launch_geometry(launch, where, &geometry);
  if (!valid_geometry.is_ok()) {
    return valid_geometry;
  }

  typedef std::array<std::uint32_t, 3> Coordinate;
  Coordinate previous = {0, 0, 0};
  std::uint32_t next_warp = 0;
  std::uint64_t observed_ctas = 0;
  bool have_cta = false;
  for (std::size_t index = 0; index < key_count; ++index) {
    const WarpKey& key = keys[index];
    if (key.launch_seq != launch.launch_seq) {
      return integrity(where + " topology includes a warp of launch " +
                       std::to_string(key.launch_seq));
    }
    for (std::size_t dimension = 0; dimension < 3; ++dimension) {
      if (key.cta[dimension] >= launch.grid[dimension]) {
        return integrity(where + " has CTA coordinate " +
                         std::to_string(key.cta[dimension]) +
                         " outside grid dimension " +
                         std::to_string(dimension) + " of size " +
                         std::to_string(launch.grid[dimension]));
      }
    }
    if (key.warp_in_cta >= geometry.warps_per_cta) {
      return integrity(where + " has warp " +
                       std::to_string(key.warp_in_cta) + " in a CTA that needs " +
                       std::to_string(geometry.warps_per_cta) + " warps");
    }
    const Coordinate coordinate = {key.cta[0], key.cta[1], key.cta[2]};
    if (!have_cta || coordinate != previous) {
      if (have_cta && next_warp != geometry.warps_per_cta) {
        return integrity(where + " CTA (" + std::to_string(previous[0]) + "," +
                         std::to_string(previous[1]) + "," +
                         std::to_string(previous[2]) + ") needs " +
                         std::to_string(geometry.warps_per_cta) +
                         " contiguous warps but contains " +
                         std::to_string(next_warp));
      }
      if (have_cta && !(previous < coordinate)) {
        return integrity(where + " has duplicate or non-canonical CTA coordinates");
      }
      previous = coordinate;
      next_warp = 0;
      observed_ctas += 1;
      have_cta = true;
    }
    if (key.warp_in_cta != next_warp) {
      return integrity(where + " CTA (" + std::to_string(coordinate[0]) + "," +
                       std::to_string(coordinate[1]) + "," +
                       std::to_string(coordinate[2]) + ") needs contiguous warp " +
                       std::to_string(next_warp) + " but contains warp " +
                       std::to_string(key.warp_in_cta));
    }
    next_warp += 1;
  }

  if (have_cta && next_warp != geometry.warps_per_cta) {
    return integrity(where + " CTA (" + std::to_string(previous[0]) + "," +
                     std::to_string(previous[1]) + "," +
                     std::to_string(previous[2]) + ") needs " +
                     std::to_string(geometry.warps_per_cta) +
                     " contiguous warps but contains " +
                     std::to_string(next_warp));
  }
  if (observed_ctas != geometry.cta_count) {
    return integrity(where + " declares " + std::to_string(geometry.cta_count) +
                     " CTAs but the trace contains " +
                     std::to_string(observed_ctas));
  }

  *out = geometry;
  return support::Status::ok();
}

}  // namespace trace
}  // namespace nvarchsim
