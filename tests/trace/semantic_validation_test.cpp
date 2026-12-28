#include <cstdint>
#include <limits>
#include <vector>

#include "check.h"
#include "sample_program.h"
#include "trace/semantic_validation.h"

namespace {

namespace trace = nvarchsim::trace;
using nvarchsim::test::Failures;

trace::TraceEvent::LaunchBegin launch(std::uint32_t function_id) {
  trace::TraceEvent::LaunchBegin out;
  out.function_id = function_id;
  out.launch_seq = 7;
  out.grid[0] = 2;
  out.grid[1] = 1;
  out.grid[2] = 1;
  out.block[0] = 64;
  out.block[1] = 1;
  out.block[2] = 1;
  out.shared_bytes = 1024;
  out.stream = 0;
  return out;
}

trace::WarpKey key(std::uint32_t cta_x, std::uint16_t warp) {
  trace::WarpKey out;
  out.launch_seq = 7;
  out.cta[0] = cta_x;
  out.cta[1] = 0;
  out.cta[2] = 0;
  out.warp_in_cta = warp;
  return out;
}

std::vector<trace::WarpKey> complete_keys() {
  std::vector<trace::WarpKey> out;
  out.push_back(key(0, 0));
  out.push_back(key(0, 1));
  out.push_back(key(1, 0));
  out.push_back(key(1, 1));
  return out;
}

bool rejected(const nvarchsim::support::Status& status) {
  return !status.is_ok();
}

void check_topology(Failures& failures, const trace::StaticTables& tables) {
  const std::uint32_t static_id =
      nvarchsim::test::sample_static_id(tables, "reduce_sum", 0x00);
  trace::TraceEvent::LaunchBegin begin =
      launch(tables.instructions[static_id].function_id);
  std::vector<trace::WarpKey> keys = complete_keys();
  trace::LaunchGeometry geometry;
  NVARCHSIM_CHECK(failures,
                  trace::validate_complete_launch_topology(
                      begin, keys.data(), keys.size(), "valid launch", &geometry)
                      .is_ok());
  NVARCHSIM_CHECK(failures, geometry.cta_count == 2);
  NVARCHSIM_CHECK(failures, geometry.warps_per_cta == 2);

  std::vector<trace::WarpKey> malformed(keys.begin(), keys.begin() + 2);
  NVARCHSIM_CHECK(failures,
                  rejected(trace::validate_complete_launch_topology(
                      begin, malformed.data(), malformed.size(), "missing CTA",
                      &geometry)));

  malformed = keys;
  malformed.pop_back();
  NVARCHSIM_CHECK(failures,
                  rejected(trace::validate_complete_launch_topology(
                      begin, malformed.data(), malformed.size(), "missing warp",
                      &geometry)));

  malformed = keys;
  malformed.push_back(keys[0]);
  NVARCHSIM_CHECK(failures,
                  rejected(trace::validate_complete_launch_topology(
                      begin, malformed.data(), malformed.size(), "duplicate warp",
                      &geometry)));

  malformed = keys;
  malformed[0].cta[0] = 2;
  NVARCHSIM_CHECK(failures,
                  rejected(trace::validate_complete_launch_topology(
                      begin, malformed.data(), malformed.size(), "out of grid CTA",
                      &geometry)));

  malformed = keys;
  malformed[0].warp_in_cta = 2;
  NVARCHSIM_CHECK(failures,
                  rejected(trace::validate_complete_launch_topology(
                      begin, malformed.data(), malformed.size(), "extra warp",
                      &geometry)));

  trace::TraceEvent::LaunchBegin overflow = begin;
  overflow.grid[0] = std::numeric_limits<std::uint32_t>::max();
  overflow.grid[1] = std::numeric_limits<std::uint32_t>::max();
  overflow.grid[2] = std::numeric_limits<std::uint32_t>::max();
  NVARCHSIM_CHECK(failures,
                  rejected(trace::validate_launch_geometry(overflow, "grid overflow",
                                                           &geometry)));
  overflow = begin;
  overflow.block[0] = std::numeric_limits<std::uint32_t>::max();
  overflow.block[1] = std::numeric_limits<std::uint32_t>::max();
  overflow.block[2] = std::numeric_limits<std::uint32_t>::max();
  NVARCHSIM_CHECK(failures,
                  rejected(trace::validate_launch_geometry(overflow, "block overflow",
                                                           &geometry)));
}

void check_dynamic_semantics(Failures& failures,
                             const trace::StaticTables& tables) {
  const std::uint32_t reduce =
      nvarchsim::test::sample_static_id(tables, "reduce_sum", 0x00);
  const std::uint32_t poll =
      nvarchsim::test::sample_static_id(tables, "spin_consumer", 0x30);
  trace::TraceEvent::LaunchBegin reduce_launch =
      launch(tables.instructions[reduce].function_id);

  trace::TraceEvent::Instruction instruction;
  instruction.warp = 0;
  instruction.static_id = poll;
  instruction.warp_ordinal = 0;
  instruction.active_mask = 1;
  instruction.predicate_mask = 1;
  instruction.addr_first = 0;
  instruction.addr_count = 0;
  NVARCHSIM_CHECK(failures,
                  rejected(trace::validate_instruction_semantics(
                      tables, reduce_launch, instruction, "wrong function")));

  instruction.static_id = reduce;
  instruction.active_mask = 1;
  instruction.predicate_mask = 3;
  NVARCHSIM_CHECK(failures,
                  rejected(trace::validate_instruction_semantics(
                      tables, reduce_launch, instruction, "invalid masks")));

  trace::TraceEvent::LaunchBegin poll_launch =
      launch(tables.instructions[poll].function_id);
  instruction.static_id = poll;
  instruction.active_mask = 3;
  instruction.predicate_mask = 1;
  trace::LaneAddress address;
  address.lane = 1;
  address.allocation_id = 0;
  address.offset = 0;
  NVARCHSIM_CHECK(failures,
                  rejected(trace::validate_lane_address_semantics(
                      tables, poll_launch, instruction, address,
                      "non-executing address lane")));

  address.lane = 0;
  const std::uint64_t allocation_length = tables.allocations[0].length;
  address.offset = allocation_length - 4;
  NVARCHSIM_CHECK(failures,
                  trace::validate_lane_address_semantics(
                      tables, poll_launch, instruction, address, "exact address boundary")
                      .is_ok());
  address.offset += 1;
  NVARCHSIM_CHECK(failures,
                  rejected(trace::validate_lane_address_semantics(
                      tables, poll_launch, instruction, address,
                      "address past allocation")));
}

void check_memcpy_extents(Failures& failures,
                          const trace::StaticTables& tables) {
  trace::TraceEvent::Memcpy copy;
  copy.allocation_id = 0;
  copy.offset = 1;
  copy.length = tables.allocations[0].length - 1;
  NVARCHSIM_CHECK(failures,
                  trace::validate_memcpy_semantics(tables, copy, "exact memcpy boundary")
                      .is_ok());

  copy.length += 1;
  NVARCHSIM_CHECK(failures,
                  rejected(trace::validate_memcpy_semantics(
                      tables, copy, "memcpy one byte past allocation")));

  copy.offset = tables.allocations[0].length;
  copy.length = 0;
  NVARCHSIM_CHECK(failures,
                  trace::validate_memcpy_semantics(tables, copy, "empty boundary memcpy")
                      .is_ok());
}

}  // namespace

int main() {
  Failures failures;
  trace::StaticTableStorage statics;
  const nvarchsim::support::Status built =
      nvarchsim::test::build_sample_statics(0, &statics);
  NVARCHSIM_CHECK_MSG(failures, built.is_ok(), built.detail());
  if (built.is_ok()) {
    check_topology(failures, statics.tables());
    check_dynamic_semantics(failures, statics.tables());
    check_memcpy_extents(failures, statics.tables());
  }
  return failures.report("trace-semantic-validation");
}
