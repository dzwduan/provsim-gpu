#include "model/memory_stats.h"

#include <cstdint>
#include <vector>

namespace nvarchsim {
namespace model {

namespace {

// One bucket per attainable value. A warp is 32 lanes, so both quantities this
// serves are in 1..32 and the table is small enough to be exact.
std::vector<std::uint64_t> per_lane_bounds() {
  std::vector<std::uint64_t> bounds;
  bounds.reserve(32);
  for (std::uint64_t value = 1; value <= 32; ++value) {
    bounds.push_back(value);
  }
  return bounds;
}

// Occupancy is unbounded in the parameter, so its buckets double. The overflow
// bucket the histogram appends is what a table larger than the largest bound
// falls into, and it is a bound being exceeded rather than a value being lost.
std::vector<std::uint64_t> occupancy_bounds() {
  std::vector<std::uint64_t> bounds;
  bounds.push_back(0);
  for (std::uint64_t value = 1; value <= 1024; value *= 2) {
    bounds.push_back(value);
  }
  return bounds;
}

}  // namespace

MemoryStats::MemoryStats()
    : accesses("accesses"),
      line_requests("line-requests"),
      shared_bank_phases("shared-bank-phases"),
      shared_conflict_unknown("shared-conflict-unknown"),
      prt_wait_cycles("prt-exhaustion-wait-cycles"),
      l1_port_wait_cycles("l1-port-wait-cycles"),
      release_map_full("release-map-full"),
      cta_slot_refusals("cta-slot-refusals"),
      cta_carveout_refusals("cta-carveout-refusals"),
      coalescing_degree("coalescing-degree", per_lane_bounds().data(), 32),
      conflict_degree("shared-conflict-degree", per_lane_bounds().data(), 32),
      prt_occupancy("prt-occupancy", occupancy_bounds().data(), occupancy_bounds().size()) {}

void MemoryStats::emit(const char* component, engine::StatisticsSink& sink) const {
  sink.emit_counter(component, accesses);
  sink.emit_counter(component, line_requests);
  sink.emit_counter(component, shared_bank_phases);
  sink.emit_counter(component, shared_conflict_unknown);
  sink.emit_counter(component, prt_wait_cycles);
  sink.emit_counter(component, l1_port_wait_cycles);
  sink.emit_counter(component, release_map_full);
  sink.emit_counter(component, cta_slot_refusals);
  sink.emit_counter(component, cta_carveout_refusals);
  sink.emit_histogram(component, coalescing_degree);
  sink.emit_histogram(component, conflict_degree);
  sink.emit_histogram(component, prt_occupancy);
}

}  // namespace model
}  // namespace nvarchsim
