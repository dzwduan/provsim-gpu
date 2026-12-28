#ifndef NVARCHSIM_MODEL_MEMORY_STATS_H
#define NVARCHSIM_MODEL_MEMORY_STATS_H

#include "engine/statistics.h"

// The spec-05 section 10 statistics this stage can produce.
//
// The list exists because this hierarchy's characteristic failure is presenting
// a structural stall as a latency stall. Two of the entries below are the ones
// that stop it and neither is obvious: the port wait is counted apart from
// anything a cache did, and the pending request table's exhaustion is counted
// apart from both.
//
// Four entries of section 10's list are deliberately not here. Hits and misses
// per level do not exist under memory.kind = fixed_latency: that model has no
// tag array and no capacity, so no access hits and none misses, and a zero miss
// counter would be a claim that every access hit. The constant caches do have
// capacity and their hit and miss counters are theirs, emitted under their own
// component name. L2 slice distribution and DRAM bytes belong to Stage 6, and a
// run under this stage reports no row for them rather than a row of zeros.
// The async-copy group statistics are spec-04's: the state is per warp and the
// warp slot is not below this seam.

namespace nvarchsim {
namespace model {

class MemoryStats {
 public:
  MemoryStats();

  // Emitted with the component's name, so a report is self-describing and a
  // renamed statistic is a visible diff rather than a missing column.
  void emit(const char* component, engine::StatisticsSink& sink) const;

  engine::Counter accesses;       // warp-level accesses accepted
  engine::Counter line_requests;  // lines below the coalescer
  engine::Counter shared_bank_phases;
  engine::Counter shared_conflict_unknown;

  // Two waits that a report must never merge. The first is a structure being
  // full and the second is a port being busy; both produce cycles that look
  // like a cache miss and neither is one.
  //
  // Both are mutable because SmEnvironment::would_accept is const at the seam
  // and spec-05 section 3 requires exhaustion to be reported through it. The
  // mutability is confined to these two counters rather than to the object,
  // because they are the only state a query may change.
  mutable engine::Counter prt_wait_cycles;
  mutable engine::Counter l1_port_wait_cycles;

  // Two bounds being reached. Each is a number a run can be repeated with a
  // larger value of, which is what separates them from a wrong input.
  engine::Counter release_map_full;
  engine::Counter cta_slot_refusals;

  // A carveout above memory.shared.block_optin_max_bytes, refused and not
  // clamped. It is counted apart from the slot refusal above because
  // acquire_cta_slot returns bool: without this counter a launch asking for
  // more shared memory than the device admits is indistinguishable from a
  // launch arriving while the one slot is occupied.
  engine::Counter cta_carveout_refusals;

  // Lines per warp instruction and bank cycles per shared access, one bucket
  // per value up to a warp's 32. The buckets are exact and not powers of two
  // because both quantities are computed from the trace's addresses, and a
  // histogram that bucketed them would put an approximation back into the one
  // place spec-05 section 3 says there must not be one.
  engine::Histogram coalescing_degree;
  engine::Histogram conflict_degree;

  // Entries in use at the moment an access was accepted, not sampled per cycle:
  // the occupancy that matters is the one an arriving access found.
  engine::Histogram prt_occupancy;
};

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_MEMORY_STATS_H
