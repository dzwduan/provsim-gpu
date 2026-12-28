#ifndef NVARCHSIM_MODEL_MEMORY_PARAMS_H
#define NVARCHSIM_MODEL_MEMORY_PARAMS_H

#include <cstdint>

#include "engine/engine_seam.h"
#include "support/config_tree.h"
#include "support/status.h"

// The structural parameters of spec-05 sections 3, 6 and 7, read once from the
// composed configuration into a plain struct.
//
// Everything in this hierarchy takes MemoryParams and not a ConfigTree. That is
// what makes each structure constructible alone: a check on the pending request
// table sets prt_entries to one and constructs the table, rather than composing
// a configuration file that redefines a key a shipped file already defines,
// which support::load_config refuses by design. The configuration path is
// exercised once, by load_memory_params against the shipped file, rather than by
// every check that needs a parameter.

namespace nvarchsim {
namespace model {

// Assumption A1, the declared mapping from a logical allocation offset to a
// line, and below Stage 4 to a cache set and an L2 slice.
//
// DR-0011 keeps physical addresses out of the container, so this mapping cannot
// be measured from a trace; it can only be declared, and its effect bounded by
// varying it. spec-05 section 13 calls it the load-bearing assumption of the
// spec and section 11 commits a run-once row that runs the correlation twice
// under two declared mappings.
//
// Only one of the two names below can be honoured by the current address seam.
// The other is registered and refuses rather than silently approximating the
// allocation bases and lengths it would need.
enum class LineMapping : std::uint8_t {
  // line = (allocation_base + offset) / line_bytes, which is spec-05 section 3's
  // formula, evaluated as (allocation_id, offset / line_bytes). The two agree
  // exactly when every allocation base is a multiple of line_bytes, which the
  // CUDA allocator guarantees at 256 bytes and which is the premise stated at
  // the coalescer. Under it, two lanes in one allocation share a line if and
  // only if their offsets divide equally, and two lanes in different
  // allocations never share one.
  LineAlignedAllocation = 0,

  // Allocations packed end to end into one logical space, so that the tail of
  // one allocation and the head of the next can share a line. It needs each
  // allocation's base and length, which is trace::AllocationRow, and spec-00
  // section 5.4 puts no allocation table below this seam: MemoryAccess carries
  // an allocation identifier and an offset and nothing else. Registered and
  // refused; see the report accompanying this plan.
  PackedLogical = 1,
};

struct MemoryParams {
  // A1. Read from memory.a1.hash, which no file this plan ships defines: it is
  // a run selection, and spec-05 section 11 varies it across two runs.
  LineMapping line_mapping;

  // A2. The L1 and L2 line size on Ada.
  std::uint32_t line_bytes;
  std::uint32_t sector_bytes;

  // spec-05 section 3. Finite, and exhaustion is back pressure rather than a
  // rejected submit.
  std::uint32_t prt_entries;

  // spec-05 section 6. The access port the four sub-cores share, expressed as a
  // Channel: the bandwidth carries the two-cycle acceptance interval for a
  // line-sized request and the latency carries the hit time.
  std::uint32_t l1_port_bytes_per_cycle;
  engine::Cycle l1_hit_latency_cycles;

  // spec-05 section 6. 32 banks, 4 bytes wide, and a conflict serialised by the
  // largest group.
  std::uint32_t shared_bank_count;
  std::uint32_t shared_bank_bytes;

  // spec-05 section 8. The largest carveout a block may opt into. The carveout
  // itself comes from the launch record and not from here; this is the limit
  // above which the request is refused rather than clamped.
  std::uint32_t shared_block_optin_max_bytes;

  // spec-04 section 10.2's release map, bounded here. An insertion past the
  // bound is NVSIM-E-RELEASE-MAP-FULL and never an eviction.
  std::uint32_t release_map_max_entries;

  // spec-05 section 7. Two L0 constant caches and one L1 behind them, with the
  // measured 79-cycle penalty for an L0 miss.
  std::uint32_t constant_line_bytes;
  std::uint32_t constant_l0_lines;
  std::uint32_t constant_l1_lines;
  engine::Cycle constant_l0_miss_penalty_cycles;
  engine::Cycle constant_l1_miss_penalty_cycles;
};

// Every key is required and none has a default here, for the reason
// support::ConfigTree has no defaults: a parameter a reader cannot see in the
// composed configuration cannot take effect in the run. A missing key is
// NVSUP-E-CONFIG-KEY-MISSING naming it; memory.a1.hash outside the closed set
// of names, or naming the mapping this stage does not implement, is refused with
// the reason.
support::Status load_memory_params(const support::ConfigTree& config, MemoryParams* out);

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_MEMORY_PARAMS_H
