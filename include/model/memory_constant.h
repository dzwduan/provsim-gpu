#ifndef NVARCHSIM_MODEL_MEMORY_CONSTANT_H
#define NVARCHSIM_MODEL_MEMORY_CONSTANT_H

#include <cstdint>
#include <vector>

#include "engine/engine_seam.h"
#include "engine/statistics.h"
#include "model/memory_params.h"

// The two constant caches of spec-05 section 7, and the L1 constant cache
// behind them.
//
// There are two L0 caches and not one, and the whole reason to build it this
// way is one measurement. An address was warmed through LDC and a fixed-latency
// instruction then referenced the same constant address; if they shared a cache
// the second reference would have hit. The paper reported a 79-cycle delay;
// the RTX 4090 target measures a 64-cycle penalty for the same mechanism.
// Modelling one cache removes that penalty from every kernel that mixes LDC
// with immediate constant references, which is most kernels that read launch
// parameters.
//
//    reference from                consults        then
//    ---------------------------   -------------   ------------------------
//    a fixed-latency instruction   L0 FL of its    L1 constant on a miss
//    reading c[bank][offset]       sub-core
//
//    LDC                           L0 VL of its    L1 constant on a miss
//                                  sub-core
//
//    L1 constant                   shared by the four sub-cores, behind both
//                                  kinds of L0
//
// The penalties are additive on top of the section 4 latency row, not
// replacements for it: that row measures an access that hits, so a hit costs
// the row alone, an L0 miss that the L1 serves costs the row plus
// memory.constant.l0_miss_penalty_cycles, and a miss in both costs the row plus
// both penalties.

namespace nvarchsim {
namespace model {

// spec-04 section 2 partitions an SM into four sub-cores and names the one a
// warp belongs to by warp_id % 4. The count is fixed there rather than
// configured, and it appears here because the L0 caches are per sub-core while
// the L1 is not: an SM-wide L0 would hold four times the working set and would
// report a hit where the hardware misses.
inline constexpr std::uint32_t kSubCoresPerSm = 4;

// One constant cache. Fully associative with least-recently-used replacement.
//
// The associativity is a decision this spec does not make: it publishes the
// existence of the caches and a miss penalty but no organisation, and no
// measurement of a constant-cache conflict miss exists to fit one to. Full
// associativity is the choice that makes the capacity mean exactly what
// memory.constant.l0_lines says and adds no second unmeasured parameter. It
// cannot understate the hit rate, so a constant working set that misses here
// misses on the device as well.
class ConstantCache {
 public:
  ConstantCache(const char* name, std::uint32_t lines, std::uint32_t line_bytes);

  // The bank and a byte offset within it. The offset need not be line-aligned:
  // the line is derived here, so a caller holding a c[bank][offset] operand
  // passes it unchanged and a caller holding a coalesced line passes its base.
  //
  // Returns true on a hit. A miss inserts the line and evicts the least
  // recently used one when the cache is full.
  bool reference(std::uint32_t bank, std::uint64_t offset);

  std::size_t resident() const;
  const char* name() const;
  void emit(engine::StatisticsSink& sink) const;

 private:
  struct Line {
    std::uint32_t bank;
    std::uint64_t index;
  };

  const char* name_;
  std::uint32_t capacity_;
  std::uint32_t line_bytes_;

  // Most recently used first. The configured capacities are small (32 and 256
  // lines in the RTX 4090 target), so moving one element to the front is the
  // whole of the replacement policy without a second lookup structure.
  std::vector<Line> lines_;

  engine::Counter hits_;
  engine::Counter misses_;
};

// The constant caches of one SM: one L0 FL and one L0 VL per sub-core, behind
// them one L1 shared by all four.
class ConstantCacheGroup {
 public:
  explicit ConstantCacheGroup(const MemoryParams& params);

  // A fixed-latency instruction reading a constant bank. Consulted in spec-04
  // section 4's Issue stage, which is above this seam: SmEnvironment declares no
  // constant-cache port, so the SM reaches this object through the environment's
  // own accessor rather than through the interface. That is stated in the report
  // accompanying this plan and is not worked around here.
  //
  // Returns the extra cycles this reference costs, which is zero on a hit.
  engine::Cycle reference_fixed_latency(std::uint32_t sub_core, std::uint32_t bank,
                                        std::uint64_t offset);

  // LDC, the variable-latency path. Returns the extra cycles on top of the
  // section 4 constant row.
  engine::Cycle reference_variable_latency(std::uint32_t sub_core, std::uint32_t bank,
                                           std::uint64_t offset);

  // The granularity a reference is resolved at. A caller that has to know when
  // a miss is served needs it: two offsets in one line are one fill, and a
  // caller keying that fill on the offset would treat the second as a hit while
  // the line is still arriving.
  std::uint32_t line_bytes() const;

  void emit(engine::StatisticsSink& sink) const;

 private:
  engine::Cycle miss_penalty(std::uint32_t bank, std::uint64_t offset);

  std::vector<ConstantCache> fixed_latency_;   // one per sub-core
  std::vector<ConstantCache> variable_latency_;
  ConstantCache shared_;
  std::uint32_t line_bytes_;
  engine::Cycle l0_miss_penalty_;
  engine::Cycle l1_miss_penalty_;
};

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_MEMORY_CONSTANT_H
