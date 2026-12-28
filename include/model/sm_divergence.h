#ifndef NVARCHSIM_MODEL_SM_DIVERGENCE_H
#define NVARCHSIM_MODEL_SM_DIVERGENCE_H

#include <cstdint>
#include <memory>

#include "model/sm_stats.h"
#include "model/sm_warp_slot.h"
#include "support/config_tree.h"
#include "trace/trace_seam.h"

// Divergence accounting and the YIELD instruction, spec-04 section 7.
//
// This model does not predict divergence and does not reconverge: the trace
// records the lanes that executed each instruction, so the active mask is an
// observation. What the SM decides is what that observation costs, and on this
// microarchitecture the answer is nothing in the pipeline -- a warp-wide unit
// takes the same cycles for one lane as for thirty-two -- and everything in the
// memory hierarchy, where only the active lanes present addresses.
//
// The counters are therefore the mechanism. A run's average active lane count
// is what tells a report whether a kernel's memory traffic is what it is
// because of its access pattern or because of its control flow, and the two are
// not distinguishable from a line count.

namespace nvarchsim {
namespace model {

class DivergenceAccounting {
 public:
  virtual ~DivergenceAccounting() {}

  // The lanes this instruction executes. Called once per issue.
  virtual std::uint32_t active_lanes(const WarpInstruction& instruction) const = 0;
};

class DivergenceAccountingFactory {
 public:
  virtual ~DivergenceAccountingFactory() {}
  virtual std::unique_ptr<DivergenceAccounting> create(const support::ConfigTree& config) = 0;
};

// A warp is thirty-two lanes on every architecture this project models, so an
// instruction with fewer active lanes than this is divergent or predicated.
inline constexpr std::uint32_t kLanesPerWarp = 32;

// kDivergenceKindKey is declared in sm_parameters.h beside the other selection
// keys this layer registers.
inline constexpr const char* kDivergenceTraced = "traced";
inline constexpr const char* kDivergenceConverged = "converged";

// The active mask the trace recorded, narrowed by the predicate mask. Both are
// per-instruction observations and neither is derived from the other: an
// instruction inside a divergent region has lanes missing from the active mask,
// and a predicated instruction has lanes missing from the predicate mask, and a
// row can have both.
class TracedDivergenceFactory : public DivergenceAccountingFactory {
 public:
  std::unique_ptr<DivergenceAccounting> create(const support::ConfigTree& config) override;
};

// Every instruction full-warp. This is spec-00 section 6's replacement
// implementation for this mechanism: it is not a model of a converged kernel
// but the absence of the accounting, and the difference between the two runs is
// what the trace's divergence contributes. It changes no issue cycle, which is
// the point -- a report that shows a timing difference between these two has a
// defect somewhere else.
class ConvergedDivergenceFactory : public DivergenceAccountingFactory {
 public:
  std::unique_ptr<DivergenceAccounting> create(const support::ConfigTree& config) override;
};

// The lanes of a mask, as the statistics count them. Written out rather than
// taken from <bit>, which is C++20 and this project is not.
inline std::uint32_t lane_count_of(std::uint32_t mask) {
  std::uint32_t count = 0;
  while (mask != 0) {
    mask &= mask - 1;
    count += 1;
  }
  return count;
}

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_SM_DIVERGENCE_H
