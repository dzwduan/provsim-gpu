#ifndef NVARCHSIM_MODEL_SM_ARBITER_H
#define NVARCHSIM_MODEL_SM_ARBITER_H

#include <cstddef>
#include <cstdint>
#include <memory>

#include "support/config_tree.h"

// The warp scheduler of spec-04 section 4, as a primitive with one entry point.
//
// Eligibility is not here. The six conditions are the sub-core's to evaluate --
// four of them read the control bits, one reads a cache and one reads a pipe --
// and the scheduler's whole responsibility is choosing among the warps that
// pass. Separating the two is what allows the policy to be swapped without the
// eligibility rules moving with it, which is the comparison spec-04 section 11
// runs.

namespace nvarchsim {
namespace model {

inline constexpr std::size_t kNoWarpSlot = static_cast<std::size_t>(-1);

class WarpArbiter {
 public:
  virtual ~WarpArbiter() {}

  // eligible_mask: one bit per local warp slot whose conditions all hold this
  // cycle, non-zero. last_issued: the local slot this sub-core issued from in
  // the previous cycle, or kNoWarpSlot.
  //
  // No implementation holds state between calls. The policies both need to know
  // only which warp went last, the caller has that, and a scheduler that
  // remembered anything else would have to be reset when a warp exits and its
  // identifier is reused.
  virtual std::size_t select_slot(std::uint64_t eligible_mask,
                                  std::size_t last_issued) const = 0;
};

// Compiler Guided Greedy Then Youngest. Greedy on the warp that issued last
// cycle, and otherwise the youngest eligible warp, which is the largest
// identifier: the paper's figure 4 starts on W3 of W0..W3 and works downward.
// The tie is total because identifiers are unique within a sub-core, so the
// choice has no dependence on event-queue order.
class CggtyArbiter : public WarpArbiter {
 public:
  std::size_t select_slot(std::uint64_t eligible_mask,
                          std::size_t last_issued) const override;
};

// Loose round robin, the alternative spec-04 section 11 measures CGGTY
// against. It takes the next eligible identifier above the one that issued
// last, wrapping, so no warp is passed over twice while another issues twice.
class LooseRoundRobinArbiter : public WarpArbiter {
 public:
  std::size_t select_slot(std::uint64_t eligible_mask,
                          std::size_t last_issued) const override;
};

class WarpArbiterFactory {
 public:
  virtual ~WarpArbiterFactory() {}
  virtual std::unique_ptr<WarpArbiter> create(const support::ConfigTree& config) = 0;
};

inline constexpr const char* kArbiterCggty = "cggty";
inline constexpr const char* kArbiterLooseRoundRobin = "lrr";

class CggtyArbiterFactory : public WarpArbiterFactory {
 public:
  std::unique_ptr<WarpArbiter> create(const support::ConfigTree& config) override;
};

class LooseRoundRobinArbiterFactory : public WarpArbiterFactory {
 public:
  std::unique_ptr<WarpArbiter> create(const support::ConfigTree& config) override;
};

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_SM_ARBITER_H
