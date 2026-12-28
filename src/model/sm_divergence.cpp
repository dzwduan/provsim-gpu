#include "model/sm_divergence.h"

namespace nvarchsim {
namespace model {
namespace {

class TracedDivergence : public DivergenceAccounting {
 public:
  std::uint32_t active_lanes(const WarpInstruction& instruction) const override {
    return instruction.active_mask & instruction.predicate_mask;
  }
};

class ConvergedDivergence : public DivergenceAccounting {
 public:
  std::uint32_t active_lanes(const WarpInstruction&) const override { return 0xFFFFFFFFu; }
};

}  // namespace

std::unique_ptr<DivergenceAccounting> TracedDivergenceFactory::create(const support::ConfigTree&) {
  return std::unique_ptr<DivergenceAccounting>(new TracedDivergence());
}

std::unique_ptr<DivergenceAccounting> ConvergedDivergenceFactory::create(
    const support::ConfigTree&) {
  return std::unique_ptr<DivergenceAccounting>(new ConvergedDivergence());
}

}  // namespace model
}  // namespace nvarchsim
