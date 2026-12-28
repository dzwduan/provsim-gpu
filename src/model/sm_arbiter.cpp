#include "model/sm_arbiter.h"

namespace nvarchsim {
namespace model {
namespace {

std::size_t lowest_slot(std::uint64_t mask) {
  std::size_t slot = 0;
  while ((mask & (std::uint64_t{1} << slot)) == 0) ++slot;
  return slot;
}

std::size_t highest_slot(std::uint64_t mask) {
  std::size_t slot = 63;
  while ((mask & (std::uint64_t{1} << slot)) == 0) --slot;
  return slot;
}

}  // namespace

std::size_t CggtyArbiter::select_slot(std::uint64_t eligible_mask,
                                     std::size_t last_issued) const {
  if (last_issued < 64 &&
      (eligible_mask & (std::uint64_t{1} << last_issued)) != 0) {
    return last_issued;
  }
  return highest_slot(eligible_mask);
}

std::size_t LooseRoundRobinArbiter::select_slot(std::uint64_t eligible_mask,
                                                std::size_t last_issued) const {
  if (last_issued < 63) {
    const std::uint64_t above =
        eligible_mask & (~std::uint64_t{0} << (last_issued + 1));
    if (above != 0) return lowest_slot(above);
  }
  return lowest_slot(eligible_mask);
}

std::unique_ptr<WarpArbiter> CggtyArbiterFactory::create(const support::ConfigTree&) {
  return std::unique_ptr<WarpArbiter>(new CggtyArbiter());
}

std::unique_ptr<WarpArbiter> LooseRoundRobinArbiterFactory::create(const support::ConfigTree&) {
  return std::unique_ptr<WarpArbiter>(new LooseRoundRobinArbiter());
}

}  // namespace model
}  // namespace nvarchsim
