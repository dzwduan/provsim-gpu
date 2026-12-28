#ifndef NVARCHSIM_MODEL_WARP_MASK_H
#define NVARCHSIM_MODEL_WARP_MASK_H

#include <cstddef>
#include <cstdint>
#include <limits>

namespace nvarchsim {
namespace model {
namespace warp_mask {

// Callers test for an empty candidate set before selecting a slot.
inline std::size_t first(std::uint64_t mask) {
  return static_cast<std::size_t>(__builtin_ctzll(mask));
}

inline std::size_t last(std::uint64_t mask) {
  constexpr int top = std::numeric_limits<unsigned long long>::digits - 1;
  return static_cast<std::size_t>(top - __builtin_clzll(mask));
}

inline std::size_t pop_first(std::uint64_t& mask) {
  const std::size_t slot = first(mask);
  mask &= mask - 1;
  return slot;
}

}  // namespace warp_mask
}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_WARP_MASK_H
