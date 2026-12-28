#ifndef NVARCHSIM_MODEL_TARGET_TIERS_H
#define NVARCHSIM_MODEL_TARGET_TIERS_H

#include <cstdint>
#include <string>
#include <vector>

#include "support/config_tree.h"
#include "support/status.h"

namespace nvarchsim {
namespace model {

// Loads <prefix>.<index>.bytes rows, requiring contiguous indices from zero,
// positive 32-bit values, and one provenance tag beside every value.
support::Status load_indexed_byte_tiers(const support::ConfigTree& config,
                                        const std::string& prefix,
                                        std::vector<std::uint32_t>* values);

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_TARGET_TIERS_H
