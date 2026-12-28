#ifndef NVARCHSIM_MODEL_TARGET_IDENTITY_H
#define NVARCHSIM_MODEL_TARGET_IDENTITY_H

#include <cstdint>
#include <string>

#include "support/config_tree.h"
#include "support/status.h"
#include "trace/target.h"
#include "trace/trace_seam.h"

namespace nvarchsim {
namespace model {

struct TargetFidelity {
  std::string trace_arch;
  std::string device_sku;
  std::string timing_model;
  std::string fidelity_tier;
};

// Reads the machine-checkable target/fidelity tuple. Missing optional tuple
// fields retain a functional legacy default; an explicitly claimed correlated
// model must name a non-placeholder timing model for the same device SKU.
support::Status load_target_fidelity(
    const support::ConfigTree& config,
    const trace::TraceTargetDescriptor& traced,
    TargetFidelity* out);

struct ReplayTargetIdentity {
  bool configured;
  const trace::TraceTargetDescriptor* trace_target;
  std::uint32_t sm_version;
  TargetFidelity fidelity;
};

// Resolves the architecture used by the model and proves that it matches the
// container. Targetless replay is admitted only for published legacy sm_89
// runs; callers constructing a full GPU pass false.
support::Status resolve_replay_target(const support::ConfigTree& config,
                                      const trace::StaticTables& statics,
                                      bool allow_legacy_sm89,
                                      ReplayTargetIdentity* out);

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_TARGET_IDENTITY_H
