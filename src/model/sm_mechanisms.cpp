#include "model/sm_mechanisms.h"

#include "model/sm_parameters.h"

namespace nvarchsim {
namespace model {
namespace {

// The first failure wins. A later registration overwriting an earlier failure
// would report the last problem rather than the first cause.
void keep_first_failure(support::Status* held, const support::Status& fresh) {
  if (held->is_ok() && !fresh.is_ok()) {
    *held = fresh;
  }
}

}  // namespace

SmMechanisms::SmMechanisms()
    : arbiters_(),
      resolvers_(),
      register_files_(),
      divergences_(),
      spinloops_(),
      cggty_(),
      loose_round_robin_(),
      control_bits_(),
      oracle_(),
      banked_(),
      zero_cost_(),
      traced_divergence_(),
      converged_divergence_(),
      replay_traced_count_(),
      operand_driven_(),
      registration_status_() {
  keep_first_failure(&registration_status_, arbiters_.register_factory(kArbiterCggty, &cggty_));
  keep_first_failure(&registration_status_,
                     arbiters_.register_factory(kArbiterLooseRoundRobin, &loose_round_robin_));
  keep_first_failure(&registration_status_,
                     resolvers_.register_factory(kDependenceControlBits, &control_bits_));
  keep_first_failure(&registration_status_,
                     resolvers_.register_factory(kDependenceOracle, &oracle_));
  keep_first_failure(&registration_status_,
                     register_files_.register_factory(kRegisterFileBanked, &banked_));
  keep_first_failure(&registration_status_,
                     register_files_.register_factory(kRegisterFileZeroCost, &zero_cost_));
  keep_first_failure(&registration_status_,
                     divergences_.register_factory(kDivergenceTraced, &traced_divergence_));
  keep_first_failure(&registration_status_,
                     divergences_.register_factory(kDivergenceConverged, &converged_divergence_));
  keep_first_failure(
      &registration_status_,
      spinloops_.register_factory(kSpinloopReplayTracedCount, &replay_traced_count_));
  keep_first_failure(&registration_status_,
                     spinloops_.register_factory(kSpinloopOperandDriven, &operand_driven_));
}

support::Status SmMechanisms::create_arbiter(const support::ConfigTree& config,
                                             std::unique_ptr<WarpArbiter>* out) const {
  if (!registration_status_.is_ok()) {
    return registration_status_;
  }
  std::string kind;
  const support::Status status = config.get_str(kArbiterKindKey, &kind);
  if (!status.is_ok()) {
    return status;
  }
  return arbiters_.create(kind, config, out);
}

support::Status SmMechanisms::create_resolver(const support::ConfigTree& config,
                                              std::unique_ptr<DependenceResolver>* out) const {
  if (!registration_status_.is_ok()) {
    return registration_status_;
  }
  std::string kind;
  const support::Status status = config.get_str(kDependenceKindKey, &kind);
  if (!status.is_ok()) {
    return status;
  }
  return resolvers_.create(kind, config, out);
}

support::Status SmMechanisms::create_register_file(const support::ConfigTree& config,
                                                   std::unique_ptr<RegisterFile>* out) const {
  if (!registration_status_.is_ok()) {
    return registration_status_;
  }
  std::string kind;
  const support::Status status = config.get_str(kRegisterFileKindKey, &kind);
  if (!status.is_ok()) {
    return status;
  }
  return register_files_.create(kind, config, out);
}

support::Status SmMechanisms::create_divergence(const support::ConfigTree& config,
                                                std::unique_ptr<DivergenceAccounting>* out) const {
  if (!registration_status_.is_ok()) {
    return registration_status_;
  }
  std::string kind;
  const support::Status status = config.get_str(kDivergenceKindKey, &kind);
  if (!status.is_ok()) {
    return status;
  }
  return divergences_.create(kind, config, out);
}

support::Status SmMechanisms::create_spinloop(const support::ConfigTree& config,
                                              std::unique_ptr<SpinloopPolicy>* out) const {
  if (!registration_status_.is_ok()) {
    return registration_status_;
  }
  std::string kind;
  const support::Status status = config.get_str(kSpinloopKindKey, &kind);
  if (!status.is_ok()) {
    return status;
  }
  return spinloops_.create(kind, config, out);
}

}  // namespace model
}  // namespace nvarchsim
