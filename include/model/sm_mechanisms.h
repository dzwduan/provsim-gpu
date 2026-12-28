#ifndef NVARCHSIM_MODEL_SM_MECHANISMS_H
#define NVARCHSIM_MODEL_SM_MECHANISMS_H

#include <memory>

#include "engine/registry.h"
#include "model/sm_arbiter.h"
#include "model/sm_dependence.h"
#include "model/sm_divergence.h"
#include "model/sm_register_file.h"
#include "model/sm_spinloop.h"
#include "support/config_tree.h"
#include "support/status.h"

// The SM's selectable mechanisms, in one object.
//
// Each mechanism this layer owns is a registry over an interface plus the
// implementations registered into it, and the run's configuration names which
// implementation to build. Selection is by configuration and never by build
// flag, so a configuration naming an implementation nobody has run since it was
// written still links and still runs.
//
// The alternative shape -- a registry per mechanism, each reached through a
// function returning a static -- was rejected because it puts mutable state at
// namespace scope, which two SMs in one process then share.

namespace nvarchsim {
namespace model {

class SmMechanisms {
 public:
  SmMechanisms();

  // Registration happens in the constructor and cannot fail on any input this
  // object controls, but the registry reports a duplicate name rather than
  // replacing, so the result is carried instead of dropped: a second
  // implementation registered under one name would otherwise disappear here and
  // reappear as a run that silently used the first.
  const support::Status& registration_status() const { return registration_status_; }

  const engine::Registry<WarpArbiterFactory>& arbiters() const { return arbiters_; }
  const engine::Registry<DependenceResolverFactory>& resolvers() const { return resolvers_; }
  const engine::Registry<RegisterFileFactory>& register_files() const { return register_files_; }
  const engine::Registry<DivergenceAccountingFactory>& divergences() const {
    return divergences_;
  }
  const engine::Registry<SpinloopPolicyFactory>& spinloops() const { return spinloops_; }

  // Reads the selection key and builds what it names. A missing key is an error
  // from the configuration and an unknown name is an error from the registry
  // listing what is registered; neither falls back to a default, because a
  // configuration that silently fell back would make a typo look like a result.
  support::Status create_arbiter(const support::ConfigTree& config,
                                 std::unique_ptr<WarpArbiter>* out) const;
  support::Status create_resolver(const support::ConfigTree& config,
                                  std::unique_ptr<DependenceResolver>* out) const;
  support::Status create_register_file(const support::ConfigTree& config,
                                       std::unique_ptr<RegisterFile>* out) const;
  support::Status create_divergence(const support::ConfigTree& config,
                                    std::unique_ptr<DivergenceAccounting>* out) const;
  support::Status create_spinloop(const support::ConfigTree& config,
                                  std::unique_ptr<SpinloopPolicy>* out) const;

 private:
  engine::Registry<WarpArbiterFactory> arbiters_;
  engine::Registry<DependenceResolverFactory> resolvers_;
  engine::Registry<RegisterFileFactory> register_files_;
  engine::Registry<DivergenceAccountingFactory> divergences_;
  engine::Registry<SpinloopPolicyFactory> spinloops_;

  // The factories are members rather than heap allocations because the registry
  // holds them by pointer and does not own them.
  CggtyArbiterFactory cggty_;
  LooseRoundRobinArbiterFactory loose_round_robin_;
  ControlBitResolverFactory control_bits_;
  OracleResolverFactory oracle_;
  BankedRegisterFileFactory banked_;
  ZeroCostRegisterFileFactory zero_cost_;
  TracedDivergenceFactory traced_divergence_;
  ConvergedDivergenceFactory converged_divergence_;
  ReplayTracedCountPolicyFactory replay_traced_count_;
  OperandDrivenPolicyFactory operand_driven_;

  support::Status registration_status_;
};

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_SM_MECHANISMS_H
