#ifndef NVARCHSIM_MODEL_MEMORY_ENVIRONMENT_H
#define NVARCHSIM_MODEL_MEMORY_ENVIRONMENT_H

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "engine/engine_seam.h"
#include "engine/registry.h"
#include "engine/statistics.h"
#include "model/memory_constant.h"
#include "model/memory_fidelity.h"
#include "model/memory_latency.h"
#include "model/memory_model.h"
#include "model/memory_params.h"
#include "model/memory_prt.h"
#include "model/memory_stats.h"
#include "model/memory_translation.h"
#include "model/model_seam.h"
#include "support/config_tree.h"
#include "support/status.h"

// The SmEnvironment implementation of Stage 4, and the two registries that
// select it and the memory model behind it.
//
// Everything above the coalescer lives here and everything below it lives
// behind MemoryModel. The split is spec-05 section 9's and it is what makes the
// fidelities substitutable: the coalescer, the pending request table, the
// shared bank serialisation and the release map are the same code under every
// memory.kind, and only the arrival of a line changes.

namespace nvarchsim {
namespace model {

// A warp is 32 lanes, so an access carrying more addresses than that is
// malformed rather than large. The environment's per-access line array is this
// size and is a member of the call, not an allocation.
inline constexpr std::uint16_t kMaxLanesPerAccess = 32;
inline constexpr std::uint16_t kMaxLineRequestsPerAccess = 64;

// The only event this component schedules for itself: one line has arrived, and
// the payload is the PRT slot it belongs to. No stale event is possible because
// a slot is freed exactly when its last line arrives.
inline constexpr std::uint32_t kLineArrivalEvent = 1;

// The spinloop release map of spec-04 section 10.2.
//
// It sits here rather than in a fidelity because a release executed by one SM
// ends a wait in another and SmEnvironment is the only device-scope object an
// SM already holds. It consults no implementation of spec-05: publish and
// observe compare a cycle against a stored cycle. spec-04 section 11 commits a
// check that one trace under two fidelities gives different spinloop iteration
// counts, which is only meaningful if this is the same code in both.
class SpinloopReleaseMap {
 public:
  explicit SpinloopReleaseMap(std::uint32_t max_entries);

  // The value becomes observable at now and not before. A second release of an
  // address already present overwrites it and consumes no new entry, because a
  // release site executed twice is one address released twice.
  //
  // Returns false when the bound is reached and the release was not recorded.
  // An insertion past the bound is never an eviction: an evicted release is a
  // wait that never ends, which appears as a hang rather than as a bound.
  bool publish(engine::Cycle now, std::uint32_t allocation_id, std::uint64_t offset,
               std::uint64_t value);

  bool observe(engine::Cycle now, std::uint32_t allocation_id, std::uint64_t offset,
               std::uint64_t* out) const;

  std::size_t size() const;

 private:
  struct Release {
    std::uint32_t allocation_id;
    std::uint64_t offset;
    std::uint64_t value;
    engine::Cycle visible_from;
  };

  std::vector<Release> releases_;  // sorted by allocation and then offset
  std::uint32_t max_entries_;
};

class SingleClientEnvironment : public SmEnvironment,
                                public engine::Component,
                                public MemoryLineCompletionSink {
 public:
  SingleClientEnvironment(engine::Engine& engine, const MemoryParams& params,
                          const LatencyTable& table, std::unique_ptr<MemoryModel> model);
  ~SingleClientEnvironment() override;

  // SmEnvironment.
  void attach(std::uint32_t sm_id, MemoryCompletionSink* sink) override;
  MemoryAdmission admission(std::uint32_t sm_id) const override;
  void account_admission_wait(MemoryAdmissionBlock block,
                              engine::Cycle cycles) override;
  support::Status submit(const MemoryAccess& access) override;
  void invalidate_l1(engine::Cycle now, std::uint32_t sm_id) override;
  bool acquire_cta_slot(const CtaDescriptor& request, CtaSlot* out) override;
  void release_cta_slot(const CtaSlot& slot) override;
  void publish_release(engine::Cycle now, std::uint32_t allocation_id, std::uint64_t offset,
                       std::uint64_t value) override;
  bool observe_release(engine::Cycle now, std::uint32_t allocation_id, std::uint64_t offset,
                       std::uint64_t* out) const override;
  const support::Status& fault() const override;
  void bind_fault_sink(EnvironmentFaultSink* sink) override;

  // engine::Component.
  const char* name() const override;
  void on_event(engine::Engine& engine, engine::Cycle now, const engine::EventTag& tag) override;

  // MemoryLineCompletionSink.
  void on_memory_line_complete(engine::Cycle now, std::uint32_t cookie) override;

  // Not on the seam. SmEnvironment declares no statistics member, so a run that
  // wants spec-05 section 10's rows reaches the implementation directly; see
  // the report accompanying this plan.
  void emit_statistics(engine::StatisticsSink& sink) const;
  const MemoryStats& stats() const;

  // Full-GPU replay binds every per-SM front end to one device-scope map. A
  // single-SM run keeps using the map owned by this environment.
  void bind_release_map(SpinloopReleaseMap* releases);
  void bind_translation_state(TranslationState* translation);

  // Not on the seam either. spec-05 section 7's L0 FL cache is consulted in
  // spec-04 section 4's Issue stage, which is above this interface, and
  // SmEnvironment declares no constant-cache port. The caches are one
  // implementation asserted from both plans, so the SM reaches them here rather
  // than building a second set that would hold a different working set; see the
  // report accompanying this plan. Non-const because a look-up is a reference
  // and a reference changes what is resident.
  ConstantCacheGroup& constant_caches();

  // Compatibility accessor for callers that predate SmEnvironment::fault().
  // It is the same first-fault value and remains useful in reports that expose
  // the environment separately from the driver.
  const support::Status& last_error() const;

 private:
  void record_fault(const support::Status& status);
  std::uint32_t line_bytes_for(trace::MemorySpace space) const;
  void arrive_line(engine::Cycle now, std::uint32_t slot);

  engine::Engine& engine_;
  MemoryParams params_;
  LatencyTable table_;
  std::unique_ptr<MemoryModel> model_;
  PendingRequestTable prt_;
  ConstantCacheGroup constants_;
  SpinloopReleaseMap releases_;
  SpinloopReleaseMap* release_map_;
  TranslationState* translation_;

  // The line count of each open access, for the completion's statistics-only
  // lines field. It is here and not in the PRT entry because spec-05 section 3
  // fixes that entry's field set at four members and a fifth would be a field
  // the fidelity swap has to carry.
  std::vector<std::uint32_t> lines_of_slot_;

  MemoryCompletionSink* sink_;
  EnvironmentFaultSink* fault_sink_;
  std::uint32_t sm_id_;
  bool attached_;
  bool cta_resident_;

  // Distinct cycles, not queries: four sub-cores asking in one cycle is one
  // cycle of back pressure. Mutable because would_accept is const at the seam.
  mutable engine::Cycle last_prt_wait_cycle_;
  mutable engine::Cycle last_port_wait_cycle_;
  mutable bool had_prt_wait_;
  mutable bool had_port_wait_;

  MemoryStats stats_;
  support::Status last_error_;
};

// memory.kind values the one-SM environment can construct. Full-GPU two_level
// state is owned and built directly by GpuReplayDriver.
class MemoryFidelityRegistry {
 public:
  MemoryFidelityRegistry();

  MemoryFidelityRegistry(const MemoryFidelityRegistry&) = delete;
  MemoryFidelityRegistry& operator=(const MemoryFidelityRegistry&) = delete;

  // Reads memory.kind, which no file this plan ships defines: it is a run
  // selection. An unregistered name is refused with the registered list, which
  // is what makes a typo distinguishable from a fidelity that does not exist.
  support::Status create(const support::ConfigTree& config,
                         std::unique_ptr<MemoryModel>* out) const;

  std::vector<std::string> names() const;

 private:
  FixedLatencyMemoryFactory fixed_latency_;
  NullMemoryFactory null_;
  engine::Registry<MemoryModelFactory> registry_;
  support::Status registration_;
};

struct SmEnvironmentHandle {
  support::Status status;  // ok only when environment is non-null
  std::unique_ptr<SmEnvironment> environment;
};

// This plan's factory interface for sm_environment.kind, taking one argument so
// that engine::Registry can deduce its product.
//
// The seam's SmEnvironmentFactory takes two -- an Engine and a ConfigTree --
// and returns a bare unique_ptr, so it fits neither the registry's one-argument
// create nor a failure that has a reason. The engine is bound into the factory
// instead of being passed through the call, which is what makes the two shapes
// meet without changing either.
class EnvironmentFactory {
 public:
  virtual ~EnvironmentFactory() {}
  virtual SmEnvironmentHandle create(const support::ConfigTree& config) = 0;
};

class SingleClientEnvironmentFactory : public EnvironmentFactory {
 public:
  SingleClientEnvironmentFactory(engine::Engine* engine, const MemoryFidelityRegistry* fidelities);

  SmEnvironmentHandle create(const support::ConfigTree& config) override;

 private:
  engine::Engine* engine_;
  const MemoryFidelityRegistry* fidelities_;
};

// The single environment the registry actually constructs.
//
// It owns the memory.kind registry, because an environment is constructed with
// the memory model its configuration names and the two selections are made in
// one call. spec-05 section 8 states the two axes and why they are not one key:
// a single key would have made single_client and shared unreachable and put
// three memory fidelities under a key that does not select a memory fidelity.
class SmEnvironmentRegistry {
 public:
  explicit SmEnvironmentRegistry(engine::Engine& engine);

  SmEnvironmentRegistry(const SmEnvironmentRegistry&) = delete;
  SmEnvironmentRegistry& operator=(const SmEnvironmentRegistry&) = delete;

  support::Status create(const support::ConfigTree& config,
                         std::unique_ptr<SmEnvironment>* out) const;

  std::vector<std::string> names() const;
  std::vector<std::string> memory_names() const;

 private:
  MemoryFidelityRegistry fidelities_;
  SingleClientEnvironmentFactory single_client_;
  engine::Registry<EnvironmentFactory> registry_;
  support::Status registration_;
};

// The seam's factory, implemented over the registry above.
//
// SmEnvironmentFactory::create returns a unique_ptr and has no Status, so a
// configuration this refuses arrives at the caller as a null pointer. The
// reason is not discarded -- it is held here and last_status names it -- but a
// caller holding only the seam's interface cannot see it, which is stated in
// the report rather than worked around by changing the seam.
class SingleClientSmEnvironmentFactory : public SmEnvironmentFactory {
 public:
  SingleClientSmEnvironmentFactory();

  std::unique_ptr<SmEnvironment> create(engine::Engine& engine,
                                        const support::ConfigTree& config) override;

  const support::Status& last_status() const;

 private:
  support::Status last_status_;
};

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_MEMORY_ENVIRONMENT_H
