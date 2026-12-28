#ifndef NVARCHSIM_MODEL_REPLAY_DRIVER_H
#define NVARCHSIM_MODEL_REPLAY_DRIVER_H

#include <cstdint>

#include "engine/engine_seam.h"
#include "model/model_seam.h"
#include "model/replay_delivery.h"
#include "model/replay_supply.h"
#include "model/sm_core.h"
#include "model/sm_stats.h"
#include "support/config_tree.h"
#include "support/status.h"
#include "trace/trace_seam.h"

// The Stage 4 driver: one SM, one trace, one engine component.
//
// It is a Component and it schedules itself once per cycle rather than being
// stepped by a loop, because that is what puts the SM and the memory hierarchy
// on one timeline: a completion the environment schedules for cycle N is
// delivered by the engine at N, and the SM's own tick at N sees it.
//
// It stops scheduling when the container is spent and the SM has drained, when
// the SM records a fault, or when the supply can place nothing against an idle
// SM. spec-03 section 3 gives the engine no cycle limit for exactly this
// reason: the run ends because a component stops scheduling.

namespace nvarchsim {
namespace model {

class ReplayDriver : public engine::Component,
                     public MemoryCompletionSink,
                     public EnvironmentFaultSink {
 public:
  enum class LifecycleState : std::uint8_t {
    Constructed = 0,
    Configured,
    Running,
    Finished,
    Faulted,
  };

  ReplayDriver();
  ~ReplayDriver() override;

  // Everything the run states, before the engine runs. The reader is already
  // open: the driver reads its static tables here, and a reader that has not
  // opened a container has none.
  support::Status configure(const support::ConfigTree& config, SmEnvironment& environment,
                            trace::TraceReader& reader, std::uint32_t sm_id);

  // The SM's Issue stage consults spec-05 section 7's L0 FL cache, and
  // SmEnvironment declares no port to it. The caller built the environment and
  // is the only party holding both, so it binds the one set of caches that
  // environment owns; see SmPipeline::bind_constant_caches.
  void bind_constant_caches(ConstantCacheGroup* caches);

  // Overrides the environment fault source used by the driver. configure()
  // binds SmEnvironment::fault() automatically; this hook remains for callers
  // that keep a separate status object at an older seam.
  void bind_environment_fault(const support::Status* fault);

  // Schedules the first cycle. Separate from configure so that a caller can
  // construct several components and start them in one place.
  support::Status start(engine::Engine& engine);
  void finalize_statistics();

  const char* name() const override;
  void on_event(engine::Engine& engine, engine::Cycle now, const engine::EventTag& tag) override;
  void on_memory_complete(engine::Cycle now, const MemoryCompletion& completion) override;
  void on_environment_fault(const support::Status& status) override;

  const SmStats& stats() const { return pipeline_.stats(); }
  const ReplayDeliveryStats& delivery_stats() const { return delivery_.stats(); }
  const ReplaySupplyStats& supply_stats() const { return supply_.stats(); }

  // Empty unless the run ended on one. A report written past a non-empty fault
  // is a report of a run that did not finish.
  const support::Status& fault() const {
    if (!fault_.is_ok()) {
      return fault_;
    }
    if (environment_fault_ != nullptr && !environment_fault_->is_ok()) {
      return *environment_fault_;
    }
    static const support::Status kNoFault = support::Status::ok();
    return kNoFault;
  }
  LifecycleState state() const { return state_; }

  // Cycles the SM ran, which is one past the last cycle it ticked. It is not
  // the engine's last cycle: the memory hierarchy may schedule past the SM's
  // last tick and those cycles are not the SM's.
  engine::Cycle cycles() const { return cycles_; }
  bool finished() const {
    return state_ == LifecycleState::Finished || state_ == LifecycleState::Faulted;
  }

 private:
  // The reader answers what an event does not carry. spec-01 section 3.6 keeps
  // the handle dense and the key behind it the reader's, and model_seam.h's
  // WarpKeySource is that one question; this is the adapter onto a reader.
  class ReaderWarpKeys : public WarpKeySource {
   public:
    ReaderWarpKeys();
    void bind(trace::TraceReader* reader);
    trace::WarpKey warp_key_of(trace::WarpHandle handle) const override;

   private:
    trace::TraceReader* reader_;
  };

  void fail(const support::Status& status);

  // True when the bound environment fault is set, having ended the run on it.
  bool environment_failed();

  SmPipeline pipeline_;
  ReplayDelivery delivery_;
  ReplaySupply supply_;
  ReaderWarpKeys warp_keys_;
  trace::TraceReader* reader_;
  const support::Status* environment_fault_;

  support::Status fault_;
  engine::Cycle cycles_;
  LifecycleState state_;
};

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_REPLAY_DRIVER_H
