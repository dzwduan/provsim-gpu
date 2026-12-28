#include "engine/engine_seam.h"
#include "model/model_seam.h"
#include "model/replay_delivery.h"
#include "model/sm_core.h"
#include "model/sm_stats.h"
#include "model/target_identity.h"
#include "support/config_tree.h"
#include "support/status.h"
#include "trace/trace_seam.h"

// The seam's SmCore. It is defined in a replay_ file and not in sm_core.cpp
// because it is the driver's class and not the microarchitecture's: it is what
// carries an SM on the engine and receives events from outside, which is the
// same job ReplayDriver does with a reader in hand. SmPipeline is the
// microarchitecture, and it is what both of them own.
//
// The seam's declared shape is what bounds what this class can do, and at
// Stage 4 integration that shape was changed once, for the reason recorded in
// spec-00 section 5.4. An event of spec-01 section 3.6 names four things it
// does not carry:
//
//     addr_first/addr_count  -> the batch's LaneAddress array
//     operand_first/count    -> the batch's LaneOperand array
//     static_id              -> the reader's StaticTables
//     warp                   -> a dense handle; the CTA and the ordinal within
//                               it are the reader's WarpKey
//
// The first two are per batch and arrive with the event; the last two are
// immutable for the container and arrive once through bind_trace. The whole
// conversion is ReplayDelivery's and is shared with ReplayDriver, so the two
// callers cannot come to disagree about what an event means.

namespace nvarchsim {
namespace model {

struct SmCore::Impl {
  Impl(engine::Engine& engine_in, SmEnvironment& environment_in,
       const support::ConfigTree& config_in)
      : engine(&engine_in),
        environment(&environment_in),
        config(config_in),
        pipeline(),
        delivery(),
        configured(),
        trace_bound(false),
        scheduled(false) {}

  engine::Engine* engine;
  SmEnvironment* environment;
  support::ConfigTree config;
  SmPipeline pipeline;
  ReplayDelivery delivery;

  // The constructor cannot return it. A configuration this class rejects
  // leaves the pipeline with no sub-core, so every event is undeliverable and
  // the counter that says so is non-zero from the first one.
  support::Status configured;
  bool trace_bound;
  bool scheduled;
};

namespace {

constexpr std::uint32_t kTickEvent = 1;
constexpr std::uint32_t kSingleSmId = 0;

engine::EventTag tick_tag() {
  engine::EventTag tag;
  tag.kind = kTickEvent;
  tag.payload = 0;
  return tag;
}

}  // namespace

SmCore::SmCore(engine::Engine& engine, SmEnvironment& environment,
               const support::ConfigTree& config)
    : impl_(new Impl(engine, environment, config)) {
  // The seam passes no identifier and the stage this class is fixed at has one
  // SM, so the SM identifier is 0. It is the identifier the environment routes
  // completions by and the one the memory tokens carry.
  impl_->delivery.bind(&impl_->pipeline, &environment, nullptr, nullptr);
  environment.bind_fault_sink(this);
  environment.attach(kSingleSmId, this);
}

SmCore::~SmCore() {}

const char* SmCore::name() const { return "sm_core"; }

const SmStats& SmCore::stats() const {
  return impl_->pipeline.statistics_snapshot();
}

void SmCore::finalize_statistics() { impl_->pipeline.finalize_statistics(); }

const support::Status& SmCore::fault() const {
  if (!impl_->configured.is_ok()) {
    return impl_->configured;
  }
  if (!impl_->pipeline.fault().is_ok()) {
    return impl_->pipeline.fault();
  }
  return impl_->environment->fault();
}

void SmCore::bind_trace(const trace::StaticTables& tables, const WarpKeySource& warps) {
  ReplayTargetIdentity target = {};
  impl_->configured = resolve_replay_target(impl_->config, tables, true, &target);
  if (impl_->configured.is_ok()) {
    impl_->configured = impl_->pipeline.configure(
        impl_->config, *impl_->environment, kSingleSmId, target.sm_version);
  }
  if (!impl_->configured.is_ok()) {
    impl_->trace_bound = false;
    return;
  }
  impl_->pipeline.set_static_tables(&tables);
  impl_->delivery.bind(&impl_->pipeline, impl_->environment, &tables, &warps);
  impl_->trace_bound = true;
}

DeliveryResult SmCore::deliver(const trace::TraceEvent& event, const trace::EventBatch& batch) {
  if (!impl_->trace_bound || !fault().is_ok()) {
    impl_->pipeline.stats().count(SmStats::kSeamEventsUndeliverable);
    return DeliveryResult::Dropped;
  }
  const DeliveryResult result = impl_->delivery.deliver(event, batch.addrs, batch.operands);
  if (result == DeliveryResult::Dropped) {
    // Retry is not counted here. It says the caller should offer the event
    // again, so an event counted at every offer would report a number of
    // undeliverable events that grows with how often the caller retries.
    impl_->pipeline.stats().count(SmStats::kSeamEventsUndeliverable);
  }
  if (!fault().is_ok()) {
    impl_->scheduled = false;
    impl_->pipeline.finalize_statistics();
    return result;
  }
  if (!impl_->scheduled) {
    impl_->scheduled = true;
    impl_->engine->schedule(impl_->engine->now(), this, tick_tag());
  }
  return result;
}

void SmCore::on_event(engine::Engine& engine, engine::Cycle now, const engine::EventTag&) {
  if (!fault().is_ok()) {
    impl_->scheduled = false;
    impl_->pipeline.finalize_statistics();
    return;
  }
  impl_->pipeline.tick(now);
  if (!fault().is_ok()) {
    impl_->scheduled = false;
    impl_->pipeline.finalize_statistics();
    return;
  }
  impl_->delivery.release_slot_if_drained();
  if (!fault().is_ok()) {
    impl_->scheduled = false;
    impl_->pipeline.finalize_statistics();
    return;
  }
  // An SM with nothing resident and nothing in flight stops scheduling, and
  // deliver starts it again. A component that woke every cycle for the whole
  // run would keep the engine's queue non-empty and turn "the run ends when the
  // queue drains" into a run that never ends.
  impl_->scheduled = impl_->pipeline.busy() || impl_->pipeline.resident_warps() != 0;
  if (impl_->scheduled) {
    engine.schedule(now + 1, this, tick_tag());
  } else {
    impl_->pipeline.finalize_statistics();
  }
}

void SmCore::on_memory_complete(engine::Cycle now, const MemoryCompletion& completion) {
  impl_->pipeline.on_memory_complete(now, completion);
  if (!impl_->pipeline.fault().is_ok() ||
      !impl_->environment->fault().is_ok()) {
    impl_->scheduled = false;
    impl_->pipeline.finalize_statistics();
  }
}

void SmCore::on_environment_fault(const support::Status& status) {
  static_cast<void>(status);
  impl_->scheduled = false;
  impl_->pipeline.finalize_statistics();
}

}  // namespace model
}  // namespace nvarchsim
