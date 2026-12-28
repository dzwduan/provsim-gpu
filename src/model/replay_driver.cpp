#include "model/replay_driver.h"

#include <sstream>

#include "model/target_identity.h"
#include "support/diagnostic.h"

namespace nvarchsim {
namespace model {
namespace {

// The driver schedules one kind of event and reads no payload from it. The tag
// is still given a kind rather than left at zero, because a component that ever
// receives a second kind has to be able to tell them apart and a zero that
// means "the only one" cannot be extended without changing what zero meant.
constexpr std::uint32_t kTickEvent = 1;

engine::EventTag tick_tag() {
  engine::EventTag tag;
  tag.kind = kTickEvent;
  tag.payload = 0;
  return tag;
}

const char* lifecycle_state_name(ReplayDriver::LifecycleState state) {
  switch (state) {
    case ReplayDriver::LifecycleState::Constructed: return "Constructed";
    case ReplayDriver::LifecycleState::Configured: return "Configured";
    case ReplayDriver::LifecycleState::Running: return "Running";
    case ReplayDriver::LifecycleState::Finished: return "Finished";
    case ReplayDriver::LifecycleState::Faulted: return "Faulted";
  }
  return "Unknown";
}

support::Status lifecycle_error(const char* operation,
                                ReplayDriver::LifecycleState state) {
  std::ostringstream detail;
  detail << operation << " is not valid while the replay driver is in state "
         << lifecycle_state_name(state);
  return support::Status::error(support::diagnostic_id::kLifecycle, detail.str());
}

}  // namespace

ReplayDriver::ReaderWarpKeys::ReaderWarpKeys() : reader_(nullptr) {}

void ReplayDriver::ReaderWarpKeys::bind(trace::TraceReader* reader) { reader_ = reader; }

trace::WarpKey ReplayDriver::ReaderWarpKeys::warp_key_of(trace::WarpHandle handle) const {
  return reader_->warp_key(handle);
}

ReplayDriver::ReplayDriver()
    : pipeline_(),
      delivery_(),
      supply_(),
      warp_keys_(),
      reader_(nullptr),
      environment_fault_(nullptr),
      fault_(),
      cycles_(0),
      state_(LifecycleState::Constructed) {}

ReplayDriver::~ReplayDriver() {}

support::Status ReplayDriver::configure(const support::ConfigTree& config,
                                        SmEnvironment& environment, trace::TraceReader& reader,
                                        std::uint32_t sm_id) {
  if (state_ != LifecycleState::Constructed) {
    return lifecycle_error("configure", state_);
  }
  const auto configuration_failed = [this](const support::Status& failure) {
    // configure() schedules nothing. Clear the driver-owned bindings so a
    // caller can correct the configuration and retry without exposing a
    // partially bound reader or environment to the next attempt.
    reader_ = nullptr;
    environment_fault_ = nullptr;
    pipeline_.reset();
    delivery_ = ReplayDelivery();
    supply_ = ReplaySupply();
    warp_keys_.bind(nullptr);
    fault_ = support::Status::ok();
    cycles_ = 0;
    state_ = LifecycleState::Constructed;
    return failure;
  };
  ReplayTargetIdentity target = {};
  support::Status status =
      resolve_replay_target(config, reader.statics(), true, &target);
  if (!status.is_ok()) {
    return configuration_failed(status);
  }
  status = pipeline_.configure(config, environment, sm_id, target.sm_version);
  if (!status.is_ok()) {
    return configuration_failed(status);
  }
  status = supply_.configure(config);
  if (!status.is_ok()) {
    return configuration_failed(status);
  }

  reader_ = &reader;
  // The tables are the reader's and live as long as it does, so the SM holds
  // them by pointer and every row it issues is a pointer into them.
  pipeline_.set_static_tables(&reader.statics());
  warp_keys_.bind(&reader);
  delivery_.bind(&pipeline_, &environment, &reader.statics(), &warp_keys_);
  supply_.bind(&reader, &delivery_, &pipeline_);

  // The SM answers its own completions: the seam names one sink per SM and the
  // driver is the component that carries the SM.
  if (!environment.fault().is_ok()) {
    return configuration_failed(environment.fault());
  }
  environment.attach(sm_id, this);
  environment.bind_fault_sink(this);
  environment_fault_ = &environment.fault();
  state_ = LifecycleState::Configured;
  return support::Status::ok();
}

void ReplayDriver::bind_constant_caches(ConstantCacheGroup* caches) {
  pipeline_.bind_constant_caches(caches);
}

void ReplayDriver::bind_environment_fault(const support::Status* fault) {
  environment_fault_ = fault;
}

support::Status ReplayDriver::start(engine::Engine& engine) {
  if (state_ != LifecycleState::Configured) {
    return lifecycle_error("start", state_);
  }
  state_ = LifecycleState::Running;
  engine.schedule(engine.now(), this, tick_tag());
  return support::Status::ok();
}

void ReplayDriver::finalize_statistics() {
  pipeline_.finalize_statistics();
}

const char* ReplayDriver::name() const { return "replay_driver"; }

void ReplayDriver::fail(const support::Status& status) {
  if (status.is_ok()) {
    return;
  }
  if (fault_.is_ok()) {
    fault_ = status;
  }
  pipeline_.finalize_statistics();
  state_ = LifecycleState::Faulted;
}

bool ReplayDriver::environment_failed() {
  if (environment_fault_ == nullptr || environment_fault_->is_ok()) {
    return false;
  }
  fail(*environment_fault_);
  return true;
}

void ReplayDriver::on_event(engine::Engine& engine, engine::Cycle now, const engine::EventTag&) {
  if (state_ != LifecycleState::Running) {
    return;
  }

  // The state the supply is about to run against. Taken before the pump: the
  // tick of the previous cycle has already run and so has the CTA slot release
  // that follows it, so this is the state that decides what the pump can do.
  // Not busy means no warp holds a row, nothing is in flight, and no completion
  // is outstanding -- the tick about to run can change nothing.
  const bool idle_before = !pipeline_.busy();

  const support::Status supplied = supply_.pump();
  if (!supplied.is_ok()) {
    fail(supplied);
    return;
  }
  // The environment's own failure, which its seam has no return value for. It
  // is read before the blocked branch below, because a CTA refused for its
  // shared-memory carveout blocks the supply in the same cycle it is refused,
  // and the environment's detail names the two numbers while the branch below
  // can only name the kind.
  if (environment_failed()) {
    return;
  }

  if (idle_before && supply_.blocked()) {
    // The SM had nothing to run and the supply still could not place the event
    // it holds, so the next cycle is this cycle and the run would not end. Both
    // causes are the CTA not being admitted, and ReplayDelivery keeps which:
    // the environment refused the slot, or the sub-core the CTA's warp belongs
    // to has no free warp slot.
    //
    // Not NVSIM-E-TRACE-SUPPLY-EXHAUSTED, which spec-03 section 8 defines as
    // the total event budget being full while the warp the model wants to issue
    // is empty. That is a different condition and this branch is not it: an
    // idle SM holds no rows, so its supplied depth is zero and no budget is
    // held. Reporting it here named a bound the run never reached.
    const char* cause = "the CTA's warp has no free slot in its sub-core";
    if (delivery_.last_retry_reason() == RetryReason::CtaSlotRefused) {
      cause = "the memory environment refused the CTA a slot";
    }
    std::ostringstream detail;
    detail << cause << ", and the SM has nothing to run, so no later cycle differs from this one";
    fail(support::Status::error(support::diagnostic_id::kCtaNotAdmitted, detail.str()));
    return;
  }

  pipeline_.tick(now);
  cycles_ = now + 1;
  delivery_.release_slot_if_drained();

  if (!pipeline_.fault().is_ok()) {
    fail(pipeline_.fault());
    return;
  }
  // Again after the tick: a release the map could not hold is recorded during
  // it, and a run that drains on this cycle would otherwise end with a fault
  // nothing read.
  if (environment_failed()) {
    return;
  }
  if (supply_.exhausted() && !pipeline_.busy() && pipeline_.resident_warps() == 0) {
    pipeline_.finalize_statistics();
    state_ = LifecycleState::Finished;
    return;
  }
  engine.schedule(now + 1, this, tick_tag());
}

void ReplayDriver::on_memory_complete(engine::Cycle now, const MemoryCompletion& completion) {
  const bool delivered = pipeline_.on_memory_complete(now, completion);
  static_cast<void>(delivered);
  if (!pipeline_.fault().is_ok()) {
    fail(pipeline_.fault());
    return;
  }
  if (environment_fault_ != nullptr && !environment_fault_->is_ok()) {
    fail(*environment_fault_);
  }
}

void ReplayDriver::on_environment_fault(const support::Status& status) {
  fail(status);
}

}  // namespace model
}  // namespace nvarchsim
