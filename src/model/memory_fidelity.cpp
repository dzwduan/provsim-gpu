#include "model/memory_fidelity.h"

#include "support/diagnostic.h"

namespace nvarchsim {
namespace model {

FixedLatencyMemory::FixedLatencyMemory(const MemoryParams& params)
    : hit_latency_(params.l1_hit_latency_cycles),
      // spec-05 section 6 states this channel in one sentence: the bandwidth
      // expresses the two-cycle acceptance interval and the latency expresses
      // the hit time. Both halves are here rather than one being a counter,
      // which is what makes the interval follow from memory.line_bytes and
      // memory.l1.port_bytes_per_cycle instead of being a third parameter that
      // can disagree with them.
      port_(params.l1_hit_latency_cycles, params.l1_port_bytes_per_cycle),
      requests_("fixed-latency-requests") {}

const char* FixedLatencyMemory::name() const { return "memory.fixed_latency"; }

MemoryIssue FixedLatencyMemory::issue(engine::Cycle now,
                                      const MemoryRequest& request,
                                      const LatencyRow& row,
                                      engine::Cycle completion_delay,
                                      MemoryLineCompletionSink* sink,
                                      std::uint32_t cookie) {
  static_cast<void>(sink);
  static_cast<void>(cookie);
  requests_.add(1);

  // The port decides when this request is taken, not when its data arrives.
  // Channel::offer returns start + latency and the acceptance cycle is start,
  // recovered here by subtracting the latency it was constructed with.
  //
  // The row is then applied from acceptance, and the port's own latency is not
  // added again. The section 4 rows measure issue to write-back for an access
  // that hits, so the array look-up is already inside the number; adding the
  // hit time to it would count the same cycles twice. The channel still carries
  // that latency because spec-05 section 6 says the port has it and because
  // two_level needs an acceptance-to-array time to build its own arrival from.
  const engine::Cycle accepted = port_.offer(now, request.bytes) - hit_latency_;

  // A store has no RAW column in the section 4 table: it has no register
  // destination, so there is nothing for a consumer to wait on and the
  // measurement does not exist. Its WAR is what the access costs the hierarchy,
  // and it is the service time the PRT completes on.
  const engine::Cycle latency = row.has_raw ? row.raw : row.war;
  return MemoryIssue{false, accepted + latency + completion_delay};
}

bool FixedLatencyMemory::port_would_block(engine::Cycle now) const {
  return port_.would_block(now);
}

engine::Cycle FixedLatencyMemory::port_ready_cycle(engine::Cycle now) const {
  return port_.next_accept_cycle(now);
}

void FixedLatencyMemory::invalidate_l1(engine::Cycle now) {
  static_cast<void>(now);
}

void FixedLatencyMemory::emit(engine::StatisticsSink& sink) const {
  sink.emit_counter(name(), requests_);
}

NullMemory::NullMemory() : requests_("null-requests") {}

const char* NullMemory::name() const { return "memory.null"; }

MemoryIssue NullMemory::issue(engine::Cycle now, const MemoryRequest& request,
                              const LatencyRow& row,
                              engine::Cycle completion_delay,
                              MemoryLineCompletionSink* sink,
                              std::uint32_t cookie) {
  // The request and the row are read by every other fidelity and by none here.
  // Naming them and using neither is the whole of this model: a run under it
  // measures spec-04's pipeline with the memory hierarchy contributing nothing.
  static_cast<void>(request);
  static_cast<void>(row);
  static_cast<void>(sink);
  static_cast<void>(cookie);
  requests_.add(1);
  return MemoryIssue{false, now + completion_delay};
}

bool NullMemory::port_would_block(engine::Cycle now) const {
  static_cast<void>(now);
  return false;
}

engine::Cycle NullMemory::port_ready_cycle(engine::Cycle now) const {
  return now;
}

void NullMemory::invalidate_l1(engine::Cycle now) {
  static_cast<void>(now);
}

void NullMemory::emit(engine::StatisticsSink& sink) const {
  sink.emit_counter(name(), requests_);
}

MemoryModelHandle FixedLatencyMemoryFactory::create(const support::ConfigTree& config) {
  MemoryModelHandle handle;
  MemoryParams params;
  handle.status = load_memory_params(config, &params);
  if (!handle.status.is_ok()) {
    return handle;
  }
  handle.model.reset(new FixedLatencyMemory(params));
  return handle;
}

MemoryModelHandle NullMemoryFactory::create(const support::ConfigTree& config) {
  // Reads nothing. A fidelity that returns immediately has no parameter, and
  // requiring the structural keys here would make isolating spec-04 depend on a
  // configuration the isolation does not use.
  static_cast<void>(config);
  MemoryModelHandle handle;
  handle.model.reset(new NullMemory());
  return handle;
}

}  // namespace model
}  // namespace nvarchsim
