#ifndef NVARCHSIM_ENGINE_ENGINE_SEAM_H
#define NVARCHSIM_ENGINE_ENGINE_SEAM_H

#include <cstddef>
#include <cstdint>
#include <memory>

#include "support/config_tree.h"

// The engine seam, spec-00 section 5.3, with the semantics in spec-03
// section 3.
//
// The engine knows nothing about warps, instructions, caches or memory.
//
// Every class here is declared and none is defined: no function body, no
// data-member initialiser, no out-of-line definition. The engine layer supplies
// all of them. Engine and Channel state their member set here because the
// layers above call those members and spec-03 sections 3 and 5 fix them, and
// they state no data member because the queue is a replaceable primitive --
// binary heap, calendar queue or ladder, per spec-00 section 6 -- and a storage
// decision taken here would be taken in the wrong layer. Each holds a pointer
// to an implementation type this header declares and src/engine/ defines, which
// is the one arrangement under which the member set is settled here and the
// representation is settled there.

namespace nvarchsim {
namespace engine {

using Cycle = std::uint64_t;

// Two integers, opaque to the engine. Deliberately not a variant, not a
// pointer, and not a type-erased payload: a pointer would make the engine's
// ordering depend on allocation addresses, and a variant would make the engine
// depend on the set of message types, which is the upward dependency the
// layering forbids. A component needing a richer payload owns a table and puts
// an index in payload.
struct EventTag {
  std::uint32_t kind;
  std::uint64_t payload;
};

// The two are mutually referential -- a component is scheduled on an engine and
// receives one -- so one of the pair is named before it is defined.
class Engine;

// What the engine schedules. Implemented above this layer, so its shape is
// settled here and not by whichever layer implements it first.
class Component {
 public:
  virtual ~Component() {}
  virtual const char* name() const = 0;
  virtual void on_event(Engine& engine, Cycle now, const EventTag& tag) = 0;
};

// spec-03 section 3 for the member set and section 4 for what it guarantees.
// schedule with at < now() is a hard failure and never a clamp: an event
// scheduled into the past means a component computed a latency from a cycle
// that had already passed, and clamping produces a plausible number that is
// wrong. run takes no cycle limit, because a run that must stop early does so
// by a component ceasing to schedule and a limit belongs to the harness.
//
// There is no global instance and no static mutable state, per DR-0002: the
// owner constructs one and passes it explicitly, which is what lets a reference
// configuration and a candidate configuration run in one process.
class Engine {
 public:
  Engine();
  ~Engine();

  void schedule(Cycle at, Component* target, const EventTag& tag);
  Cycle now() const;
  std::size_t pending_event_count() const;
  std::size_t peak_pending_event_count() const;
  void run();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Abstract bandwidth plus latency: offer computes start = max(now, next_free),
// arrival = start + latency, next_free = start + ceil(bytes / bytes_per_cycle),
// and next_free is the whole of the state. spec-03 section 5.
//
// One concrete class, not an interface. spec-00 section 6's primitive table
// lists fixed-latency, bandwidth-limited and contended against this row, which
// reads as substitution by configuration; spec-03 section 5 gives Channel
// non-virtual members and one state variable, and the per-layer spec is what
// settles a shape spec-00 section 5 calls normative only in outline. The first
// two of those alternatives are parameterisations of this one model.
//
// The bandwidth is an integer because ceil(bytes / bytes_per_cycle) decides an
// arrival cycle: a floating-point divide would put rounding inside the ordering
// that spec-03 section 4 requires to be reproducible across processes.
//
// A channel does not model retry -- an offer that cannot be served at now is
// reported as a later arrival cycle, never as a rejection the sender resends --
// and it is a collaborator rather than a Component: it never enters the event
// queue, and the component that offered schedules its own wake-up at the
// arrival cycle it was given.
class Channel {
 public:
  Channel(Cycle latency, std::uint32_t bytes_per_cycle);
  ~Channel();

  Cycle offer(Cycle now, std::uint32_t bytes);
  bool would_block(Cycle now) const;
  // The first cycle at or after now at which an offer starts immediately.
  Cycle next_accept_cycle(Cycle now) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Fidelity is per component and selected by configuration rather than by build
// flag, so two fidelities can run in one process and be compared. This factory
// constructs Components and nothing else: a factory in this layer returning a
// model type would be an upward dependency, so each layer owns the factories
// for the interfaces it defines.
class ComponentFactory {
 public:
  virtual ~ComponentFactory() {}
  virtual std::unique_ptr<Component> create(const support::ConfigTree& config) = 0;
};

}  // namespace engine
}  // namespace nvarchsim

#endif  // NVARCHSIM_ENGINE_ENGINE_SEAM_H
