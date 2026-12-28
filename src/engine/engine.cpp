#include <sstream>

#include "engine/engine_seam.h"
#include "engine/event_queue.h"
#include "hard_failure.h"
#include "support/diagnostic.h"

namespace nvarchsim {
namespace engine {

// The representation the seam header defers to this layer. It is defined here
// and nowhere else, so replacing the binary heap with one of the other two
// queues of spec-00 section 6 changes this file and no header.
struct Engine::Impl {
  Impl() : queue(), now(0) {}

  EventQueue queue;
  Cycle now;
};

Engine::Engine() : impl_(new Impl()) {}

// Out of line, and not defaulted in the header: the header declares Impl
// without defining it, so the deleter unique_ptr instantiates has to be
// compiled where the definition is.
Engine::~Engine() {}

void Engine::schedule(Cycle at, Component* target, const EventTag& tag) {
  if (at < impl_->now) {
    // spec-03 section 3. An event scheduled into the past means a component
    // computed a latency from a cycle that had already passed. Clamping it to
    // now would produce a plausible number that is wrong, and this precondition
    // is what the ordering argument of section 4 rests on.
    std::ostringstream detail;
    detail << "component " << (target != nullptr ? target->name() : "(none)") << " scheduled cycle "
           << at << " while now is " << impl_->now;
    fail_hard(support::diagnostic_id::kScheduleInPast, detail.str());
  }
  impl_->queue.push(at, target, tag);
}

Cycle Engine::now() const { return impl_->now; }

std::size_t Engine::pending_event_count() const { return impl_->queue.size(); }

std::size_t Engine::peak_pending_event_count() const {
  return impl_->queue.peak_size();
}

void Engine::run() {
  // Time advances only by dequeuing, so now is set from the event and never
  // stepped. A run stops when the queue drains; there is no cycle limit,
  // because a run that must stop early does so by a component ceasing to
  // schedule and a limit belongs to the harness.
  ScheduledEvent event;
  while (impl_->queue.pop(&event)) {
    impl_->now = event.cycle;
    event.target->on_event(*this, event.cycle, event.tag);
  }
}

}  // namespace engine
}  // namespace nvarchsim
