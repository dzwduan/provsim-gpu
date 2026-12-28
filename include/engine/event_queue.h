#ifndef NVARCHSIM_ENGINE_EVENT_QUEUE_H
#define NVARCHSIM_ENGINE_EVENT_QUEUE_H

#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

#include "engine/engine_seam.h"

namespace nvarchsim {
namespace engine {

// One scheduled event, with the ordering key the queue assigns to it.
//
// sequence is the queue's, not the caller's: it is the whole of the tie-break
// argument of spec-03 section 4, and a key the caller could supply would let two
// callers choose the same one.
struct ScheduledEvent {
  Cycle cycle;
  std::uint64_t sequence;
  Component* target;
  EventTag tag;
};

// The event queue of spec-03 section 4. Events are bucketed by cycle and remain
// in insertion order within a bucket, which is the same total (cycle, sequence)
// order as a heap without comparing the cycle again for every same-cycle event.
//
// The rejected alternative is worth naming because it is the natural one.
// Breaking ties by Component* compiles, runs, and produces an order that is not
// the model's: it is a function of where the allocator put the components,
// which is a function of the order and the sizes of every allocation the
// program made before them, so an unrelated object constructed earlier reorders
// two same-cycle events and changes any statistic that depends on that order.
// Breaking ties by name has the same defect in a milder form: it is stable, but
// it makes the order depend on a string chosen for display.
//
// Running one binary twice under different ASLR offsets does not catch the
// pointer tie-break, and spec-03 section 4 records the measurement on this
// project's host pair: the randomisation moves the base, but the components are
// allocated in a fixed order and the allocator hands out increasing addresses,
// so the relative order of the pointers survives and the two runs agree. What
// catches it is the literal order assertion in tests/engine/queue_test.cpp,
// over a fill order chosen so that insertion order and address order disagree.
//
// This is a primitive in the sense of spec-00 section 6: it is constructed
// alone, exercised alone, and replaceable by a calendar queue or a ladder queue.
// A replacement has to keep the key, which is why the key is asserted against
// this type and not only through Engine.
class EventQueue {
 public:
  EventQueue();

  // Assigns the next sequence number and inserts. There is no precondition on
  // at: the queue does not know the current cycle, so spec-03 section 3's
  // rejection of a past schedule is Engine's, which does.
  void push(Cycle at, Component* target, const EventTag& tag);

  // Removes the least (cycle, sequence) and writes it to out. False when the
  // queue is empty, in which case out is untouched -- the same rule the L0
  // getters follow, so a caller that ignores the result reads what it
  // initialised rather than a value the queue does not have.
  bool pop(ScheduledEvent* out);

  bool empty() const;
  std::size_t size() const;
  std::size_t peak_size() const;

 private:
  struct CycleBucket {
    CycleBucket() : events(), next(0) {}
    std::vector<ScheduledEvent> events;
    std::size_t next;
  };

  std::map<Cycle, CycleBucket> buckets_;
  std::size_t size_;
  std::size_t peak_size_;
  std::uint64_t next_sequence_;
};

}  // namespace engine
}  // namespace nvarchsim

#endif  // NVARCHSIM_ENGINE_EVENT_QUEUE_H
