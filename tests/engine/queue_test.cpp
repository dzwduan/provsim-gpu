// Subject: the ordering key is (cycle, sequence) and nothing else.
//
// The literal order asserted below is the one check that separates insertion
// order from the two orders a reasonable author reaches for instead. Its two
// cycle groups are deliberately in different component orders: a queue that
// broke ties by Component* would emit both groups in allocation order, and one
// that broke ties by name would emit both in name order, so either produces the
// same group twice and fails here. spec-03 section 4.
//
// The event queue is exercised directly as well as through Engine, because
// spec-00 section 6 makes it a primitive that is replaceable by a calendar queue
// or a ladder queue, and a replacement is written against this type.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "check.h"
#include "engine/engine_seam.h"
#include "engine/event_queue.h"

using nvarchsim::engine::Component;
using nvarchsim::engine::Cycle;
using nvarchsim::engine::Engine;
using nvarchsim::engine::EventQueue;
using nvarchsim::engine::EventTag;
using nvarchsim::engine::ScheduledEvent;
using nvarchsim::test::Failures;

namespace {

EventTag tag_of(std::uint32_t kind, std::uint64_t payload) {
  EventTag tag;
  tag.kind = kind;
  tag.payload = payload;
  return tag;
}

// What a dispatched event looked like from inside the component.
struct Dispatch {
  Cycle cycle;
  std::string component;
  std::uint64_t payload;
};

// Appends what it was given to a trace the caller owns. The trace is a
// constructor parameter and not a namespace-scope object, for the same reason
// Engine has no global instance.
class Recorder : public Component {
 public:
  Recorder(const char* name, std::vector<Dispatch>* trace) : name_(name), trace_(trace) {}

  const char* name() const override { return name_; }

  void on_event(Engine& engine, Cycle now, const EventTag& tag) override {
    static_cast<void>(engine);
    Dispatch dispatch;
    dispatch.cycle = now;
    dispatch.component = name_;
    dispatch.payload = tag.payload;
    trace_->push_back(dispatch);
  }

 private:
  const char* name_;
  std::vector<Dispatch>* trace_;
};

// Schedules itself again, at the cycle it was woken on, until its budget runs
// out. A schedule at exactly now is not a past schedule and must be ordered
// after everything already queued for that cycle.
class Reentrant : public Component {
 public:
  Reentrant(const char* name, std::uint64_t budget, std::vector<Dispatch>* trace)
      : name_(name), remaining_(budget), trace_(trace) {}

  const char* name() const override { return name_; }

  void on_event(Engine& engine, Cycle now, const EventTag& tag) override {
    Dispatch dispatch;
    dispatch.cycle = now;
    dispatch.component = name_;
    dispatch.payload = tag.payload;
    trace_->push_back(dispatch);
    if (remaining_ > 0) {
      --remaining_;
      engine.schedule(now, this, tag_of(tag.kind, tag.payload + 1));
    }
  }

 private:
  const char* name_;
  std::uint64_t remaining_;
  std::vector<Dispatch>* trace_;
};

void check_literal_tie_order(Failures& failures) {
  std::vector<Dispatch> trace;
  Recorder a("a", &trace);
  Recorder b("b", &trace);
  Recorder c("c", &trace);

  Engine engine;
  engine.schedule(5, &c, tag_of(1, 0));
  engine.schedule(2, &a, tag_of(1, 1));
  engine.schedule(5, &a, tag_of(1, 2));
  engine.schedule(2, &b, tag_of(1, 3));
  engine.schedule(5, &b, tag_of(1, 4));
  engine.schedule(2, &c, tag_of(1, 5));
  engine.run();

  // Cycle 2 was filled in the order a, b, c and cycle 5 in the order c, a, b.
  const char* const expected_component[] = {"a", "b", "c", "c", "a", "b"};
  const Cycle expected_cycle[] = {2, 2, 2, 5, 5, 5};
  const std::uint64_t expected_payload[] = {1, 3, 5, 0, 2, 4};

  NVARCHSIM_CHECK(failures, trace.size() == 6);
  if (trace.size() != 6) {
    return;
  }
  for (std::size_t i = 0; i < 6; ++i) {
    NVARCHSIM_CHECK_MSG(failures, trace[i].component == expected_component[i],
                        "position " + std::to_string(i) + " ran " + trace[i].component);
    NVARCHSIM_CHECK(failures, trace[i].cycle == expected_cycle[i]);
    NVARCHSIM_CHECK(failures, trace[i].payload == expected_payload[i]);
  }

  // Time advances only by dequeuing, so it stops at the last event rather than
  // at some end the run was given: run takes no cycle limit.
  NVARCHSIM_CHECK(failures, engine.now() == 5);
}

void check_same_cycle_reentry(Failures& failures) {
  std::vector<Dispatch> trace;
  Reentrant looper("looper", 2, &trace);
  Recorder other("other", &trace);

  Engine engine;
  engine.schedule(7, &looper, tag_of(2, 0));
  engine.schedule(7, &other, tag_of(2, 100));
  engine.run();

  // The re-entry is scheduled while cycle 7 is being dispatched, so it carries a
  // higher sequence than anything queued before the run and follows it.
  NVARCHSIM_CHECK(failures, trace.size() == 4);
  if (trace.size() != 4) {
    return;
  }
  NVARCHSIM_CHECK(failures, trace[0].component == "looper" && trace[0].payload == 0);
  NVARCHSIM_CHECK(failures, trace[1].component == "other" && trace[1].payload == 100);
  NVARCHSIM_CHECK(failures, trace[2].component == "looper" && trace[2].payload == 1);
  NVARCHSIM_CHECK(failures, trace[3].component == "looper" && trace[3].payload == 2);
  for (std::size_t i = 0; i < trace.size(); ++i) {
    NVARCHSIM_CHECK(failures, trace[i].cycle == 7);
  }
}

// A fixed permutation. The generator is here rather than in <random>, whose
// engines are specified but whose distributions are not, so two standard
// libraries can disagree about what a distribution makes of one sequence.
std::uint64_t next_pseudo_random(std::uint64_t* state) {
  *state = (*state * 6364136223846793005ull) + 1442695040888963407ull;
  return *state >> 33;
}

// Cycle alone, so that a stable sort under it decides ties by insertion order
// and asserts exactly what the queue claims.
bool cycle_precedes(const ScheduledEvent& left, const ScheduledEvent& right) {
  return left.cycle < right.cycle;
}

void check_shuffled_insertion(Failures& failures) {
  // Deliberately few distinct cycles over many events, so most of the order is
  // decided by the tie-break rather than by the cycle.
  const std::size_t kEvents = 400;
  const std::uint64_t kDistinctCycles = 11;

  std::vector<Dispatch> trace;
  Recorder target("target", &trace);

  EventQueue queue;
  std::vector<ScheduledEvent> inserted;
  std::uint64_t state = 0x1234567890ABCDEFull;
  for (std::size_t i = 0; i < kEvents; ++i) {
    const Cycle at = next_pseudo_random(&state) % kDistinctCycles;
    const std::uint64_t payload = static_cast<std::uint64_t>(i);
    queue.push(at, &target, tag_of(3, payload));

    ScheduledEvent record;
    record.cycle = at;
    record.sequence = payload;
    record.target = &target;
    record.tag = tag_of(3, payload);
    inserted.push_back(record);
  }
  NVARCHSIM_CHECK(failures, queue.size() == kEvents);

  // The expectation is computed by a stable sort on cycle, which is a different
  // algorithm making the same statement: ties keep insertion order. A sift bug
  // that an already-ascending insertion would hide fails here.
  std::vector<ScheduledEvent> expected = inserted;
  std::stable_sort(expected.begin(), expected.end(), cycle_precedes);

  std::vector<ScheduledEvent> popped;
  ScheduledEvent event;
  while (queue.pop(&event)) {
    popped.push_back(event);
  }
  NVARCHSIM_CHECK(failures, queue.empty());
  NVARCHSIM_CHECK(failures, popped.size() == expected.size());
  if (popped.size() != expected.size()) {
    return;
  }
  for (std::size_t i = 0; i < popped.size(); ++i) {
    NVARCHSIM_CHECK_MSG(failures, popped[i].cycle == expected[i].cycle,
                        "position " + std::to_string(i));
    NVARCHSIM_CHECK_MSG(failures, popped[i].sequence == expected[i].sequence,
                        "position " + std::to_string(i) + " popped sequence " +
                            std::to_string(popped[i].sequence) + ", expected " +
                            std::to_string(expected[i].sequence));
    NVARCHSIM_CHECK(failures, popped[i].tag.payload == expected[i].tag.payload);
  }

  // An empty queue leaves the out parameter alone, so a caller that ignores the
  // result reads what it initialised.
  ScheduledEvent untouched;
  untouched.cycle = 0xFFFFFFFFFFFFFFFFull;
  NVARCHSIM_CHECK(failures, !queue.pop(&untouched));
  NVARCHSIM_CHECK(failures, untouched.cycle == 0xFFFFFFFFFFFFFFFFull);
}

// Schedules one cycle behind the cycle it was woken on. This is the shape the
// error takes in a model: a component computes a latency from a cycle that has
// already passed.
class SchedulesIntoThePast : public Component {
 public:
  const char* name() const override { return "schedules-into-the-past"; }

  void on_event(Engine& engine, Cycle now, const EventTag& tag) override {
    engine.schedule(now - 1, this, tag);
  }
};

int run_schedule_in_past() {
  SchedulesIntoThePast component;
  Engine engine;
  engine.schedule(10, &component, tag_of(4, 0));
  engine.run();
  // Not reached: spec-03 section 3 makes a past schedule a hard failure and not
  // a clamp. Reaching this line is the failure the ctest entry watches for,
  // because a queue replacement that dropped the precondition would return here.
  std::fprintf(stdout, "the engine accepted a schedule into the past\n");
  return 1;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::strcmp(argv[1], "schedule-in-past") == 0) {
    return run_schedule_in_past();
  }
  if (argc != 1) {
    std::fprintf(stderr, "usage: %s [schedule-in-past]\n", argv[0]);
    return 2;
  }

  Failures failures;
  check_literal_tie_order(failures);
  check_same_cycle_reentry(failures);
  check_shuffled_insertion(failures);
  return failures.report("engine queue");
}
