// Subject: the synthetic component graph, which is Stage 3's exit artefact.
//
// Two producers share one channel and feed one consumer. It is the smallest
// graph that exercises cycle ties, channel contention and statistics together,
// and every cycle it produces is derived on paper in the table below, because a
// divergence between the two hosts has to be distinguishable from a defect in
// the fixture.
//
//    producer-a  12 bytes every 3 cycles --+
//                                          +-- channel(latency 4, 8 B/cycle) --> consumer
//    producer-b   8 bytes every 3 cycles --+
//
// The diagram joins with '+' and not with a backslash: GCC's -Wcomment, which
// -Wall turns on, rejects a // comment whose line ends in a backslash because
// that continues the comment onto the next line. AppleClang accepts it, so the
// remote lane is where this was found.
//
// spec-00 section 7's Stage 3 exit, spec-03 sections 4, 5, 7 and 9.

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "check.h"
#include "engine/engine_seam.h"
#include "engine/statistics.h"

using nvarchsim::engine::Channel;
using nvarchsim::engine::Component;
using nvarchsim::engine::Counter;
using nvarchsim::engine::Cycle;
using nvarchsim::engine::Engine;
using nvarchsim::engine::EventTag;
using nvarchsim::engine::Histogram;
using nvarchsim::engine::StatisticsReport;
using nvarchsim::test::Failures;

namespace {

const Cycle kChannelLatency = 4;
const std::uint32_t kChannelBandwidth = 8;
const Cycle kIssueInterval = 3;

const std::uint32_t kIssue = 1;
const std::uint32_t kArrival = 2;

// Fixed bucket edges, given here and never adapted to the data: a histogram that
// chose its buckets from what it saw could not be compared between the two
// hosts, and comparing the two hosts is what this fixture is for.
const std::uint64_t kDelayEdges[] = {0, 1, 2, 4};
const std::uint64_t kGapEdges[] = {1, 2, 4};

EventTag tag_of(std::uint32_t kind, std::uint64_t payload) {
  EventTag tag;
  tag.kind = kind;
  tag.payload = payload;
  return tag;
}

struct Dispatch {
  Cycle cycle;
  const char* component;
  std::uint32_t kind;
  std::uint64_t payload;
};

void record(std::vector<Dispatch>* trace, Cycle now, const char* component, const EventTag& tag) {
  Dispatch dispatch;
  dispatch.cycle = now;
  dispatch.component = component;
  dispatch.kind = tag.kind;
  dispatch.payload = tag.payload;
  trace->push_back(dispatch);
}

// Counts what arrives and how far apart the arrivals were. It reads its own
// counters nowhere: what it records never steers what it does, per spec-03
// section 7.
class Consumer : public Component {
 public:
  explicit Consumer(std::vector<Dispatch>* trace)
      : trace_(trace),
        arrivals_("arrivals"),
        bytes_received_("bytes_received"),
        arrival_gap_("arrival_gap", kGapEdges, sizeof(kGapEdges) / sizeof(kGapEdges[0])),
        last_arrival_(0),
        has_arrived_(false) {}

  const char* name() const override { return "consumer"; }

  void on_event(Engine& engine, Cycle now, const EventTag& tag) override {
    static_cast<void>(engine);
    record(trace_, now, name(), tag);
    arrivals_.add(1);
    bytes_received_.add(tag.payload);
    if (has_arrived_) {
      arrival_gap_.observe(now - last_arrival_);
    }
    last_arrival_ = now;
    has_arrived_ = true;
  }

  void report(StatisticsReport* into) const {
    into->emit_counter(name(), arrivals_);
    into->emit_counter(name(), bytes_received_);
    into->emit_histogram(name(), arrival_gap_);
  }

  const Counter& arrivals() const { return arrivals_; }
  const Counter& bytes_received() const { return bytes_received_; }
  const Histogram& arrival_gap() const { return arrival_gap_; }

 private:
  std::vector<Dispatch>* trace_;
  Counter arrivals_;
  Counter bytes_received_;
  Histogram arrival_gap_;
  Cycle last_arrival_;
  bool has_arrived_;
};

// Offers a fixed transfer every kIssueInterval cycles until its budget is spent,
// then wakes once more and does nothing.
//
// That last wake-up is deliberate and is what spec-03 section 10 is about: the
// engine has no event cancellation, so a component that would withdraw a
// scheduled wake-up instead makes it a no-op on arrival and counts it. The count
// is what would justify adding cancellation, and it is a component's counter
// rather than an Engine member because the seam gives Engine no accessor and the
// engine cannot tell a wake-up that did nothing from one that did.
class Producer : public Component {
 public:
  Producer(const char* name, std::uint32_t bytes, std::uint64_t budget, Channel* channel,
           Component* destination, std::vector<Dispatch>* trace)
      : name_(name),
        bytes_(bytes),
        remaining_(budget),
        channel_(channel),
        destination_(destination),
        trace_(trace),
        transfers_("transfers"),
        bytes_offered_("bytes_offered"),
        idle_wakeups_("idle_wakeups"),
        queue_delay_("queue_delay", kDelayEdges, sizeof(kDelayEdges) / sizeof(kDelayEdges[0])) {}

  const char* name() const override { return name_; }

  void on_event(Engine& engine, Cycle now, const EventTag& tag) override {
    record(trace_, now, name_, tag);
    if (remaining_ == 0) {
      idle_wakeups_.add(1);
      return;
    }
    --remaining_;

    const Cycle arrival = channel_->offer(now, bytes_);
    transfers_.add(1);
    bytes_offered_.add(bytes_);
    // How long the channel made the transfer wait before it could start. The
    // component knows its own latency, so start - now is arrival - now -
    // latency; it does not need to read next_free.
    queue_delay_.observe(arrival - now - kChannelLatency);

    // The order of these two schedules is part of the model's observable
    // behaviour, per spec-03 section 4: they are at different cycles here, but
    // exchanging them would exchange two sequence numbers and could reorder a
    // same-cycle tie elsewhere in the graph. The offering component is the one
    // that schedules, which is why the channel never enters the queue.
    engine.schedule(arrival, destination_, tag_of(kArrival, bytes_));
    engine.schedule(now + kIssueInterval, this, tag_of(kIssue, remaining_));
  }

  void report(StatisticsReport* into) const {
    into->emit_counter(name(), transfers_);
    into->emit_counter(name(), bytes_offered_);
    into->emit_counter(name(), idle_wakeups_);
    into->emit_histogram(name(), queue_delay_);
  }

  const Counter& transfers() const { return transfers_; }
  const Counter& bytes_offered() const { return bytes_offered_; }
  const Counter& idle_wakeups() const { return idle_wakeups_; }
  const Histogram& queue_delay() const { return queue_delay_; }

 private:
  const char* name_;
  std::uint32_t bytes_;
  std::uint64_t remaining_;
  Channel* channel_;
  Component* destination_;
  std::vector<Dispatch>* trace_;
  Counter transfers_;
  Counter bytes_offered_;
  Counter idle_wakeups_;
  Histogram queue_delay_;
};

// Everything one run owns. Two of these in one process share nothing, which is
// what DR-0002's instance ownership means here.
class SyntheticGraph {
 public:
  explicit SyntheticGraph(std::uint64_t transfers_each)
      : trace_(),
        channel_(kChannelLatency, kChannelBandwidth),
        consumer_(&trace_),
        producer_a_("producer-a", 12, transfers_each, &channel_, &consumer_, &trace_),
        producer_b_("producer-b", 8, transfers_each, &channel_, &consumer_, &trace_) {}

  // Both producers start at cycle 0, so every issue cycle is a tie and a is
  // always seeded first.
  void seed(Engine& engine) {
    engine.schedule(0, &producer_a_, tag_of(kIssue, 0));
    engine.schedule(0, &producer_b_, tag_of(kIssue, 0));
  }

  void report(StatisticsReport* into) const {
    producer_a_.report(into);
    producer_b_.report(into);
    consumer_.report(into);
  }

  const std::vector<Dispatch>& trace() const { return trace_; }
  const Producer& producer_a() const { return producer_a_; }
  const Producer& producer_b() const { return producer_b_; }
  const Consumer& consumer() const { return consumer_; }

 private:
  std::vector<Dispatch> trace_;  // declared first: the components take its address
  Channel channel_;
  Consumer consumer_;
  Producer producer_a_;
  Producer producer_b_;
};

void print_run(const char* label, const SyntheticGraph& graph, Cycle final_cycle) {
  std::printf("graph %s\n", label);
  const std::vector<Dispatch>& trace = graph.trace();
  for (std::size_t i = 0; i < trace.size(); ++i) {
    std::printf("event %s %llu %s %u %llu\n", label,
                static_cast<unsigned long long>(trace[i].cycle), trace[i].component,
                trace[i].kind, static_cast<unsigned long long>(trace[i].payload));
  }
  std::printf("final-cycle %s %llu\n", label, static_cast<unsigned long long>(final_cycle));
  std::printf("event-count %s %llu\n", label, static_cast<unsigned long long>(trace.size()));

  StatisticsReport report;
  graph.report(&report);
  const std::vector<StatisticsReport::CounterRow>& counters = report.counter_rows();
  for (std::size_t i = 0; i < counters.size(); ++i) {
    std::printf("counter %s %s %s %llu\n", label, counters[i].component.c_str(),
                counters[i].statistic.c_str(), static_cast<unsigned long long>(counters[i].value));
  }
  const std::vector<StatisticsReport::HistogramRow>& buckets = report.histogram_rows();
  for (std::size_t i = 0; i < buckets.size(); ++i) {
    std::printf("histogram %s %s %s %llu %llu\n", label, buckets[i].component.c_str(),
                buckets[i].statistic.c_str(),
                static_cast<unsigned long long>(buckets[i].upper_bound),
                static_cast<unsigned long long>(buckets[i].count));
  }
}

std::uint64_t bucket_total(const Histogram& histogram) {
  std::uint64_t total = 0;
  for (std::size_t i = 0; i < histogram.bucket_count(); ++i) {
    total += histogram.count(i);
  }
  return total;
}

std::string describe(const char* label, const char* what) {
  return std::string(label) + " " + what;
}

// The arrival cycles are the derivation in this file's header, carried out.
//
//   cycle  who         start  arrival  next_free   the tie at that cycle
//   -----  ----------  -----  -------  ---------   ---------------------------
//       0  producer-a      0        4          2   a before b, a was seeded first
//       0  producer-b      2        6          3
//       3  producer-a      3        7          5   a before b
//       3  producer-b      5        9          6
//       6  consumer                                consumer first: queued at cycle 0
//       6  producer-a      6       10          8
//       6  producer-b      8       12          9
//       9  consumer                                consumer first: queued at cycle 3
//       9  producer-a      9       13         11
//       9  producer-b     11       15         12
//      12  consumer                                consumer first: queued at cycle 6
//      12  producer-a                              budget spent: an idle wake-up
//      12  producer-b                              budget spent: an idle wake-up
//
// Arrivals land at 4, 6, 7, 9, 10, 12, 13, 15, so the run ends at cycle 15.
void check_four_transfers_each(Failures& failures, const SyntheticGraph& graph, Cycle final_cycle) {
  const char* label = "reference";
  NVARCHSIM_CHECK_MSG(failures, final_cycle == 15, describe(label, "final cycle"));
  NVARCHSIM_CHECK_MSG(failures, graph.trace().size() == 18, describe(label, "event count"));

  NVARCHSIM_CHECK(failures, graph.producer_a().transfers().value() == 4);
  NVARCHSIM_CHECK(failures, graph.producer_a().bytes_offered().value() == 48);
  NVARCHSIM_CHECK(failures, graph.producer_a().idle_wakeups().value() == 1);
  NVARCHSIM_CHECK(failures, graph.producer_b().transfers().value() == 4);
  NVARCHSIM_CHECK(failures, graph.producer_b().bytes_offered().value() == 32);
  NVARCHSIM_CHECK(failures, graph.producer_b().idle_wakeups().value() == 1);
  NVARCHSIM_CHECK(failures, graph.consumer().arrivals().value() == 8);
  NVARCHSIM_CHECK(failures, graph.consumer().bytes_received().value() == 80);

  // producer-a is never made to wait: it offers at 0, 3, 6 and 9, and the
  // channel is free at each. producer-b offers at the same cycles and waits two
  // cycles every time, because a's 12 bytes occupy two cycles of an eight-byte
  // channel.
  NVARCHSIM_CHECK(failures, graph.producer_a().queue_delay().count(0) == 4);
  NVARCHSIM_CHECK(failures, bucket_total(graph.producer_a().queue_delay()) == 4);
  NVARCHSIM_CHECK(failures, graph.producer_b().queue_delay().count(2) == 4);
  NVARCHSIM_CHECK(failures, bucket_total(graph.producer_b().queue_delay()) == 4);

  // Arrivals at 4, 6, 7, 9, 10, 12, 13, 15: gaps of 2, 1, 2, 1, 2, 1, 2.
  NVARCHSIM_CHECK(failures, graph.consumer().arrival_gap().count(0) == 3);
  NVARCHSIM_CHECK(failures, graph.consumer().arrival_gap().count(1) == 4);
  NVARCHSIM_CHECK(failures, bucket_total(graph.consumer().arrival_gap()) == 7);
}

// The same graph with half the budget. Its last arrival is at cycle 9, so a run
// that had inherited anything from the other one reports a cycle from it.
void check_two_transfers_each(Failures& failures, const SyntheticGraph& graph, Cycle final_cycle) {
  const char* label = "candidate";
  NVARCHSIM_CHECK_MSG(failures, final_cycle == 9, describe(label, "final cycle"));
  NVARCHSIM_CHECK_MSG(failures, graph.trace().size() == 10, describe(label, "event count"));

  NVARCHSIM_CHECK(failures, graph.producer_a().transfers().value() == 2);
  NVARCHSIM_CHECK(failures, graph.producer_a().bytes_offered().value() == 24);
  NVARCHSIM_CHECK(failures, graph.producer_a().idle_wakeups().value() == 1);
  NVARCHSIM_CHECK(failures, graph.producer_b().transfers().value() == 2);
  NVARCHSIM_CHECK(failures, graph.producer_b().bytes_offered().value() == 16);
  NVARCHSIM_CHECK(failures, graph.producer_b().idle_wakeups().value() == 1);
  NVARCHSIM_CHECK(failures, graph.consumer().arrivals().value() == 4);
  NVARCHSIM_CHECK(failures, graph.consumer().bytes_received().value() == 40);
}

// Every total reconstructs from the parts that produced it. This is what makes
// the statistics an account of the run rather than three independent tallies:
// a counter added in the wrong branch, or a histogram observing something other
// than what its counter counts, breaks the identity rather than shifting a
// number nobody can check.
void check_counter_conservation(Failures& failures, const SyntheticGraph& graph) {
  const std::uint64_t offered_transfers =
      graph.producer_a().transfers().value() + graph.producer_b().transfers().value();
  const std::uint64_t offered_bytes =
      graph.producer_a().bytes_offered().value() + graph.producer_b().bytes_offered().value();

  NVARCHSIM_CHECK(failures, graph.consumer().arrivals().value() == offered_transfers);
  NVARCHSIM_CHECK(failures, graph.consumer().bytes_received().value() == offered_bytes);
  NVARCHSIM_CHECK(failures,
                  bucket_total(graph.producer_a().queue_delay()) ==
                      graph.producer_a().transfers().value());
  NVARCHSIM_CHECK(failures,
                  bucket_total(graph.producer_b().queue_delay()) ==
                      graph.producer_b().transfers().value());
  NVARCHSIM_CHECK(failures, bucket_total(graph.consumer().arrival_gap()) + 1 ==
                                graph.consumer().arrivals().value());

  // Every dispatched event is one producer wake-up or one consumer arrival, and
  // nothing else ran.
  const std::uint64_t producer_wakeups = offered_transfers +
                                         graph.producer_a().idle_wakeups().value() +
                                         graph.producer_b().idle_wakeups().value();
  NVARCHSIM_CHECK(failures, graph.trace().size() ==
                                producer_wakeups + graph.consumer().arrivals().value());
}

// Two Engines in one process, driven differently. They are seeded alternately
// rather than one after the other, so a queue or a cycle counter shared between
// them would show up as the first run dispatching the second run's events, or as
// the second run's seed at cycle 0 being rejected as a schedule into the past.
void check_instance_isolation(Failures& failures, const SyntheticGraph& reference,
                              const SyntheticGraph& candidate, Cycle reference_cycle,
                              Cycle candidate_cycle) {
  NVARCHSIM_CHECK(failures, reference_cycle == 15 && candidate_cycle == 9);
  NVARCHSIM_CHECK(failures,
                  reference.consumer().arrivals().value() != candidate.consumer().arrivals().value());
  NVARCHSIM_CHECK(failures, reference.trace().size() == 18 && candidate.trace().size() == 10);
}

}  // namespace

int main() {
  SyntheticGraph reference(4);
  SyntheticGraph candidate(2);
  Engine reference_engine;
  Engine candidate_engine;

  // Alternated on purpose; see check_instance_isolation.
  reference.seed(reference_engine);
  candidate.seed(candidate_engine);

  reference_engine.run();
  candidate_engine.run();

  const Cycle reference_cycle = reference_engine.now();
  const Cycle candidate_cycle = candidate_engine.now();

  print_run("reference", reference, reference_cycle);
  print_run("candidate", candidate, candidate_cycle);
  Failures failures;
  check_four_transfers_each(failures, reference, reference_cycle);
  check_two_transfers_each(failures, candidate, candidate_cycle);
  check_counter_conservation(failures, reference);
  check_counter_conservation(failures, candidate);
  check_instance_isolation(failures, reference, candidate, reference_cycle, candidate_cycle);
  return failures.report("engine synthetic graph");
}
