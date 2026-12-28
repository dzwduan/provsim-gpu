#ifndef NVARCHSIM_ENGINE_STATISTICS_H
#define NVARCHSIM_ENGINE_STATISTICS_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// spec-03 section 7 states three properties of a statistic and each rejects a
// shortcut.
//
// A statistic is owned by an instance, so two Engines in one process do not
// share counters, per DR-0002. That is why nothing here has static storage and
// why neither type registers itself anywhere on construction.
//
// A statistic is never read during the run by the model itself. A component that
// steers on its own counter has made the counter part of the model, and changing
// what is measured then changes what is simulated. The types cannot enforce this
// -- value() is what a report needs -- so it is a review rule, and it is written
// down here rather than left to be remembered.
//
// Every statistic is emitted with its component's name and its own name, so a
// report is self-describing and a renamed statistic is a visible diff rather
// than a silently missing column. That is why the name is a constructor
// parameter and not a label the reporting site supplies.

namespace nvarchsim {
namespace engine {

// A named counter owned by a component.
//
// The name is a const char* and not a std::string because it is a literal at
// every construction site, and a statistic that allocated on construction would
// be a reason not to declare one.
class Counter {
 public:
  explicit Counter(const char* name) : name_(name), value_(0) {}

  void add(std::uint64_t amount) { value_ += amount; }
  std::uint64_t value() const { return value_; }
  const char* name() const { return name_; }

 private:
  const char* name_;
  std::uint64_t value_;
};

// A named histogram with fixed bucket edges.
//
// The edges are given at construction and never adapt to the data. A histogram
// that chose its buckets from what it saw could not be compared between two runs
// or between the two hosts, and comparing runs is what these exist for.
//
// Bucket i counts observations at or below upper_bound(i). The last bucket is
// the overflow and its upper bound is the largest representable cycle count, so
// a reader walking the buckets needs no special case for it.
class Histogram {
 public:
  Histogram(const char* name, const std::uint64_t* upper_bounds, std::size_t bound_count);

  void observe(std::uint64_t value);

  const char* name() const;
  std::size_t bucket_count() const;
  std::uint64_t upper_bound(std::size_t bucket) const;
  std::uint64_t count(std::size_t bucket) const;

 private:
  const char* name_;
  std::vector<std::uint64_t> upper_bounds_;  // ascending, with the overflow bound last
  std::vector<std::uint64_t> counts_;
};

// Where a statistic is emitted to. The engine provides the type and the
// registration, not the storage: the component owns its Counter and its
// Histogram, and whatever owns the component walks it and emits what it holds.
//
// This is the seam that keeps the model from reading its own statistics: a
// component hands its statistics out at the end of a run rather than a sink
// handing values back during one.
class StatisticsSink {
 public:
  virtual ~StatisticsSink() {}

  virtual void emit_counter(const char* component, const Counter& counter) = 0;
  virtual void emit_histogram(const char* component, const Histogram& histogram) = 0;
};

// The one sink this layer ships: it keeps the rows, in lexicographic order.
//
// The order is a property of the report and not of the emission sequence, for
// the same reason DiagnosticRegistry sorts its enumeration: a caller comparing
// two runs then compares two lists rather than two orders.
class StatisticsReport : public StatisticsSink {
 public:
  struct CounterRow {
    std::string component;
    std::string statistic;
    std::uint64_t value;
  };

  struct HistogramRow {
    std::string component;
    std::string statistic;
    std::uint64_t upper_bound;
    std::uint64_t count;
  };

  void emit_counter(const char* component, const Counter& counter) override;
  void emit_histogram(const char* component, const Histogram& histogram) override;

  const std::vector<CounterRow>& counter_rows() const;
  const std::vector<HistogramRow>& histogram_rows() const;

 private:
  std::vector<CounterRow> counter_rows_;
  std::vector<HistogramRow> histogram_rows_;
};

}  // namespace engine
}  // namespace nvarchsim

#endif  // NVARCHSIM_ENGINE_STATISTICS_H
