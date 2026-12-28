#include "engine/statistics.h"

#include <algorithm>

namespace nvarchsim {
namespace engine {

Histogram::Histogram(const char* name, const std::uint64_t* upper_bounds, std::size_t bound_count)
    : name_(name), upper_bounds_(), counts_() {
  upper_bounds_.reserve(bound_count + 1);
  for (std::size_t i = 0; i < bound_count; ++i) {
    upper_bounds_.push_back(upper_bounds[i]);
  }
  // The overflow bucket, carrying a real bound rather than a sentinel, so that
  // a reader walking the buckets needs no special case for the last one.
  upper_bounds_.push_back(0xFFFFFFFFFFFFFFFFull);
  counts_.assign(upper_bounds_.size(), 0);
}

void Histogram::observe(std::uint64_t value) {
  // Linear over the edges rather than a binary search: the bucket count is
  // fixed at construction and is a handful, and observe is called once per
  // event by a component that has just done more work than this.
  for (std::size_t i = 0; i < upper_bounds_.size(); ++i) {
    if (value <= upper_bounds_[i]) {
      ++counts_[i];
      return;
    }
  }
}

const char* Histogram::name() const { return name_; }

std::size_t Histogram::bucket_count() const { return upper_bounds_.size(); }

std::uint64_t Histogram::upper_bound(std::size_t bucket) const { return upper_bounds_[bucket]; }

std::uint64_t Histogram::count(std::size_t bucket) const { return counts_[bucket]; }

namespace {

bool counter_row_precedes(const StatisticsReport::CounterRow& row,
                          const StatisticsReport::CounterRow& other) {
  if (row.component != other.component) {
    return row.component < other.component;
  }
  return row.statistic < other.statistic;
}

bool histogram_row_precedes(const StatisticsReport::HistogramRow& row,
                            const StatisticsReport::HistogramRow& other) {
  if (row.component != other.component) {
    return row.component < other.component;
  }
  if (row.statistic != other.statistic) {
    return row.statistic < other.statistic;
  }
  // Ascending bound within one histogram, which is bucket order, so the rows of
  // one statistic read as the histogram rather than as a set.
  return row.upper_bound < other.upper_bound;
}

}  // namespace

void StatisticsReport::emit_counter(const char* component, const Counter& counter) {
  CounterRow row;
  row.component = component;
  row.statistic = counter.name();
  row.value = counter.value();
  counter_rows_.insert(
      std::lower_bound(counter_rows_.begin(), counter_rows_.end(), row, counter_row_precedes), row);
}

void StatisticsReport::emit_histogram(const char* component, const Histogram& histogram) {
  for (std::size_t i = 0; i < histogram.bucket_count(); ++i) {
    HistogramRow row;
    row.component = component;
    row.statistic = histogram.name();
    row.upper_bound = histogram.upper_bound(i);
    row.count = histogram.count(i);
    histogram_rows_.insert(std::lower_bound(histogram_rows_.begin(), histogram_rows_.end(), row,
                                            histogram_row_precedes),
                           row);
  }
}

const std::vector<StatisticsReport::CounterRow>& StatisticsReport::counter_rows() const {
  return counter_rows_;
}

const std::vector<StatisticsReport::HistogramRow>& StatisticsReport::histogram_rows() const {
  return histogram_rows_;
}

}  // namespace engine
}  // namespace nvarchsim
