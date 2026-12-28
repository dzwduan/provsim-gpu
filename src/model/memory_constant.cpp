#include "model/memory_constant.h"

#include <algorithm>

namespace nvarchsim {
namespace model {

namespace {

// The component name each cache emits its counters under. One literal per
// sub-core rather than a composed string, because engine::Counter holds a
// const char* and a name built at construction would have to be owned
// somewhere; the set is closed at four, which is what makes that acceptable.
const char* fixed_latency_name(std::uint32_t sub_core) {
  switch (sub_core) {
    case 0:
      return "memory.constant.l0_fl.0";
    case 1:
      return "memory.constant.l0_fl.1";
    case 2:
      return "memory.constant.l0_fl.2";
    default:
      return "memory.constant.l0_fl.3";
  }
}

const char* variable_latency_name(std::uint32_t sub_core) {
  switch (sub_core) {
    case 0:
      return "memory.constant.l0_vl.0";
    case 1:
      return "memory.constant.l0_vl.1";
    case 2:
      return "memory.constant.l0_vl.2";
    default:
      return "memory.constant.l0_vl.3";
  }
}

}  // namespace

ConstantCache::ConstantCache(const char* name, std::uint32_t lines, std::uint32_t line_bytes)
    : name_(name),
      capacity_(lines),
      line_bytes_(line_bytes),
      lines_(),
      hits_("hits"),
      misses_("misses") {
  lines_.reserve(capacity_);
}

bool ConstantCache::reference(std::uint32_t bank, std::uint64_t offset) {
  // The line is derived here rather than by the caller, so that a constant bank
  // operand and a coalesced line reach the same entry. line_bytes is refused at
  // zero when the parameters are read, so this divides.
  const std::uint64_t index = offset / line_bytes_;

  for (std::size_t at = 0; at < lines_.size(); ++at) {
    if (lines_[at].bank == bank && lines_[at].index == index) {
      // Most recently used first, which is the whole of the replacement policy.
      std::rotate(lines_.begin(), lines_.begin() + static_cast<std::ptrdiff_t>(at),
                  lines_.begin() + static_cast<std::ptrdiff_t>(at) + 1);
      hits_.add(1);
      return true;
    }
  }

  misses_.add(1);

  Line line;
  line.bank = bank;
  line.index = index;
  lines_.insert(lines_.begin(), line);
  if (lines_.size() > capacity_) {
    // The least recently used line, and no second policy: a cache configured
    // with no lines holds none and misses every reference, which is what a
    // capacity of zero means rather than a case to special-case.
    lines_.pop_back();
  }
  return false;
}

std::size_t ConstantCache::resident() const { return lines_.size(); }

const char* ConstantCache::name() const { return name_; }

void ConstantCache::emit(engine::StatisticsSink& sink) const {
  sink.emit_counter(name_, hits_);
  sink.emit_counter(name_, misses_);
}

ConstantCacheGroup::ConstantCacheGroup(const MemoryParams& params)
    : fixed_latency_(),
      variable_latency_(),
      shared_("memory.constant.l1", params.constant_l1_lines, params.constant_line_bytes),
      line_bytes_(params.constant_line_bytes),
      l0_miss_penalty_(params.constant_l0_miss_penalty_cycles),
      l1_miss_penalty_(params.constant_l1_miss_penalty_cycles) {
  fixed_latency_.reserve(kSubCoresPerSm);
  variable_latency_.reserve(kSubCoresPerSm);
  for (std::uint32_t sub_core = 0; sub_core < kSubCoresPerSm; ++sub_core) {
    fixed_latency_.push_back(ConstantCache(fixed_latency_name(sub_core), params.constant_l0_lines,
                                           params.constant_line_bytes));
    variable_latency_.push_back(ConstantCache(
        variable_latency_name(sub_core), params.constant_l0_lines, params.constant_line_bytes));
  }
}

engine::Cycle ConstantCacheGroup::miss_penalty(std::uint32_t bank, std::uint64_t offset) {
  // Charged only when an L0 missed, and the L1 is consulted exactly once for
  // that miss. The two penalties are additive because they are two structures
  // in series and not two alternatives.
  if (shared_.reference(bank, offset)) {
    return l0_miss_penalty_;
  }
  return l0_miss_penalty_ + l1_miss_penalty_;
}

engine::Cycle ConstantCacheGroup::reference_fixed_latency(std::uint32_t sub_core,
                                                          std::uint32_t bank,
                                                          std::uint64_t offset) {
  // spec-04 names a warp's sub-core by warp_id % 4, so the index is already in
  // range; taking it modulo the count makes an out-of-range one deterministic
  // rather than out of bounds.
  ConstantCache& cache = fixed_latency_[sub_core % kSubCoresPerSm];
  if (cache.reference(bank, offset)) {
    return 0;
  }
  return miss_penalty(bank, offset);
}

std::uint32_t ConstantCacheGroup::line_bytes() const { return line_bytes_; }

engine::Cycle ConstantCacheGroup::reference_variable_latency(std::uint32_t sub_core,
                                                             std::uint32_t bank,
                                                             std::uint64_t offset) {
  ConstantCache& cache = variable_latency_[sub_core % kSubCoresPerSm];
  if (cache.reference(bank, offset)) {
    return 0;
  }
  return miss_penalty(bank, offset);
}

void ConstantCacheGroup::emit(engine::StatisticsSink& sink) const {
  for (std::size_t at = 0; at < fixed_latency_.size(); ++at) {
    fixed_latency_[at].emit(sink);
  }
  for (std::size_t at = 0; at < variable_latency_.size(); ++at) {
    variable_latency_[at].emit(sink);
  }
  shared_.emit(sink);
}

}  // namespace model
}  // namespace nvarchsim
