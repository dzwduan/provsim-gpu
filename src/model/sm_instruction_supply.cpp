#include "model/sm_instruction_supply.h"

namespace nvarchsim {
namespace model {
namespace {

constexpr std::uint64_t kEmptyTag = 0xFFFFFFFFFFFFFFFFull;

std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment) {
  if (alignment == 0) {
    return value;
  }
  return ((value + alignment - 1) / alignment) * alignment;
}

}  // namespace

FunctionLayout::FunctionLayout() : base_() {}

void FunctionLayout::build(const trace::StaticTables& tables, std::uint32_t instruction_bytes,
                           std::uint32_t line_bytes) {
  base_.assign(tables.function_count, 0);
  std::uint64_t next = 0;
  for (std::size_t i = 0; i < tables.function_count; ++i) {
    base_[i] = next;
    const std::uint64_t bytes =
        static_cast<std::uint64_t>(tables.functions[i].instruction_count) * instruction_bytes;
    next = align_up(next + bytes, line_bytes);
  }
}

std::uint64_t FunctionLayout::line_of(const trace::StaticInstruction& row,
                                      std::uint32_t line_bytes) const {
  const std::uint64_t base = row.function_id < base_.size() ? base_[row.function_id] : 0;
  if (line_bytes == 0) {
    return base + row.pc_offset;
  }
  return (base + row.pc_offset) / line_bytes;
}

InstructionCacheLevel::InstructionCacheLevel(std::uint32_t sets, std::uint32_t ways)
    : sets_(sets == 0 ? 1 : sets),
      ways_(ways == 0 ? 1 : ways),
      tags_(static_cast<std::size_t>(sets_) * ways_, kEmptyTag),
      age_(static_cast<std::size_t>(sets_) * ways_, 0),
      ready_(static_cast<std::size_t>(sets_) * ways_, 0) {}

bool InstructionCacheLevel::lookup(std::uint64_t line, engine::Cycle* ready) {
  const std::size_t set = static_cast<std::size_t>(line % sets_);
  const std::size_t first = set * ways_;
  for (std::uint32_t way = 0; way < ways_; ++way) {
    if (tags_[first + way] != line) {
      continue;
    }
    const std::uint32_t was = age_[first + way];
    for (std::uint32_t other = 0; other < ways_; ++other) {
      if (age_[first + other] < was) {
        age_[first + other] += 1;
      }
    }
    age_[first + way] = 0;
    *ready = ready_[first + way];
    return true;
  }
  return false;
}

void InstructionCacheLevel::insert(std::uint64_t line, engine::Cycle ready) {
  const std::size_t set = static_cast<std::size_t>(line % sets_);
  const std::size_t first = set * ways_;
  std::uint32_t victim = 0;
  std::uint32_t oldest = 0;
  for (std::uint32_t way = 0; way < ways_; ++way) {
    if (tags_[first + way] == kEmptyTag) {
      victim = way;
      break;
    }
    if (age_[first + way] >= oldest) {
      oldest = age_[first + way];
      victim = way;
    }
  }
  for (std::uint32_t way = 0; way < ways_; ++way) {
    if (age_[first + way] < age_[first + victim]) {
      age_[first + way] += 1;
    }
  }
  tags_[first + victim] = line;
  age_[first + victim] = 0;
  ready_[first + victim] = ready;
}

SharedInstructionCache::SharedInstructionCache(const SmParameters& parameters, SmStats* stats)
    : cache_(parameters.l1_sets, parameters.l1_ways),
      hit_latency_(parameters.l1_hit_latency),
      miss_latency_(parameters.l1_miss_latency),
      port_free_(0),
      stats_(stats) {}

engine::Cycle SharedInstructionCache::request(engine::Cycle now, std::uint64_t line) {
  const engine::Cycle start = now > port_free_ ? now : port_free_;
  port_free_ = start + 1;

  engine::Cycle ready = 0;
  if (cache_.lookup(line, &ready)) {
    // A line still on its way answers with its arrival. Charging a second miss
    // here would give four sub-cores four misses for one line of one kernel.
    stats_->count(SmStats::kFetchL1Hits);
    const engine::Cycle at = start + hit_latency_;
    return at > ready ? at : ready;
  }
  stats_->count(SmStats::kFetchL1Misses);
  const engine::Cycle arrival = start + miss_latency_;
  cache_.insert(line, arrival);
  return arrival;
}

InstructionSupply::InstructionSupply(const SmParameters& parameters,
                                     SharedInstructionCache* shared, SmStats* stats)
    : l0_(parameters.l0_sets, parameters.l0_ways),
      hit_latency_(parameters.l0_hit_latency),
      stream_hit_latency_(parameters.stream_buffer_hit_latency),
      stream_entries_(parameters.stream_buffer_entries),
      stream_(),
      shared_(shared),
      stats_(stats) {}

void InstructionSupply::restart_stream(engine::Cycle now, std::uint64_t line) {
  stream_.clear();
  for (std::uint32_t i = 0; i < stream_entries_; ++i) {
    StreamEntry entry;
    entry.line = line + 1 + i;
    entry.arrival = shared_->request(now, entry.line);
    stream_.push_back(entry);
  }
}

engine::Cycle InstructionSupply::request(engine::Cycle now, std::uint64_t line) {
  stats_->count(SmStats::kFetchRequests);
  engine::Cycle resident = 0;
  if (l0_.lookup(line, &resident)) {
    stats_->count(SmStats::kFetchL0Hits);
    // The second warp of a sub-core reaching a line the first one is still
    // waiting for waits with it. Returning the hit latency here would make the
    // whole instruction supply free for every warp but the one that missed.
    const engine::Cycle at = now + hit_latency_;
    return at > resident ? at : resident;
  }
  stats_->count(SmStats::kFetchL0Misses);

  for (std::size_t i = 0; i < stream_.size(); ++i) {
    if (stream_[i].line != line) {
      continue;
    }
    stats_->count(SmStats::kFetchStreamBufferHits);
    const engine::Cycle ready = now + stream_hit_latency_;
    const engine::Cycle arrival = ready > stream_[i].arrival ? ready : stream_[i].arrival;
    l0_.insert(line, arrival);
    // The buffer is a queue over one stream, so a hit consumes everything
    // ahead of it as well: those lines were prefetched for a position the
    // stream has now passed.
    stream_.erase(stream_.begin(), stream_.begin() + static_cast<std::ptrdiff_t>(i) + 1);
    std::uint64_t next_line = stream_.empty() ? line + 1 : stream_.back().line + 1;
    while (stream_.size() < stream_entries_) {
      StreamEntry entry;
      entry.line = next_line;
      entry.arrival = shared_->request(now, entry.line);
      stream_.push_back(entry);
      next_line += 1;
    }
    return arrival;
  }

  const engine::Cycle arrival = shared_->request(now, line);
  l0_.insert(line, arrival);
  restart_stream(now, line);
  return arrival;
}

ConstantCacheTags::ConstantCacheTags() : caches_(nullptr), fills_() {}

void ConstantCacheTags::bind(ConstantCacheGroup* caches) { caches_ = caches; }

bool ConstantCacheTags::bound() const { return caches_ != nullptr; }

bool ConstantCacheTags::fixed_latency_tag_hit(engine::Cycle now, std::uint32_t sub_core,
                                              std::uint8_t bank, std::uint64_t offset) {
  if (caches_ == nullptr || sub_core >= fills_.size()) {
    return true;
  }
  Fill& fill = fills_[sub_core];
  const std::uint64_t line = offset / caches_->line_bytes();
  if (fill.valid && fill.bank == bank && fill.line == line) {
    if (now < fill.ready) {
      return false;
    }
    fill.valid = false;
    return true;
  }
  const engine::Cycle penalty = caches_->reference_fixed_latency(sub_core, bank, offset);
  if (penalty == 0) {
    return true;
  }
  fill.valid = true;
  fill.bank = bank;
  fill.line = line;
  fill.ready = now + penalty;
  return false;
}

bool reads_fixed_latency_constant(const trace::StaticInstruction& row) {
  if (row.klass != trace::InstructionClass::FixedLatency) {
    return false;
  }
  for (std::uint8_t i = 0; i < row.src_count && i < 6; ++i) {
    if (row.src[i].kind == trace::OperandKind::ConstBank) {
      return true;
    }
  }
  return false;
}

}  // namespace model
}  // namespace nvarchsim
