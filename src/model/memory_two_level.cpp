#include "model/memory_fidelity.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "model/memory_params.h"
#include "model/target_tiers.h"
#include "support/diagnostic.h"
#include "support/parameter_provenance.h"

namespace nvarchsim {
namespace model {
namespace {

struct LineKey {
  std::uint32_t allocation;
  std::uint64_t line;
};

bool same_key(const LineKey& left, const LineKey& right) {
  return left.allocation == right.allocation && left.line == right.line;
}

bool operator==(const LineKey& left, const LineKey& right) {
  return same_key(left, right);
}

struct LineKeyHash {
  std::size_t operator()(const LineKey& key) const {
    const std::size_t line = std::hash<std::uint64_t>()(key.line);
    const std::size_t allocation = std::hash<std::uint32_t>()(key.allocation);
    return line ^ (allocation + 0x9e3779b9u + (line << 6) + (line >> 2));
  }
};

std::uint32_t popcount(std::uint8_t mask) {
  std::uint32_t count = 0;
  while (mask != 0) {
    count += mask & 1u;
    mask = static_cast<std::uint8_t>(mask >> 1u);
  }
  return count;
}

support::Status read_u32(const support::ConfigTree& config, const char* key,
                         std::uint32_t* out) {
  std::uint64_t value = 0;
  const support::Status read = config.get_u64(key, &value);
  if (!read.is_ok()) {
    return read;
  }
  if (value == 0 || value > 0xFFFFFFFFull) {
    return support::Status::error(support::diagnostic_id::kParameterDomain,
                                  std::string(key) + " is not a positive 32-bit value");
  }
  *out = static_cast<std::uint32_t>(value);
  return support::Status::ok();
}

support::Status read_cycle(const support::ConfigTree& config, const char* key,
                           engine::Cycle* out) {
  std::uint64_t value = 0;
  const support::Status read = config.get_u64(key, &value);
  if (!read.is_ok()) {
    return read;
  }
  *out = value;
  return support::Status::ok();
}

struct TwoLevelParams {
  MemoryParams memory;
  std::uint32_t sm_count;
  std::vector<std::uint32_t> l1_capacity_by_carveout;
  std::vector<std::uint32_t> shared_carveout;
  std::uint32_t l1_sets;
  std::uint32_t l1_associativity;
  std::uint32_t l1_tag_banks;
  std::uint32_t l1_data_banks;
  engine::Cycle l1_tag_latency;
  engine::Cycle l1_data_latency;
  std::uint32_t l1_mshrs;
  std::uint32_t l1_fill_entries;
  std::uint32_t l1_writeback_entries;
  std::uint32_t l2_capacity;
  std::uint32_t l2_sets;
  std::uint32_t l2_associativity;
  std::uint32_t l2_partitions;
  std::uint32_t l2_clock_ticks_per_1000_sm_cycles;
  std::uint32_t l2_tag_banks;
  std::uint32_t l2_data_banks;
  std::uint32_t l2_requests_per_lts_cycle;
  std::uint32_t l2_request_bytes_per_lts_cycle;
  engine::Cycle l2_tag_latency;
  engine::Cycle l2_data_latency;
  engine::Cycle l2_hit_latency;
  std::uint32_t l2_mshrs;
  std::uint32_t l2_fill_entries;
  std::uint32_t l2_writeback_entries;
  std::uint32_t dram_partitions;
  engine::Cycle dram_latency;
  std::uint32_t dram_bytes_per_cycle;
};

support::Status load_params(const support::ConfigTree& config, TwoLevelParams* out) {
  TwoLevelParams params = {};
  support::Status status = load_memory_params(config, &params.memory);
  if (!status.is_ok()) {
    return status;
  }
  struct U32Field {
    const char* key;
    std::uint32_t* value;
  };
  const U32Field u32[] = {
      {"target.sm_count", &params.sm_count},
      {"memory.l1.sets", &params.l1_sets},
      {"memory.l1.associativity", &params.l1_associativity},
      {"memory.l1.tag_banks", &params.l1_tag_banks},
      {"memory.l1.data_banks", &params.l1_data_banks},
      {"memory.l1.mshr_entries", &params.l1_mshrs},
      {"memory.l1.fill_queue_entries", &params.l1_fill_entries},
      {"memory.l1.writeback_queue_entries", &params.l1_writeback_entries},
      {"memory.l2.capacity_bytes", &params.l2_capacity},
      {"memory.l2.sets_per_partition", &params.l2_sets},
      {"memory.l2.associativity", &params.l2_associativity},
      {"memory.l2.partitions", &params.l2_partitions},
      {"memory.l2.clock_ticks_per_1000_sm_cycles",
       &params.l2_clock_ticks_per_1000_sm_cycles},
      {"memory.l2.tag_banks_per_partition", &params.l2_tag_banks},
      {"memory.l2.data_banks_per_partition", &params.l2_data_banks},
      {"memory.l2.requests_per_lts_cycle_per_partition",
       &params.l2_requests_per_lts_cycle},
      {"memory.l2.request_bytes_per_lts_cycle_per_partition",
       &params.l2_request_bytes_per_lts_cycle},
      {"memory.l2.mshr_entries_per_partition", &params.l2_mshrs},
      {"memory.l2.fill_queue_entries_per_partition", &params.l2_fill_entries},
      {"memory.l2.writeback_queue_entries_per_partition", &params.l2_writeback_entries},
      {"memory.dram.partitions", &params.dram_partitions},
      {"memory.dram.partition_bytes_per_cycle", &params.dram_bytes_per_cycle},
  };
  std::vector<std::string> hardware_keys;
  for (std::size_t i = 0; i < sizeof(u32) / sizeof(u32[0]); ++i) {
    status = read_u32(config, u32[i].key, u32[i].value);
    if (!status.is_ok()) {
      return status;
    }
    hardware_keys.push_back(u32[i].key);
  }
  status = load_indexed_byte_tiers(config, "target.shared_carveout",
                                   &params.shared_carveout);
  if (!status.is_ok()) return status;
  status = load_indexed_byte_tiers(
      config, "memory.l1.capacity_by_shared_carveout",
      &params.l1_capacity_by_carveout);
  if (!status.is_ok()) return status;
  struct CycleField {
    const char* key;
    engine::Cycle* value;
  };
  const CycleField cycles[] = {
      {"memory.l1.tag_latency_cycles", &params.l1_tag_latency},
      {"memory.l1.data_latency_cycles", &params.l1_data_latency},
      {"memory.l2.tag_latency_cycles", &params.l2_tag_latency},
      {"memory.l2.data_latency_cycles", &params.l2_data_latency},
      {"memory.l2.hit_latency_cycles", &params.l2_hit_latency},
      {"memory.dram.latency_cycles", &params.dram_latency},
  };
  for (std::size_t i = 0; i < sizeof(cycles) / sizeof(cycles[0]); ++i) {
    status = read_cycle(config, cycles[i].key, cycles[i].value);
    if (!status.is_ok()) {
      return status;
    }
    hardware_keys.push_back(cycles[i].key);
  }
  std::string l1_store_policy;
  status = config.get_str("memory.l1.store_policy", &l1_store_policy);
  if (!status.is_ok()) {
    return status;
  }
  if (l1_store_policy != "write_through_write_allocate") {
    return support::Status::error(support::diagnostic_id::kParameterDomain,
                                  "memory.l1.store_policy is not write_through_write_allocate");
  }
  hardware_keys.push_back("memory.l1.store_policy");

  std::string l2_store_policy;
  status = config.get_str("memory.l2.store_policy", &l2_store_policy);
  if (!status.is_ok()) {
    return status;
  }
  if (l2_store_policy != "write_back_write_allocate_subsector") {
    return support::Status::error(support::diagnostic_id::kParameterDomain,
                                  "memory.l2.store_policy is not "
                                  "write_back_write_allocate_subsector");
  }
  hardware_keys.push_back("memory.l2.store_policy");

  std::string hash;
  status = config.get_str("memory.l2.hash", &hash);
  if (!status.is_ok()) {
    return status;
  }
  if (hash != "allocation_xor_line") {
    return support::Status::error(support::diagnostic_id::kParameterDomain,
                                  "memory.l2.hash is not allocation_xor_line");
  }
  hardware_keys.push_back("memory.l2.hash");

  status = support::check_parameter_provenance(config, hardware_keys);
  if (!status.is_ok()) {
    return status;
  }
  const std::uint64_t l1_set_span =
      static_cast<std::uint64_t>(params.memory.line_bytes) * params.l1_sets;
  const std::uint64_t l2_geometry =
      static_cast<std::uint64_t>(params.l2_partitions) * params.l2_sets *
      params.memory.line_bytes * params.l2_associativity;
  bool tiers_valid = params.shared_carveout.size() ==
                     params.l1_capacity_by_carveout.size();
  for (std::size_t i = 0; tiers_valid && i < params.shared_carveout.size(); ++i) {
    if (params.l1_capacity_by_carveout[i] % l1_set_span != 0 ||
        params.l1_capacity_by_carveout[i] / l1_set_span > params.l1_associativity ||
        (i != 0 &&
         (params.shared_carveout[i - 1] >= params.shared_carveout[i] ||
          params.l1_capacity_by_carveout[i - 1] <=
              params.l1_capacity_by_carveout[i]))) {
      tiers_valid = false;
    }
  }
  if (params.memory.line_bytes % params.memory.sector_bytes != 0 ||
      params.memory.line_bytes / params.memory.sector_bytes > 8 ||
      !tiers_valid ||
      params.l2_capacity % params.l2_partitions != 0 ||
      params.l2_partitions % params.dram_partitions != 0 ||
      l2_geometry != params.l2_capacity) {
    return support::Status::error(support::diagnostic_id::kParameterDomain,
                                  "cache capacity, geometry, or carveout tiers are inconsistent");
  }
  *out = params;
  return support::Status::ok();
}

class SectorArray {
 public:
  struct Eviction {
    bool valid;
    LineKey key;
    std::uint8_t dirty;
  };

  SectorArray(std::uint32_t sets, std::uint32_t ways, std::uint32_t line_bytes,
              std::uint32_t set_divisor, bool allocation_xor)
      : sets_(sets),
        ways_(ways),
        line_bytes_(line_bytes),
        set_divisor_(set_divisor),
        allocation_xor_(allocation_xor),
        valid_lines_(0),
        index_enabled_(false),
        generation_(1),
        lines_(static_cast<std::size_t>(sets) * ways),
        lru_(sets, SetState(ways)),
        index_() {}

  void reset(std::uint32_t sets, std::uint32_t ways) {
    sets_ = sets;
    ways_ = ways;
    valid_lines_ = 0;
    index_enabled_ = false;
    generation_ += 1;
    lines_.assign(static_cast<std::size_t>(sets_) * ways_, Line());
    lru_.assign(sets_, SetState(ways_));
    index_.clear();
  }

  std::uint64_t invalidate_all() {
    const std::uint64_t invalidated = valid_lines_;
    valid_lines_ = 0;
    index_enabled_ = false;
    generation_ += 1;
    for (std::size_t set = 0; set < lru_.size(); ++set) {
      lru_[set] = SetState(ways_);
    }
    // Old index entries remain addressable but are rejected by generation.
    // Bound retained stale entries so repeated invalidations do not turn the
    // cache index into an unbounded history of prior epochs.
    if (index_.size() > kIndexStaleEntryLimit) {
      index_.clear();
    }
    return invalidated;
  }

  std::uint32_t set_of(const LineKey& key) const {
    const std::uint64_t line_number = key.line / line_bytes_;
    const std::uint64_t hashed =
        allocation_xor_ ? line_number ^ key.allocation : line_number;
    return static_cast<std::uint32_t>((hashed / set_divisor_) % sets_);
  }

  bool hit(const LineKey& key, std::uint8_t sectors, engine::Cycle now) {
    const std::uint32_t index = find_index(key);
    if (index != kNoLine && (lines_[index].sectors & sectors) == sectors) {
      static_cast<void>(now);
      touch(index);
      return true;
    }
    return false;
  }

  bool resident(const LineKey& key, std::uint8_t* sectors, engine::Cycle now) {
    const std::uint32_t index = find_index(key);
    if (index != kNoLine) {
      *sectors = lines_[index].sectors;
      static_cast<void>(now);
      touch(index);
      return true;
    }
    *sectors = 0;
    return false;
  }

  Eviction eviction_for(const LineKey& key) const {
    const std::uint32_t set = set_of(key);
    if (find_index(key) != kNoLine) {
      return Eviction{false, {}, 0};
    }
    const std::uint32_t victim = victim_of(set);
    const Line& line = lines_[victim];
    return Eviction{line_is_valid(victim), line.key, line.dirty};
  }

  Eviction fill(const LineKey& key, std::uint8_t sectors, engine::Cycle now) {
    const std::uint32_t set = set_of(key);
    const std::uint32_t existing = find_index(key);
    if (existing != kNoLine) {
      Line& line = lines_[existing];
      line.sectors = static_cast<std::uint8_t>(line.sectors | sectors);
      static_cast<void>(now);
      touch(existing);
      return Eviction{false, {}, 0};
    }
    const std::uint32_t victim = victim_of(set);
    Line& line = lines_[victim];
    Eviction eviction{line_is_valid(victim), line.key, line.dirty};
    if (line_is_valid(victim) && index_enabled_) {
      index_.erase(line.key);
    }
    if (!line_is_valid(victim)) {
      valid_lines_ += 1;
      lru_[set].free_count -= 1;
    } else {
      unlink(victim, set);
    }
    line.valid = true;
    line.generation = generation_;
    line.key = key;
    line.sectors = sectors;
    line.dirty = 0;
    static_cast<void>(now);
    link_mru(victim, set);
    if (index_enabled_) {
      index_[key] = IndexEntry{victim, generation_};
    } else {
      maybe_enable_index();
    }
    return eviction;
  }

  bool dirty(const LineKey& key, std::uint8_t sectors) {
    const std::uint32_t index = find_index(key);
    if (index != kNoLine) {
      lines_[index].dirty = static_cast<std::uint8_t>(lines_[index].dirty | sectors);
      return true;
    }
    return false;
  }

  void clean(const LineKey& key, std::uint8_t sectors) {
    const std::uint32_t index = find_index(key);
    if (index != kNoLine) {
      lines_[index].dirty = static_cast<std::uint8_t>(lines_[index].dirty & ~sectors);
    }
  }

 private:
  static constexpr std::uint32_t kNoLine =
      std::numeric_limits<std::uint32_t>::max();

  struct Line {
    Line()
        : valid(false),
          key(),
          sectors(0),
          dirty(0),
          previous(kNoLine),
          next(kNoLine),
          generation(0) {}
    bool valid;
    LineKey key;
    std::uint8_t sectors;
    std::uint8_t dirty;
    std::uint32_t previous;
    std::uint32_t next;
    std::uint64_t generation;
  };

  struct IndexEntry {
    std::uint32_t index;
    std::uint64_t generation;
  };

  struct SetState {
    explicit SetState(std::uint32_t free = 0)
        : head(kNoLine), tail(kNoLine), free_count(free) {}
    std::uint32_t head;
    std::uint32_t tail;
    std::uint32_t free_count;
  };

  std::uint32_t find_index(const LineKey& key) const {
    if (index_enabled_) {
      const std::unordered_map<LineKey, IndexEntry, LineKeyHash>::const_iterator at =
          index_.find(key);
      if (at == index_.end() || at->second.generation != generation_ ||
          !line_is_valid(at->second.index)) {
        return kNoLine;
      }
      return at->second.index;
    }
    const std::uint32_t set = set_of(key);
    for (std::uint32_t way = 0; way < ways_; ++way) {
      const std::uint32_t index = set * ways_ + way;
      const Line& line = lines_[index];
      if (line_is_valid(index) && same_key(line.key, key)) {
        return index;
      }
    }
    return kNoLine;
  }

  std::uint32_t victim_of(std::uint32_t set) const {
    const SetState& state = lru_[set];
    return state.free_count != 0
               ? set * ways_ + state.free_count - 1u
               : state.tail;
  }

  void unlink(std::uint32_t index, std::uint32_t set) {
    Line& line = lines_[index];
    SetState& state = lru_[set];
    if (line.previous == kNoLine) {
      state.head = line.next;
    } else {
      lines_[line.previous].next = line.next;
    }
    if (line.next == kNoLine) {
      state.tail = line.previous;
    } else {
      lines_[line.next].previous = line.previous;
    }
    line.previous = kNoLine;
    line.next = kNoLine;
  }

  void link_mru(std::uint32_t index, std::uint32_t set) {
    Line& line = lines_[index];
    SetState& state = lru_[set];
    line.previous = kNoLine;
    line.next = state.head;
    if (state.head == kNoLine) {
      state.tail = index;
    } else {
      lines_[state.head].previous = index;
    }
    state.head = index;
  }

  void touch(std::uint32_t index) {
    const std::uint32_t set = index / ways_;
    if (lru_[set].head == index) {
      return;
    }
    unlink(index, set);
    link_mru(index, set);
  }

  void maybe_enable_index() {
    const std::size_t threshold = std::min<std::size_t>(512, lines_.size());
    if (index_enabled_ || valid_lines_ < threshold) {
      return;
    }
    if (index_.size() > kIndexStaleEntryLimit) {
      index_.clear();
    }
    index_.reserve(index_.size() + valid_lines_);
    for (std::size_t i = 0; i < lines_.size(); ++i) {
      if (line_is_valid(i)) {
        index_[lines_[i].key] = IndexEntry{static_cast<std::uint32_t>(i), generation_};
      }
    }
    index_enabled_ = true;
  }

  bool line_is_valid(std::size_t index) const {
    return index < lines_.size() && lines_[index].valid &&
           lines_[index].generation == generation_;
  }

  static constexpr std::size_t kIndexStaleEntryLimit = 1u << 20;

  std::uint32_t sets_;
  std::uint32_t ways_;
  std::uint32_t line_bytes_;
  std::uint32_t set_divisor_;
  bool allocation_xor_;
  std::size_t valid_lines_;
  bool index_enabled_;
  std::uint64_t generation_;
  std::vector<Line> lines_;
  std::vector<SetState> lru_;
  std::unordered_map<LineKey, IndexEntry, LineKeyHash> index_;
};

struct RetryWaiter {
  std::uint32_t id;
  std::uint64_t sequence;
};

struct RetryBatch {
  std::vector<RetryWaiter> waiters;
};

struct PendingFill {
  PendingFill()
      : sectors(0),
        dirty(0),
        lower_outstanding(0),
        lower_ready(0),
        ready(0),
        waiters(),
        retry_waiters(),
        filling(false),
        fill_waiting(false),
        fill_wait_from(0),
        writeback_waiting(false),
        writeback_wait_from(0) {}

  void reset() {
    sectors = 0;
    dirty = 0;
    lower_outstanding = 0;
    lower_ready = 0;
    ready = 0;
    waiters.clear();
    retry_waiters.clear();
    filling = false;
    fill_waiting = false;
    fill_wait_from = 0;
    writeback_waiting = false;
    writeback_wait_from = 0;
  }

  std::uint8_t sectors;
  std::uint8_t dirty;
  std::uint32_t lower_outstanding;
  engine::Cycle lower_ready;
  engine::Cycle ready;
  std::vector<std::uint32_t> waiters;
  std::vector<RetryWaiter> retry_waiters;
  bool filling;
  bool fill_waiting;
  engine::Cycle fill_wait_from;
  bool writeback_waiting;
  engine::Cycle writeback_wait_from;
};

class PendingTable {
 public:
  typedef std::uint32_t Handle;
  static constexpr Handle kNotFound =
      std::numeric_limits<Handle>::max();

  explicit PendingTable(std::uint32_t capacity)
      : size_(0),
        buckets_(bucket_count(capacity), kNotFound),
        slots_(capacity),
        free_slots_(),
        active_slots_() {
    free_slots_.reserve(capacity);
    active_slots_.reserve(capacity);
    reset_free_slots();
  }

  Handle find(const LineKey& key) const {
    Handle current = buckets_[bucket_of(key)];
    while (current != kNotFound) {
      const Slot& slot = slots_[current];
      if (same_key(slot.key, key)) {
        return current;
      }
      current = slot.next;
    }
    return kNotFound;
  }

  Handle insert(const LineKey& key) {
    const Handle handle = free_slots_.back();
    free_slots_.pop_back();
    Slot& slot = slots_[handle];
    slot.value.reset();
    slot.key = key;
    slot.bucket = bucket_of(key);
    slot.previous = kNotFound;
    slot.next = buckets_[slot.bucket];
    if (slot.next != kNotFound) {
      slots_[slot.next].previous = handle;
    }
    buckets_[slot.bucket] = handle;
    slot.active_position = static_cast<std::uint32_t>(active_slots_.size());
    slot.active = true;
    active_slots_.push_back(handle);
    ++size_;
    return handle;
  }

  void erase(Handle handle) {
    Slot& slot = slots_[handle];
    if (slot.previous == kNotFound) {
      buckets_[slot.bucket] = slot.next;
    } else {
      slots_[slot.previous].next = slot.next;
    }
    if (slot.next != kNotFound) {
      slots_[slot.next].previous = slot.previous;
    }

    const Handle moved = active_slots_.back();
    active_slots_[slot.active_position] = moved;
    slots_[moved].active_position = slot.active_position;
    active_slots_.pop_back();

    slot.active = false;
    slot.previous = kNotFound;
    slot.next = kNotFound;
    slot.value.reset();
    free_slots_.push_back(handle);
    --size_;
  }

  void clear() {
    for (std::size_t i = 0; i < active_slots_.size(); ++i) {
      Slot& slot = slots_[active_slots_[i]];
      slot.active = false;
      slot.value.reset();
    }
    std::fill(buckets_.begin(), buckets_.end(), kNotFound);
    active_slots_.clear();
    size_ = 0;
    reset_free_slots();
  }

  PendingFill& value(Handle handle) { return slots_[handle].value; }
  const PendingFill& value(Handle handle) const { return slots_[handle].value; }
  std::size_t size() const { return size_; }
  const std::vector<Handle>& active_slots() const { return active_slots_; }

 private:
  struct Slot {
    Slot()
        : active(false),
          key(),
          value(),
          bucket(0),
          previous(kNotFound),
          next(kNotFound),
          active_position(0) {}
    bool active;
    LineKey key;
    PendingFill value;
    std::uint32_t bucket;
    Handle previous;
    Handle next;
    std::uint32_t active_position;
  };

  static std::size_t bucket_count(std::uint32_t capacity) {
    std::size_t count = 1;
    while (count < static_cast<std::size_t>(capacity) * 2u) {
      count <<= 1u;
    }
    return count;
  }

  Handle bucket_of(const LineKey& key) const {
    return static_cast<Handle>(LineKeyHash()(key) & (buckets_.size() - 1u));
  }

  void reset_free_slots() {
    free_slots_.clear();
    for (std::size_t i = slots_.size(); i != 0; --i) {
      free_slots_.push_back(static_cast<Handle>(i - 1u));
    }
  }

  std::size_t size_;
  std::vector<Handle> buckets_;
  std::vector<Slot> slots_;
  std::vector<Handle> free_slots_;
  std::vector<Handle> active_slots_;
};

// A bounded queue represented by the cycle at which each physical entry is
// free. Cache requests are offered in simulator issue order; an entry that is
// still occupied delays admission to the earliest release cycle.
class TimedSlots {
 public:
  explicit TimedSlots(std::uint32_t capacity) : free_at_(capacity, 0) {}

  engine::Cycle next_admission(engine::Cycle now) const {
    engine::Cycle earliest = free_at_[0];
    for (std::size_t i = 0; i < free_at_.size(); ++i) {
      if (free_at_[i] <= now) {
        return now;
      }
      earliest = std::min(earliest, free_at_[i]);
    }
    return earliest;
  }

  void reserve(engine::Cycle admitted, engine::Cycle released) {
    std::size_t selected = 0;
    for (std::size_t i = 0; i < free_at_.size(); ++i) {
      if (free_at_[i] <= admitted) {
        selected = i;
        break;
      }
      if (free_at_[i] < free_at_[selected]) {
        selected = i;
      }
    }
    free_at_[selected] = released;
  }

 private:
  std::vector<engine::Cycle> free_at_;
};

// A byte channel clocked by the LTS domain while the event engine advances in
// SM cycles. Byte slots within one LTS tick let independent sector requests
// share the measured two-sector width. The rational tick conversion preserves
// the lower LTS clock without floating-point event ordering.
class LtsChannel {
 public:
  LtsChannel(engine::Cycle latency_sm_cycles, std::uint32_t bytes_per_tick,
             std::uint32_t ticks_per_1000_sm_cycles)
      : latency_sm_cycles_(latency_sm_cycles),
        bytes_per_tick_(bytes_per_tick),
        ticks_per_1000_sm_cycles_(ticks_per_1000_sm_cycles),
        next_free_byte_(0) {}

  engine::Cycle offer(engine::Cycle now, std::uint32_t bytes) {
    const std::uint64_t now_tick =
        now * ticks_per_1000_sm_cycles_ / 1000u;
    const std::uint64_t available_byte = now_tick * bytes_per_tick_;
    const std::uint64_t start_byte =
        available_byte > next_free_byte_ ? available_byte : next_free_byte_;
    const std::uint64_t start_tick = start_byte / bytes_per_tick_;
    next_free_byte_ = start_byte + bytes;
    const engine::Cycle start = tick_to_sm(start_tick);
    const engine::Cycle accepted = start > now ? start : now;
    return accepted + latency_sm_cycles_;
  }

  bool would_block(engine::Cycle now) const {
    const std::uint64_t now_tick =
        now * ticks_per_1000_sm_cycles_ / 1000u;
    return next_free_byte_ >= (now_tick + 1u) * bytes_per_tick_;
  }

  engine::Cycle next_accept_cycle(engine::Cycle now) const {
    if (!would_block(now)) return now;
    const std::uint64_t first_tick_with_capacity =
        next_free_byte_ / bytes_per_tick_;
    const engine::Cycle ready = tick_to_sm(first_tick_with_capacity);
    return ready > now ? ready : now;
  }

 private:
  engine::Cycle tick_to_sm(std::uint64_t tick) const {
    return (tick * 1000u + ticks_per_1000_sm_cycles_ - 1u) /
           ticks_per_1000_sm_cycles_;
  }

  engine::Cycle latency_sm_cycles_;
  std::uint32_t bytes_per_tick_;
  std::uint32_t ticks_per_1000_sm_cycles_;
  std::uint64_t next_free_byte_;
};

class ServiceChannel {
 public:
  ServiceChannel(engine::Cycle latency, std::uint32_t bytes_per_cycle)
      : sm_(new engine::Channel(latency, bytes_per_cycle)), lts_() {}

  ServiceChannel(engine::Cycle latency_sm_cycles, std::uint32_t bytes_per_tick,
                 std::uint32_t ticks_per_1000_sm_cycles)
      : sm_(),
        lts_(new LtsChannel(latency_sm_cycles, bytes_per_tick,
                            ticks_per_1000_sm_cycles)) {}

  engine::Cycle offer(engine::Cycle now, std::uint32_t bytes) {
    return sm_ ? sm_->offer(now, bytes) : lts_->offer(now, bytes);
  }

  bool would_block(engine::Cycle now) const {
    return sm_ ? sm_->would_block(now) : lts_->would_block(now);
  }

  engine::Cycle next_accept_cycle(engine::Cycle now) const {
    return sm_ ? sm_->next_accept_cycle(now)
               : lts_->next_accept_cycle(now);
  }

 private:
  std::unique_ptr<engine::Channel> sm_;
  std::unique_ptr<LtsChannel> lts_;
};

struct CacheNode {
  CacheNode(std::uint32_t sets, std::uint32_t ways, std::uint32_t line_bytes,
            std::uint32_t set_divisor, bool allocation_xor,
            std::uint32_t tag_banks,
            std::uint32_t data_banks, engine::Cycle tag_latency,
            engine::Cycle data_latency, std::uint32_t sector_bytes,
            std::uint32_t mshrs, std::uint32_t fill_capacity,
            std::uint32_t writeback_capacity, std::uint32_t request_bytes_per_cycle,
            std::uint32_t lts_ticks_per_1000_sm_cycles = 0,
            std::uint32_t requests_per_lts_cycle = 0)
      : array(sets, ways, line_bytes, set_divisor, allocation_xor),
        request_port(lts_ticks_per_1000_sm_cycles == 0
                         ? new ServiceChannel(0, request_bytes_per_cycle)
                         : new ServiceChannel(0, request_bytes_per_cycle,
                                              lts_ticks_per_1000_sm_cycles)),
        request_count_port(requests_per_lts_cycle == 0
                               ? nullptr
                               : new ServiceChannel(
                                     0, requests_per_lts_cycle,
                                     lts_ticks_per_1000_sm_cycles)),
        tag(),
        data(),
        fill_port(new engine::Channel(0, sector_bytes)),
        writeback_port(new engine::Channel(0, sector_bytes)),
        pending(mshrs),
        capacity_waiters(),
        retry_batches(),
        next_retry_sequence(0),
        retry_depth(0),
        mshr_entries(mshrs),
        fill_queue(fill_capacity),
        writeback_queue(writeback_capacity) {
    for (std::uint32_t i = 0; i < tag_banks; ++i) {
      tag.push_back(std::unique_ptr<engine::Channel>(new engine::Channel(tag_latency, 1)));
    }
    for (std::uint32_t i = 0; i < data_banks; ++i) {
      data.push_back(lts_ticks_per_1000_sm_cycles == 0
                         ? std::unique_ptr<ServiceChannel>(
                               new ServiceChannel(data_latency, sector_bytes))
                         : std::unique_ptr<ServiceChannel>(new ServiceChannel(
                               data_latency, sector_bytes,
                               lts_ticks_per_1000_sm_cycles)));
    }
  }

  SectorArray array;
  std::unique_ptr<ServiceChannel> request_port;
  std::unique_ptr<ServiceChannel> request_count_port;
  std::vector<std::unique_ptr<engine::Channel> > tag;
  std::vector<std::unique_ptr<ServiceChannel> > data;
  std::unique_ptr<engine::Channel> fill_port;
  std::unique_ptr<engine::Channel> writeback_port;
  PendingTable pending;
  std::deque<RetryWaiter> capacity_waiters;
  std::deque<RetryBatch> retry_batches;
  std::uint64_t next_retry_sequence;
  std::size_t retry_depth;
  std::uint32_t mshr_entries;
  TimedSlots fill_queue;
  TimedSlots writeback_queue;

  void reset_array(std::uint32_t sets, std::uint32_t ways) {
    array.reset(sets, ways);
    pending.clear();
    capacity_waiters.clear();
    retry_batches.clear();
    next_retry_sequence = 0;
    retry_depth = 0;
  }
};

engine::Cycle max_cycle(engine::Cycle a, engine::Cycle b) { return a > b ? a : b; }

enum TwoLevelEvent : std::uint32_t {
  kL1RequestAccepted = 1,
  kL1TagDone = 2,
  kL1RetryDrain = 3,
  kL2Request = 4,
  kL2RequestAccepted = 5,
  kL2TagDone = 6,
  kL2RetryDrain = 7,
  kDramRequest = 8,
  kDramDone = 9,
  kL1FillTry = 10,
  kL1FillDone = 11,
  kL2FillTry = 12,
  kL2FillDone = 13,
  kL2HitDone = 14,
  kRequestComplete = 15,
  kWritebackReady = 16,
};

}  // namespace

struct TwoLevelMemoryState::Impl {
  struct Transaction {
    Transaction()
        : active(false),
          request(),
          row(),
          key{0, 0},
          sink(nullptr),
          cookie(0),
          completion_delay(0),
          l1_accepted(0),
          l2_accepted(0),
          merged_store_ready(0),
          lower_sectors(0),
          store(false),
          atomic(false),
          l1_mshr_wait_counted(false),
          l2_mshr_wait_counted(false),
          l1_retry_seen(false),
          l2_retry_seen(false),
          l1_retry_queued(false),
          l2_retry_queued(false) {}

    bool active;
    MemoryRequest request;
    LatencyRow row;
    LineKey key;
    MemoryLineCompletionSink* sink;
    std::uint32_t cookie;
    engine::Cycle completion_delay;
    engine::Cycle l1_accepted;
    engine::Cycle l2_accepted;
    engine::Cycle merged_store_ready;
    std::uint8_t lower_sectors;
    bool store;
    bool atomic;
    bool l1_mshr_wait_counted;
    bool l2_mshr_wait_counted;
    bool l1_retry_seen;
    bool l2_retry_seen;
    bool l1_retry_queued;
    bool l2_retry_queued;
  };

  struct Writeback {
    Writeback() : active(false), partition(0), bytes(0) {}
    bool active;
    std::uint32_t partition;
    std::uint32_t bytes;
  };

  Impl(engine::Engine& engine_in, engine::Component* owner_in,
       const TwoLevelParams& parameters)
      : engine(&engine_in),
        owner(owner_in),
        params(parameters),
        l1(),
        l2(),
        dram(),
        allocation_bases(),
        transactions(),
        free_transactions(),
        atomic_queues(params.l2_partitions),
        writebacks(),
        free_writebacks(),
        l1_hits("l1-sector-hits"),
        l1_misses("l1-sector-misses"),
        l1_merges("l1-mshr-merges"),
        l1_mshr_waits("l1-mshr-full-waits"),
        l1_fill_queue_waits("l1-fill-queue-full-waits"),
        l1_fill_queue_wait_cycles("l1-fill-queue-wait-cycles"),
        l1_writeback_queue_waits("l1-writeback-queue-full-waits"),
        l1_writeback_queue_wait_cycles("l1-writeback-queue-wait-cycles"),
        l1_evictions("l1-evictions"),
        l1_invalidations("l1-invalidations"),
        l1_lines_invalidated("l1-lines-invalidated"),
        l2_hits("l2-sector-hits"),
        l2_misses("l2-sector-misses"),
        l2_merges("l2-mshr-merges"),
        l2_mshr_waits("l2-mshr-full-waits"),
        l2_fill_queue_waits("l2-fill-queue-full-waits"),
        l2_fill_queue_wait_cycles("l2-fill-queue-wait-cycles"),
        l2_writeback_queue_waits("l2-writeback-queue-full-waits"),
        l2_writeback_queue_wait_cycles("l2-writeback-queue-wait-cycles"),
        l2_evictions("l2-evictions"),
        dram_requests("dram-requests"),
        dram_bytes("dram-bytes"),
        memcpy_htod_sectors("memcpy-htod-sectors-installed"),
        memcpy_dtoh_sectors("memcpy-dtoh-sectors-installed"),
        atomic_serialized("atomic-serialized"),
        mshr_retry_waiters_enqueued("mshr-retry-waiters-enqueued"),
        mshr_retry_waiters_woken("mshr-retry-waiters-woken"),
        mshr_retry_waiters_progressed("mshr-retry-waiters-progressed"),
        mshr_retry_waiters_requeued("mshr-retry-waiters-requeued"),
        mshr_retry_batches("mshr-retry-batches"),
        mshr_retry_max_depth(0) {
    const std::uint32_t l1_ways = params.l1_capacity_by_carveout.front() /
                                  (params.memory.line_bytes * params.l1_sets);
    for (std::uint32_t sm = 0; sm < params.sm_count; ++sm) {
      l1.push_back(std::unique_ptr<CacheNode>(new CacheNode(
          params.l1_sets, l1_ways, params.memory.line_bytes, 1, false,
          params.l1_tag_banks,
          params.l1_data_banks,
          params.l1_tag_latency, params.l1_data_latency, params.memory.sector_bytes,
          params.l1_mshrs, params.l1_fill_entries, params.l1_writeback_entries,
          params.memory.l1_port_bytes_per_cycle)));
    }
    for (std::uint32_t p = 0; p < params.l2_partitions; ++p) {
      l2.push_back(std::unique_ptr<CacheNode>(new CacheNode(
          params.l2_sets, params.l2_associativity, params.memory.line_bytes,
          params.l2_partitions, true, params.l2_tag_banks,
          params.l2_data_banks,
          params.l2_tag_latency, params.l2_data_latency, params.memory.sector_bytes,
          params.l2_mshrs, params.l2_fill_entries, params.l2_writeback_entries,
          params.l2_request_bytes_per_lts_cycle,
          params.l2_clock_ticks_per_1000_sm_cycles,
          params.l2_requests_per_lts_cycle)));
    }
    for (std::uint32_t p = 0; p < params.dram_partitions; ++p) {
      dram.push_back(std::unique_ptr<engine::Channel>(
          new engine::Channel(params.dram_latency, params.dram_bytes_per_cycle)));
    }
  }

  std::uint32_t allocate_transaction(std::uint32_t sm_id,
                                     const MemoryRequest& request,
                                     const LatencyRow& row,
                                     engine::Cycle completion_delay,
                                     MemoryLineCompletionSink* sink,
                                     std::uint32_t cookie) {
    std::uint32_t id = 0;
    if (free_transactions.empty()) {
      id = static_cast<std::uint32_t>(transactions.size());
      transactions.push_back(Transaction());
    } else {
      id = free_transactions.back();
      free_transactions.pop_back();
    }
    Transaction& tx = transactions[id];
    tx = Transaction();
    tx.active = true;
    tx.request = request;
    tx.request.sm_id = sm_id;
    tx.row = row;
    tx.sink = sink;
    tx.cookie = cookie;
    tx.completion_delay = completion_delay;
    tx.store = request.kind == trace::AccessKind::Store;
    tx.atomic = request.kind == trace::AccessKind::Atomic ||
                request.kind == trace::AccessKind::Reduction;
    const std::uint64_t offset =
        request.space == trace::MemorySpace::Global ||
                request.space == trace::MemorySpace::Generic ||
                request.space == trace::MemorySpace::Local
            ? logical_offset(request.allocation_id, request.offset)
            : request.offset;
    tx.key = LineKey{request.allocation_id, offset};
    return id;
  }

  void schedule(std::uint32_t kind, engine::Cycle at, std::uint32_t id) {
    engine->schedule(at, owner, engine::EventTag{kind, id});
  }

  void schedule_completion(std::uint32_t id, engine::Cycle now) {
    const Transaction& tx = transactions[id];
    schedule(kRequestComplete, now + tx.completion_delay, id);
  }

  void complete(std::uint32_t id, engine::Cycle now) {
    Transaction& tx = transactions[id];
    MemoryLineCompletionSink* sink = tx.sink;
    const std::uint32_t cookie = tx.cookie;
    tx.active = false;
    free_transactions.push_back(id);
    sink->on_memory_line_complete(now, cookie);
  }

  std::uint32_t allocate_writeback(std::uint32_t partition,
                                   std::uint32_t bytes) {
    std::uint32_t id = 0;
    if (free_writebacks.empty()) {
      id = static_cast<std::uint32_t>(writebacks.size());
      writebacks.push_back(Writeback());
    } else {
      id = free_writebacks.back();
      free_writebacks.pop_back();
    }
    writebacks[id].active = true;
    writebacks[id].partition = partition;
    writebacks[id].bytes = bytes;
    return id;
  }

  std::uint32_t partition(const LineKey& key) const {
    const std::uint64_t line = key.line / params.memory.line_bytes;
    return static_cast<std::uint32_t>((line ^ key.allocation) % params.l2_partitions);
  }

  std::uint32_t dram_partition(const LineKey& key) const {
    return partition(key) % params.dram_partitions;
  }

  support::Status configure_allocations(const trace::StaticTables& tables) {
    allocation_bases.assign(tables.allocation_count, 0);
    for (std::size_t i = 0; i < tables.allocation_count; ++i) {
      allocation_bases[tables.allocations[i].allocation_id] =
          tables.allocations[i].logical_base;
    }
    return support::Status::ok();
  }

  std::uint64_t logical_offset(std::uint32_t allocation_id, std::uint64_t offset) const {
    return allocation_id < allocation_bases.size() ? allocation_bases[allocation_id] + offset
                                                    : offset;
  }

  support::Status configure_l1_carveout(std::uint32_t carveout_bytes,
                                        std::uint32_t* capacity_bytes) {
    const std::vector<std::uint32_t>::const_iterator at =
        std::lower_bound(params.shared_carveout.begin(),
                         params.shared_carveout.end(), carveout_bytes);
    if (at == params.shared_carveout.end() || *at != carveout_bytes) {
      return support::Status::error(
          support::diagnostic_id::kParameterDomain,
          "shared carveout " + std::to_string(carveout_bytes) +
              " is not one of the configured target carveout tiers");
    }
    const std::size_t index = static_cast<std::size_t>(
        at - params.shared_carveout.begin());
    const std::uint32_t capacity = params.l1_capacity_by_carveout[index];
    const std::uint32_t ways = capacity / (params.memory.line_bytes * params.l1_sets);
    for (std::size_t sm = 0; sm < l1.size(); ++sm) {
      l1[sm]->reset_array(params.l1_sets, ways);
    }
    for (std::unordered_map<LineKey, std::deque<std::uint32_t>, LineKeyHash>& queues :
         atomic_queues) {
      queues.clear();
    }
    *capacity_bytes = capacity;
    return support::Status::ok();
  }

  void invalidate_l1(std::uint32_t sm_id) {
    l1_invalidations.add(1);
    l1_lines_invalidated.add(l1[sm_id]->array.invalidate_all());
  }

  void observe_memcpy(engine::Cycle now, bool to_device, std::uint32_t allocation_id,
                      std::uint64_t offset, std::uint64_t length) {
    if (length == 0) {
      return;
    }
    const std::uint64_t end = offset + length;
    const std::uint64_t line_bytes = params.memory.line_bytes;
    const std::uint64_t sector_bytes = params.memory.sector_bytes;
    std::uint64_t line_offset = (offset / line_bytes) * line_bytes;
    while (line_offset < end) {
      const std::uint64_t line_end = line_offset + line_bytes;
      const std::uint64_t covered_first = std::max(offset, line_offset);
      const std::uint64_t covered_end = std::min(end, line_end);
      const std::uint32_t first_sector = static_cast<std::uint32_t>(
          (covered_first - line_offset) / sector_bytes);
      const std::uint32_t last_sector = static_cast<std::uint32_t>(
          (covered_end - 1u - line_offset) / sector_bytes);
      std::uint8_t sectors = 0;
      for (std::uint32_t sector = first_sector; sector <= last_sector; ++sector) {
        sectors = static_cast<std::uint8_t>(sectors | (1u << sector));
      }
      const std::uint32_t sector_count = last_sector - first_sector + 1u;
      const LineKey key{allocation_id, logical_offset(allocation_id, line_offset)};
      CacheNode& node = *l2[partition(key)];
      const SectorArray::Eviction evicted = node.array.fill(key, sectors, now);
      if (evicted.valid && evicted.dirty != 0) {
        dram_requests.add(1);
        dram_bytes.add(popcount(evicted.dirty) * params.memory.sector_bytes);
      }
      if (to_device) {
        node.array.clean(key, sectors);
      }
      (to_device ? memcpy_htod_sectors : memcpy_dtoh_sectors).add(sector_count);
      line_offset += line_bytes;
    }
  }

  std::uint32_t bank(const CacheNode& node, const LineKey& key,
                     std::size_t count) const {
    return static_cast<std::uint32_t>(node.array.set_of(key) % count);
  }

  void issue(engine::Cycle now, std::uint32_t sm_id,
             const MemoryRequest& request, const LatencyRow& row,
             engine::Cycle completion_delay,
             MemoryLineCompletionSink* sink, std::uint32_t cookie) {
    const std::uint32_t id = allocate_transaction(
        sm_id, request, row, completion_delay, sink, cookie);
    Transaction& tx = transactions[id];
    CacheNode& node = *l1[sm_id];
    tx.l1_accepted = node.request_port->offer(now, request.bytes);
    const engine::Cycle hit_latency = row.has_raw ? row.raw : row.war;
    if (request.space == trace::MemorySpace::Shared ||
        request.space == trace::MemorySpace::Constant) {
      schedule(kRequestComplete,
               tx.l1_accepted + hit_latency + completion_delay, id);
      return;
    }
    schedule(kL1RequestAccepted, tx.l1_accepted, id);
  }

  void on_l1_request_accepted(std::uint32_t id, engine::Cycle now) {
    Transaction& tx = transactions[id];
    CacheNode& node = *l1[tx.request.sm_id];
    const std::uint32_t tag_bank = bank(node, tx.key, node.tag.size());
    schedule(kL1TagDone, node.tag[tag_bank]->offer(now, 1), id);
  }

  void queue_retry(CacheNode& node, std::uint32_t id, bool at_l2,
                   bool mshr_full) {
    Transaction& tx = transactions[id];
    bool& counted = at_l2 ? tx.l2_mshr_wait_counted : tx.l1_mshr_wait_counted;
    bool& seen = at_l2 ? tx.l2_retry_seen : tx.l1_retry_seen;
    bool& queued = at_l2 ? tx.l2_retry_queued : tx.l1_retry_queued;
    if (mshr_full && !counted) {
      (at_l2 ? l2_mshr_waits : l1_mshr_waits).add(1);
      counted = true;
    }
    if (seen) {
      mshr_retry_waiters_requeued.add(1);
    }
    seen = true;
    queued = true;
    RetryWaiter waiter{id, node.next_retry_sequence++};
    if (mshr_full) {
      node.capacity_waiters.push_back(waiter);
    } else {
      node.pending.value(node.pending.find(tx.key)).retry_waiters.push_back(waiter);
    }
    ++node.retry_depth;
    mshr_retry_max_depth = std::max<std::uint64_t>(mshr_retry_max_depth,
                                                   node.retry_depth);
    mshr_retry_waiters_enqueued.add(1);
  }

  // Retry is not host-only in this model: start_l1_miss/start_l2_miss call
  // SectorArray::resident, which advances exact LRU state for a partial line.
  // Preserve the old global retry order and same-cycle queue rotation, but run
  // one ordered snapshot per event instead of publishing one event per waiter.
  void schedule_retry_batch(CacheNode& node, bool at_l2,
                            std::uint32_t node_index, engine::Cycle now) {
    RetryBatch batch;
    while (!node.capacity_waiters.empty()) {
      batch.waiters.push_back(node.capacity_waiters.front());
      node.capacity_waiters.pop_front();
    }
    const std::vector<PendingTable::Handle>& active =
        node.pending.active_slots();
    for (std::size_t i = 0; i < active.size(); ++i) {
      PendingFill& pending = node.pending.value(active[i]);
      batch.waiters.insert(batch.waiters.end(),
                           pending.retry_waiters.begin(),
                           pending.retry_waiters.end());
      pending.retry_waiters.clear();
    }
    if (batch.waiters.empty()) {
      return;
    }
    std::sort(batch.waiters.begin(), batch.waiters.end(),
              [](const RetryWaiter& left, const RetryWaiter& right) {
                return left.sequence < right.sequence;
              });
    node.retry_batches.push_back(std::move(batch));
    mshr_retry_batches.add(1);
    schedule(at_l2 ? kL2RetryDrain : kL1RetryDrain, now, node_index);
  }

  void drain_retry_batch(CacheNode& node, bool at_l2,
                         engine::Cycle now) {
    RetryBatch batch = std::move(node.retry_batches.front());
    node.retry_batches.pop_front();
    for (std::size_t i = 0; i < batch.waiters.size(); ++i) {
      const RetryWaiter waiter = batch.waiters[i];
      --node.retry_depth;
      Transaction& tx = transactions[waiter.id];
      bool& queued = at_l2 ? tx.l2_retry_queued : tx.l1_retry_queued;
      queued = false;
      mshr_retry_waiters_woken.add(1);
      if (at_l2) {
        start_l2_miss(waiter.id, now, false);
      } else {
        start_l1_miss(waiter.id, now, false);
      }
      if (!queued) {
        mshr_retry_waiters_progressed.add(1);
      }
    }
  }

  void start_l1_miss(std::uint32_t id, engine::Cycle now, bool count_miss) {
    Transaction& tx = transactions[id];
    CacheNode& node = *l1[tx.request.sm_id];
    const std::uint8_t sectors =
        tx.request.sector_mask == 0 ? 1 : tx.request.sector_mask;
    std::uint8_t resident = 0;
    node.array.resident(tx.key, &resident, now);
    const std::uint8_t needed = static_cast<std::uint8_t>(sectors & ~resident);
    if (count_miss) {
      l1_misses.add(popcount(needed));
    }
    if (needed == 0) {
      schedule_completion(id, now);
      return;
    }

    PendingTable::Handle at = node.pending.find(tx.key);
    if (at != PendingTable::kNotFound && node.pending.value(at).filling) {
      queue_retry(node, id, false, false);
      return;
    }
    if (at == PendingTable::kNotFound &&
        node.pending.size() >= node.mshr_entries) {
      queue_retry(node, id, false, true);
      return;
    }
    if (at == PendingTable::kNotFound) {
      at = node.pending.insert(tx.key);
    }
    PendingFill& pending = node.pending.value(at);
    const std::uint8_t missing =
        static_cast<std::uint8_t>(needed & ~pending.sectors);
    pending.waiters.push_back(id);
    if (missing == 0) {
      l1_merges.add(1);
      return;
    }
    pending.sectors = static_cast<std::uint8_t>(pending.sectors | missing);
    pending.lower_outstanding += 1;
    tx.lower_sectors = missing;
    schedule(kL2Request, now, id);
  }

  void on_l1_tag_done(std::uint32_t id, engine::Cycle now) {
    Transaction& tx = transactions[id];
    CacheNode& node = *l1[tx.request.sm_id];
    const std::uint8_t sectors =
        tx.request.sector_mask == 0 ? 1 : tx.request.sector_mask;
    if (!tx.store && !tx.atomic && node.array.hit(tx.key, sectors, now)) {
      l1_hits.add(popcount(sectors));
      const std::uint32_t data_bank = bank(node, tx.key, node.data.size());
      const engine::Cycle data_done = node.data[data_bank]->offer(
          now, popcount(sectors) * params.memory.sector_bytes);
      const engine::Cycle hit_latency = tx.row.has_raw ? tx.row.raw : tx.row.war;
      schedule(kRequestComplete,
               max_cycle(tx.l1_accepted + hit_latency, data_done) +
                   tx.completion_delay,
               id);
      return;
    }
    if (tx.store) {
      std::uint8_t resident = 0;
      node.array.resident(tx.key, &resident, now);
      l1_hits.add(popcount(static_cast<std::uint8_t>(sectors & resident)));
      l1_misses.add(popcount(static_cast<std::uint8_t>(sectors & ~resident)));
      const std::uint32_t data_bank = bank(node, tx.key, node.data.size());
      node.data[data_bank]->offer(
          now, popcount(sectors) * params.memory.sector_bytes);
      const SectorArray::Eviction evicted = node.array.fill(tx.key, sectors, now);
      if (evicted.valid) {
        l1_evictions.add(1);
      }
      tx.lower_sectors = sectors;
      schedule(kL2Request, now, id);
      return;
    }
    if (tx.atomic) {
      std::unordered_map<LineKey, std::deque<std::uint32_t>, LineKeyHash>& queues =
          atomic_queues[partition(tx.key)];
      std::deque<std::uint32_t>& queue = queues[tx.key];
      const bool starts = queue.empty();
      queue.push_back(id);
      if (!starts) {
        atomic_serialized.add(1);
      }
      if (starts) {
        tx.lower_sectors = sectors;
        schedule(kL2Request, now, id);
      }
      return;
    }
    start_l1_miss(id, now, true);
  }

  void on_l2_request(std::uint32_t id, engine::Cycle now) {
    Transaction& tx = transactions[id];
    const std::uint32_t p = partition(tx.key);
    CacheNode& node = *l2[p];
    const std::uint32_t bytes =
        popcount(tx.lower_sectors) * params.memory.sector_bytes;
    const engine::Cycle request_accepted =
        node.request_count_port->offer(now, 1);
    tx.l2_accepted = node.request_port->offer(request_accepted, bytes);
    schedule(kL2RequestAccepted, tx.l2_accepted, id);
  }

  void on_l2_request_accepted(std::uint32_t id, engine::Cycle now) {
    Transaction& tx = transactions[id];
    CacheNode& node = *l2[partition(tx.key)];
    const std::uint32_t tag_bank = bank(node, tx.key, node.tag.size());
    schedule(kL2TagDone, node.tag[tag_bank]->offer(now, 1), id);
  }

  void start_l2_miss(std::uint32_t id, engine::Cycle now, bool count_miss) {
    Transaction& tx = transactions[id];
    CacheNode& node = *l2[partition(tx.key)];
    const std::uint8_t sectors = tx.lower_sectors;
    std::uint8_t resident = 0;
    const bool line_resident = node.array.resident(tx.key, &resident, now);
    const std::uint8_t needed = static_cast<std::uint8_t>(sectors & ~resident);
    if (count_miss) {
      l2_misses.add(popcount(needed));
    }
    if (needed == 0) {
      if (tx.store || tx.atomic) {
        node.array.dirty(tx.key, sectors);
      }
      finish_l2(id, now);
      return;
    }

    // Ada's L2 write allocation installs the line tag and dirty sector mask,
    // but it does not fetch the missing data. A later load therefore still
    // misses until DRAM supplies the readable sector.
    if (tx.store && line_resident) {
      const std::uint32_t data_bank = bank(node, tx.key, node.data.size());
      const engine::Cycle data_done = node.data[data_bank]->offer(
          now, popcount(sectors) * params.memory.sector_bytes);
      schedule(kL2HitDone,
               max_cycle(tx.l2_accepted + params.l2_hit_latency, data_done), id);
      return;
    }

    PendingTable::Handle at = node.pending.find(tx.key);
    if (at != PendingTable::kNotFound && node.pending.value(at).filling) {
      queue_retry(node, id, true, false);
      return;
    }
    if (at == PendingTable::kNotFound &&
        node.pending.size() >= node.mshr_entries) {
      queue_retry(node, id, true, true);
      return;
    }
    const bool creates_pending = at == PendingTable::kNotFound;
    if (creates_pending) {
      at = node.pending.insert(tx.key);
    }
    PendingFill& pending = node.pending.value(at);
    pending.waiters.push_back(id);
    if (tx.store) {
      if (creates_pending) {
        pending.dirty = static_cast<std::uint8_t>(pending.dirty | sectors);
        pending.filling = true;
        const std::uint32_t data_bank = bank(node, tx.key, node.data.size());
        const engine::Cycle data_done = node.data[data_bank]->offer(
            now, popcount(sectors) * params.memory.sector_bytes);
        pending.ready =
            max_cycle(tx.l2_accepted + params.l2_hit_latency, data_done);
        schedule(kL2FillDone, pending.ready, id);
      } else {
        // A store sharing an outstanding load miss still consumes its own L2
        // data-bank service. Its dirty update becomes visible only after that
        // service, not when the older load's fill happens to complete.
        const std::uint32_t data_bank = bank(node, tx.key, node.data.size());
        const engine::Cycle data_done = node.data[data_bank]->offer(
            now, popcount(sectors) * params.memory.sector_bytes);
        tx.merged_store_ready =
            max_cycle(tx.l2_accepted + params.l2_hit_latency, data_done);
        l2_merges.add(1);
      }
      return;
    }
    const std::uint8_t missing =
        static_cast<std::uint8_t>(needed & ~pending.sectors);
    if (tx.atomic) {
      pending.dirty = static_cast<std::uint8_t>(pending.dirty | sectors);
    }
    if (missing == 0) {
      l2_merges.add(1);
      return;
    }
    pending.sectors = static_cast<std::uint8_t>(pending.sectors | missing);
    pending.lower_outstanding += 1;
    tx.lower_sectors = missing;
    schedule(kDramRequest, now, id);
  }

  void on_l2_tag_done(std::uint32_t id, engine::Cycle now) {
    Transaction& tx = transactions[id];
    CacheNode& node = *l2[partition(tx.key)];
    const std::uint8_t sectors = tx.lower_sectors;
    if (node.array.hit(tx.key, sectors, now)) {
      l2_hits.add(popcount(sectors));
      const std::uint32_t data_bank = bank(node, tx.key, node.data.size());
      const engine::Cycle data_done = node.data[data_bank]->offer(
          now, popcount(sectors) * params.memory.sector_bytes);
      schedule(kL2HitDone,
               max_cycle(tx.l2_accepted + params.l2_hit_latency, data_done), id);
      return;
    }
    start_l2_miss(id, now, true);
  }

  void on_dram_request(std::uint32_t id, engine::Cycle now) {
    Transaction& tx = transactions[id];
    const std::uint32_t p = dram_partition(tx.key);
    const std::uint32_t bytes =
        popcount(tx.lower_sectors) * params.memory.sector_bytes;
    dram_requests.add(1);
    dram_bytes.add(bytes);
    schedule(kDramDone, dram[p]->offer(now, bytes), id);
  }

  void try_fill(CacheNode& node, const LineKey& key, bool at_l2,
                std::uint32_t event_id, engine::Cycle now) {
    const PendingTable::Handle at = node.pending.find(key);
    if (at == PendingTable::kNotFound) {
      return;
    }
    PendingFill& pending = node.pending.value(at);
    pending.filling = true;
    const engine::Cycle admitted = node.fill_queue.next_admission(now);
    if (admitted > now) {
      if (!pending.fill_waiting) {
        (at_l2 ? l2_fill_queue_waits : l1_fill_queue_waits).add(1);
        pending.fill_waiting = true;
        pending.fill_wait_from = now;
      }
      schedule(at_l2 ? kL2FillTry : kL1FillTry, admitted, event_id);
      return;
    }
    if (pending.fill_waiting) {
      (at_l2 ? l2_fill_queue_wait_cycles : l1_fill_queue_wait_cycles)
          .add(now - pending.fill_wait_from);
      pending.fill_waiting = false;
    }
    const std::uint32_t bytes =
        popcount(pending.sectors) * params.memory.sector_bytes;
    const engine::Cycle fill_start = node.fill_port->offer(now, bytes);
    const engine::Cycle fill_done =
        fill_start +
        (bytes + params.memory.sector_bytes - 1u) /
            params.memory.sector_bytes;
    node.fill_queue.reserve(now, fill_done);
    pending.ready = fill_done;
    schedule(at_l2 ? kL2FillDone : kL1FillDone, fill_done, event_id);
  }

  void on_dram_done(std::uint32_t id, engine::Cycle now) {
    Transaction& tx = transactions[id];
    CacheNode& node = *l2[partition(tx.key)];
    const PendingTable::Handle at = node.pending.find(tx.key);
    if (at == PendingTable::kNotFound) {
      return;
    }
    PendingFill& pending = node.pending.value(at);
    pending.lower_outstanding -= 1;
    pending.lower_ready = max_cycle(pending.lower_ready, now);
    if (pending.lower_outstanding == 0) {
      try_fill(node, tx.key, true, pending.waiters.front(), now);
    }
  }

  void lower_returned_to_l1(std::uint32_t id, engine::Cycle now) {
    Transaction& tx = transactions[id];
    CacheNode& node = *l1[tx.request.sm_id];
    const PendingTable::Handle at = node.pending.find(tx.key);
    if (at == PendingTable::kNotFound) {
      schedule_completion(id, now);
      return;
    }
    PendingFill& pending = node.pending.value(at);
    pending.lower_outstanding -= 1;
    pending.lower_ready = max_cycle(pending.lower_ready, now);
    if (pending.lower_outstanding == 0) {
      try_fill(node, tx.key, false, pending.waiters.front(), now);
    }
  }

  void finish_l2(std::uint32_t id, engine::Cycle now) {
    Transaction& tx = transactions[id];
    if (tx.atomic) {
      std::unordered_map<LineKey, std::deque<std::uint32_t>, LineKeyHash>& queues =
          atomic_queues[partition(tx.key)];
      std::unordered_map<LineKey, std::deque<std::uint32_t>, LineKeyHash>::iterator at =
          queues.find(tx.key);
      if (at == queues.end() || at->second.empty()) {
        return;
      }
      at->second.pop_front();
      if (!at->second.empty()) {
        Transaction& next = transactions[at->second.front()];
        next.lower_sectors = next.request.sector_mask == 0
                                 ? 1
                                 : next.request.sector_mask;
        schedule(kL2Request, now, at->second.front());
      } else {
        queues.erase(at);
      }
      schedule_completion(id, now);
      return;
    }
    if (tx.store) {
      schedule_completion(id, now);
      return;
    }
    lower_returned_to_l1(id, now);
  }

  void on_l2_hit_done(std::uint32_t id, engine::Cycle now) {
    Transaction& tx = transactions[id];
    if (tx.store || tx.atomic) {
      if (!l2[partition(tx.key)]->array.dirty(tx.key, tx.lower_sectors)) {
        // Another fill may evict the tag while this request waits for data
        // service. Re-enter allocation rather than dropping the dirty update.
        start_l2_miss(id, now, false);
        return;
      }
    }
    finish_l2(id, now);
  }

  void finish_fill(CacheNode& node, const LineKey& key, bool at_l2,
                   std::uint32_t event_id, engine::Cycle now) {
    const PendingTable::Handle at = node.pending.find(key);
    if (at == PendingTable::kNotFound ||
        node.pending.value(at).ready != now) {
      return;
    }
    PendingFill& pending = node.pending.value(at);
    const SectorArray::Eviction expected = node.array.eviction_for(key);
    if (expected.valid && expected.dirty != 0) {
      const engine::Cycle admitted = node.writeback_queue.next_admission(now);
      if (admitted > now) {
        if (!pending.writeback_waiting) {
          (at_l2 ? l2_writeback_queue_waits : l1_writeback_queue_waits)
              .add(1);
          pending.writeback_waiting = true;
          pending.writeback_wait_from = now;
        }
        pending.ready = admitted;
        schedule(at_l2 ? kL2FillDone : kL1FillDone, admitted, event_id);
        return;
      }
    }
    if (pending.writeback_waiting) {
      (at_l2 ? l2_writeback_queue_wait_cycles
             : l1_writeback_queue_wait_cycles)
          .add(now - pending.writeback_wait_from);
    }

    const std::uint8_t sectors = pending.sectors;
    const std::uint8_t dirty = pending.dirty;
    std::vector<std::uint32_t> waiters;
    waiters.swap(pending.waiters);
    const SectorArray::Eviction evicted = node.array.fill(key, sectors, now);
    if (dirty != 0) {
      node.array.dirty(key, dirty);
    }
    if (evicted.valid) {
      (at_l2 ? l2_evictions : l1_evictions).add(1);
      if (evicted.dirty != 0) {
        const std::uint32_t bytes =
            popcount(evicted.dirty) * params.memory.sector_bytes;
        const engine::Cycle start = node.writeback_port->offer(now, bytes);
        const engine::Cycle done =
            start +
            (bytes + params.memory.sector_bytes - 1u) /
                params.memory.sector_bytes;
        node.writeback_queue.reserve(now, done);
        if (at_l2) {
          const std::uint32_t writeback =
              allocate_writeback(dram_partition(evicted.key), bytes);
          schedule(kWritebackReady, done, writeback);
        }
      }
    }
    const std::uint32_t node_index =
        at_l2 ? partition(key) : transactions[event_id].request.sm_id;
    schedule_retry_batch(node, at_l2, node_index, now);
    node.pending.erase(at);
    for (std::size_t i = 0; i < waiters.size(); ++i) {
      if (at_l2) {
        Transaction& waiter = transactions[waiters[i]];
        if (waiter.store && waiter.merged_store_ready != 0) {
          if (waiter.merged_store_ready > now) {
            schedule(kL2HitDone, waiter.merged_store_ready, waiters[i]);
          } else {
            on_l2_hit_done(waiters[i], now);
          }
        } else {
          finish_l2(waiters[i], now);
        }
      } else {
        schedule_completion(waiters[i], now);
      }
    }
  }

  void on_writeback_ready(std::uint32_t id, engine::Cycle now) {
    Writeback& writeback = writebacks[id];
    dram[writeback.partition]->offer(now, writeback.bytes);
    dram_requests.add(1);
    dram_bytes.add(writeback.bytes);
    writeback.active = false;
    free_writebacks.push_back(id);
  }

  void on_event(engine::Cycle now, const engine::EventTag& tag) {
    const std::uint32_t id = static_cast<std::uint32_t>(tag.payload);
    switch (tag.kind) {
      case kL1RequestAccepted: on_l1_request_accepted(id, now); break;
      case kL1TagDone: on_l1_tag_done(id, now); break;
      case kL1RetryDrain:
        drain_retry_batch(*l1[id], false, now);
        break;
      case kL2Request: on_l2_request(id, now); break;
      case kL2RequestAccepted: on_l2_request_accepted(id, now); break;
      case kL2TagDone: on_l2_tag_done(id, now); break;
      case kL2RetryDrain:
        drain_retry_batch(*l2[id], true, now);
        break;
      case kDramRequest: on_dram_request(id, now); break;
      case kDramDone: on_dram_done(id, now); break;
      case kL1FillTry: {
        Transaction& tx = transactions[id];
        try_fill(*l1[tx.request.sm_id], tx.key, false, id, now);
        break;
      }
      case kL1FillDone: {
        Transaction& tx = transactions[id];
        finish_fill(*l1[tx.request.sm_id], tx.key, false, id, now);
        break;
      }
      case kL2FillTry: {
        Transaction& tx = transactions[id];
        try_fill(*l2[partition(tx.key)], tx.key, true, id, now);
        break;
      }
      case kL2FillDone: {
        Transaction& tx = transactions[id];
        finish_fill(*l2[partition(tx.key)], tx.key, true, id, now);
        break;
      }
      case kL2HitDone: on_l2_hit_done(id, now); break;
      case kRequestComplete: complete(id, now); break;
      case kWritebackReady: on_writeback_ready(id, now); break;
    }
  }

  engine::Engine* engine;
  engine::Component* owner;
  TwoLevelParams params;
  std::vector<std::unique_ptr<CacheNode> > l1;
  std::vector<std::unique_ptr<CacheNode> > l2;
  std::vector<std::unique_ptr<engine::Channel> > dram;
  std::vector<std::uint64_t> allocation_bases;
  std::vector<Transaction> transactions;
  std::vector<std::uint32_t> free_transactions;
  // Atomic serialization is a property of one L2 line. Keeping one queue
  // table per L2 partition prevents unrelated partitions from sharing a host
  // container while preserving FIFO order within each line.
  std::vector<std::unordered_map<LineKey, std::deque<std::uint32_t>, LineKeyHash> >
      atomic_queues;
  std::vector<Writeback> writebacks;
  std::vector<std::uint32_t> free_writebacks;

  engine::Counter l1_hits;
  engine::Counter l1_misses;
  engine::Counter l1_merges;
  engine::Counter l1_mshr_waits;
  engine::Counter l1_fill_queue_waits;
  engine::Counter l1_fill_queue_wait_cycles;
  engine::Counter l1_writeback_queue_waits;
  engine::Counter l1_writeback_queue_wait_cycles;
  engine::Counter l1_evictions;
  engine::Counter l1_invalidations;
  engine::Counter l1_lines_invalidated;
  engine::Counter l2_hits;
  engine::Counter l2_misses;
  engine::Counter l2_merges;
  engine::Counter l2_mshr_waits;
  engine::Counter l2_fill_queue_waits;
  engine::Counter l2_fill_queue_wait_cycles;
  engine::Counter l2_writeback_queue_waits;
  engine::Counter l2_writeback_queue_wait_cycles;
  engine::Counter l2_evictions;
  engine::Counter dram_requests;
  engine::Counter dram_bytes;
  engine::Counter memcpy_htod_sectors;
  engine::Counter memcpy_dtoh_sectors;
  engine::Counter atomic_serialized;
  engine::Counter mshr_retry_waiters_enqueued;
  engine::Counter mshr_retry_waiters_woken;
  engine::Counter mshr_retry_waiters_progressed;
  engine::Counter mshr_retry_waiters_requeued;
  engine::Counter mshr_retry_batches;
  std::uint64_t mshr_retry_max_depth;
};

TwoLevelMemoryState::TwoLevelMemoryState(engine::Engine& engine,
                                         const support::ConfigTree& config,
                                         std::uint32_t modeled_sm_count,
                                         support::Status* status)
    : impl_() {
  TwoLevelParams params;
  *status = load_params(config, &params);
  if (status->is_ok() && modeled_sm_count > params.sm_count) {
    *status = support::Status::error(
        support::diagnostic_id::kParameterDomain,
        "modeled SM count " + std::to_string(modeled_sm_count) +
            " exceeds target.sm_count " + std::to_string(params.sm_count));
  }
  if (status->is_ok() && modeled_sm_count != 0) {
    params.sm_count = modeled_sm_count;
  }
  if (status->is_ok()) {
    impl_.reset(new Impl(engine, this, params));
  }
}

TwoLevelMemoryState::~TwoLevelMemoryState() {}

support::Status TwoLevelMemoryState::create(engine::Engine& engine,
                                            const support::ConfigTree& config,
                                            std::shared_ptr<TwoLevelMemoryState>* out,
                                            std::uint32_t modeled_sm_count) {
  support::Status status;
  std::shared_ptr<TwoLevelMemoryState> state(
      new TwoLevelMemoryState(engine, config, modeled_sm_count, &status));
  if (!status.is_ok()) {
    return status;
  }
  *out = state;
  return support::Status::ok();
}

void TwoLevelMemoryState::issue(engine::Cycle now, std::uint32_t sm_id,
                                const MemoryRequest& request,
                                const LatencyRow& row,
                                engine::Cycle completion_delay,
                                MemoryLineCompletionSink* sink,
                                std::uint32_t cookie) {
  impl_->issue(now, sm_id, request, row, completion_delay, sink, cookie);
}

bool TwoLevelMemoryState::port_would_block(engine::Cycle now, std::uint32_t sm_id) const {
  return sm_id >= impl_->l1.size() || impl_->l1[sm_id]->request_port->would_block(now);
}

engine::Cycle TwoLevelMemoryState::port_ready_cycle(
    engine::Cycle now, std::uint32_t sm_id) const {
  if (sm_id >= impl_->l1.size()) {
    return std::numeric_limits<engine::Cycle>::max();
  }
  return impl_->l1[sm_id]->request_port->next_accept_cycle(now);
}

support::Status TwoLevelMemoryState::configure_allocations(
    const trace::StaticTables& tables) {
  return impl_->configure_allocations(tables);
}

support::Status TwoLevelMemoryState::configure_l1_carveout(
    std::uint32_t carveout_bytes, std::uint32_t* capacity_bytes) {
  return impl_->configure_l1_carveout(carveout_bytes, capacity_bytes);
}

void TwoLevelMemoryState::observe_memcpy(engine::Cycle now, bool to_device,
                                         std::uint32_t allocation_id,
                                         std::uint64_t offset,
                                         std::uint64_t length) {
  impl_->observe_memcpy(now, to_device, allocation_id, offset, length);
}

void TwoLevelMemoryState::invalidate_l1(engine::Cycle now,
                                        std::uint32_t sm_id) {
  static_cast<void>(now);
  impl_->invalidate_l1(sm_id);
}

void TwoLevelMemoryState::emit(engine::StatisticsSink& sink) const {
  const char* component = "memory.two_level";
  sink.emit_counter(component, impl_->l1_hits);
  sink.emit_counter(component, impl_->l1_misses);
  sink.emit_counter(component, impl_->l1_merges);
  sink.emit_counter(component, impl_->l1_mshr_waits);
  sink.emit_counter(component, impl_->l1_fill_queue_waits);
  sink.emit_counter(component, impl_->l1_fill_queue_wait_cycles);
  sink.emit_counter(component, impl_->l1_writeback_queue_waits);
  sink.emit_counter(component, impl_->l1_writeback_queue_wait_cycles);
  sink.emit_counter(component, impl_->l1_evictions);
  sink.emit_counter(component, impl_->l1_invalidations);
  sink.emit_counter(component, impl_->l1_lines_invalidated);
  sink.emit_counter(component, impl_->l2_hits);
  sink.emit_counter(component, impl_->l2_misses);
  sink.emit_counter(component, impl_->l2_merges);
  sink.emit_counter(component, impl_->l2_mshr_waits);
  sink.emit_counter(component, impl_->l2_fill_queue_waits);
  sink.emit_counter(component, impl_->l2_fill_queue_wait_cycles);
  sink.emit_counter(component, impl_->l2_writeback_queue_waits);
  sink.emit_counter(component, impl_->l2_writeback_queue_wait_cycles);
  sink.emit_counter(component, impl_->l2_evictions);
  sink.emit_counter(component, impl_->dram_requests);
  sink.emit_counter(component, impl_->dram_bytes);
  sink.emit_counter(component, impl_->memcpy_htod_sectors);
  sink.emit_counter(component, impl_->memcpy_dtoh_sectors);
  sink.emit_counter(component, impl_->atomic_serialized);
  sink.emit_counter(component, impl_->mshr_retry_waiters_enqueued);
  sink.emit_counter(component, impl_->mshr_retry_waiters_woken);
  sink.emit_counter(component, impl_->mshr_retry_waiters_progressed);
  sink.emit_counter(component, impl_->mshr_retry_waiters_requeued);
  sink.emit_counter(component, impl_->mshr_retry_batches);
  engine::Counter max_depth("mshr-retry-max-depth");
  max_depth.add(impl_->mshr_retry_max_depth);
  sink.emit_counter(component, max_depth);
}

const char* TwoLevelMemoryState::name() const { return "memory.two_level.events"; }

void TwoLevelMemoryState::on_event(engine::Engine& engine, engine::Cycle now,
                                   const engine::EventTag& tag) {
  static_cast<void>(engine);
  impl_->on_event(now, tag);
}

TwoLevelMemory::TwoLevelMemory(std::shared_ptr<TwoLevelMemoryState> state,
                               std::uint32_t sm_id)
    : state_(std::move(state)), sm_id_(sm_id) {}

const char* TwoLevelMemory::name() const { return "memory.two_level"; }

MemoryIssue TwoLevelMemory::issue(engine::Cycle now,
                                  const MemoryRequest& request,
                                  const LatencyRow& row,
                                  engine::Cycle completion_delay,
                                  MemoryLineCompletionSink* sink,
                                  std::uint32_t cookie) {
  state_->issue(now, sm_id_, request, row, completion_delay, sink, cookie);
  return MemoryIssue{true, 0};
}

bool TwoLevelMemory::port_would_block(engine::Cycle now) const {
  return state_->port_would_block(now, sm_id_);
}

engine::Cycle TwoLevelMemory::port_ready_cycle(engine::Cycle now) const {
  return state_->port_ready_cycle(now, sm_id_);
}

void TwoLevelMemory::invalidate_l1(engine::Cycle now) {
  state_->invalidate_l1(now, sm_id_);
}

void TwoLevelMemory::emit(engine::StatisticsSink& sink) const { state_->emit(sink); }

}  // namespace model
}  // namespace nvarchsim
