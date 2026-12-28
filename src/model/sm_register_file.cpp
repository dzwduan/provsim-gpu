#include "model/sm_register_file.h"

#include <algorithm>

#include "model/sm_pipes.h"

namespace nvarchsim {
namespace model {
namespace {

// spec-04 section 7 gives the cache three sub-entries, one per regular source
// operand position, and spec-01 section 3.3 gives the reuse mask three
// meaningful bits. Bit i is operand position i, which is what the measurement
// establishes: over 5,893,376 sm_89 instructions the popcount of the field
// equals the number of operands cuobjdump annotates .reuse on the same row.
constexpr std::uint8_t kMaxCachedPositions = 3;

}  // namespace

std::size_t collect_operand_reads(const trace::StaticInstruction& row, OperandRead* out,
                                  std::size_t capacity) {
  // Decided once, for the whole row: whether the reads belong to the scalar
  // operand collector's cache at all. A matrix-unit row's do not.
  const bool tensor_row = pipe_of(row) == ExecPipe::Tensor;
  std::size_t count = 0;
  std::uint8_t position = 0;
  for (std::uint8_t i = 0; i < row.src_count && i < 6; ++i) {
    if (row.src[i].kind != trace::OperandKind::Reg) {
      continue;
    }
    if (count >= capacity) {
      break;
    }
    OperandRead read;
    read.reg = row.src[i].index;
    read.width_regs = row.src[i].width_regs == 0 ? 1 : row.src[i].width_regs;
    read.position = position;
    read.reuse = position < kMaxCachedPositions &&
                 (row.reuse_mask & static_cast<std::uint8_t>(1u << position)) != 0;
    read.bypasses_cache = tensor_row;
    out[count] = read;
    count += 1;
    position += 1;
  }
  return count;
}

BankedRegisterFile::BankedRegisterFile()
    : banks_(1),
      ports_per_bank_(1),
      read_window_cycles_(1),
      sub_entries_(kMaxCachedPositions),
      port_free_(),
      cache_(),
      yield_epoch_(0) {}

void BankedRegisterFile::configure(const SmParameters& parameters) {
  banks_ = parameters.rf_banks == 0 ? 1 : parameters.rf_banks;
  ports_per_bank_ = parameters.rf_read_ports_per_bank == 0 ? 1 : parameters.rf_read_ports_per_bank;
  read_window_cycles_ = parameters.allocate_lookahead_cycles;
  sub_entries_ = parameters.rfc_sub_entries;
  port_free_.assign(static_cast<std::size_t>(banks_) * ports_per_bank_, 0);
  CacheEntry empty;
  empty.valid = false;
  empty.warp = 0;
  empty.reg = 0;
  empty.epoch = 0;
  cache_.assign(static_cast<std::size_t>(banks_) * sub_entries_, empty);
}

BankedRegisterFile::CacheEntry* BankedRegisterFile::entry(std::uint32_t bank,
                                                          std::uint8_t position) {
  if (position >= sub_entries_) {
    return nullptr;
  }
  return &cache_[static_cast<std::size_t>(bank) * sub_entries_ + position];
}

const BankedRegisterFile::CacheEntry* BankedRegisterFile::entry(std::uint32_t bank,
                                                                std::uint8_t position) const {
  if (position >= sub_entries_) {
    return nullptr;
  }
  return &cache_[static_cast<std::size_t>(bank) * sub_entries_ + position];
}

bool BankedRegisterFile::hits(std::uint32_t bank, std::uint8_t position, std::uint32_t warp,
                              std::uint16_t reg) const {
  const CacheEntry* at = entry(bank, position);
  return at != nullptr && at->valid && at->warp == warp && at->reg == reg;
}

void BankedRegisterFile::port_reads(std::uint32_t warp, const OperandRead* reads,
                                    std::size_t count,
                                    std::vector<std::uint32_t>* per_bank) const {
  per_bank->assign(banks_, 0);
  std::vector<std::uint16_t> needed;
  for (std::size_t i = 0; i < count; ++i) {
    for (std::uint8_t k = 0; k < reads[i].width_regs; ++k) {
      const std::uint16_t reg = static_cast<std::uint16_t>(reads[i].reg + k);
      const std::uint32_t bank = reg % banks_;
      const bool cacheable = reads[i].width_regs == 1 && !reads[i].bypasses_cache;
      if (cacheable && hits(bank, reads[i].position, warp, reg)) {
        continue;
      }
      if (std::find(needed.begin(), needed.end(), reg) != needed.end()) {
        continue;
      }
      needed.push_back(reg);
      (*per_bank)[bank] += 1;
    }
  }
}

engine::Cycle BankedRegisterFile::schedule_reads(
    engine::Cycle at, const std::vector<std::uint32_t>& per_bank,
    std::vector<engine::Cycle>* port_free) const {
  engine::Cycle completed = at;
  for (std::uint32_t bank = 0; bank < banks_; ++bank) {
    const std::size_t first = static_cast<std::size_t>(bank) * ports_per_bank_;
    for (std::uint32_t read = 0; read < per_bank[bank]; ++read) {
      std::size_t selected = first;
      for (std::uint32_t port = 1; port < ports_per_bank_; ++port) {
        const std::size_t candidate = first + port;
        if ((*port_free)[candidate] < (*port_free)[selected]) {
          selected = candidate;
        }
      }
      const engine::Cycle cycle = std::max(at, (*port_free)[selected]);
      (*port_free)[selected] = cycle + 1;
      completed = std::max(completed, cycle + 1);
    }
  }
  return completed;
}

bool BankedRegisterFile::can_reserve(engine::Cycle at, std::uint32_t warp,
                                     const OperandRead* reads, std::size_t count) const {
  std::vector<std::uint32_t> per_bank;
  port_reads(warp, reads, count, &per_bank);
  std::uint32_t own_cycles = 0;
  for (std::uint32_t bank = 0; bank < banks_; ++bank) {
    const std::uint32_t cycles = (per_bank[bank] + ports_per_bank_ - 1) / ports_per_bank_;
    own_cycles = std::max(own_cycles, cycles);
  }
  std::vector<engine::Cycle> trial = port_free_;
  const engine::Cycle window = std::max(read_window_cycles_, own_cycles);
  return schedule_reads(at, per_bank, &trial) <= at + window;
}

std::uint32_t BankedRegisterFile::reserve(engine::Cycle at, std::uint32_t warp,
                                          const OperandRead* reads, std::size_t count,
                                          SmStats* stats) {
  std::vector<std::uint32_t> per_bank;
  port_reads(warp, reads, count, &per_bank);
  schedule_reads(at, per_bank, &port_free_);

  std::uint32_t busiest = 0;
  for (std::uint32_t bank = 0; bank < banks_; ++bank) {
    if (per_bank[bank] == 0) {
      continue;
    }
    stats->add(SmStats::kRegisterFilePortReads, per_bank[bank]);
    const std::uint32_t cycles = (per_bank[bank] + ports_per_bank_ - 1) / ports_per_bank_;
    if (cycles > busiest) {
      busiest = cycles;
    }
  }

  for (std::size_t i = 0; i < count; ++i) {
    if (reads[i].bypasses_cache) {
      // A matrix-unit operand group neither hits, fills nor invalidates. The
      // invalidation is skipped as well as the fill: a structure that never
      // holds a value for this read has no reason to drop the one it holds for
      // another, and dropping it would make the tensor pipe change the scalar
      // hit rate of the rows around it.
      continue;
    }
    for (std::uint8_t k = 0; k < reads[i].width_regs; ++k) {
      const std::uint16_t reg = static_cast<std::uint16_t>(reads[i].reg + k);
      const std::uint32_t bank = reg % banks_;
      CacheEntry* slot = entry(bank, reads[i].position);
      if (slot == nullptr) {
        continue;
      }
      const bool cacheable = reads[i].width_regs == 1;
      if (cacheable) {
        if (slot->valid && slot->warp == warp && slot->reg == reg) {
          stats->count(SmStats::kRegisterFileCacheHits);
          if (slot->epoch != yield_epoch_) {
            // Measured compiler streams do not request reuse across this
            // boundary. Keep the observation visible if a synthetic or future
            // stream does.
            stats->count(SmStats::kRegisterFileCacheHitsAcrossYield);
          }
        } else {
          stats->count(SmStats::kRegisterFileCacheMisses);
        }
      }
      // A cached value becomes unavailable once a read request arrives at the
      // same bank and operand position, whether or not that request hit. This
      // is what makes the structure a bypass of the immediately preceding read
      // rather than a small cache, and it is the rule an implementation that
      // treats it as a cache gets wrong.
      if (slot->valid) {
        stats->count(SmStats::kRegisterFileCacheInvalidations);
      }
      slot->valid = false;
      if (cacheable && reads[i].reuse) {
        slot->valid = true;
        slot->warp = warp;
        slot->reg = reg;
        slot->epoch = yield_epoch_;
      }
    }
  }

  const std::uint32_t bubbles = busiest > 1 ? busiest - 1 : 0;
  if (bubbles > 0) {
    stats->add(SmStats::kRegisterFileBankConflictBubbles, bubbles);
  }
  return bubbles;
}

void BankedRegisterFile::note_yield() { yield_epoch_ += 1; }

void ZeroCostRegisterFile::configure(const SmParameters&) {}

bool ZeroCostRegisterFile::can_reserve(engine::Cycle, std::uint32_t, const OperandRead*,
                                       std::size_t) const {
  return true;
}

std::uint32_t ZeroCostRegisterFile::reserve(engine::Cycle, std::uint32_t, const OperandRead*,
                                            std::size_t, SmStats*) {
  return 0;
}

void ZeroCostRegisterFile::note_yield() {}

std::unique_ptr<RegisterFile> BankedRegisterFileFactory::create(const support::ConfigTree&) {
  return std::unique_ptr<RegisterFile>(new BankedRegisterFile());
}

std::unique_ptr<RegisterFile> ZeroCostRegisterFileFactory::create(const support::ConfigTree&) {
  return std::unique_ptr<RegisterFile>(new ZeroCostRegisterFile());
}

}  // namespace model
}  // namespace nvarchsim
