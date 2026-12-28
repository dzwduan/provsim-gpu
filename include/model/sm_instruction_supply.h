#ifndef NVARCHSIM_MODEL_SM_INSTRUCTION_SUPPLY_H
#define NVARCHSIM_MODEL_SM_INSTRUCTION_SUPPLY_H

#include <array>
#include <cstdint>
#include <vector>

#include "engine/engine_seam.h"
#include "model/memory_constant.h"
#include "model/sm_parameters.h"
#include "model/sm_stats.h"
#include "trace/trace_seam.h"

// Instruction supply, spec-04 section 3: a private L0 instruction cache with a
// stream-buffer prefetcher per sub-core, behind an arbiter to an L1 instruction
// cache shared by the four.
//
// Modelling it is not a refinement. The paper's sensitivity study puts the
// whole prefetcher at 32 points of MAPE, which is more than the entire gap
// between that model and Accel-Sim, and puts a perfect instruction cache worse
// than a stream buffer of eight. Assuming fetch is free is a wrong
// approximation rather than an optimistic one.

namespace nvarchsim {
namespace model {

// Where a function's instructions sit in the address space the caches index.
// The trace carries a byte offset within a function and a function identifier,
// and a cache line is a range of addresses, so the two need a layout. Functions
// are laid out consecutively and line-aligned: it makes sequential prefetch
// correct inside a function, which is what the stream buffer models, and it
// keeps two functions off one line, which is what makes a call a miss.
class FunctionLayout {
 public:
  FunctionLayout();

  void build(const trace::StaticTables& tables, std::uint32_t instruction_bytes,
             std::uint32_t line_bytes);

  std::uint64_t line_of(const trace::StaticInstruction& row, std::uint32_t line_bytes) const;

 private:
  std::vector<std::uint64_t> base_;
};

// One set-associative level, least-recently-used within a set. Instructions are
// never written, so there is no dirty state and no write-back.
//
// A way carries the cycle its line arrives as well as its tag. A line is
// allocated when it is requested and not when it comes back, so the tags hold
// lines that are still on their way, and a second requester for one of those
// has to be told when it arrives rather than the hit latency. Two warps in one
// sub-core run the same code, so that requester is the common case and not a
// corner: without the arrival the second warp fetches in one cycle a line the
// first is still waiting two hundred for.
class InstructionCacheLevel {
 public:
  InstructionCacheLevel(std::uint32_t sets, std::uint32_t ways);

  // Touches the recency order on a hit and writes the line's arrival cycle,
  // which is in the past for a line that has already come back.
  bool lookup(std::uint64_t line, engine::Cycle* ready);
  void insert(std::uint64_t line, engine::Cycle ready);

 private:
  std::uint32_t sets_;
  std::uint32_t ways_;
  std::vector<std::uint64_t> tags_;   // set-major; kEmpty marks a free way
  std::vector<std::uint32_t> age_;    // 0 is most recent within its set
  std::vector<engine::Cycle> ready_;  // the cycle the way's line arrives
};

// The L1 instruction cache, one per SM, reached through an arbiter that accepts
// one request per cycle from any sub-core. A second requester for a line
// already in flight is given that line's arrival cycle rather than a second
// miss: without the merge, four sub-cores running one kernel would each pay the
// full miss for the same line. The merge is the arrival the level carries, so
// there is no separate table of outstanding requests to bound or to prune.
class SharedInstructionCache {
 public:
  SharedInstructionCache(const SmParameters& parameters, SmStats* stats);

  engine::Cycle request(engine::Cycle now, std::uint64_t line);

 private:
  InstructionCacheLevel cache_;
  std::uint32_t hit_latency_;
  std::uint32_t miss_latency_;
  engine::Cycle port_free_;
  SmStats* stats_;
};

// The per-sub-core L0 and its stream buffer. The buffer prefetches the lines
// that follow the one that missed, which is what makes it effective on GPU code
// at all: warps in a sub-core usually run the same region and the control flow
// is simple.
class InstructionSupply {
 public:
  InstructionSupply(const SmParameters& parameters, SharedInstructionCache* shared,
                    SmStats* stats);

  // The cycle at which the line is available to decode.
  engine::Cycle request(engine::Cycle now, std::uint64_t line);

 private:
  struct StreamEntry {
    std::uint64_t line;
    engine::Cycle arrival;
  };

  void restart_stream(engine::Cycle now, std::uint64_t line);

  InstructionCacheLevel l0_;
  std::uint32_t hit_latency_;
  std::uint32_t stream_hit_latency_;
  std::uint32_t stream_entries_;
  std::vector<StreamEntry> stream_;  // ascending lines, oldest first
  SharedInstructionCache* shared_;
  SmStats* stats_;
};

// The Issue-stage constant tag look-up of spec-04 section 4. A fixed-latency
// instruction with a constant-address-space source has its tag looked up during
// Issue, and on a miss the warp does not issue.
//
// The two L0 constant caches themselves are spec-05 section 7's code, and the
// separation between them is what a fixed-latency use of an address warmed only
// through LDC pays 79 cycles for. What this layer owns is the look-up and what
// a miss does to the warp, so it takes the answer through this interface.
// The sub-core is part of the question because the L0 caches are per sub-core:
// four sub-cores referencing one address miss four times, and a look-up that
// did not say which sub-core asked would report one miss and three hits.
class ConstantTagLookup {
 public:
  virtual ~ConstantTagLookup() {}
  virtual bool fixed_latency_tag_hit(engine::Cycle now, std::uint32_t sub_core, std::uint8_t bank,
                                     std::uint64_t offset) = 0;
};

// The look-up over spec-05 section 7's caches, and the absence of a cache while
// none is bound.
//
// The caches are that spec's structures and this is the call across, per the
// split their two plans state: whichever spec defines a structure owns its
// files and the other side calls into it. The SM reaches them through
// SingleClientEnvironment::constant_caches() rather than through SmEnvironment,
// which declares no constant-cache port; building a second set here would hold
// a different working set and would report hits the hardware does not have.
//
// Unbound, every look-up hits. That is not a model of a perfect cache but the
// absence of one, and the statistic counting blocked issues stays at zero under
// it so a report cannot mistake the two.
//
// A miss is not served in the cycle it is taken. ConstantCacheGroup inserts the
// line as it reports the miss, so a second look-up in the next cycle would hit
// and the paper's 79 cycles would become one; the penalty that reference
// returns is held here as the cycle the line arrives, and the look-up says miss
// until then. That is what spec-04 section 4's four-cycle abandon window is
// measured against.
class ConstantCacheTags : public ConstantTagLookup {
 public:
  ConstantCacheTags();

  // Null unbinds. The pointer is to the caches of the SM this look-up serves.
  void bind(ConstantCacheGroup* caches);
  bool bound() const;

  bool fixed_latency_tag_hit(engine::Cycle now, std::uint32_t sub_core, std::uint8_t bank,
                             std::uint64_t offset) override;

 private:
  // One fill per sub-core. A second miss in the same sub-core while one is
  // outstanding replaces it: the sub-core issues one instruction per cycle, so
  // the warp that took the first miss is the one being retried, and any other
  // address reaching this stage means the scheduler already abandoned it.
  struct Fill {
    bool valid;
    std::uint32_t bank;
    std::uint64_t line;
    engine::Cycle ready;
  };

  ConstantCacheGroup* caches_;
  std::array<Fill, kSubCoreCount> fills_;
};

// True when this row's issue must consult the L0 FL constant cache: a
// fixed-latency row with a constant-bank source operand.
bool reads_fixed_latency_constant(const trace::StaticInstruction& row);

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_SM_INSTRUCTION_SUPPLY_H
