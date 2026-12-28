#ifndef NVARCHSIM_MODEL_SM_REGISTER_FILE_H
#define NVARCHSIM_MODEL_SM_REGISTER_FILE_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "engine/engine_seam.h"
#include "model/sm_parameters.h"
#include "model/sm_stats.h"
#include "support/config_tree.h"
#include "trace/trace_seam.h"

// The register file and the register file cache, spec-04 section 7.
//
// Per sub-core: two banks, one read port each, 1024 bits wide, and no operand
// collector. The absence of the collector is a direct claim in the paper about
// modern NVIDIA parts and is the structure most likely to be carried over from
// Accel-Sim; carrying it over is not the conservative choice.
//
// The port count is worth 45% on a compute-bound kernel and the cache is worth
// 8 points of MAPE overall and 49 on Cutlass, whose static instructions carry a
// reuse flag on 37.91% of instructions against MaxFlops' 1.32%. A model without
// the cache is not uniformly slightly wrong; it is nearly right on one kernel
// and wrong by a factor on another.

namespace nvarchsim {
namespace model {

// One regular-register source operand of a row, as the file sees it.
struct OperandRead {
  std::uint16_t reg;        // first register of the group
  std::uint8_t width_regs;  // 1, 2 or 4 consecutive registers
  std::uint8_t position;    // regular source operand position, 0..2
  bool reuse;               // the compiler's reuse flag for this position

  // True when this read must neither consult nor fill the cache below. It is
  // set for the operand groups of a matrix-unit row, and it is what keeps one
  // saving from being counted twice once the tensor pipe and this file are in
  // one SM. The reuse a compiler flags on an MMA is the tensor unit's own
  // operand path, spec-06 section 6, and TensorStats::register_reads against
  // register_reads_without_reuse is the pair that reports it. The ports are
  // still charged the full group width, which is spec-06 section 11's own row:
  // an MMA reads 4 + 2 + 4 registers and not three operands.
  bool bypasses_cache;
};

inline constexpr std::size_t kMaxOperandReads = 6;

// The regular-register sources of a row, in operand order. Uniform, predicate,
// immediate and constant sources are not in this file and take no port.
std::size_t collect_operand_reads(const trace::StaticInstruction& row, OperandRead* out,
                                  std::size_t capacity);

class RegisterFile {
 public:
  virtual ~RegisterFile() {}

  // The geometry arrives after construction because the registry's factory
  // interface takes a configuration and returns the product, with no way to
  // report a missing key; the sub-core has already loaded and validated the
  // parameters, so it hands them over rather than having each implementation
  // re-read and re-reject the same four values.
  virtual void configure(const SmParameters& parameters) = 0;

  // Whether Allocate can place every read in this row's fixed operand-read
  // window. Reads from adjacent rows may occupy different bank slots in the
  // same window; fixed latency does not require their first reads to coincide.
  virtual bool can_reserve(engine::Cycle at, std::uint32_t warp, const OperandRead* reads,
                           std::size_t count) const = 0;

  // Reserves the row's reads in the fixed window beginning at `at` and updates
  // the cache. can_reserve must have accepted the same row at the same cycle.
  // Returns the row-local bank-conflict bubbles; the read latency stays fixed.
  virtual std::uint32_t reserve(engine::Cycle at, std::uint32_t warp, const OperandRead* reads,
                                std::size_t count, SmStats* stats) = 0;

  // Issue passed over the warp. Nothing is invalidated here -- the invalidation
  // rule is driven by reads and not by yields -- but the validation counter for
  // a later hit needs to know where the boundary was.
  virtual void note_yield() = 0;
};

// Two banks, one read port each by default, with the compiler-managed cache in
// front. The bank of a register is its index modulo the bank count, and a
// multi-register operand group is expanded into its registers rather than
// charged as one: consecutive registers land in alternating banks, which is
// what makes a 64-bit read cost one cycle on each of two ports instead of two
// cycles on one.
class BankedRegisterFile : public RegisterFile {
 public:
  BankedRegisterFile();

  void configure(const SmParameters& parameters) override;
  bool can_reserve(engine::Cycle at, std::uint32_t warp, const OperandRead* reads,
                   std::size_t count) const override;
  std::uint32_t reserve(engine::Cycle at, std::uint32_t warp, const OperandRead* reads,
                        std::size_t count, SmStats* stats) override;
  void note_yield() override;

 private:
  // One 1024-bit value: exactly one warp-wide register, which is why a
  // multi-register operand group is never cached.
  struct CacheEntry {
    bool valid;
    std::uint32_t warp;
    std::uint16_t reg;
    std::uint64_t epoch;  // the yield epoch at which it was filled
  };

  CacheEntry* entry(std::uint32_t bank, std::uint8_t position);
  const CacheEntry* entry(std::uint32_t bank, std::uint8_t position) const;
  bool hits(std::uint32_t bank, std::uint8_t position, std::uint32_t warp, std::uint16_t reg) const;

  // Physical reads each bank owes for this row, cache hits and duplicate
  // references to the same register already removed.
  void port_reads(std::uint32_t warp, const OperandRead* reads, std::size_t count,
                  std::vector<std::uint32_t>* per_bank) const;
  engine::Cycle schedule_reads(engine::Cycle at, const std::vector<std::uint32_t>& per_bank,
                               std::vector<engine::Cycle>* port_free) const;

  std::uint32_t banks_;
  std::uint32_t ports_per_bank_;
  std::uint32_t read_window_cycles_;
  std::uint32_t sub_entries_;
  std::vector<engine::Cycle> port_free_;  // bank-major, ports_per_bank_ per bank
  std::vector<CacheEntry> cache_;  // bank-major, sub_entries_ per bank
  std::uint64_t yield_epoch_;
};

// No banks, no ports, no cache: the "ideal" column of the port study. It is not
// a faster model of the same thing, it is the measurement of what the banking
// costs, and its cache counters stay at zero so a report cannot read it as a
// cache that always hits.
class ZeroCostRegisterFile : public RegisterFile {
 public:
  void configure(const SmParameters& parameters) override;
  bool can_reserve(engine::Cycle at, std::uint32_t warp, const OperandRead* reads,
                   std::size_t count) const override;
  std::uint32_t reserve(engine::Cycle at, std::uint32_t warp, const OperandRead* reads,
                        std::size_t count, SmStats* stats) override;
  void note_yield() override;
};

class RegisterFileFactory {
 public:
  virtual ~RegisterFileFactory() {}
  virtual std::unique_ptr<RegisterFile> create(const support::ConfigTree& config) = 0;
};

inline constexpr const char* kRegisterFileBanked = "banked";
inline constexpr const char* kRegisterFileZeroCost = "zero_cost";

class BankedRegisterFileFactory : public RegisterFileFactory {
 public:
  std::unique_ptr<RegisterFile> create(const support::ConfigTree& config) override;
};

class ZeroCostRegisterFileFactory : public RegisterFileFactory {
 public:
  std::unique_ptr<RegisterFile> create(const support::ConfigTree& config) override;
};

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_SM_REGISTER_FILE_H
