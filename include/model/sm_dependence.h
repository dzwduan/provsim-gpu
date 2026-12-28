#ifndef NVARCHSIM_MODEL_SM_DEPENDENCE_H
#define NVARCHSIM_MODEL_SM_DEPENDENCE_H

#include <cstdint>
#include <memory>

#include "support/config_tree.h"
#include "trace/trace_seam.h"

// Control-bit dependence resolution, spec-04 section 5. The 41 bits of per-warp
// architectural state and the four entry points that mutate them.
//
// No implementation here reads a raw instruction word. That is structural
// rather than a rule: trace::StaticInstruction has no such member, and the two
// operands of DEPBAR.LE SBx, N arrive as the typed fields depbar_barrier and
// depbar_threshold precisely so that a resolver never has to recover N from an
// encoding.

namespace nvarchsim {
namespace model {

// spec-01 s.3.3 gives a barrier field 0..5 for a counter, 7 for none, and marks
// 6 invalid. Every use below tests "names a counter" rather than "is not 7", so
// a 6 that reached this layer indexes nothing.
inline constexpr std::uint8_t kDependenceCounterCount = 6;
inline constexpr std::uint8_t kDependenceCounterMax = 63;
inline constexpr std::uint8_t kStallCounterMax = 15;

inline bool names_counter(std::uint8_t barrier) { return barrier < kDependenceCounterCount; }

// 41 bits per warp: six 6-bit counters, a 4-bit stall counter, one yield bit.
// spec-04 section 5. Owned by the warp slot, mutated only through the resolver.
struct DependenceState {
  std::uint8_t counter[kDependenceCounterCount];
  // Derived from counter[], not architectural state. Eligibility consults it
  // for the common wait-mask test instead of searching all six counters.
  std::uint8_t nonzero_mask;
  std::uint8_t stall;          // 0..15
  std::uint8_t yield_encoded;  // bit 109 as stored: 1 means do not yield
};

void reset_dependence_state(DependenceState* state);

class DependenceResolver {
 public:
  virtual ~DependenceResolver() {}

  // The whole issue condition this mechanism owns. For a row whose
  // depbar_barrier names no counter this is "every counter named by wait_mask
  // is zero"; for a DEPBAR row it is additionally
  //     counter[row.depbar_barrier] <= row.depbar_threshold
  virtual bool can_issue(const DependenceState&, const trace::StaticInstruction&) const = 0;
  virtual void on_control(DependenceState*, const trace::StaticInstruction&) = 0;
  virtual void on_sources_read(DependenceState*, std::uint8_t read_barrier) = 0;
  virtual void on_write_back(DependenceState*, std::uint8_t write_barrier) = 0;
};

// The stall value the issue stage applies, which is the encoded value except in
// the two combinations spec-04 section 5 records as never produced by this
// compiler. Using the encoded value directly would apply a fifteen-cycle stall
// where the paper measured two, so the two rules live here and are reported
// when they fire rather than being rejected at the container.
std::uint8_t effective_stall(const trace::StaticInstruction& row);

// True when the row's yield bit asks the scheduler to pass over this warp next
// cycle. Bit 109 is stored inverted -- set means the paper's Yield = 0 -- and
// this is the only place the polarity is applied.
inline bool row_yields(const trace::StaticInstruction& row) { return row.yield_encoded == 0; }

// spec-01 section 6's identifier for YIELD. The instruction is not the control
// bit: bit 109 asks the scheduler to pass over the warp next cycle and this
// opcode is an instruction the compiler issues to do the same thing explicitly,
// usually at a point where it knows the warp will wait. Both are counted, and
// they are counted separately, because a run in which the two are confused
// reports a yield rate that is neither.
inline constexpr std::uint32_t kOpcodeYield = 105;

inline bool row_is_yield_instruction(const trace::StaticInstruction& row) {
  return row.klass == trace::InstructionClass::Branch && row.base_opcode == kOpcodeYield;
}

class DependenceResolverFactory {
 public:
  virtual ~DependenceResolverFactory() {}
  virtual std::unique_ptr<DependenceResolver> create(const support::ConfigTree& config) = 0;
};

// Selected by configuration, never by build flag. The oracle is spec-00
// section 6's replacement implementation: it satisfies the same interface with
// can_issue always true, which is what makes the mechanism's contribution
// measurable rather than assumed.
inline constexpr const char* kDependenceKindKey = "sm.dependence.kind";
inline constexpr const char* kDependenceControlBits = "control_bits";
inline constexpr const char* kDependenceOracle = "oracle";

// Concrete rather than obtained from a function returning a static, so the
// object that registers them holds them as members and the model keeps no
// mutable state at namespace scope.
class ControlBitResolverFactory : public DependenceResolverFactory {
 public:
  std::unique_ptr<DependenceResolver> create(const support::ConfigTree& config) override;
};

class OracleResolverFactory : public DependenceResolverFactory {
 public:
  std::unique_ptr<DependenceResolver> create(const support::ConfigTree& config) override;
};

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_SM_DEPENDENCE_H
