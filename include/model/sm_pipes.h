#ifndef NVARCHSIM_MODEL_SM_PIPES_H
#define NVARCHSIM_MODEL_SM_PIPES_H

#include <cstdint>

#include "engine/engine_seam.h"
#include "trace/trace_seam.h"

// Execution pipes, their initiation intervals and the fixed-latency table's
// shape. spec-04 section 8.
//
// The interval is the number of cycles between one instruction entering a pipe
// and the next being accepted. For the arithmetic pipes it follows from the
// unit's width -- one cycle full-warp-wide, two at half a warp -- and for the
// tensor pipe it is neither small nor a width consequence: spec-06 section 5
// supplies it per opcode and target, and this file holds only the counter that
// tests it.

namespace nvarchsim {
namespace model {

// Which unit a row occupies. Memory-class rows occupy none of these: they leave
// through the sub-core memory queue, whose own throughput is the throttle.
enum class ExecPipe : std::uint8_t {
  None = 0,
  Fma,               // FP32 and the half-precision packed forms
  Alu,               // integer, logic, movement, predicate
  SpecialFunction,   // MUFU
  DoublePrecision,   // shared by the four sub-cores on compute capability 8.9
  Tensor,            // spec-06 owns the interval; this layer owns the counter
  Branch,            // BRA, BSSY, BSYNC, YIELD and the rest of the class
  Uniform,           // the uniform datapath; UIADD3's measured seat
  Mio,               // MOVM and CCTL.IVALL; an assumed separate seat
  UniformMove,       // ULDC and UMOV; measured off UIADD3's seat on Ada
};

inline constexpr std::uint8_t kExecPipeCount = 10;

const char* exec_pipe_name(ExecPipe pipe);

// The unit that executes an opcode. This is the model's own classification of
// spec-01 section 6's opcode table onto units, not a second copy of that table:
// it maps identifiers the trace layer assigns and defines no new ones. The
// assignment is provisional in the same sense the latency table is -- it is
// what a microbenchmark on the target would confirm or move -- and a row whose
// opcode is not named below takes the class default.
ExecPipe pipe_of(const trace::StaticInstruction& row);

// Physical pipe labels used by the Ada PMU. This taxonomy is observational:
// it is checked against the NCU smsp__inst_executed_pipe_* counters and is
// never consulted by the issue path. A row may name more than one bit when
// those counters attribute it to a shared dispatch/address path (for example
// S2R).
enum class PmuPipe : std::uint8_t {
  Lsu = 0,
  Adu,
  Alu,
  Fma,
  Fp64,
  Tensor,
  Cbu,
  Uniform,
  Xu,
  Count,
};

using PmuPipeMask = std::uint16_t;

constexpr PmuPipeMask pmu_pipe_bit(PmuPipe pipe) {
  return static_cast<PmuPipeMask>(1u << static_cast<std::uint8_t>(pipe));
}

// Returns the physical-PMU mask for an already decoded static row. The
// fallback is deliberately conservative: an unlisted fixed-latency row uses
// the logical pipe mapping, while memory, branch and special-function classes
// use their class-level physical bucket. No value here drives timing.
PmuPipeMask pmu_pipe_mask(const trace::StaticInstruction& row);

// True when the double-precision unit executes this row, which is the one pipe
// whose busy counter is per SM rather than per sub-core.
inline bool is_shared_pipe(ExecPipe pipe) { return pipe == ExecPipe::DoublePrecision; }

// One pipe instance's occupancy. The whole state is the cycle at which it next
// accepts, which is what makes the eligibility test of section 4 a comparison
// and not a search.
class PipeOccupancy {
 public:
  PipeOccupancy();

  bool accepts(engine::Cycle now) const;
  void take(engine::Cycle now, std::uint32_t interval);
  engine::Cycle next_free_cycle() const { return next_free_; }
  std::uint64_t generation() const { return generation_; }

 private:
  engine::Cycle next_free_;
  std::uint64_t generation_;
};

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_SM_PIPES_H
