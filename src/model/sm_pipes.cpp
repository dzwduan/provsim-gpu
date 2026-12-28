#include "model/sm_pipes.h"

namespace nvarchsim {
namespace model {
namespace {

// spec-01 section 6 owns the opcode identifiers; the second column here is this
// layer's statement about which unit executes each one. Sorted by identifier so
// the lookup is a subscript into a dense range rather than a search.
//
// The double-precision entries are the load-bearing ones: on compute capability
// 8.9 the four sub-cores share one double-precision unit, and a per-sub-core
// counter would give DADD four times its rate with nothing else in the model
// disagreeing.
//
// Apart from the two sm_120 rows, the Uniform and UniformMove rows are opcodes
// the public CUDA Binary Utilities instruction-set reference (section 4.2,
// compute capability 8.x) lists under "Uniform Datapath Instructions". Without
// a row they would take the integer default below.
//
// ULDC and UMOV are UniformMove, not Uniform. On RTX 4090
// (docs/validation/uniform-pipe-l0-geometry-rtx4090-20261019.md, E1, run
// runs/seat-20261019T035722) UIADD3 alone issues every 2.0000 cycles, ULDC and
// UMOV alone every 1.0078, and UIADD3 alternated with either costs 2.0000
// cycles per pair against 3.0078 for a shared issue resource. So neither shares
// UIADD3's seat. Whether ULDC and UMOV share one with each other is unresolved
// (both issue every cycle, so E1 cannot separate the cases), and at an interval
// of 1 the choice does not change timing; this table puts both on one seat.
//
// Every other uniform-datapath opcode stays on Uniform. E1 measured UIADD3's
// interval only; UPOPC, UIMAD, VOTEU, UP2UR and the rest were not measured for
// issue interval or seat, and their placement here is the model's assumption.
struct OpcodePipe {
  std::uint32_t base_opcode;
  ExecPipe pipe;
};

constexpr OpcodePipe kOpcodePipes[] = {
    {4, ExecPipe::Alu},                // B2R
    {9, ExecPipe::Alu},                // BREV
    {15, ExecPipe::Alu},               // CS2R
    {16, ExecPipe::DoublePrecision},   // DADD
    {18, ExecPipe::DoublePrecision},   // DFMA
    {19, ExecPipe::Tensor},            // DMMA
    {20, ExecPipe::DoublePrecision},   // DMUL
    {21, ExecPipe::DoublePrecision},   // DSETP
    {24, ExecPipe::Fma},               // F2F
    {25, ExecPipe::Fma},               // F2FP
    {26, ExecPipe::Fma},               // F2I
    {27, ExecPipe::Fma},               // FADD
    {28, ExecPipe::Fma},               // FCHK
    {29, ExecPipe::Fma},               // FFMA
    {30, ExecPipe::Alu},               // FLO
    {31, ExecPipe::Fma},               // FMNMX
    {32, ExecPipe::Fma},               // FMUL
    {33, ExecPipe::Fma},               // FRND
    {34, ExecPipe::Fma},               // FSEL
    {35, ExecPipe::Fma},               // FSETP
    {36, ExecPipe::Fma},               // HADD2
    {37, ExecPipe::Fma},               // HFMA2
    {38, ExecPipe::Tensor},            // HMMA
    {39, ExecPipe::Fma},               // HMUL2
    {40, ExecPipe::Fma},               // HSET2
    {41, ExecPipe::Fma},               // HSETP2
    {42, ExecPipe::Fma},               // I2F
    {43, ExecPipe::Fma},               // I2FP
    {44, ExecPipe::Alu},               // IABS
    {45, ExecPipe::Alu},               // IADD3
    {46, ExecPipe::Fma},               // IDP
    {47, ExecPipe::Alu},               // IMAD
    {48, ExecPipe::Tensor},            // IMMA
    {49, ExecPipe::Alu},               // IMNMX
    {50, ExecPipe::Alu},               // ISETP
    {59, ExecPipe::Alu},               // LEA
    {60, ExecPipe::Alu},               // LEPC
    {61, ExecPipe::Alu},               // LOP3
    {62, ExecPipe::Alu},               // MATCH
    {64, ExecPipe::Alu},               // MOV
    {65, ExecPipe::SpecialFunction},   // MUFU
    {67, ExecPipe::Alu},               // NOP
    {68, ExecPipe::Alu},               // P2R
    {69, ExecPipe::Alu},               // PLOP3
    {70, ExecPipe::Alu},               // POPC
    {71, ExecPipe::Alu},               // PRMT
    {72, ExecPipe::Tensor},            // QMMA
    {73, ExecPipe::Alu},               // QSPC
    {74, ExecPipe::Alu},               // R2P
    {75, ExecPipe::Uniform},           // R2UR
    {77, ExecPipe::Alu},               // REDUX
    {79, ExecPipe::Alu},               // S2R
    {80, ExecPipe::Uniform},           // S2UR
    {81, ExecPipe::Alu},               // SEL
    {82, ExecPipe::Alu},               // SGXT
    {83, ExecPipe::Alu},               // SHF
    {84, ExecPipe::Alu},               // SHFL
    {89, ExecPipe::Uniform},           // UFLO
    {90, ExecPipe::Uniform},           // UIADD3
    {91, ExecPipe::Uniform},           // UIMAD
    {92, ExecPipe::Uniform},           // UISETP
    {93, ExecPipe::UniformMove},       // ULDC
    {94, ExecPipe::Uniform},           // ULEA
    {95, ExecPipe::Uniform},           // ULOP3
    {96, ExecPipe::UniformMove},       // UMOV
    {97, ExecPipe::Uniform},           // UPLOP3
    {98, ExecPipe::Uniform},           // UPOPC
    {99, ExecPipe::Uniform},           // UPRMT
    {100, ExecPipe::Uniform},          // USEL
    {101, ExecPipe::Uniform},          // USHF
    {102, ExecPipe::Alu},              // VOTE
    {103, ExecPipe::Uniform},          // VOTEU
    {108, ExecPipe::DoublePrecision},  // F2F.F32.F64
    {109, ExecPipe::DoublePrecision},  // F2F.F64.F32
    {110, ExecPipe::Uniform},          // sm_120 LDCU
    {111, ExecPipe::Alu},              // sm_120 IADD; functional bring-up mapping
    {113, ExecPipe::Alu},              // GA10X HMNMX2
    {trace::kBaseOpcodeMovm, ExecPipe::Mio},  // MOVM
    {trace::kBaseOpcodeUp2ur, ExecPipe::Uniform},  // UP2UR
    {trace::kBaseOpcodeFset, ExecPipe::Alu},  // FSET
    {trace::kBaseOpcodeCctlIvall, ExecPipe::Mio},  // CCTL.IVALL
    {trace::kBaseOpcodeUvimnmx, ExecPipe::Uniform},  // sm_120 UVIMNMX
};

constexpr std::size_t kOpcodePipeCount = sizeof(kOpcodePipes) / sizeof(kOpcodePipes[0]);

}  // namespace

const char* exec_pipe_name(ExecPipe pipe) {
  switch (pipe) {
    case ExecPipe::None:
      return "none";
    case ExecPipe::Fma:
      return "fma";
    case ExecPipe::Alu:
      return "alu";
    case ExecPipe::SpecialFunction:
      return "special_function";
    case ExecPipe::DoublePrecision:
      return "double_precision";
    case ExecPipe::Tensor:
      return "tensor";
    case ExecPipe::Branch:
      return "branch";
    case ExecPipe::Uniform:
      return "uniform";
    case ExecPipe::Mio:
      return "mio";
    case ExecPipe::UniformMove:
      return "uniform_move";
  }
  return "none";
}

ExecPipe pipe_of(const trace::StaticInstruction& row) {
  // A memory row occupies the sub-core memory queue and no arithmetic pipe, and
  // a barrier row occupies only its issue slot. Testing the class first is what
  // keeps the table above to the rows where the unit is not implied.
  switch (row.klass) {
    case trace::InstructionClass::Memory:
      return ExecPipe::None;
    case trace::InstructionClass::Barrier:
      return ExecPipe::None;
    case trace::InstructionClass::Branch:
      return ExecPipe::Branch;
    case trace::InstructionClass::SpecialFunction:
      return ExecPipe::SpecialFunction;
    case trace::InstructionClass::FixedLatency:
      break;
  }
  std::size_t low = 0;
  std::size_t high = kOpcodePipeCount;
  while (low < high) {
    const std::size_t mid = low + (high - low) / 2;
    if (kOpcodePipes[mid].base_opcode < row.base_opcode) {
      low = mid + 1;
    } else {
      high = mid;
    }
  }
  if (low < kOpcodePipeCount && kOpcodePipes[low].base_opcode == row.base_opcode) {
    return kOpcodePipes[low].pipe;
  }
  // A fixed-latency opcode the table does not name is integer-side work. It is
  // a default and not a guess about a specific instruction: the alternative is
  // to refuse a container over an opcode the timing model has no opinion about.
  return ExecPipe::Alu;
}

PmuPipeMask pmu_pipe_mask(const trace::StaticInstruction& row) {
  using trace::InstructionClass;
  constexpr PmuPipeMask lsu = pmu_pipe_bit(PmuPipe::Lsu);
  constexpr PmuPipeMask adu = pmu_pipe_bit(PmuPipe::Adu);
  constexpr PmuPipeMask alu = pmu_pipe_bit(PmuPipe::Alu);
  constexpr PmuPipeMask fma = pmu_pipe_bit(PmuPipe::Fma);
  constexpr PmuPipeMask fp64 = pmu_pipe_bit(PmuPipe::Fp64);
  constexpr PmuPipeMask tensor = pmu_pipe_bit(PmuPipe::Tensor);
  constexpr PmuPipeMask cbu = pmu_pipe_bit(PmuPipe::Cbu);
  constexpr PmuPipeMask uniform = pmu_pipe_bit(PmuPipe::Uniform);
  constexpr PmuPipeMask xu = pmu_pipe_bit(PmuPipe::Xu);

  if (row.klass == InstructionClass::Memory) {
    return row.space == trace::MemorySpace::Texture ||
                   row.space == trace::MemorySpace::Surface
               ? 0
               : lsu;
  }
  if (row.klass == InstructionClass::Barrier) {
    // BAR/BAR.DEFERRED are the one barrier family with an observed ADU
    // counter. Other barrier forms have no selected NCU pipe analogue yet.
    return row.base_opcode == 5 || row.base_opcode == 112 ? adu : 0;
  }
  if (row.klass == InstructionClass::Branch) return cbu;
  if (row.klass == InstructionClass::SpecialFunction) return xu;

  // These three exceptions are the only fixed-latency rows whose physical
  // counter placement differs from the logical ExecPipe abstraction used by
  // the scheduler. The IDs are stable trace IDs. The evidence is the ada-01
  // NCU closure record
  // (docs/validation/pmu-counter-alignment-rtx4090-ada-01-20260901.md), whose
  // smsp__inst_executed_pipe_* counts the physical buckets match.
  if (row.base_opcode == 28) return xu;              // FCHK
  if (row.base_opcode == 47) return fma;             // IMAD
  if (row.base_opcode == 79) return lsu | adu;       // S2R

  switch (pipe_of(row)) {
    case ExecPipe::Fma: return fma;
    case ExecPipe::Alu: return alu;
    case ExecPipe::DoublePrecision: return fp64;
    case ExecPipe::Tensor: return tensor;
    case ExecPipe::Branch: return cbu;
    case ExecPipe::Uniform: return uniform;
    // The UniformMove split is an issue-seat statement only. In the closure
    // record the uniform bucket, with ULDC and UMOV in it, differs from NCU
    // by exactly the UIMAD rows.
    case ExecPipe::UniformMove: return uniform;
    case ExecPipe::SpecialFunction: return xu;
    case ExecPipe::Mio: return 0;
    case ExecPipe::None: break;
  }
  return 0;
}

PipeOccupancy::PipeOccupancy() : next_free_(0), generation_(0) {}

bool PipeOccupancy::accepts(engine::Cycle now) const { return now >= next_free_; }

void PipeOccupancy::take(engine::Cycle now, std::uint32_t interval) {
  next_free_ = now + (interval == 0 ? 1 : interval);
  generation_ += 1;
}

}  // namespace model
}  // namespace nvarchsim
