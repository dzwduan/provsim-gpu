#ifndef NVARCHSIM_MODEL_TENSOR_OPCODE_H
#define NVARCHSIM_MODEL_TENSOR_OPCODE_H

#include <cstdint>
#include <string>

#include "trace/trace_seam.h"

// The tensor instruction taxonomy, spec-06 sections 2 and 4.
//
// The set below is closed and measured. It is the union of the MMA forms the
// sm_80 and sm_89 cuBLAS images emit, which is what evidence-mma-measured.md
// timed, plus the TF32 shape the microbenchmark issues from PTX. An opcode
// string outside it decodes to Unsupported and names itself, because the
// failure this taxonomy exists to prevent is a new shape taking some other
// shape's interval: the shapes differ by a factor of eight in throughput and a
// wrong assignment is invisible in every output except a timing residual.
//
// Sparse MMA, BMMA, wgmma, tensor memory and the FP64 tensor form are not here.
// None is measured, so none has an interval this project can state.

namespace nvarchsim {
namespace model {

// The compute capability the device model is of. It selects a measured rate
// table and it selects which MMA forms exist at all; it never selects a
// decoder, because the encodings this project decodes are common to both.
enum class TensorTarget : std::uint8_t {
  Sm80 = 0,
  Sm89,
  Sm120,
};

inline constexpr std::uint8_t kTensorTargetCount = 3;

const char* tensor_target_name(TensorTarget target);

// The input class of the A and B operands. BF16 and FP16 share one enumerator
// because the measurement does not separate them: on both parts every BF16 row
// times within 0.03 cycles of its FP16 counterpart at the same shape and
// accumulate, and there is one hardware rate behind both.
enum class TensorDatatype : std::uint8_t {
  Fp16Bf16 = 0,
  Tf32,
  Fp8,
  Int8,
};

inline constexpr std::uint8_t kTensorDatatypeCount = 4;

// The accumulate class of the C operand and the destination. It is a separate
// axis and not a property of the input class because it is the axis Ada halves:
// on compute capability 8.9 every FP32-accumulate row runs at half the rate of
// its FP16-accumulate counterpart at the same shape, and on 8.0 the two are
// equal. A model that carried one rate per input class would be wrong by a
// factor of two on one part or the other.
enum class TensorAccumulate : std::uint8_t {
  Fp32 = 0,
  Fp16,
  Int32,
};

inline constexpr std::uint8_t kTensorAccumulateCount = 3;

// The nine measured identities. The name is shape, input class and accumulate,
// which is exactly what the rate rule of spec-06 section 5 consumes.
enum class TensorOpcode : std::uint8_t {
  HmmaM16N8K16Fp32 = 0,  // HMMA.16816.F32, and its .BF16 form
  HmmaM16N8K16Fp16,      // HMMA.16816.F16
  HmmaM16N8K8Fp32,       // HMMA.1688.F32, and its .BF16 form
  HmmaM16N8K8Fp16,       // HMMA.1688.F16
  HmmaM16N8K8Tf32,       // TF32 in, FP32 accumulate
  ImmaM8N8K16Int32,      // IMMA.8816.S8
  ImmaM16N8K32Int32,     // IMMA.16832.S8
  QmmaM16N8K32Fp32,      // QMMA.16832.F32, E4M3 or E5M2 in
  QmmaM16N8K32Fp16,      // QMMA.16832.F16
};

inline constexpr std::uint8_t kTensorOpcodeCount = 9;

// True when the part's instruction set contains this form. This is an ISA fact
// and not a measurement: compute capability 8.0 has no FP8 matrix instruction,
// so QMMA has no rate on it and no configuration can supply one. Everything
// else in the taxonomy exists on both, which is what lets an sm_80 image run on
// an sm_89 device at the sm_89 rates.
bool tensor_target_implements(TensorTarget target, TensorOpcode opcode);

// The per-opcode facts that are architectural rather than configured. The
// shape and the operand widths follow from the instruction's definition, so
// they are stated here; the rate that turns them into cycles is measured per
// part and is configured.
//
// a_regs, b_regs and c_regs are warp-wide register counts, which is what the
// register file is charged and what the latency table is keyed by. The
// destination aliases the C source and is not counted twice.
struct TensorOpInfo {
  TensorOpcode opcode;
  const char* name;
  std::uint32_t m;
  std::uint32_t n;
  std::uint32_t k;
  TensorDatatype inputs;
  TensorAccumulate accumulate;
  std::uint8_t a_regs;
  std::uint8_t b_regs;
  std::uint8_t c_regs;
};

const TensorOpInfo& tensor_op_info(TensorOpcode opcode);

// 2 * M * N * K, the multiply-accumulate operation count one warp-wide
// instruction performs. The rate rule divides four times this by the part's
// measured rate.
std::uint32_t tensor_operations(TensorOpcode opcode);

// a_regs + b_regs. The fixed latency of spec-06 section 7 is a function of this
// count and of nothing else: 2 registers measure 14 cycles, 3 measure 17 and 6
// measure 24, on both parts.
std::uint32_t tensor_source_regs(TensorOpcode opcode);

const char* tensor_datatype_name(TensorDatatype datatype);
const char* tensor_accumulate_name(TensorAccumulate accumulate);
const char* tensor_opcode_name(TensorOpcode opcode);

// What an opcode string or a static row turned out to be. The three failing
// outcomes are distinct because they call for different responses: NotTensor is
// an instruction that belongs to another pipe and is not this layer's business,
// while Unsupported is a tensor-unit instruction this taxonomy has no interval
// for, which must be named and must never take some other row's number.
enum class TensorDecodeResult : std::uint8_t {
  Mma = 0,       // a matrix multiply-accumulate the pipe models; opcode is set
  FragmentLoad,  // LDSM: a shared-memory load on spec-05's path, not a tensor operation
  NotTensor,     // the string or row names no tensor-unit instruction
  Unsupported,   // a tensor-unit instruction outside the measured taxonomy
};

const char* tensor_decode_result_name(TensorDecodeResult result);

struct TensorDecode {
  TensorDecode() : result(TensorDecodeResult::NotTensor),
                   opcode(TensorOpcode::HmmaM16N8K16Fp32),
                   transposed(false) {}

  TensorDecodeResult result;
  TensorOpcode opcode;  // meaningful when result is Mma
  bool transposed;      // meaningful when result is FragmentLoad: the MT variant
};

// Decode a full SASS opcode string with its dot-modifiers, as a disassembly
// scan reports it: "HMMA.16816.F32.BF16", "IMMA.8816.S8.S8.SAT",
// "QMMA.16832.F32.E5M2.E4M3", "LDSM.16.MT88.4".
//
// This is the offline path. It is how the shipped taxonomy is checked against a
// scan of a real image, and it is not what the model runs on. Tensor entries in
// the stable trace opcode table use their short family ID, so the run-time path
// is classify_tensor_row below.
TensorDecode decode_tensor_opcode(const std::string& text);

// Identify the MMA a static row performs.
//
// The tensor entries currently carry their short family ID, so the shape and
// the accumulate class are recovered from operand group widths: the A, B and C
// sources of an MMA are 4, 2 and 4 registers at m16n8k16 with FP32 accumulate
// and 2, 1 and 2 at m16n8k8 with FP16, and the four combinations are distinct
// within a family.
//
// One pair is not distinguishable this way: TF32 m16n8k8 presents the same
// family and the same three widths as FP16 m16n8k16, and this function reports
// the latter. The two agree in interval and in fixed latency on both measured
// parts, so nothing downstream differs. A part on which they diverge needs
// timing-distinct stable opcode IDs, as the table already provides for MUFU.
TensorDecodeResult classify_tensor_row(const trace::StaticInstruction& row, TensorOpcode* out);

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_TENSOR_OPCODE_H
