#include "model/tensor_pipe.h"

namespace nvarchsim {
namespace model {
namespace {

constexpr std::uint8_t kNoBarrier = 7;
constexpr std::uint32_t kFullWarpMask = 0xFFFFFFFFu;

// The three source positions of an MMA, in the order the encoding lists them:
// A, B, then the accumulator C. reuse_mask has one bit per position, which is
// the same three positions spec-04 section 7's register file cache is indexed
// by.
constexpr std::uint8_t kSourceGroups = 3;

bool same_group(const trace::Operand& current, const trace::Operand& previous) {
  return current.kind == trace::OperandKind::Reg && previous.kind == trace::OperandKind::Reg &&
         current.index == previous.index && current.width_regs == previous.width_regs;
}

}  // namespace

TensorStats::TensorStats()
    : mma_issued("mma-issued"),
      mma_unsupported("mma-unsupported"),
      mma_partial_active_mask("mma-partial-active-mask"),
      mma_write_barrier_armed("mma-write-barrier-armed"),
      mma_read_barrier_armed("mma-read-barrier-armed"),
      register_reads("operand-register-reads"),
      register_reads_without_reuse("operand-register-reads-without-reuse") {}

void TensorStats::emit(const char* component, engine::StatisticsSink& sink) const {
  sink.emit_counter(component, mma_issued);
  sink.emit_counter(component, mma_unsupported);
  sink.emit_counter(component, mma_partial_active_mask);
  sink.emit_counter(component, mma_write_barrier_armed);
  sink.emit_counter(component, mma_read_barrier_armed);
  sink.emit_counter(component, register_reads);
  sink.emit_counter(component, register_reads_without_reuse);
}

TensorOperandCharge tensor_operand_charge(const trace::StaticInstruction& row,
                                          const trace::StaticInstruction* previous) {
  TensorOperandCharge charge;
  charge.groups = 0;
  charge.registers = 0;
  charge.registers_without_reuse = 0;

  const std::uint8_t groups = row.src_count < kSourceGroups ? row.src_count : kSourceGroups;
  for (std::uint8_t position = 0; position < groups; ++position) {
    const trace::Operand& operand = row.src[position];
    if (operand.kind != trace::OperandKind::Reg) {
      continue;
    }
    const std::uint32_t width = operand.width_regs;
    ++charge.groups;
    charge.registers_without_reuse += width;

    bool kept = false;
    if (previous != nullptr && position < previous->src_count) {
      const bool flagged = ((previous->reuse_mask >> position) & 1u) != 0u;
      kept = flagged && same_group(operand, previous->src[position]);
    }
    if (!kept) {
      charge.registers += width;
    }
  }
  return charge;
}

TensorPipe::TensorPipe(const TensorPipeParams& params) : params_(&params), stats_() {}

const TensorPipeParams& TensorPipe::params() const { return *params_; }

TensorDecodeResult TensorPipe::classify(const trace::StaticInstruction& row, TensorOpcode* out) {
  TensorOpcode opcode = TensorOpcode::HmmaM16N8K16Fp32;
  const TensorDecodeResult result = classify_tensor_row(row, &opcode);
  if (result != TensorDecodeResult::Mma) {
    if (result == TensorDecodeResult::Unsupported) {
      stats_.mma_unsupported.add(1);
    }
    return result;
  }
  if (!params_->implements(opcode)) {
    // The taxonomy knows the instruction and this part does not have it. That
    // is a trace from another part, not a shape to approximate.
    stats_.mma_unsupported.add(1);
    return TensorDecodeResult::Unsupported;
  }
  if (out != nullptr) {
    *out = opcode;
  }
  return TensorDecodeResult::Mma;
}

engine::Cycle TensorPipe::interval(TensorOpcode opcode) const { return params_->interval(opcode); }

engine::Cycle TensorPipe::admit(engine::Cycle issue, TensorOpcode opcode,
                                const trace::StaticInstruction& row, std::uint32_t active_mask,
                                const trace::StaticInstruction* previous) {
  stats_.mma_issued.add(1);
  if (active_mask != kFullWarpMask) {
    stats_.mma_partial_active_mask.add(1);
  }
  if (row.write_barrier != kNoBarrier) {
    stats_.mma_write_barrier_armed.add(1);
  }
  if (row.read_barrier != kNoBarrier) {
    stats_.mma_read_barrier_armed.add(1);
  }

  const TensorOperandCharge charge = tensor_operand_charge(row, previous);
  stats_.register_reads.add(charge.registers);
  stats_.register_reads_without_reuse.add(charge.registers_without_reuse);

  return issue + params_->chain_latency(opcode);
}

const TensorStats& TensorPipe::stats() const { return stats_; }

TensorStats& TensorPipe::stats() { return stats_; }

}  // namespace model
}  // namespace nvarchsim
