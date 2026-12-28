#ifndef NVARCHSIM_MODEL_TENSOR_PIPE_H
#define NVARCHSIM_MODEL_TENSOR_PIPE_H

#include <cstdint>

#include "engine/engine_seam.h"
#include "engine/statistics.h"
#include "model/tensor_opcode.h"
#include "model/tensor_params.h"
#include "trace/trace_seam.h"

// The tensor pipe, spec-06 sections 4, 6, 7 and 8.
//
// What this object is: the per-SM accounting of the matrix unit. It classifies
// a row, states the cycle the row's result is readable, charges the operand
// groups, and counts the four things about an MMA a run has to be able to see.
//
// What it is not: the issue stage. Which warp issues, whether the pipe is busy
// and what a blocked warp is counted as belong to spec-04's sub-core, and the
// busy counter is model::PipeOccupancy. This layer supplies the interval that
// counter is advanced by; it does not hold the counter, because there is one
// per sub-core and one instance of these parameters per SM.

namespace nvarchsim {
namespace model {

// spec-06 section 10.
//
// Two of these exist to make a claim falsifiable rather than assumed. The
// barrier counters are the reason: across 165,432 traced instances no MMA arms
// a read barrier and 96% of them set write_barrier to 7, and the model
// completes every MMA at its chain latency regardless. Asserting that the
// pattern holds would make the model refuse a trace that disagrees; counting it
// makes a run that meets one say so, while the timing stays a function of the
// pipe and not of a bit in the encoding.
class TensorStats {
 public:
  TensorStats();

  void emit(const char* component, engine::StatisticsSink& sink) const;

  engine::Counter mma_issued;

  // A row of the matrix unit that the measured taxonomy has no interval for,
  // or one the configured target does not implement. It is counted rather than
  // given a default interval, because a default would be a throughput claim
  // about an instruction nobody timed.
  engine::Counter mma_unsupported;

  // An MMA issued with fewer than 32 lanes active. The model charges it as a
  // full-width instruction: the tensor unit's operand groups are warp-wide and
  // a predicated-off lane frees no cycle. Counted so that a kernel doing it is
  // visible rather than silently modelled as if it were not.
  engine::Counter mma_partial_active_mask;

  // Rows whose encoding arms a dependence counter. Neither changes when the
  // result is ready in this model.
  engine::Counter mma_write_barrier_armed;
  engine::Counter mma_read_barrier_armed;

  // Registers the file must deliver for the MMAs that issued, and what the same
  // rows would have cost with the reuse flags ignored. Both are emitted because
  // the difference is the whole of what the reuse flags do, and on the sm_89
  // FP8 loop they are set on 77.6% of the QMMA rows.
  engine::Counter register_reads;
  engine::Counter register_reads_without_reuse;

};

// What one MMA costs the register file.
//
// Every source group is charged at its full width: an m16n8k16 FP32-accumulate
// HMMA reads 4 + 2 + 4 registers, not three operands. The destination is a
// write and is not charged here; in the measured kernels it names the same
// registers as the C source.
struct TensorOperandCharge {
  std::uint32_t groups;                   // source groups read, three for every MMA
  std::uint32_t registers;                // what the file delivers, given the reuse flags
  std::uint32_t registers_without_reuse;  // the same row with the flags ignored
};

// `previous` is the MMA this warp issued before this one, or null. A group that
// row flagged for reuse, at the same operand position and naming the same
// register, is delivered from the reuse path and is not read again.
//
// It is the previous MMA and not the previous instruction because that is what
// the evidence supports. In probe/seq80.txt six consecutive HMMA.16816.F32 rows
// carry the flag on an A operand that does not change while B advances, and
// address arithmetic and LDSM rows are scheduled between them; a compiler does
// not set six flags that the next instruction would discard. What the tensor
// unit's operand path holds between two MMAs is not what spec-04 section 7's
// register file cache holds between two scalar rows, and that cache -- one
// 1024-bit entry per bank and position -- cannot hold a four-register group at
// all. This function states the count the flags imply for the matrix unit; the
// scalar file's own hit rule stays that file's.
TensorOperandCharge tensor_operand_charge(const trace::StaticInstruction& row,
                                          const trace::StaticInstruction* previous);

class TensorPipe {
 public:
  explicit TensorPipe(const TensorPipeParams& params);

  const TensorPipeParams& params() const;

  // Identify a row. Mma is the only outcome that sets *out, and it is the only
  // outcome for which this pipe has an interval. An instruction of the matrix
  // unit outside the taxonomy, or one the target does not implement, is counted
  // and reported as Unsupported.
  TensorDecodeResult classify(const trace::StaticInstruction& row, TensorOpcode* out);

  engine::Cycle interval(TensorOpcode opcode) const;

  // Record one MMA issued at `issue` and return the cycle its destination is
  // readable.
  //
  // The completion is issue + chain_latency and nothing else releases it. The
  // encoding's write barrier is counted and not consulted: a scoreboard release
  // is what an instruction of unpredictable duration needs, an MMA's duration
  // is a function of its shape and the part, and a model that waited for the
  // barrier would report the compiler's assumption about the latency instead of
  // the pipe's.
  engine::Cycle admit(engine::Cycle issue, TensorOpcode opcode,
                      const trace::StaticInstruction& row, std::uint32_t active_mask,
                      const trace::StaticInstruction* previous);

  const TensorStats& stats() const;
  TensorStats& stats();

 private:
  const TensorPipeParams* params_;
  TensorStats stats_;
};

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_TENSOR_PIPE_H
