// The two counters, injected into the traced kernel.
//
// Neither reads the guard predicate. An instruction whose predicate is false
// for every lane still issues, still occupies an issue slot and still appears
// in the container as a dynamic warp-level instruction record, so a count that
// skipped it would not be a count of the same thing. NVBit's own instr_count
// makes the other choice at warp level -- it adds one only when the predicate
// admitted a lane -- and that is why this file exists rather than a flag on
// that tool.
//
// The predicate is nonetheless taken as an argument, because
// nvbit_add_call_arg_guard_pred_val is what makes the injected call
// unpredicated. Without it the call inherits the predicate of the instruction
// it is attached to and the count silently becomes NVBit's.

#include <cstdint>

#include "utils/utils.h"

extern "C" __device__ __noinline__ void nvtrc_count_instruction(int guard_pred,
                                                                std::uint64_t pcounter) {
  (void)guard_pred;

  const int active = __ballot_sync(__activemask(), 1);
  if (get_laneid() != __ffs(active) - 1) {
    return;
  }
  atomicAdd(reinterpret_cast<unsigned long long*>(pcounter), 1ULL);
}

// Attached to the instruction at the lowest program counter of a launched
// kernel, and to nothing else. A warp reaches that instruction exactly once, so
// the count is the number of warps that began executing -- which is what the
// container's warp table holds, since a warp that executes at all enters a
// basic block and therefore appears in it.
extern "C" __device__ __noinline__ void nvtrc_count_warp(int guard_pred, std::uint64_t pcounter) {
  (void)guard_pred;

  const int active = __ballot_sync(__activemask(), 1);
  if (get_laneid() != __ffs(active) - 1) {
    return;
  }
  atomicAdd(reinterpret_cast<unsigned long long*>(pcounter), 1ULL);
}
