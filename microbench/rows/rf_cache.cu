// Row: the register file cache, spec-04 section 7.
//
// In front of the file's two banks sit three sub-entries per bank, one per
// regular source operand position, holding the value the previous read of that
// bank and that position returned. A row whose compiler set a reuse flag at a
// position takes its operand from there and spends no port cycle on it. The
// structure is not a cache the hardware manages: it holds exactly the previous
// read, the compiler decides when that read is worth keeping, and a read to the
// same bank and position displaces it whether or not it hit.
//
//     FFMA R8,  R6, R8,  R5      R6 and R5 are read from the file
//     FFMA R10, R6, R10, R5      .reuse on both: only R10 reaches the file
//     FFMA R12, R6, R12, R5      .reuse again
//
// Both points below read three registers per instruction and differ in one
// thing: whether the register at a given operand position is the same as the
// one the previous instruction read there.
//
//     repeated   one multiplier and one addend for all eight chains, so every
//                instruction presents the same two registers at positions 0
//                and 2 as the instruction before it, and ptxas sets .reuse on
//                both. One operand per instruction reaches the file.
//     rotated    a multiplier and an addend per chain, so no two adjacent
//                instructions present the same register anywhere and no reuse
//                flag can be set. Three operands per instruction reach the
//                file, and the busiest of the two banks is what spaces them.
//
// The difference between the two numbers is the whole of what the cache is
// worth on this instruction stream, and it is why the paper's sensitivity study
// puts the structure at 8 points of MAPE overall and 49 on Cutlass: a kernel
// whose static instructions carry the flag on 37.91% of rows is a kernel where
// most operand reads never reach a port.
//
// The expectation on the Ampere host is the pipe's own interval for both
// points, so the row there checks the instrument and cannot see the mechanism:
// the FMA pipe accepts one instruction every two cycles on that part, which is
// what three reads over two ports already cost. On the correlation target the
// pipe accepts one every cycle and what remains between the two points is the
// file. The repeated point there is also the fixed-latency throughput row's FFMA
// point in a different source file, and it must reproduce its number.
//
// Eight independent chains, so no instruction waits for a result; the sweep is
// over operand adjacency and over nothing else.

#include "../harness.cuh"
#include "../row.h"

#define RF_CACHE_ITER 256
#define RF_CACHE_CHAINS 8
#define RF_CACHE_ROUNDS 16

// The multipliers run below the host's word and the addends above it by at least
// one chain count, so the two ranges are disjoint and the repeated point holds
// two distinct registers rather than one register at two operand positions.

#define RF_CACHE_ROW(NAME, MULTIPLIER, ADDEND)                                             \
  extern "C" __global__ void NAME(RegionOutput out) {                                      \
    const unsigned raw0 = out.input[0];                                                    \
    const unsigned raw1 = out.input[1];                                                    \
    float acc[RF_CACHE_CHAINS];                                                            \
    float mul[RF_CACHE_CHAINS];                                                            \
    float add[RF_CACHE_CHAINS];                                                            \
    _Pragma("unroll") for (unsigned i = 0; i < RF_CACHE_CHAINS; ++i) {                      \
      acc[i] = __uint_as_float(raw1);                                                      \
      mul[i] = __uint_as_float(raw0 - i);                                                  \
      add[i] = __uint_as_float(raw0 + i + RF_CACHE_CHAINS);                                \
    }                                                                                      \
    NVARCHSIM_REGION_BEGIN(out);                                                           \
    _Pragma("unroll 1") for (int pass = 0; pass < RF_CACHE_ITER; ++pass) {                  \
      _Pragma("unroll") for (int r = 0; r < RF_CACHE_ROUNDS; ++r) {                         \
        _Pragma("unroll") for (int i = 0; i < RF_CACHE_CHAINS; ++i) {                       \
          asm volatile("fma.rn.f32 %0, %0, %1, %2;"                                        \
                       : "+f"(acc[i])                                                      \
                       : "f"(MULTIPLIER), "f"(ADDEND));                                    \
        }                                                                                  \
      }                                                                                    \
    }                                                                                      \
    NVARCHSIM_REGION_END(out,                                                              \
                         static_cast<unsigned long long>(RF_CACHE_ITER) *                  \
                             static_cast<unsigned long long>(RF_CACHE_ROUNDS) *            \
                             static_cast<unsigned long long>(RF_CACHE_CHAINS),             \
                         static_cast<unsigned long long>(RF_CACHE_ITER));                  \
    float folded = acc[0];                                                                 \
    _Pragma("unroll") for (int i = 1; i < RF_CACHE_CHAINS; ++i) {                           \
      folded += acc[i];                                                                    \
    }                                                                                      \
    out.sink[blockIdx.x * blockDim.x + threadIdx.x] = folded;                               \
  }                                                                                         \
  static cudaError_t NAME##_launch(const BenchLaunch& launch, const RegionOutput& out) {    \
    return nvarchsim_launch(NAME, launch, out);                                             \
  }

RF_CACHE_ROW(rf_cache_repeated, mul[0], add[0])
RF_CACHE_ROW(rf_cache_rotated, mul[i], add[i])

static const BenchPointCode kPoints[] = {
    {"rf_cache_repeated", rf_cache_repeated_launch},
    {"rf_cache_rotated", rf_cache_rotated_launch},
};

const BenchPointCode* rf_cache_points(unsigned* count) {
  *count = sizeof(kPoints) / sizeof(kPoints[0]);
  return kPoints;
}
