// Row: LDSM is a shared-memory access and not a tensor-unit operation,
// spec-05 section 6.
//
// src/model/tensor_opcode.cpp decodes LDSM.<element bits>.<M88|MT88>.<fragments>
// and classifies it FragmentLoad, whose stated meaning is that the tensor layer
// says nothing about its timing because the timing is spec-05's. That is a claim
// with a number in it. If LDSM is priced on the shared path then it costs what
// the shared bank array charges for the bytes it moves, and nothing else: a
// fragment is 8 rows of 8 halves, one row is 16 bytes, and the x1, x2 and x4
// forms move 128, 256 and 512 bytes for one warp.
//
// The rate is the one microbench/rows/shared_bank_conflict already read on both
// parts. That row put 1, 8, 16 and 32 phases through the same array and measured
// 4.299, 16.330, 32.330 and 64.330 cycles on a800, which is two cycles per
// 128-byte phase once the count exceeds the sub-core's own four-cycle issue
// period. Applying that rate to the three LDSM forms:
//
//     point   fragments   bytes   phases   max(4, 2 * phases)
//     x1          1        128       1        4
//     x2          2        256       2        4
//     x4          4        512       4        8
//
// so the row's expectation is not a new constant. It is the bank array's own
// rate, quoted from a different instrument, and the x4 point is the one that can
// disagree: an LDSM served by a path of its own rather than by the bank array
// would not step at 512 bytes.
//
// It stepped by 3.984 on both hosts -- 6.508, 6.748 and 10.732 on 4090d, 6.374,
// 6.748 and 10.732 on a800 -- which is the rate. What the row also found is a
// constant about 2.4 cycles above the array's own price at every point, which is
// not the loop and not the array: an LDSM costs the issuing warp about two
// cycles more than a shared load moving the same bytes. The manifest reports it
// and the expectation stays at what the array predicts.
//
// The three points read the same shared bytes and differ only in how many rows
// the participating lanes name. x1 takes its 8 rows from lanes 0 through 7, x2
// its 16 from lanes 0 through 15 and x4 its 32 from all of them; the addresses
// the other lanes carry are inside the same block, so no point reaches memory
// another point does not.
//
// The loop needs nothing to hold the accesses inside it, and that is worth
// recording because the other memory rows of this set do. The destinations of
// these eight LDSMs are dead at the back edge -- they are summed after the loop
// and every pass overwrites them -- which is exactly the condition under which
// microbench/rows/coalescing found ptxas sinking all 32 of its global loads past
// the back edge. The region listing here shows all eight LDSMs between the
// increment and the branch that closes the loop, at both architectures. The
// difference is the .sync in ldmatrix.sync: it is a warp-collective instruction,
// and ptxas does not move one across a branch the way it moves a plain load.
//
// A bar.warp.sync was in the first version of this row as a pin. It was removed
// after the listing showed it was not needed and that ptxas had compiled it into
// a branch over a stub that returns, which cost the loop two instructions a pass
// and pinned nothing. What remains is the loop's own three, which is the residue
// every point carries.

#include "../harness.cuh"
#include "../row.h"

#define LDSM_ITER 256
#define LDSM_GROUPS 8
#define LDSM_ROW_WORDS 4                 // 16 bytes, one row of 8 halves
#define LDSM_GROUP_ROWS 32               // what an x4 reads: 512 bytes
#define LDSM_WORDS (LDSM_GROUPS * LDSM_GROUP_ROWS * LDSM_ROW_WORDS)  // 4 KB

extern __shared__ unsigned ldsm_shared[];

#define LDSM_X1(DST, ADDR)                                              \
  asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];"   \
               : "=r"((DST)[0])                                         \
               : "r"(ADDR))

#define LDSM_X2(DST, ADDR)                                                  \
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"   \
               : "=r"((DST)[0]), "=r"((DST)[1])                             \
               : "r"(ADDR))

#define LDSM_X4(DST, ADDR)                                                          \
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"   \
               : "=r"((DST)[0]), "=r"((DST)[1]), "=r"((DST)[2]), "=r"((DST)[3])     \
               : "r"(ADDR))

#define LDSM_ROW(NAME, OP, PARTICIPATING_ROWS)                                          \
  extern "C" __global__ void NAME(RegionOutput out) {                                   \
    for (unsigned i = threadIdx.x; i < LDSM_WORDS; i += blockDim.x) {                    \
      ldsm_shared[i] = i + out.input[0];                                                 \
    }                                                                                    \
    __syncthreads();                                                                     \
    unsigned address[LDSM_GROUPS];                                                       \
    _Pragma("unroll") for (int g = 0; g < LDSM_GROUPS; ++g) {                             \
      const unsigned row = (threadIdx.x & 31u) & ((PARTICIPATING_ROWS)-1u);               \
      const unsigned word =                                                              \
          (static_cast<unsigned>(g) * LDSM_GROUP_ROWS + row) * LDSM_ROW_WORDS;            \
      address[g] = static_cast<unsigned>(__cvta_generic_to_shared(&ldsm_shared[word]));   \
    }                                                                                    \
    unsigned value[LDSM_GROUPS][4];                                                       \
    _Pragma("unroll") for (int g = 0; g < LDSM_GROUPS; ++g) {                              \
      _Pragma("unroll") for (int k = 0; k < 4; ++k) { value[g][k] = 0u; }                  \
    }                                                                                      \
    NVARCHSIM_REGION_BEGIN(out);                                                           \
    _Pragma("unroll 1") for (int pass = 0; pass < LDSM_ITER; ++pass) {                      \
      _Pragma("unroll") for (int g = 0; g < LDSM_GROUPS; ++g) { OP(value[g], address[g]); } \
    }                                                                                       \
    NVARCHSIM_REGION_END(out,                                                               \
                         static_cast<unsigned long long>(LDSM_ITER) *                       \
                             static_cast<unsigned long long>(LDSM_GROUPS),                  \
                         static_cast<unsigned long long>(LDSM_ITER));                       \
    unsigned total = 0u;                                                                    \
    _Pragma("unroll") for (int g = 0; g < LDSM_GROUPS; ++g) {                                \
      _Pragma("unroll") for (int k = 0; k < 4; ++k) { total += value[g][k]; }                \
    }                                                                                        \
    out.sink[blockIdx.x * blockDim.x + threadIdx.x] = static_cast<float>(total);              \
  }                                                                                           \
  static cudaError_t NAME##_launch(const BenchLaunch& launch, const RegionOutput& out) {      \
    return nvarchsim_launch(NAME, launch, out);                                               \
  }

LDSM_ROW(ldsm_x1, LDSM_X1, 8u)
LDSM_ROW(ldsm_x2, LDSM_X2, 16u)
LDSM_ROW(ldsm_x4, LDSM_X4, 32u)

static const BenchPointCode kPoints[] = {
    {"ldsm_x1", ldsm_x1_launch},
    {"ldsm_x2", ldsm_x2_launch},
    {"ldsm_x4", ldsm_x4_launch},
};

const BenchPointCode* ldsm_points(unsigned* count) {
  *count = sizeof(kPoints) / sizeof(kPoints[0]);
  return kPoints;
}
