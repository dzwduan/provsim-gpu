// Row: a matrix instruction and a non-matrix instruction in one sub-core,
// spec-06 section 6.
//
// A warp issues at most one instruction per cycle, and an MMA occupies the
// tensor pipe for its whole initiation interval. What this row asks is what the
// cycles inside that interval are worth to the warp: whether an FFMA issued
// while the tensor pipe is busy is free, because the two pipes proceed at once
// and only the issue slot is shared, or whether it delays the next MMA, because
// the sub-core may not have both accepting.
//
//     MMA  |=========== interval ===========|
//     FFMA  ff ff ff ff                          free: the MMA rate is unchanged
//
//     MMA  |=========== interval ===========|
//     FFMA                                   ff ff ff ff   excluded: the pair
//                                                          costs the sum
//
// The sweep is how many FFMA one MMA carries, and each point is expected at the
// issue account of the first picture over the loop body ptxas emitted: a warp
// issues one instruction per cycle in program order, an MMA waits for the tensor
// pipe to accept and an FFMA for the FMA pipe, and under co-issue those two
// waits are independent while under exclusion each instruction blocks both
// pipes. Both accounts are run over the region listing this row stores, so the
// order the compiler chose is part of the prediction rather than an assumption
// about it. The manifest holds the numbers.
//
// The order matters and cannot be dictated. ptxas hoists independent FFMA above
// the MMA they were written next to, so the sm_89 four-FFMA point is not the
// clean equality the rule alone would give -- a burst of FFMA that no MMA covers
// costs its own issue slots. What survives that is the separation between the
// two accounts, which is 20 to 30 percent at every point that carries FFMA at
// all, because the exclusion account is the sum of the two pipes' occupancies
// and does not depend on the order.
//
// The shape is HMMA.1688.F16, whose interval is 4 on sm_80 and 8 on sm_89. It is
// chosen because both of those are small enough that the FFMA burst passes them
// within a region that stays readable, and because the point with no FFMA is the
// same shape evidence-mma-measured.md put at 4.06 and 8.02 at one warp, so that
// point is a cross-check of this construction against another instrument rather
// than a new claim.
//
// Eight accumulators, so no MMA waits for another, and eight FFMA chains sharing
// one multiplier and one addend, so the FFMA stream runs at its pipe's interval
// and not at whatever the register file would charge a stream with no reuse. The
// two structures this row must not be measuring are dependence and operand
// delivery, and that is how each is removed.

#include "../harness.cuh"
#include "../row.h"

#define CO_ISSUE_ITER 1024
#define CO_ISSUE_ACCUMULATORS 8
// Written twice, as the literal in the pragma and as this constant in the pass
// count, because a pragma operand is not macro-expanded. Sixty-four MMA between
// two taken branches. The taken branch costs a few cycles that the issue account
// does not model: the rows measured against another instrument put it between 0
// and 9 cycles a pass, which is under 0.15 cycles per MMA here and is the whole
// of the expected excess over the account. Two was tried and gives the same
// schedule at four times that excess; going the other way costs region listing,
// because the eight-FFMA point already stores 64 MMA and 512 FFMA per pass and
// every one of them is written into the record.
#define CO_ISSUE_UNROLL 8

#define CO_ISSUE_ROW(NAME, FFMA_PER_MMA)                                                    \
  extern "C" __global__ void NAME(RegionOutput out) {                                       \
    const unsigned a0 = out.input[2];                                                       \
    const unsigned a1 = out.input[3];                                                       \
    const unsigned b0 = out.input[6];                                                       \
    const unsigned raw0 = out.input[0];                                                     \
    const unsigned raw1 = out.input[1];                                                     \
    unsigned d[CO_ISSUE_ACCUMULATORS][2];                                                   \
    float acc[CO_ISSUE_ACCUMULATORS];                                                       \
    _Pragma("unroll") for (unsigned i = 0; i < CO_ISSUE_ACCUMULATORS; ++i) {                 \
      d[i][0] = raw1;                                                                       \
      d[i][1] = raw1;                                                                       \
      acc[i] = __uint_as_float(raw0 + i);                                                   \
    }                                                                                       \
    NVARCHSIM_REGION_BEGIN(out);                                                            \
    _Pragma("unroll 8") for (int pass = 0; pass < CO_ISSUE_ITER; ++pass) {                   \
      _Pragma("unroll") for (int i = 0; i < CO_ISSUE_ACCUMULATORS; ++i) {                    \
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "                    \
                     "{%0,%1}, {%2,%3}, {%4}, {%0,%1};"                                     \
                     : "+r"(d[i][0]), "+r"(d[i][1])                                         \
                     : "r"(a0), "r"(a1), "r"(b0));                                          \
        _Pragma("unroll") for (int f = 0; f < (FFMA_PER_MMA); ++f) {                         \
          asm volatile("fma.rn.f32 %0, %0, %1, %2;"                                         \
                       : "+f"(acc[(i + f) & (CO_ISSUE_ACCUMULATORS - 1)])                   \
                       : "f"(__uint_as_float(raw0)), "f"(__uint_as_float(raw1)));           \
        }                                                                                   \
      }                                                                                     \
    }                                                                                       \
    NVARCHSIM_REGION_END(out,                                                               \
                         static_cast<unsigned long long>(CO_ISSUE_ITER) *                   \
                             static_cast<unsigned long long>(CO_ISSUE_ACCUMULATORS),        \
                         static_cast<unsigned long long>(CO_ISSUE_ITER) /                   \
                             static_cast<unsigned long long>(CO_ISSUE_UNROLL));             \
    float total = 0.f;                                                                      \
    _Pragma("unroll") for (int i = 0; i < CO_ISSUE_ACCUMULATORS; ++i) {                      \
      total += acc[i] + static_cast<float>(d[i][0] + d[i][1]);                               \
    }                                                                                        \
    out.sink[blockIdx.x * blockDim.x + threadIdx.x] = total;                                 \
  }                                                                                          \
  static cudaError_t NAME##_launch(const BenchLaunch& launch, const RegionOutput& out) {     \
    return nvarchsim_launch(NAME, launch, out);                                              \
  }

CO_ISSUE_ROW(co_issue_ffma00, 0)
CO_ISSUE_ROW(co_issue_ffma04, 4)
CO_ISSUE_ROW(co_issue_ffma08, 8)

static const BenchPointCode kPoints[] = {
    {"co_issue_ffma00", co_issue_ffma00_launch},
    {"co_issue_ffma04", co_issue_ffma04_launch},
    {"co_issue_ffma08", co_issue_ffma08_launch},
};

const BenchPointCode* co_issue_points(unsigned* count) {
  *count = sizeof(kPoints) / sizeof(kPoints[0]);
  return kPoints;
}
