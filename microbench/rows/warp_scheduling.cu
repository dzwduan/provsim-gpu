// Row: the warp scheduler, spec-04 section 4.
//
// A sub-core issues at most one instruction per cycle, from one of the warps
// whose eligibility conditions all hold. What a single warp gets out of that is
// therefore not a property of the warp: it is the pipe's acceptance rate divided
// among however many warps are competing for it.
//
//     1 warp per sub-core    the warp waits for its own result and issues one
//                            instruction every latency cycles
//     W warps per sub-core   the sub-core accepts one every occupancy cycles and
//                            the eligible warps share those slots, so each of
//                            them issues one every W * occupancy cycles once
//                            that product passes the latency
//
// Occupancy is how long one instruction of this chain holds the sub-core: the
// FMA pipe's acceptance interval, or the busiest register file bank of its
// source operands where that is larger. spec-04 section 7 gives the file two
// banks of one read port and puts a register in the bank of its index modulo
// two, so an FFMA reading three distinct registers always has two of them in
// one bank - with two banks and three operands no allocation avoids it - and
// only the reuse structure removes a read, which a dependent chain cannot use
// because its accumulator changes every instruction. The body here is 62 rows
// of FFMA R7, R5, R7, R6, two odd registers and one even, so occupancy is 2 on
// both parts:
//
//     warps per sub-core   sm_80 (4.14, 2.08, 2)   sm_89 (4.14, 1.11, 2)
//     1                    max(4, 2)  = 4          max(4, 2)  = 4
//     2                    max(4, 4)  = 4          max(4, 4)  = 4
//     4                    max(4, 8)  = 8          max(4, 8)  = 8
//     8                    max(4, 16) = 16         max(4, 16) = 16
//
// The three numbers in each column head are the FMA latency, the FMA interval
// and the bank cost. On sm_80 the interval and the bank cost are both 2 and the
// row cannot say which one spaces the stream; on sm_89 the interval is 1.110
// and the bank cost is the only remaining term that can hold a warp's rate at
// 2, which is what makes the last two points there a statement about the file
// rather than about the interval.
//
// Every warp runs the same dependent FFMA chain, so a warp on its own is spaced
// by the FMA pipe's latency of 4, which the fixed-latency latency row measures
// on both parts. Adding warps to the sub-core does not shorten that; it fills
// the cycles the single warp was leaving empty, and past latency / occupancy
// warps the sub-core is saturated and every further warp lengthens what each
// one gets.
//
// The sweep is the CTA's thread count and nothing else: 128 threads is four
// warps, which the hardware distributes one to each sub-core, and every
// doubling from there doubles the warps each sub-core holds. The kernel is the
// same in all four points, so a difference between them is the scheduler and
// not the code.
//
// This is also what the value being a median over warps is for. Every warp of
// the launch reports its own cycles per instruction, and under a policy that
// shares the issue slots the whole population sits at W * occupancy; a policy
// that ran one warp to completion before starting another would leave the
// median far above it while one slot read 4. spec-04 section 11 compares two
// such policies in the model and this is the measurement the comparison is
// against.
//
// The chain is dependent and not independent on purpose. An independent stream
// would saturate the pipe from a single warp and every point would read the
// interval, which measures the pipe again rather than the scheduler.

#include "../harness.cuh"
#include "../row.h"

#define WARP_SCHEDULING_ITER 256
#define WARP_SCHEDULING_UNROLL 64

#define WARP_SCHEDULING_ROW(NAME)                                                          \
  extern "C" __global__ void NAME(RegionOutput out) {                                      \
    const unsigned raw0 = out.input[0];                                                    \
    const unsigned raw1 = out.input[1];                                                    \
    float acc = __uint_as_float(raw0);                                                     \
    NVARCHSIM_REGION_BEGIN(out);                                                           \
    _Pragma("unroll 1") for (int pass = 0; pass < WARP_SCHEDULING_ITER; ++pass) {           \
      _Pragma("unroll") for (int r = 0; r < WARP_SCHEDULING_UNROLL; ++r) {                  \
        asm volatile("fma.rn.f32 %0, %0, %1, %2;"                                          \
                     : "+f"(acc)                                                           \
                     : "f"(__uint_as_float(raw0)), "f"(__uint_as_float(raw1)));            \
      }                                                                                    \
    }                                                                                      \
    NVARCHSIM_REGION_END(out,                                                              \
                         static_cast<unsigned long long>(WARP_SCHEDULING_ITER) *           \
                             static_cast<unsigned long long>(WARP_SCHEDULING_UNROLL),      \
                         static_cast<unsigned long long>(WARP_SCHEDULING_ITER));           \
    out.sink[blockIdx.x * blockDim.x + threadIdx.x] = acc;                                  \
  }                                                                                         \
  static cudaError_t NAME##_launch(const BenchLaunch& launch, const RegionOutput& out) {    \
    return nvarchsim_launch(NAME, launch, out);                                             \
  }

// One kernel per point, identical in body and differing only in the thread count
// the manifest launches it with. They are separate symbols because a point's
// identity is its symbol: the SASS listing is searched for it and the record
// names it, and one symbol launched four ways would store one region against
// four different results.
WARP_SCHEDULING_ROW(warp_scheduling_w1)
WARP_SCHEDULING_ROW(warp_scheduling_w2)
WARP_SCHEDULING_ROW(warp_scheduling_w4)
WARP_SCHEDULING_ROW(warp_scheduling_w8)

static const BenchPointCode kPoints[] = {
    {"warp_scheduling_w1", warp_scheduling_w1_launch},
    {"warp_scheduling_w2", warp_scheduling_w2_launch},
    {"warp_scheduling_w4", warp_scheduling_w4_launch},
    {"warp_scheduling_w8", warp_scheduling_w8_launch},
};

const BenchPointCode* warp_scheduling_points(unsigned* count) {
  *count = sizeof(kPoints) / sizeof(kPoints[0]);
  return kPoints;
}
