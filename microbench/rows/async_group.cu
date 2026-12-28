// Row: the asynchronous copy group counter, spec-05 section 5.
//
// include/model/sm_warp_slot.h gives every warp kAsyncGroupCount = 8 groups and
// makes them a queue rather than a set: LDGSTS joins the open group, LDGDEPBAR
// closes it, a completion decrements the group its token names, and the front is
// popped while it is at zero. DEPBAR.LE SB0, N is the wait, and what it waits on
// is a count of closed groups, so a warp that has committed one copy per group
// can hold N + 1 copies in flight and no more.
//
// That is a throughput claim and this row reads it as one. One copy per group,
// one group per unrolled step, and a wait after every commit:
//
//     cp.async  ->  commit_group  ->  wait_group N   x8 per pass
//
// The wait releases when at most N groups remain outstanding, so the warp keeps
// N + 1 copies in flight and the steady-state cost of a copy is the latency
// divided by that number. The latency is
// memory.latency.global.async_copy.32.regular.raw = 39 [ampere-measured]:
//
//     point    N   copies in flight   39 / (N + 1)   expected
//     wait0    0          1               39.0          39
//     wait1    1          2               19.5          20
//     wait3    3          4                9.8          10
//     wait7    7          8                4.9          the instrument's floor
//
// The last point is where the row stops being able to divide. Each copy carries
// three instructions -- the copy, the commit and the wait -- and one warp cannot
// issue them faster than the sub-core accepts them, which is 11.25 cycles a copy
// on both hosts. The wait7 point is therefore a floor and not a division, and
// what it establishes is a lower bound on the depth: a counter of four groups
// would read the wait3 value there, and how far above four the bound reaches
// depends on where the floor falls against the fitted latency. The paragraph at
// the end of this comment gives the bound the measurement supports, which is six
// on the correlation target and five on the Ampere host, not the eight the model
// declares.
//
// The mechanism is the counter and not the copy. Every point issues the same
// copies to the same addresses in the same order, and the only thing that
// differs is the operand of the wait. The row before this one measures what the
// copy costs; this one measures how many of them the warp may have outstanding,
// and neither number can be read off the other.
//
// The wait0 point is also the second reading of the latency, from a different
// direction than ldgsts_latency takes: there the wait is what the interval
// contains, here it is what bounds the pipeline. They should agree, and if they
// do not, the difference is the commit and the wait instructions themselves.
//
// What the four points read: 54.877, 28.377, 15.127 and 11.252 on 4090d and
// 47.752, 24.752, 13.252 and 11.251 on a800. Each host's four fit
// overhead + latency / (N + 1) to three decimals, at latency 53.0 and 46.0, so
// the 39 above is superseded and config/memory_latency.txt now carries 53
// [ada-measured]. The depth the row can establish from those numbers is a lower
// bound and not the eight: the floor arrives at six groups on the target part
// and five on the Ampere host, and six, seven and eight are indistinguishable
// once the fit is under the floor. The manifest states the bound rather than
// claiming the model's number was confirmed.

#include "../harness.cuh"
#include "../row.h"

#define ASYNC_GROUP_ITER 256
#define ASYNC_GROUP_STEPS 8   // one copy per group, eight groups per pass
#define ASYNC_GROUP_LANE_WORDS 32
#define ASYNC_GROUP_WORDS (ASYNC_GROUP_STEPS * ASYNC_GROUP_LANE_WORDS)

__device__ __align__(128) unsigned async_group_source[ASYNC_GROUP_WORDS];

extern __shared__ unsigned async_group_shared[];

#define ASYNC_GROUP_STEP(DST, SRC, N)                                        \
  do {                                                                       \
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(DST),       \
                 "l"(SRC)                                                    \
                 : "memory");                                                \
    asm volatile("cp.async.commit_group;" ::: "memory");                     \
    asm volatile("cp.async.wait_group " #N ";" ::: "memory");                 \
  } while (0)

#define ASYNC_GROUP_ROW(NAME, N)                                                              \
  extern "C" __global__ void NAME(RegionOutput out) {                                          \
    for (unsigned i = threadIdx.x; i < ASYNC_GROUP_WORDS; i += blockDim.x) {                    \
      async_group_source[i] = i + out.input[0];                                                 \
    }                                                                                           \
    __syncthreads();                                                                            \
    unsigned destination[ASYNC_GROUP_STEPS];                                                    \
    unsigned long long source[ASYNC_GROUP_STEPS];                                               \
    _Pragma("unroll") for (int g = 0; g < ASYNC_GROUP_STEPS; ++g) {                              \
      const unsigned word =                                                                     \
          static_cast<unsigned>(g) * ASYNC_GROUP_LANE_WORDS + (threadIdx.x & 31u);              \
      destination[g] =                                                                          \
          static_cast<unsigned>(__cvta_generic_to_shared(&async_group_shared[word]));            \
      source[g] = reinterpret_cast<unsigned long long>(&async_group_source[word]);               \
    }                                                                                            \
    NVARCHSIM_REGION_BEGIN(out);                                                                 \
    _Pragma("unroll 1") for (int pass = 0; pass < ASYNC_GROUP_ITER; ++pass) {                     \
      _Pragma("unroll") for (int g = 0; g < ASYNC_GROUP_STEPS; ++g) {                             \
        ASYNC_GROUP_STEP(destination[g], source[g], N);                                          \
      }                                                                                           \
    }                                                                                             \
    NVARCHSIM_REGION_END(out,                                                                     \
                         static_cast<unsigned long long>(ASYNC_GROUP_ITER) *                      \
                             static_cast<unsigned long long>(ASYNC_GROUP_STEPS),                  \
                         static_cast<unsigned long long>(ASYNC_GROUP_ITER));                      \
    asm volatile("cp.async.wait_group 0;" ::: "memory");                                          \
    __syncthreads();                                                                              \
    unsigned total = 0u;                                                                          \
    _Pragma("unroll") for (int g = 0; g < ASYNC_GROUP_STEPS; ++g) {                                \
      total += async_group_shared[static_cast<unsigned>(g) * ASYNC_GROUP_LANE_WORDS +             \
                                  (threadIdx.x & 31u)];                                           \
    }                                                                                              \
    out.sink[blockIdx.x * blockDim.x + threadIdx.x] = static_cast<float>(total);                   \
  }                                                                                                \
  static cudaError_t NAME##_launch(const BenchLaunch& launch, const RegionOutput& out) {           \
    return nvarchsim_launch(NAME, launch, out);                                                    \
  }

ASYNC_GROUP_ROW(async_group_wait0, 0)
ASYNC_GROUP_ROW(async_group_wait1, 1)
ASYNC_GROUP_ROW(async_group_wait3, 3)
ASYNC_GROUP_ROW(async_group_wait7, 7)

static const BenchPointCode kPoints[] = {
    {"async_group_wait0", async_group_wait0_launch},
    {"async_group_wait1", async_group_wait1_launch},
    {"async_group_wait3", async_group_wait3_launch},
    {"async_group_wait7", async_group_wait7_launch},
};

const BenchPointCode* async_group_points(unsigned* count) {
  *count = sizeof(kPoints) / sizeof(kPoints[0]);
  return kPoints;
}
