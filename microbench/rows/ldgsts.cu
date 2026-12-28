// Row: what an asynchronous copy costs the warp that issues it, spec-05
// section 5.
//
// LDGSTS moves a line from global memory into shared memory with no register
// destination, so its completion is not a register-file event and cannot be
// waited on by a scoreboard the way a load is. The model states this twice: the
// latency table of config/memory_latency.txt gives the three async_copy
// granularities one pair of numbers "because neither release is a register file
// event", and include/model/sm_warp_slot.h makes completion a group event. The
// consequence a warp can observe is that the copy costs it an issue slot and
// nothing more until something asks about the group.
//
// The two points separate the two numbers that consequence contains:
//
//     ldgsts_latency    one copy, committed, waited on immediately. The
//                       interval is issue to completion, which is
//                       memory.latency.global.async_copy.32.regular.raw = 39
//                       [ampere-measured].
//
//     ldgsts_interval   eight copies per pass, committed as one group, with
//                       three groups left outstanding. Thirty-two copies in
//                       flight against a 39-cycle latency is four times what
//                       the latency can hold, so what remains is the rate the
//                       sub-core accepts them at: 4 cycles, the same period
//                       shared_bank_conflict reads for one conflict-free
//                       shared load and coalescing reads for one line-sized
//                       global load.
//
// Both points came in above what was declared and for different reasons. The
// latency reads 56.754 on 4090d and 49.505 on a800 against the 39 the file
// carried, which microbench/rows/async_group settles at 53 on the target part by
// fitting four pipeline depths; config/memory_latency.txt now carries that. The
// interval reads 8.627 and 8.501 against the 4-cycle acceptance period a plain
// load shows, and that is this row's own finding: an asynchronous copy reads the
// global path and writes the shared array, and the sub-core accepts one about
// every 8.5 cycles rather than every 4. Nothing in the shipped configuration
// distinguishes the two occupancies, so the number is reported and not written.
//
// The pair is one mechanism and not two. A copy whose cost to the issuing warp
// were its latency would read 39 at both points, and a copy that returned to a
// register would not be able to reach the second number at all: eight in flight
// with no register destination is the property being measured, and the interval
// point is where it shows.
//
// The wait at the end of the interval pass is cp.async.wait_group 3 and not
// wait_group 0, which would put the latency back into the measurement, and not
// the absence of a wait, which would let the copies accumulate past the pending
// request table and measure that instead. Three groups outstanding is inside
// the depth microbench/rows/async_group establishes, so this row does not depend
// on it.
//
// The copies are 4 bytes per lane, which is one 128-byte line for the warp and
// the .32 row of the latency table. The source is 1 KB re-read every pass, so
// after the first pass it is an L1 hit and the 39 is the hit-path figure the
// table's "regular" rows are.

#include "../harness.cuh"
#include "../row.h"

#define LDGSTS_ITER 256
#define LDGSTS_GROUPS 8         // copies per pass at the interval point
#define LDGSTS_LATENCY_COPIES 4 // copies per pass at the latency point
#define LDGSTS_LANE_WORDS 32    // one 128-byte line for one warp
#define LDGSTS_WORDS (LDGSTS_GROUPS * LDGSTS_LANE_WORDS)

__device__ __align__(128) unsigned ldgsts_source[LDGSTS_WORDS];

extern __shared__ unsigned ldgsts_shared[];

#define LDGSTS_COPY(DST, SRC)                                    \
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(DST), "l"(SRC) : "memory")

#define LDGSTS_COMMIT() asm volatile("cp.async.commit_group;" ::: "memory")
#define LDGSTS_WAIT(N) asm volatile("cp.async.wait_group " #N ";" ::: "memory")

#define LDGSTS_ADDRESSES(DST, SRC)                                                        \
  unsigned DST[LDGSTS_GROUPS];                                                            \
  unsigned long long SRC[LDGSTS_GROUPS];                                                  \
  _Pragma("unroll") for (int g = 0; g < LDGSTS_GROUPS; ++g) {                              \
    const unsigned word =                                                                 \
        static_cast<unsigned>(g) * LDGSTS_LANE_WORDS + (threadIdx.x & 31u);               \
    DST[g] = static_cast<unsigned>(__cvta_generic_to_shared(&ldgsts_shared[word]));        \
    SRC[g] = reinterpret_cast<unsigned long long>(&ldgsts_source[word]);                   \
  }

#define LDGSTS_SINK(out)                                                                  \
  unsigned total = 0u;                                                                    \
  _Pragma("unroll") for (int g = 0; g < LDGSTS_GROUPS; ++g) {                               \
    total += ldgsts_shared[static_cast<unsigned>(g) * LDGSTS_LANE_WORDS + (threadIdx.x & 31u)]; \
  }                                                                                        \
  out.sink[blockIdx.x * blockDim.x + threadIdx.x] = static_cast<float>(total)

extern "C" __global__ void ldgsts_latency(RegionOutput out) {
  for (unsigned i = threadIdx.x; i < LDGSTS_WORDS; i += blockDim.x) {
    ldgsts_source[i] = i + out.input[0];
  }
  __syncthreads();
  LDGSTS_ADDRESSES(destination, source);
  NVARCHSIM_REGION_BEGIN(out);
#pragma unroll 1
  for (int pass = 0; pass < LDGSTS_ITER; ++pass) {
#pragma unroll
    for (int g = 0; g < LDGSTS_LATENCY_COPIES; ++g) {
      LDGSTS_COPY(destination[g], source[g]);
      LDGSTS_COMMIT();
      LDGSTS_WAIT(0);
    }
  }
  NVARCHSIM_REGION_END(out,
                       static_cast<unsigned long long>(LDGSTS_ITER) *
                           static_cast<unsigned long long>(LDGSTS_LATENCY_COPIES),
                       static_cast<unsigned long long>(LDGSTS_ITER));
  LDGSTS_SINK(out);
}

extern "C" __global__ void ldgsts_interval(RegionOutput out) {
  for (unsigned i = threadIdx.x; i < LDGSTS_WORDS; i += blockDim.x) {
    ldgsts_source[i] = i + out.input[0];
  }
  __syncthreads();
  LDGSTS_ADDRESSES(destination, source);
  NVARCHSIM_REGION_BEGIN(out);
#pragma unroll 1
  for (int pass = 0; pass < LDGSTS_ITER; ++pass) {
#pragma unroll
    for (int g = 0; g < LDGSTS_GROUPS; ++g) {
      LDGSTS_COPY(destination[g], source[g]);
    }
    LDGSTS_COMMIT();
    LDGSTS_WAIT(3);
  }
  NVARCHSIM_REGION_END(out,
                       static_cast<unsigned long long>(LDGSTS_ITER) *
                           static_cast<unsigned long long>(LDGSTS_GROUPS),
                       static_cast<unsigned long long>(LDGSTS_ITER));
  LDGSTS_WAIT(0);
  __syncthreads();
  LDGSTS_SINK(out);
}

static cudaError_t ldgsts_latency_launch(const BenchLaunch& launch, const RegionOutput& out) {
  return nvarchsim_launch(ldgsts_latency, launch, out);
}

static cudaError_t ldgsts_interval_launch(const BenchLaunch& launch, const RegionOutput& out) {
  return nvarchsim_launch(ldgsts_interval, launch, out);
}

static const BenchPointCode kPoints[] = {
    {"ldgsts_latency", ldgsts_latency_launch},
    {"ldgsts_interval", ldgsts_interval_launch},
};

const BenchPointCode* ldgsts_points(unsigned* count) {
  *count = sizeof(kPoints) / sizeof(kPoints[0]);
  return kPoints;
}
