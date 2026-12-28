// Row: the sub-core memory issue rate. spec-04 section 9 with spec-05.
//
// This is the row neither spec can pass alone. spec-04 owns the sub-core's
// memory queue and its address calculation rate of one instruction per four
// cycles; spec-05 owns the structures the four sub-cores share, which accept one
// request every two cycles. The steady-state period per sub-core that the two
// together predict is
//
//     active sub-cores    1    2    3    4
//     period per sub-core 4    4    6    8
//
// and the way to make the sub-core count the only variable is to put one warp on
// each sub-core and vary how many warps there are. Warps of a CTA are assigned
// to sub-cores in turn, so 32, 64, 96 and 128 threads are one, two, three and
// four active sub-cores with exactly one warp on each. Two warps on one sub-core
// would measure something else: the sub-core's own arbitration.
//
//     32 threads    sub-core 0: warp 0        period 4, address calculation
//                                             is what binds
//     64 threads    sub-core 0: warp 0        period 4, two sub-cores at one
//                   sub-core 1: warp 1        per four cycles is exactly the
//                                             one per two the shared side takes
//     96 threads    sub-cores 0,1,2           period 6, the shared side binds
//    128 threads    sub-cores 0,1,2,3         period 8, the shared side binds
//
// The region holds sixty-four independent shared-memory loads per pass and
// nothing else but the loop. They are independent so that no dependence can be
// mistaken for a throughput limit. The retained LDS control carries a
// four-cycle stall. With one or two active sub-cores, supply equals the drain
// rate and the queue need not fill; with three or four, the shared side slows
// each sub-core to six or eight cycles and can back-pressure the queue. Neither
// case exposes a fits/does-not-fit boundary, so the row measures steady-state
// period rather than depth. Sixty-four rather than eight amortizes the transient
// and the pass's one taken branch: at eight loads the branch was a third of the
// pass and all four points read 6.5 cycles per load, which is one branch-bound
// number divided by eight and not the table's 4, 4, 6, 8.
//
// The loads land in shared memory rather than in the data cache because the
// period this row is about is the one the sub-core sustains against a structure
// that always hits. A miss would put spec-05's latency and its MSHR count in
// front of the number and the row would no longer isolate one mechanism.
//
// The addresses are one 32-bit word per lane, consecutive across the warp, so
// each lane reads a different bank and no load takes a conflict replay. A
// conflict would multiply the period by the conflict degree and the row would
// report it as a sub-core rate.
//
// The loads are ld.volatile.shared. A plain ld.shared here is a load whose
// result no iteration reads and whose address no iteration changes, and ptxas
// deletes the loop that holds it: the first listing of this row had the eight
// loads once and no backward branch at all, which is the region elimination
// spec-07 section 2 is about, caught by reading the SASS. PTX states that a
// volatile access is not eliminated, reordered or merged with another volatile
// access, which is the property this row needs and the only one it needs -- the
// eight loads stay eight LDS in program order, once per pass. Consuming the
// results instead would have put a load-to-use wait inside the region and the
// row would report shared-memory latency where it means to report issue rate.

#include "../harness.cuh"
#include "../row.h"

#define SUBCORE_MEMORY_ITER 256
#define SUBCORE_MEMORY_ADDRESSES 8
#define SUBCORE_MEMORY_GROUPS 8  // 64 loads per pass, so the branch is 5% of it
#define SUBCORE_MEMORY_SLOTS 1024  // 4 KB of the reservation, touched by the row

extern __shared__ float subcore_memory_shared[];

// Two banks of destination registers, alternating per group. A load writing the
// register the previous load wrote cannot issue until that one has landed, so
// with one bank the row would report the shared-memory latency divided by eight
// as soon as that exceeded the issue period. Sixteen destinations put sixteen
// loads between a register and its reuse, which is more than the latency at
// every period this row can report.
#define SUBCORE_MEMORY_ROW(NAME)                                                        \
  extern "C" __global__ void NAME(RegionOutput out) {                                    \
    for (unsigned i = threadIdx.x; i < SUBCORE_MEMORY_SLOTS; i += blockDim.x) {          \
      subcore_memory_shared[i] = static_cast<float>(i + out.input[0]);                   \
    }                                                                                    \
    unsigned address[SUBCORE_MEMORY_ADDRESSES];                                          \
    _Pragma("unroll") for (int k = 0; k < SUBCORE_MEMORY_ADDRESSES; ++k) {                \
      const unsigned slot =                                                              \
          (threadIdx.x + static_cast<unsigned>(k) * 32u) % SUBCORE_MEMORY_SLOTS;          \
      address[k] = static_cast<unsigned>(                                                \
          __cvta_generic_to_shared(&subcore_memory_shared[slot]));                        \
    }                                                                                    \
    float value[2 * SUBCORE_MEMORY_ADDRESSES];                                           \
    _Pragma("unroll") for (int k = 0; k < 2 * SUBCORE_MEMORY_ADDRESSES; ++k) {            \
      value[k] = 0.f;                                                                    \
    }                                                                                    \
    NVARCHSIM_REGION_BEGIN(out);                                                         \
    _Pragma("unroll 1") for (int pass = 0; pass < SUBCORE_MEMORY_ITER; ++pass) {          \
      _Pragma("unroll") for (int g = 0; g < SUBCORE_MEMORY_GROUPS; ++g) {                 \
        _Pragma("unroll") for (int k = 0; k < SUBCORE_MEMORY_ADDRESSES; ++k) {            \
          asm volatile("ld.volatile.shared.f32 %0, [%1];"                                \
                       : "=f"(value[(g & 1) * SUBCORE_MEMORY_ADDRESSES + k])             \
                       : "r"(address[k]));                                               \
        }                                                                                \
      }                                                                                  \
    }                                                                                    \
    NVARCHSIM_REGION_END(out,                                                            \
                         static_cast<unsigned long long>(SUBCORE_MEMORY_ITER) *          \
                             static_cast<unsigned long long>(SUBCORE_MEMORY_GROUPS) *    \
                             static_cast<unsigned long long>(SUBCORE_MEMORY_ADDRESSES),  \
                         static_cast<unsigned long long>(SUBCORE_MEMORY_ITER));          \
    float total = 0.f;                                                                   \
    _Pragma("unroll") for (int k = 0; k < 2 * SUBCORE_MEMORY_ADDRESSES; ++k) {            \
      total += value[k];                                                                 \
    }                                                                                    \
    out.sink[blockIdx.x * blockDim.x + threadIdx.x] = total;                              \
  }                                                                                      \
  static cudaError_t NAME##_launch(const BenchLaunch& launch, const RegionOutput& out) {   \
    return nvarchsim_launch(NAME, launch, out);                                           \
  }

SUBCORE_MEMORY_ROW(subcore_memory_w1)
SUBCORE_MEMORY_ROW(subcore_memory_w2)
SUBCORE_MEMORY_ROW(subcore_memory_w3)
SUBCORE_MEMORY_ROW(subcore_memory_w4)

// Four kernels with one body. The point that varies is the launch's thread
// count, which the manifest states per point, and a single kernel launched four
// times would give the four points one SASS listing and one region-elimination
// check between them. One symbol per point is what makes the stored region the
// region that point ran.
static const BenchPointCode kPoints[] = {
    {"subcore_memory_w1", subcore_memory_w1_launch},
    {"subcore_memory_w2", subcore_memory_w2_launch},
    {"subcore_memory_w3", subcore_memory_w3_launch},
    {"subcore_memory_w4", subcore_memory_w4_launch},
};

const BenchPointCode* subcore_memory_points(unsigned* count) {
  *count = sizeof(kPoints) / sizeof(kPoints[0]);
  return kPoints;
}
