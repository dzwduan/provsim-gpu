// Row: divergence, spec-04 section 10.
//
// A warp is one instruction stream. When its lanes take different paths, the
// instructions of every path some lane takes are issued, and a lane pays for the
// paths it is not on. This row holds one lane's work fixed and varies how many
// paths the warp is split into:
//
//     point   paths   FFMA per path per pass   FFMA the warp issues   per lane
//     way01     1      32                       32                     32
//     way02     2      32                       64                     32
//     way04     4      32                      128                     32
//     way08     8      32                      256                     32
//
// Every lane executes 32 FFMA per pass whatever the point, so the operation count
// is the same four times and only the interval moves. The chain is dependent
// through one accumulator, one FFMA of it costs the FMA pipe latency of 4 that
// the ALU latency row measures on both parts, and the expected value is 4 * paths.
//
// The path body is 8 FFMA and the whole set of paths is repeated 4 times per pass
// for one reason: at that length ptxas predicates the paths rather than branching
// around them, and a predicated path costs the pipe and nothing else. The first
// listing of this row put 64 / paths FFMA in each path; ptxas predicated the
// eight-way point and branched the two- and four-way points, and those two read
// 10.658 and 25.878 against 8 and 16 on a800. The excess was the reconvergence
// machinery -- BSSY, BRA and BSYNC around each path, about 42 cycles per path
// structure -- which is the branch unit and the instruction supply, not the
// serialisation this row is about. A row cannot measure both, and the
// serialisation is the one spec-04 section 10 states.
//
// Predication is not a weaker demonstration of the mechanism than branching. A
// predicated-off FFMA still issues, still holds its dependence on the
// accumulator, and still costs the warp four cycles; that is precisely the claim
// that a lane pays for the paths it is not on. What predication removes from the
// interval is the divergence stack, which no point here is trying to price.
//
// The paths must stay distinct in the SASS, because eight blocks holding the same
// opcode on the same accumulator are a tail-merge candidate and a merged path
// would make every point read 4. Each path carries its own multiplier register
// for that reason, and the instruction count in the manifest is what fails the
// run if a later toolkit merges them anyway.

#include "../harness.cuh"
#include "../row.h"

#define DIVERGENCE_ITER 256
#define DIVERGENCE_PATH 8
#define DIVERGENCE_REPEAT 4
#define DIVERGENCE_MAX_WAYS 8

#define DIVERGENCE_ROW(NAME, WAYS)                                                    \
  extern "C" __global__ void NAME(RegionOutput out) {                                  \
    const float seed = __uint_as_float(out.input[0]);                                  \
    const float addend = __uint_as_float(out.input[1]);                                \
    float multiplier[DIVERGENCE_MAX_WAYS];                                             \
    _Pragma("unroll") for (int w = 0; w < DIVERGENCE_MAX_WAYS; ++w) {                   \
      multiplier[w] = __uint_as_float(out.input[0] + static_cast<unsigned>(w));         \
    }                                                                                  \
    const unsigned which = threadIdx.x & ((WAYS)-1u);                                  \
    float accumulator = seed;                                                          \
    NVARCHSIM_REGION_BEGIN(out);                                                       \
    _Pragma("unroll 1") for (int pass = 0; pass < DIVERGENCE_ITER; ++pass) {            \
      _Pragma("unroll") for (int rep = 0; rep < DIVERGENCE_REPEAT; ++rep) {             \
        _Pragma("unroll") for (unsigned w = 0; w < (WAYS); ++w) {                       \
          if (which == w) {                                                            \
            _Pragma("unroll") for (int r = 0; r < DIVERGENCE_PATH; ++r) {               \
              asm volatile("fma.rn.f32 %0, %0, %1, %2;"                                \
                           : "+f"(accumulator)                                         \
                           : "f"(multiplier[w]), "f"(addend));                         \
            }                                                                          \
          }                                                                            \
        }                                                                              \
      }                                                                                \
    }                                                                                  \
    NVARCHSIM_REGION_END(out,                                                          \
                         static_cast<unsigned long long>(DIVERGENCE_ITER) *            \
                             static_cast<unsigned long long>(DIVERGENCE_PATH) *        \
                             static_cast<unsigned long long>(DIVERGENCE_REPEAT),       \
                         static_cast<unsigned long long>(DIVERGENCE_ITER));            \
    out.sink[blockIdx.x * blockDim.x + threadIdx.x] = accumulator;                      \
  }                                                                                    \
  static cudaError_t NAME##_launch(const BenchLaunch& launch, const RegionOutput& out) { \
    return nvarchsim_launch(NAME, launch, out);                                        \
  }

DIVERGENCE_ROW(divergence_way01, 1u)
DIVERGENCE_ROW(divergence_way02, 2u)
DIVERGENCE_ROW(divergence_way04, 4u)
DIVERGENCE_ROW(divergence_way08, 8u)

static const BenchPointCode kPoints[] = {
    {"divergence_way01", divergence_way01_launch},
    {"divergence_way02", divergence_way02_launch},
    {"divergence_way04", divergence_way04_launch},
    {"divergence_way08", divergence_way08_launch},
};

const BenchPointCode* divergence_points(unsigned* count) {
  *count = sizeof(kPoints) / sizeof(kPoints[0]);
  return kPoints;
}
