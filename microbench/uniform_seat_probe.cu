// Template cubin for the RTX 4090 uniform-datapath seat experiment.
//
// Each kernel runs one fully unrolled POPC chain of SLOTS instructions between
// two clock reads, inside a loop whose earlier passes warm the instruction
// caches. ptxas emits the chain as SLOTS consecutive POPC instructions; it is a
// placeholder only. scripts/frontend-rewrite-campaign.py (subcommand seat)
// replaces each placeholder with the 128-bit encoding of the instruction a
// variant measures (UIADD3, ULDC, UMOV or NOP, all without a RAW dependence
// inside the region), checks every rewritten address with cuobjdump, and runs
// the cubin through microbench/region_cubin_launcher.cu. Only the last pass is
// recorded.

#include <cstdint>

namespace {

__device__ __forceinline__ unsigned long long probe_clock() {
  unsigned long long now;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(now)::"memory");
  return now;
}

}  // namespace

#define UNIFORM_SEAT_REGION(NAME, SLOTS)                                         \
  extern "C" __global__ void NAME(std::uint32_t seed, int passes,                \
                                  unsigned long long* cycles,                    \
                                  std::uint32_t* sink) {                         \
    std::uint32_t value = seed;                                                  \
    unsigned long long elapsed = 0;                                              \
    for (int pass = 0; pass < passes; ++pass) {                                  \
      const unsigned long long begin = probe_clock();                            \
      _Pragma("unroll") for (int slot = 0; slot < (SLOTS); ++slot) {             \
        value = __popc(value);                                                   \
      }                                                                          \
      const unsigned long long end = probe_clock();                              \
      elapsed = end - begin;                                                     \
    }                                                                            \
    if ((threadIdx.x & 31u) == 0u) {                                             \
      cycles[threadIdx.x >> 5] = elapsed;                                        \
    }                                                                            \
    sink[threadIdx.x] = value;                                                   \
  }

UNIFORM_SEAT_REGION(uniform_seat_256, 256)
UNIFORM_SEAT_REGION(uniform_seat_512, 512)
UNIFORM_SEAT_REGION(uniform_seat_1024, 1024)
