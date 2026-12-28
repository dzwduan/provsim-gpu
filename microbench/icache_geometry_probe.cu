// Template cubin for the RTX 4090 L0 instruction-cache set/way experiment.
//
// The loop body is a straight-line POPC chain of 66048 instructions (1 MiB plus
// 8 KiB of code). It is a placeholder only: scripts/frontend-rewrite-campaign.py
// keeps the loop head and tail that ptxas emitted and rewrites the body so that
// each pass executes k one-line blocks placed S bytes apart. Every block is a
// single BRA at the start of a 128-byte line; the last block branches to the
// loop tail. The rest of the body is never executed. The rewritten cubin is
// checked with cuobjdump before microbench/region_cubin_launcher.cu runs it.
// The kernel records the cycles of all passes; the campaign takes the slope
// between two pass counts so that cold misses and loop entry cancel.

#include <cstdint>

namespace {

__device__ __forceinline__ unsigned long long probe_clock() {
  unsigned long long now;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(now)::"memory");
  return now;
}

}  // namespace

#define ICACHE_FILL_1 value = __popc(value);
#define ICACHE_FILL_8                                                       \
  ICACHE_FILL_1 ICACHE_FILL_1 ICACHE_FILL_1 ICACHE_FILL_1 ICACHE_FILL_1     \
      ICACHE_FILL_1 ICACHE_FILL_1 ICACHE_FILL_1
#define ICACHE_FILL_64                                                      \
  ICACHE_FILL_8 ICACHE_FILL_8 ICACHE_FILL_8 ICACHE_FILL_8 ICACHE_FILL_8     \
      ICACHE_FILL_8 ICACHE_FILL_8 ICACHE_FILL_8
#define ICACHE_FILL_512                                                     \
  ICACHE_FILL_64 ICACHE_FILL_64 ICACHE_FILL_64 ICACHE_FILL_64               \
      ICACHE_FILL_64 ICACHE_FILL_64 ICACHE_FILL_64 ICACHE_FILL_64
#define ICACHE_FILL_4096                                                    \
  ICACHE_FILL_512 ICACHE_FILL_512 ICACHE_FILL_512 ICACHE_FILL_512           \
      ICACHE_FILL_512 ICACHE_FILL_512 ICACHE_FILL_512 ICACHE_FILL_512
#define ICACHE_FILL_32768                                                   \
  ICACHE_FILL_4096 ICACHE_FILL_4096 ICACHE_FILL_4096 ICACHE_FILL_4096       \
      ICACHE_FILL_4096 ICACHE_FILL_4096 ICACHE_FILL_4096 ICACHE_FILL_4096

extern "C" __global__ void icache_geometry(std::uint32_t seed, int passes,
                                           unsigned long long* cycles,
                                           std::uint32_t* sink) {
  std::uint32_t value = seed + threadIdx.x;
  const unsigned long long begin = probe_clock();
  for (int pass = 0; pass < passes; ++pass) {
    ICACHE_FILL_32768
    ICACHE_FILL_32768
    ICACHE_FILL_512
  }
  const unsigned long long end = probe_clock();
  if ((threadIdx.x & 31u) == 0u) {
    cycles[threadIdx.x >> 5] = end - begin;
  }
  sink[threadIdx.x] = value;
}
