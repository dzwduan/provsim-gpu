#ifndef NVARCHSIM_MICROBENCH_HARNESS_CUH
#define NVARCHSIM_MICROBENCH_HARNESS_CUH

// The device half of the ground truth of DR-0006 and spec-07 section 2.
//
// Every row's kernel is written through the two macros below and through
// nothing else, so that what delimits a measured region is the same two
// instructions in every row and a row cannot quietly measure something wider:
//
//     __global__ void row_kernel(RegionOutput out) {
//       ...setup, outside the region...
//       NVARCHSIM_REGION_BEGIN(out);
//       ...the region...
//       NVARCHSIM_REGION_END(out, operations, passes);
//       ...store the outputs so the region is not eliminated...
//     }
//
// which expands to
//
//     residency register  <- observed here, not inferred from the launch
//     __syncthreads()     <- so several warps enter the region together
//     t0 = clock64()
//     REGION
//     t1 = clock64()
//     store t1 - t0
//     residency release
//
// The residency registration is before the first clock read and the release
// after the second, so neither is inside the region and neither appears in the
// instruction count the manifest records.
//
// Co-residency is counted per SM and not per grid. The reservation that forces
// one CTA per SM is a launch parameter, so the only place its effect exists is
// the machine: %smid says which SM this CTA landed on, an atomic increment on
// entry and the running maximum say how many CTAs were on that SM at once, and
// the host compares that maximum with what the row declared. A count of CTAs in
// the grid would say nothing -- the grid is as large as the harness asked for
// whether the reservation worked or not.

struct RegionOutput {
  unsigned long long* cycles;  // [blocks * warps per block], per warp
  unsigned long long* ops;     // operations the warp performed in the region
  unsigned long long* passes;  // times the warp went round the region's loop
  unsigned* live;              // [sm count] CTAs currently resident on that SM
  unsigned* peak;              // [sm count] the maximum `live` reached
  float* sink;                 // [blocks * threads] keeps the region alive
  const unsigned* input;       // values the compiler cannot fold
};

// The first 16 words are scalar seeds shared by every row. Coalescing uses the
// full allocation as its read-only 16 KB working set so the trace can encode
// its lane addresses as allocation-relative offsets.
constexpr unsigned kRegionInputWords = 4096;

__device__ __forceinline__ unsigned long long nvarchsim_clock() {
  unsigned long long now;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(now)::"memory");
  return now;
}

__device__ __forceinline__ unsigned nvarchsim_smid() {
  unsigned identifier;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(identifier));
  return identifier;
}

__device__ __forceinline__ unsigned nvarchsim_residency_enter(const RegionOutput& out) {
  const unsigned sm = nvarchsim_smid();
  if (threadIdx.x == 0) {
    const unsigned live = atomicAdd(&out.live[sm], 1u) + 1u;
    atomicMax(&out.peak[sm], live);
  }
  __syncthreads();
  return sm;
}

__device__ __forceinline__ void nvarchsim_residency_leave(const RegionOutput& out, unsigned sm) {
  __syncthreads();
  if (threadIdx.x == 0) {
    atomicSub(&out.live[sm], 1u);
  }
}

#define NVARCHSIM_REGION_BEGIN(out)                                \
  const unsigned nvarchsim_sm = nvarchsim_residency_enter(out);     \
  const unsigned long long nvarchsim_t0 = nvarchsim_clock()

#define NVARCHSIM_REGION_END(out, operations, region_passes)                       \
  do {                                                                              \
    const unsigned long long nvarchsim_t1 = nvarchsim_clock();                       \
    if ((threadIdx.x & 31u) == 0u) {                                                 \
      const unsigned nvarchsim_slot = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); \
      out.cycles[nvarchsim_slot] = nvarchsim_t1 - nvarchsim_t0;                      \
      out.ops[nvarchsim_slot] = (operations);                                        \
      out.passes[nvarchsim_slot] = (region_passes);                                  \
    }                                                                                \
    nvarchsim_residency_leave(out, nvarchsim_sm);                                    \
  } while (0)

#endif  // NVARCHSIM_MICROBENCH_HARNESS_CUH
