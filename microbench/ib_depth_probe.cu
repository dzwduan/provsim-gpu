// RTX 4090 effective instruction-buffer-depth probe. Sixteen warps place four
// warps on each sub-core. Each warp times a run of independent FFMA operations
// to test whether the greedy scheduler exposes the two-entry discontinuity
// described by the MICRO 2025 front-end model.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

constexpr int kWarps = 16;
constexpr int kRepetitions = 15;

void require(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    std::exit(1);
  }
}

__device__ __forceinline__ std::uint32_t probe_clock_after(std::uint32_t dependency) {
  std::uint32_t now;
  asm volatile("{ .reg .u32 raw; mov.u32 raw, %%clock; add.u32 %0, raw, %1; }"
               : "=r"(now)
               : "r"(dependency)
               : "memory");
  return now - dependency;
}

#define EIGHT_FMAS()                                                        \
  asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x0) : "f"(a), "f"(b)); \
  asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x1) : "f"(a), "f"(b)); \
  asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x2) : "f"(a), "f"(b)); \
  asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x3) : "f"(a), "f"(b)); \
  asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x4) : "f"(a), "f"(b)); \
  asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x5) : "f"(a), "f"(b)); \
  asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x6) : "f"(a), "f"(b)); \
  asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x7) : "f"(a), "f"(b));

extern "C" __global__ void ib_depth_greedy(std::uint32_t seed,
                                             std::uint32_t* elapsed,
                                             std::uint32_t* sink) {
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t warp = threadIdx.x >> 5;
  const float a = __uint_as_float(0x3f800000u | (seed & 0x3ffu));
  const float b = __uint_as_float(0x3a800000u | (seed & 0x3ffu));
  const std::uint32_t begin = probe_clock_after(seed + warp);
  const float base =
      __uint_as_float(0x3f800000u | ((seed + warp + begin) & 0x007fffffu));
  float x0 = base;
  float x1 = base + 0.01f;
  float x2 = base + 0.02f;
  float x3 = base + 0.03f;
  float x4 = base + 0.04f;
  float x5 = base + 0.05f;
  float x6 = base + 0.06f;
  float x7 = base + 0.07f;
  EIGHT_FMAS()
  EIGHT_FMAS()
  EIGHT_FMAS()
  EIGHT_FMAS()
  const std::uint32_t value =
      __float_as_uint(((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7)));
  const std::uint32_t end = probe_clock_after(value);

  if (lane == 0) {
    elapsed[warp] = end - begin;
    sink[warp] = value;
  }
}

#undef EIGHT_FMAS

}  // namespace

int main() {
  std::uint32_t* elapsed = nullptr;
  std::uint32_t* sink = nullptr;
  const std::uint32_t seed = 0x1729u;
  require(cudaMalloc(&elapsed, kWarps * sizeof(*elapsed)), "allocate elapsed");
  require(cudaMalloc(&sink, kWarps * sizeof(*sink)), "allocate sink");

  std::uint32_t host[kWarps];
  const int active_warps[] = {4, 8, 16};
  for (int point = 0; point < 3; ++point) {
    const int warps = active_warps[point];
    ib_depth_greedy<<<1, warps * 32>>>(seed, elapsed, sink);
    require(cudaDeviceSynchronize(), "warm instruction cache");
    for (int repetition = 0; repetition < kRepetitions; ++repetition) {
      ib_depth_greedy<<<1, warps * 32>>>(seed, elapsed, sink);
      require(cudaMemcpy(host, elapsed, warps * sizeof(*host), cudaMemcpyDeviceToHost),
              "copy elapsed cycles");
      std::sort(host, host + warps);
      std::printf("warps_per_subcore=%d repetition=%d min=%u median=%u max=%u values=",
                  warps / 4, repetition, host[0], host[warps / 2], host[warps - 1]);
      for (int warp = 0; warp < warps; ++warp) {
        std::printf("%s%u", warp == 0 ? "" : ",", host[warp]);
      }
      std::printf("\n");
    }
  }

  cudaFree(sink);
  cudaFree(elapsed);
  return 0;
}
