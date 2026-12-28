// Direct RTX 4090 uniform-pipe latency probe. The timed region is a fully
// unrolled dependency chain; retained SASS decides whether ptxas preserved the
// intended UPOPC-only shape before any timing result is used.

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

constexpr int kRepetitions = 15;

void require(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    std::exit(1);
  }
}

__device__ __forceinline__ unsigned long long probe_clock() {
  unsigned long long now;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(now)::"memory");
  return now;
}

template <int Operations>
__global__ void uniform_popc_chain(std::uint32_t seed, unsigned long long* cycles,
                                   std::uint32_t* sink) {
  std::uint32_t value = seed;
  const unsigned long long begin = probe_clock();
#pragma unroll
  for (int operation = 0; operation < Operations; ++operation) {
    value = __popc(value);
  }
  *sink = value;
  const unsigned long long end = probe_clock();
  *cycles = end - begin;
}

template <int Operations>
unsigned long long run_once(std::uint32_t seed, unsigned long long* device_cycles,
                            std::uint32_t* device_sink) {
  uniform_popc_chain<Operations><<<1, 1>>>(seed, device_cycles, device_sink);
  require(cudaGetLastError(), "uniform_popc_chain launch");
  unsigned long long cycles = 0;
  require(cudaMemcpy(&cycles, device_cycles, sizeof(cycles), cudaMemcpyDeviceToHost),
          "cudaMemcpy cycles");
  return cycles;
}

}  // namespace

int main() {
  unsigned long long* device_cycles = nullptr;
  std::uint32_t* device_sink = nullptr;
  require(cudaMalloc(&device_cycles, sizeof(*device_cycles)), "cudaMalloc cycles");
  require(cudaMalloc(&device_sink, sizeof(*device_sink)), "cudaMalloc sink");
  (void)run_once<64>(0x9e3779b9u, device_cycles, device_sink);
  (void)run_once<128>(0x9e3779b9u, device_cycles, device_sink);
  for (int repetition = 0; repetition < kRepetitions; ++repetition) {
    const std::uint32_t seed = 0x9e3779b9u + static_cast<std::uint32_t>(repetition);
    const unsigned long long cycles64 = run_once<64>(seed, device_cycles, device_sink);
    const unsigned long long cycles128 = run_once<128>(seed, device_cycles, device_sink);
    const long long delta =
        static_cast<long long>(cycles128) - static_cast<long long>(cycles64);
    std::printf("repetition=%d cycles64=%llu cycles128=%llu delta=%lld cycles_per_upopc=%.6f\n",
                repetition, cycles64, cycles128, delta, static_cast<double>(delta) / 64.0);
  }
  cudaFree(device_sink);
  cudaFree(device_cycles);
  return 0;
}
