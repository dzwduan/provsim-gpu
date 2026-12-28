// Direct RTX 4090 probes for the two uniform opcodes that dominate the
// configured workload traces. Retained SASS decides whether either timed
// region has the intended single-opcode shape before its cycles are used.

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
__global__ void upopc_chain(std::uint32_t seed, unsigned long long* cycles,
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
__global__ void upopc_uiadd3_chain(std::uint32_t seed, unsigned long long* cycles,
                                   std::uint32_t* sink) {
  std::uint32_t value = seed;
  const unsigned long long begin = probe_clock();
#pragma unroll
  for (int operation = 0; operation < Operations; ++operation) {
    value += __popc(value);
  }
  *sink = value;
  const unsigned long long end = probe_clock();
  *cycles = end - begin;
}

template <bool WarmTarget>
__global__ void uldc_target(std::uint32_t warmup_seed, std::uint32_t padding,
                            std::uint32_t target_seed, unsigned long long* cycles,
                            std::uint32_t* sink) {
  // Keep target_seed out of the same 64-bit parameter load as warmup_seed.
  (void)padding;
  const std::uint32_t before = __popc(__popc(WarmTarget ? target_seed : warmup_seed));
  *sink = before;
  *cycles = 0;
  const unsigned long long begin = probe_clock();
  const std::uint32_t value = __popc(target_seed ^ 0xa5a55a5au);
  *sink = value;
  const unsigned long long end = probe_clock();
  *cycles = end - begin;
}

template <bool WarmTarget>
__global__ void uldc64_target(std::uint64_t warmup_seed, std::uint64_t padding,
                              std::uint64_t target_seed, unsigned long long* cycles,
                              std::uint32_t* sink) {
  // The cold preamble must not bring target_seed into the uniform register file.
  (void)padding;
  const std::uint32_t before = __popc(__popcll(WarmTarget ? target_seed : warmup_seed));
  *sink = before;
  *cycles = 0;
  const unsigned long long begin = probe_clock();
  const std::uint32_t value = __popcll(target_seed ^ 0xa5a55a5a5a5aa5a5ull);
  *sink = value;
  const unsigned long long end = probe_clock();
  *cycles = end - begin;
}

template <int Operations>
unsigned long long run_upopc(std::uint32_t seed, unsigned long long* device_cycles,
                             std::uint32_t* device_sink) {
  upopc_chain<Operations><<<1, 1>>>(seed, device_cycles, device_sink);
  require(cudaGetLastError(), "upopc_chain launch");
  unsigned long long cycles = 0;
  require(cudaMemcpy(&cycles, device_cycles, sizeof(cycles), cudaMemcpyDeviceToHost),
          "cudaMemcpy UPOPC cycles");
  return cycles;
}

template <int Operations>
unsigned long long run_upopc_uiadd3(std::uint32_t seed, unsigned long long* device_cycles,
                                    std::uint32_t* device_sink) {
  upopc_uiadd3_chain<Operations><<<1, 1>>>(seed, device_cycles, device_sink);
  require(cudaGetLastError(), "upopc_uiadd3_chain launch");
  unsigned long long cycles = 0;
  require(cudaMemcpy(&cycles, device_cycles, sizeof(cycles), cudaMemcpyDeviceToHost),
          "cudaMemcpy UPOPC+UIADD3 cycles");
  return cycles;
}

template <bool WarmTarget>
unsigned long long run_uldc(std::uint32_t warmup_seed, std::uint32_t target_seed,
                            unsigned long long* device_cycles, std::uint32_t* device_sink) {
  uldc_target<WarmTarget><<<1, 1>>>(warmup_seed, 0, target_seed, device_cycles, device_sink);
  require(cudaGetLastError(), "uldc_target launch");
  unsigned long long cycles = 0;
  require(cudaMemcpy(&cycles, device_cycles, sizeof(cycles), cudaMemcpyDeviceToHost),
          "cudaMemcpy ULDC cycles");
  return cycles;
}

template <bool WarmTarget>
unsigned long long run_uldc64(std::uint64_t warmup_seed, std::uint64_t target_seed,
                              unsigned long long* device_cycles, std::uint32_t* device_sink) {
  uldc64_target<WarmTarget><<<1, 1>>>(warmup_seed, 0, target_seed, device_cycles, device_sink);
  require(cudaGetLastError(), "uldc64_target launch");
  unsigned long long cycles = 0;
  require(cudaMemcpy(&cycles, device_cycles, sizeof(cycles), cudaMemcpyDeviceToHost),
          "cudaMemcpy ULDC.64 cycles");
  return cycles;
}

}  // namespace

int main() {
  unsigned long long* device_cycles = nullptr;
  std::uint32_t* device_sink = nullptr;
  require(cudaMalloc(&device_cycles, sizeof(*device_cycles)), "cudaMalloc cycles");
  require(cudaMalloc(&device_sink, sizeof(*device_sink)), "cudaMalloc sink");

  (void)run_upopc<64>(1, device_cycles, device_sink);
  (void)run_upopc<128>(1, device_cycles, device_sink);
  (void)run_upopc_uiadd3<64>(1, device_cycles, device_sink);
  (void)run_upopc_uiadd3<128>(1, device_cycles, device_sink);
  (void)run_uldc<false>(1, 2, device_cycles, device_sink);
  (void)run_uldc<true>(1, 2, device_cycles, device_sink);
  (void)run_uldc64<false>(1, 2, device_cycles, device_sink);
  (void)run_uldc64<true>(1, 2, device_cycles, device_sink);
  for (int repetition = 0; repetition < kRepetitions; ++repetition) {
    const std::uint32_t seed = static_cast<std::uint32_t>(repetition + 1);
    const unsigned long long upopc_64 = run_upopc<64>(seed, device_cycles, device_sink);
    const unsigned long long upopc_128 = run_upopc<128>(seed, device_cycles, device_sink);
    const unsigned long long pair_64 = run_upopc_uiadd3<64>(seed, device_cycles, device_sink);
    const unsigned long long pair_128 = run_upopc_uiadd3<128>(seed, device_cycles, device_sink);
    const unsigned long long uldc_cold =
        run_uldc<false>(seed, seed + 0x1234u, device_cycles, device_sink);
    const unsigned long long uldc_warm =
        run_uldc<true>(seed, seed + 0x1234u, device_cycles, device_sink);
    const unsigned long long uldc64_cold =
        run_uldc64<false>(seed, seed + 0x12345678ull, device_cycles, device_sink);
    const unsigned long long uldc64_warm =
        run_uldc64<true>(seed, seed + 0x12345678ull, device_cycles, device_sink);
    std::printf(
        "repetition=%d upopc_64=%llu upopc_128=%llu upopc_delta=%lld "
        "pair_64=%llu pair_128=%llu pair_delta=%lld "
        "uldc_cold=%llu uldc_warm=%llu uldc_delta=%lld "
        "uldc64_cold=%llu uldc64_warm=%llu uldc64_delta=%lld\n",
        repetition, upopc_64, upopc_128,
        static_cast<long long>(upopc_128) - static_cast<long long>(upopc_64), pair_64,
        pair_128, static_cast<long long>(pair_128) - static_cast<long long>(pair_64), uldc_cold,
        uldc_warm, static_cast<long long>(uldc_cold) - static_cast<long long>(uldc_warm),
        uldc64_cold, uldc64_warm,
        static_cast<long long>(uldc64_cold) - static_cast<long long>(uldc64_warm));
  }

  cudaFree(device_sink);
  cudaFree(device_cycles);
  return 0;
}
