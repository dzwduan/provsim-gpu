// Measures the dependent issue-to-use interval of an L1-resident .ca load.
// The warm-only kernel is the counter baseline for traffic before the timer.

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr unsigned kSlots = 16;
constexpr unsigned kWarmLoads = 64;
constexpr unsigned kPasses = 256;
constexpr unsigned kLoadsPerPass = 32;

void require(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    std::exit(1);
  }
}

unsigned parse_unsigned(const char* text) {
  return static_cast<unsigned>(std::strtoul(text, nullptr, 10));
}

__device__ __forceinline__ std::uint64_t load_ca(std::uint64_t address) {
  std::uint64_t next;
  asm volatile("ld.global.ca.u64 %0, [%1];" : "=l"(next) : "l"(address) : "memory");
  return next;
}

__device__ __forceinline__ std::uint64_t warm_line(std::uint64_t address) {
#pragma unroll 1
  for (unsigned load = 0; load < kWarmLoads; ++load) {
    address = load_ca(address);
  }
  return address;
}

extern "C" __global__ void l1_hit_latency_warm_control(std::uint64_t address,
                                                         std::uint64_t* sink) {
  address = warm_line(address);
  if (threadIdx.x == 0) {
    *sink = address;
  }
}

extern "C" __global__ void l1_hit_latency_measured(std::uint64_t address,
                                                     std::uint64_t* cycles,
                                                     std::uint64_t* sink,
                                                     unsigned repetition) {
  address = warm_line(address);
  const std::uint64_t begin = clock64();
#pragma unroll 1
  for (unsigned pass = 0; pass < kPasses; ++pass) {
#pragma unroll
    for (unsigned load = 0; load < kLoadsPerPass; ++load) {
      address = load_ca(address);
    }
  }
  const std::uint64_t end = clock64();
  if (threadIdx.x == 0) {
    cycles[repetition] = end - begin;
    *sink = address;
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 2) {
    std::fprintf(stderr, "usage: l1-hit-latency-probe [REPETITIONS]\n");
    return 2;
  }
  const unsigned repetitions = argc == 2 ? parse_unsigned(argv[1]) : 15;
  if (repetitions == 0) {
    std::fprintf(stderr, "repetitions must be non-zero\n");
    return 2;
  }

  require(cudaSetDevice(0), "cudaSetDevice");
  cudaDeviceProp properties = {};
  require(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties");

  std::uint64_t* device_ring = nullptr;
  std::uint64_t* device_cycles = nullptr;
  std::uint64_t* device_sink = nullptr;
  require(cudaMalloc(&device_ring, kSlots * sizeof(*device_ring)), "cudaMalloc ring");
  require(cudaMalloc(&device_cycles, repetitions * sizeof(*device_cycles)),
          "cudaMalloc cycles");
  require(cudaMalloc(&device_sink, sizeof(*device_sink)), "cudaMalloc sink");

  std::array<std::uint64_t, kSlots> ring = {};
  const std::uint64_t base = reinterpret_cast<std::uint64_t>(device_ring);
  for (unsigned slot = 0; slot < kSlots; ++slot) {
    ring[slot] = base + ((slot + 1) % kSlots) * sizeof(ring[slot]);
  }
  require(cudaMemcpy(device_ring, ring.data(), sizeof(ring), cudaMemcpyHostToDevice),
          "cudaMemcpy ring");

  l1_hit_latency_warm_control<<<1, 32>>>(base, device_sink);
  require(cudaGetLastError(), "warm control launch");
  for (unsigned repetition = 0; repetition < repetitions; ++repetition) {
    l1_hit_latency_measured<<<1, 32>>>(base, device_cycles, device_sink, repetition);
    require(cudaGetLastError(), "measured launch");
  }

  std::vector<std::uint64_t> elapsed(repetitions);
  require(cudaMemcpy(elapsed.data(), device_cycles, elapsed.size() * sizeof(elapsed[0]),
                     cudaMemcpyDeviceToHost),
          "cudaMemcpy cycles");
  std::sort(elapsed.begin(), elapsed.end());

  const double operations = static_cast<double>(kPasses * kLoadsPerPass);
  std::printf("gpu=%s sm=%d.%d slots=%u warm_loads=%u measured_loads=%u repetitions=%u\n",
              properties.name, properties.major, properties.minor, kSlots, kWarmLoads,
              kPasses * kLoadsPerPass, repetitions);
  std::printf("median_cycles_per_load,min_cycles_per_load,max_cycles_per_load\n");
  std::printf("%.6f,%.6f,%.6f\n", elapsed[elapsed.size() / 2] / operations,
              elapsed.front() / operations, elapsed.back() / operations);

  require(cudaFree(device_sink), "cudaFree sink");
  require(cudaFree(device_cycles), "cudaFree cycles");
  require(cudaFree(device_ring), "cudaFree ring");
  return 0;
}
