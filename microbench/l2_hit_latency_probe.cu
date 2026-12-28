// Measures the complete dependent-load latency of an L2-resident .cg ring.
// NCU hit/miss counters establish residency; this probe does not decompose the
// hardware tag and data-array stages.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

namespace {

constexpr std::size_t kLineBytes = 128;
constexpr std::size_t kWorkingSetBytes = 4u * 1024u * 1024u;
constexpr unsigned kWarmTraversals = 2;
constexpr unsigned kMeasuredTraversals = 16;

void require(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    std::exit(1);
  }
}

__device__ __forceinline__ std::uint64_t load_cg(
    const std::uint64_t* address) {
  std::uint64_t value;
  asm volatile("ld.global.cg.u64 %0, [%1];"
               : "=l"(value)
               : "l"(address)
               : "memory");
  return value;
}

extern "C" __global__ void l2_hit_latency_warm(const std::uint64_t* first,
                                                std::uint64_t steps,
                                                std::uint64_t* sink) {
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }
  std::uint64_t address = reinterpret_cast<std::uint64_t>(first);
  for (std::uint64_t step = 0; step < steps; ++step) {
    address = load_cg(reinterpret_cast<const std::uint64_t*>(address));
  }
  *sink = address;
}

extern "C" __global__ void l2_hit_latency_measure(
    const std::uint64_t* first, std::uint64_t steps, std::uint64_t* cycles,
    std::uint64_t* sink) {
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }
  std::uint64_t address = reinterpret_cast<std::uint64_t>(first);
  const std::uint64_t begin = clock64();
  for (std::uint64_t step = 0; step < steps; ++step) {
    address = load_cg(reinterpret_cast<const std::uint64_t*>(address));
  }
  const std::uint64_t end = clock64();
  *cycles = end - begin;
  *sink = address;
}

std::uint32_t next_random(std::uint32_t* state) {
  std::uint32_t value = *state;
  value ^= value << 13;
  value ^= value >> 17;
  value ^= value << 5;
  *state = value;
  return value;
}

std::vector<std::uint64_t> make_ring(std::uint64_t device_base) {
  constexpr std::size_t kLines = kWorkingSetBytes / kLineBytes;
  std::vector<std::size_t> order(kLines);
  std::iota(order.begin(), order.end(), 0u);
  std::uint32_t state = 0x89ada102u;
  for (std::size_t remaining = order.size(); remaining > 1; --remaining) {
    const std::size_t selected = next_random(&state) % remaining;
    std::swap(order[remaining - 1], order[selected]);
  }

  std::vector<std::uint64_t> ring(kWorkingSetBytes / sizeof(std::uint64_t), 0);
  for (std::size_t position = 0; position < order.size(); ++position) {
    const std::size_t line = order[position];
    const std::size_t next = order[(position + 1) % order.size()];
    ring[line * kLineBytes / sizeof(std::uint64_t)] =
        device_base + next * kLineBytes;
  }
  return ring;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 2) {
    std::fprintf(stderr, "usage: l2-hit-latency-probe [REPETITIONS]\n");
    return 2;
  }
  const unsigned repetitions =
      argc == 2 ? static_cast<unsigned>(std::strtoul(argv[1], nullptr, 10)) : 15;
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
  require(cudaMalloc(&device_ring, kWorkingSetBytes), "cudaMalloc ring");
  require(cudaMalloc(&device_cycles, sizeof(*device_cycles)), "cudaMalloc cycles");
  require(cudaMalloc(&device_sink, sizeof(*device_sink)), "cudaMalloc sink");

  std::vector<std::uint64_t> ring =
      make_ring(reinterpret_cast<std::uint64_t>(device_ring));
  require(cudaMemcpy(device_ring, ring.data(), kWorkingSetBytes,
                     cudaMemcpyHostToDevice),
          "cudaMemcpy ring");

  constexpr std::uint64_t kLines = kWorkingSetBytes / kLineBytes;
  constexpr std::uint64_t kWarmSteps = kLines * kWarmTraversals;
  constexpr std::uint64_t kMeasuredSteps = kLines * kMeasuredTraversals;
  std::vector<double> samples;
  for (unsigned repetition = 0; repetition < repetitions; ++repetition) {
    l2_hit_latency_warm<<<1, 1>>>(device_ring, kWarmSteps, device_sink);
    require(cudaGetLastError(), "l2_hit_latency_warm launch");
    l2_hit_latency_measure<<<1, 1>>>(device_ring, kMeasuredSteps, device_cycles,
                                     device_sink);
    require(cudaGetLastError(), "l2_hit_latency_measure launch");
    std::uint64_t elapsed = 0;
    require(cudaMemcpy(&elapsed, device_cycles, sizeof(elapsed),
                       cudaMemcpyDeviceToHost),
            "cudaMemcpy cycles");
    samples.push_back(static_cast<double>(elapsed) / kMeasuredSteps);
  }
  std::sort(samples.begin(), samples.end());

  std::printf("gpu=%s sm=%d.%d working_set_bytes=%zu lines=%llu "
              "measured_steps=%llu\n",
              properties.name, properties.major, properties.minor,
              kWorkingSetBytes, static_cast<unsigned long long>(kLines),
              static_cast<unsigned long long>(kMeasuredSteps));
  std::printf("median_cycles_per_load,min_cycles_per_load,max_cycles_per_load\n");
  std::printf("%.6f,%.6f,%.6f\n", samples[samples.size() / 2], samples.front(),
              samples.back());

  require(cudaFree(device_sink), "cudaFree sink");
  require(cudaFree(device_cycles), "cudaFree cycles");
  require(cudaFree(device_ring), "cudaFree ring");
  return 0;
}
