// Measures the issue-to-use interval of a 32-bit shared-memory atomic whose
// returned value supplies the next atomic's address. Every lane uses a
// different shared bank, so the interval contains no bank-conflict replay.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr unsigned kPasses = 256;
constexpr unsigned kAtomicsPerPass = 32;

void require(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    std::exit(1);
  }
}

unsigned parse_unsigned(const char* text) {
  return static_cast<unsigned>(std::strtoul(text, nullptr, 10));
}

__device__ __forceinline__ unsigned shared_atomic_add_zero(unsigned address) {
  unsigned previous;
  asm volatile("atom.shared.add.u32 %0, [%1], 0;"
               : "=r"(previous) : "r"(address) : "memory");
  return previous;
}

extern "C" __global__ void shared_atomic_latency_measured(
    std::uint64_t* cycles, unsigned repetition, unsigned* sink) {
  extern __shared__ unsigned shared[];
  const unsigned lane = static_cast<unsigned>(threadIdx.x) & 31u;
  unsigned address = static_cast<unsigned>(
      __cvta_generic_to_shared(&shared[lane]));
  shared[lane] = address;
  __syncthreads();

  const std::uint64_t begin = clock64();
#pragma unroll 1
  for (unsigned pass = 0; pass < kPasses; ++pass) {
#pragma unroll
    for (unsigned atomic = 0; atomic < kAtomicsPerPass; ++atomic) {
      address = shared_atomic_add_zero(address);
    }
  }
  const std::uint64_t end = clock64();

  if (lane == 0) cycles[repetition] = end - begin;
  sink[lane] = address;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 2) {
    std::fprintf(stderr, "usage: shared-atomic-latency-probe [REPETITIONS]\n");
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

  std::uint64_t* device_cycles = nullptr;
  unsigned* device_sink = nullptr;
  require(cudaMalloc(&device_cycles, repetitions * sizeof(*device_cycles)),
          "cudaMalloc cycles");
  require(cudaMalloc(&device_sink, 32 * sizeof(*device_sink)), "cudaMalloc sink");

  for (unsigned repetition = 0; repetition < repetitions; ++repetition) {
    shared_atomic_latency_measured<<<1, 32, 32 * sizeof(unsigned)>>>(
        device_cycles, repetition, device_sink);
    require(cudaGetLastError(), "shared atomic launch");
  }

  std::vector<std::uint64_t> elapsed(repetitions);
  require(cudaMemcpy(elapsed.data(), device_cycles,
                     elapsed.size() * sizeof(elapsed[0]), cudaMemcpyDeviceToHost),
          "cudaMemcpy cycles");
  std::sort(elapsed.begin(), elapsed.end());

  const double operations = static_cast<double>(kPasses * kAtomicsPerPass);
  std::printf("gpu=%s sm=%d.%d lanes=32 banks=32 atomics=%u repetitions=%u\n",
              properties.name, properties.major, properties.minor,
              kPasses * kAtomicsPerPass, repetitions);
  std::printf("median_cycles_per_atomic,min_cycles_per_atomic,max_cycles_per_atomic\n");
  std::printf("%.6f,%.6f,%.6f\n",
              elapsed[elapsed.size() / 2] / operations,
              elapsed.front() / operations, elapsed.back() / operations);

  require(cudaFree(device_sink), "cudaFree sink");
  require(cudaFree(device_cycles), "cudaFree cycles");
  return 0;
}
