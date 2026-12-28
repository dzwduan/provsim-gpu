// Locates the immediate-constant L0 capacity boundary around the 32-line
// bracket established by the constant_set row. Every pass is a dependent,
// cyclic sweep over compile-time constant addresses, matching that row.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr unsigned kThreads = 32;
constexpr unsigned kTrials = 15;
constexpr unsigned kPasses = 64;
constexpr unsigned kWordsPerLine = 3;
constexpr unsigned kLineWords = 16;  // measured 64-byte immediate-constant line
constexpr unsigned kTableLines = 64;

__constant__ std::uint32_t
    constant_l0_capacity_table[kTableLines * kLineWords];

void require(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    std::exit(1);
  }
}

__device__ __forceinline__ unsigned long long probe_clock() {
  unsigned long long value;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(value)::"memory");
  return value;
}

#define CONSTANT_L0_CAPACITY_KERNEL(NAME, BASE, LINES)                                \
  extern "C" __global__ void NAME(std::uint32_t seed,                                \
                                    unsigned long long* elapsed,                       \
                                    std::uint32_t* sink) {                             \
    std::uint32_t accumulator = seed;                                                  \
    const unsigned long long begin = probe_clock();                                    \
    _Pragma("unroll 1") for (unsigned pass = 0; pass < kPasses; ++pass) {             \
      _Pragma("unroll") for (unsigned word = 0; word < kWordsPerLine; ++word) {       \
        _Pragma("unroll") for (unsigned line = 0; line < (LINES); ++line) {           \
          const std::uint32_t value = constant_l0_capacity_table[                      \
              ((BASE) + line) * kLineWords + word];                                    \
          if (((line + word) & 1u) == 0u) {                                            \
            accumulator += value;                                                       \
          } else {                                                                      \
            accumulator ^= value;                                                       \
          }                                                                             \
        }                                                                               \
      }                                                                                 \
    }                                                                                   \
    const unsigned long long end = probe_clock();                                      \
    sink[threadIdx.x] = accumulator;                                                    \
    if (threadIdx.x == 0) *elapsed = end - begin;                                      \
  }                                                                                     \
  static void NAME##_launch(std::uint32_t seed, unsigned long long* elapsed,            \
                            std::uint32_t* sink) {                                      \
    NAME<<<1, kThreads>>>(seed, elapsed, sink);                                         \
  }

CONSTANT_L0_CAPACITY_KERNEL(constant_l0_capacity_31, 0, 31)
CONSTANT_L0_CAPACITY_KERNEL(constant_l0_capacity_32, 0, 32)
CONSTANT_L0_CAPACITY_KERNEL(constant_l0_capacity_32_shifted, 1, 32)
CONSTANT_L0_CAPACITY_KERNEL(constant_l0_capacity_33, 0, 33)
CONSTANT_L0_CAPACITY_KERNEL(constant_l0_capacity_33_shifted, 1, 33)
CONSTANT_L0_CAPACITY_KERNEL(constant_l0_capacity_34, 0, 34)

// Same 99 reference sites and loop shape as the 33-line probe, but the final
// site aliases line zero. A jump in the 33-line probe that is absent here is a
// data-working-set boundary, not an instruction-footprint boundary.
extern "C" __global__ void constant_l0_capacity_32_control(
    std::uint32_t seed, unsigned long long* elapsed, std::uint32_t* sink) {
  std::uint32_t accumulator = seed;
  const unsigned long long begin = probe_clock();
#pragma unroll 1
  for (unsigned pass = 0; pass < kPasses; ++pass) {
#pragma unroll
    for (unsigned word = 0; word < kWordsPerLine; ++word) {
#pragma unroll
      for (unsigned site = 0; site < 33; ++site) {
        const unsigned line = site == 32 ? 0 : site;
        const std::uint32_t value =
            constant_l0_capacity_table[line * kLineWords + word];
        if (((site + word) & 1u) == 0u) {
          accumulator += value;
        } else {
          accumulator ^= value;
        }
      }
    }
  }
  const unsigned long long end = probe_clock();
  sink[threadIdx.x] = accumulator;
  if (threadIdx.x == 0) *elapsed = end - begin;
}

void constant_l0_capacity_32_control_launch(std::uint32_t seed,
                                            unsigned long long* elapsed,
                                            std::uint32_t* sink) {
  constant_l0_capacity_32_control<<<1, kThreads>>>(seed, elapsed, sink);
}

using Launcher = void (*)(std::uint32_t, unsigned long long*, std::uint32_t*);

struct Probe {
  const char* name;
  unsigned unique_lines;
  unsigned reference_sites;
  Launcher launch;
};

const Probe kProbes[] = {
    {"lines31", 31, 31 * kWordsPerLine, constant_l0_capacity_31_launch},
    {"lines32", 32, 32 * kWordsPerLine, constant_l0_capacity_32_launch},
    {"lines32_shifted", 32, 32 * kWordsPerLine,
     constant_l0_capacity_32_shifted_launch},
    {"lines32_control", 32, 33 * kWordsPerLine,
     constant_l0_capacity_32_control_launch},
    {"lines33", 33, 33 * kWordsPerLine, constant_l0_capacity_33_launch},
    {"lines33_shifted", 33, 33 * kWordsPerLine,
     constant_l0_capacity_33_shifted_launch},
    {"lines34", 34, 34 * kWordsPerLine, constant_l0_capacity_34_launch},
};

}  // namespace

int main() {
  require(cudaSetDevice(0), "cudaSetDevice");
  cudaDeviceProp properties = {};
  require(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties");

  std::vector<std::uint32_t> table(kTableLines * kLineWords);
  for (unsigned index = 0; index < table.size(); ++index) {
    table[index] = 0x9e3779b9u ^ (index * 17u + 1u);
  }
  require(cudaMemcpyToSymbol(constant_l0_capacity_table, table.data(),
                             table.size() * sizeof(table[0])),
          "cudaMemcpyToSymbol table");

  unsigned long long* elapsed = nullptr;
  std::uint32_t* sink = nullptr;
  require(cudaMalloc(&elapsed, sizeof(*elapsed)), "cudaMalloc elapsed");
  require(cudaMalloc(&sink, kThreads * sizeof(*sink)), "cudaMalloc sink");

  std::printf("gpu=%s sm=%d.%d trials=%u passes=%u line_bytes=%u\n",
              properties.name, properties.major, properties.minor, kTrials,
              kPasses, kLineWords * static_cast<unsigned>(sizeof(std::uint32_t)));
  std::printf("point,unique_lines,reference_sites,min_cycles_per_reference,"
              "median_cycles_per_reference,max_cycles_per_reference,samples\n");
  for (const Probe& probe : kProbes) {
    probe.launch(0x6a09e667u, elapsed, sink);
    require(cudaGetLastError(), "warm-up launch");
    require(cudaDeviceSynchronize(), "warm-up synchronize");

    std::vector<unsigned long long> samples;
    for (unsigned trial = 0; trial < kTrials; ++trial) {
      probe.launch(0x6a09e667u + trial, elapsed, sink);
      require(cudaGetLastError(), "probe launch");
      unsigned long long cycles = 0;
      require(cudaMemcpy(&cycles, elapsed, sizeof(cycles), cudaMemcpyDeviceToHost),
              "cudaMemcpy elapsed");
      samples.push_back(cycles);
    }
    std::sort(samples.begin(), samples.end());
    const double operations =
        static_cast<double>(kPasses) * probe.reference_sites;
    std::printf("%s,%u,%u,%.6f,%.6f,%.6f,", probe.name,
                probe.unique_lines, probe.reference_sites,
                samples.front() / operations,
                samples[samples.size() / 2] / operations,
                samples.back() / operations);
    for (unsigned index = 0; index < samples.size(); ++index) {
      std::printf("%s%llu", index == 0 ? "" : ";",
                  static_cast<unsigned long long>(samples[index]));
    }
    std::printf("\n");
  }

  cudaFree(sink);
  cudaFree(elapsed);
  return 0;
}
