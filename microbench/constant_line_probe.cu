// Locates the immediate-constant L0 line boundary. Each launch first sweeps a
// disjoint 12 KiB of immediate constants, then warms one aligned constant
// address and times one reference at a compile-time byte offset from it.

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr int kRepetitions = 15;
constexpr int kTableWords = 8192;
constexpr int kTrashLines = 96;
constexpr int kTrashStrideWords = 32;  // 128 bytes, independent of a 32/64/128 B candidate
constexpr int kBaseWord = 4096;        // 16 KiB, aligned to every candidate line size

__constant__ std::uint32_t constant_line_table[kTableWords];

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

template <int WarmByteOffset, int TargetByteOffset>
__global__ void constant_line_boundary(std::uint32_t seed, unsigned long long* cycles,
                                       std::uint32_t* sink) {
  std::uint32_t accumulator = seed;
#pragma unroll
  for (int line = 0; line < kTrashLines; ++line) {
    if ((line & 1) == 0) {
      accumulator += constant_line_table[line * kTrashStrideWords];
    } else {
      accumulator ^= constant_line_table[line * kTrashStrideWords];
    }
  }
  reinterpret_cast<volatile std::uint32_t*>(sink)[threadIdx.x] = accumulator;

  accumulator += constant_line_table[kBaseWord + WarmByteOffset / 4];
  reinterpret_cast<volatile std::uint32_t*>(sink)[threadIdx.x] = accumulator;

  const unsigned long long begin = probe_clock();
  accumulator += constant_line_table[kBaseWord + TargetByteOffset / 4];
  const unsigned long long end = probe_clock();
  sink[threadIdx.x] = accumulator;
  if (threadIdx.x == 0) {
    *cycles = end - begin;
  }
}

template <int WarmByteOffset, int TargetByteOffset>
unsigned long long run_once(unsigned long long* cycles, std::uint32_t* sink) {
  constant_line_boundary<WarmByteOffset, TargetByteOffset><<<1, 32>>>(
      0x9e3779b9u, cycles, sink);
  require(cudaGetLastError(), "constant_line_boundary launch");
  unsigned long long result = 0;
  require(cudaMemcpy(&result, cycles, sizeof(result), cudaMemcpyDeviceToHost),
          "cudaMemcpy cycles");
  return result;
}

template <int WarmByteOffset, int TargetByteOffset>
void run_point(unsigned long long* cycles, std::uint32_t* sink) {
  (void)run_once<WarmByteOffset, TargetByteOffset>(cycles, sink);
  for (int repetition = 0; repetition < kRepetitions; ++repetition) {
    std::printf("warm=%d target=%d repetition=%d cycles=%llu\n", WarmByteOffset,
                TargetByteOffset, repetition,
                run_once<WarmByteOffset, TargetByteOffset>(cycles, sink));
  }
}

}  // namespace

int main() {
  std::vector<std::uint32_t> table(kTableWords);
  for (int i = 0; i < kTableWords; ++i) {
    table[static_cast<std::size_t>(i)] = 0x9e3779b9u ^ static_cast<std::uint32_t>(i);
  }
  require(cudaMemcpyToSymbol(constant_line_table, table.data(),
                             table.size() * sizeof(table[0])),
          "cudaMemcpyToSymbol table");
  unsigned long long* cycles = nullptr;
  std::uint32_t* sink = nullptr;
  require(cudaMalloc(&cycles, sizeof(*cycles)), "cudaMalloc cycles");
  require(cudaMalloc(&sink, 32 * sizeof(*sink)), "cudaMalloc sink");
  run_point<0, 4>(cycles, sink);
  run_point<0, 32>(cycles, sink);
  run_point<0, 60>(cycles, sink);
  run_point<0, 64>(cycles, sink);
  run_point<0, 68>(cycles, sink);
  run_point<0, 96>(cycles, sink);
  run_point<0, 128>(cycles, sink);
  run_point<32, 0>(cycles, sink);
  cudaFree(sink);
  cudaFree(cycles);
  return 0;
}
