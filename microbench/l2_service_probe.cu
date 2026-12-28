// Separates the LTS request acceptance rate from its 32-byte sector service
// rate. Both modes visit the same 128-byte lines. The one-sector mode sends
// each lane to a different line, while the four-sector mode sends one warp to
// one line; request count and working set stay equal while sectors/request
// changes from one to four.

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

constexpr std::uint32_t kLineWords = 32;
constexpr std::uint32_t kThreads = 256;

void require(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    std::exit(1);
  }
}

__device__ __forceinline__ std::uint32_t load_cg(
    const std::uint32_t* address) {
  std::uint32_t value;
  asm volatile("ld.global.cg.u32 %0, [%1];"
               : "=r"(value)
               : "l"(address)
               : "memory");
  return value;
}

template <bool OneSectorPerRequest>
__device__ __forceinline__ void visit_lines(const std::uint32_t* input,
                                            std::uint64_t lines,
                                            std::uint32_t repeats,
                                            std::uint32_t* output) {
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint64_t thread =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t threads =
      static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
  const std::uint64_t warp =
      static_cast<std::uint64_t>(blockIdx.x) * (blockDim.x / 32u) +
      threadIdx.x / 32u;
  const std::uint64_t warps =
      static_cast<std::uint64_t>(gridDim.x) * (blockDim.x / 32u);
  std::uint32_t sum = 0;
  for (std::uint32_t repeat = 0; repeat < repeats; ++repeat) {
    if constexpr (OneSectorPerRequest) {
      for (std::uint64_t line = thread; line < lines; line += threads) {
        sum += load_cg(input + line * kLineWords);
      }
    } else {
      for (std::uint64_t line = warp; line < lines; line += warps) {
        sum += load_cg(input + line * kLineWords + lane);
      }
    }
  }
  output[thread] = sum;
}

extern "C" __global__ void warm_one_sector(const std::uint32_t* input,
                                             std::uint64_t lines,
                                             std::uint32_t* output) {
  visit_lines<true>(input, lines, 1, output);
}

extern "C" __global__ void warm_four_sectors(const std::uint32_t* input,
                                               std::uint64_t lines,
                                               std::uint32_t* output) {
  visit_lines<false>(input, lines, 1, output);
}

extern "C" __global__ void l2_service_one_sector(
    const std::uint32_t* input, std::uint64_t lines, std::uint32_t repeats,
    std::uint32_t* output) {
  visit_lines<true>(input, lines, repeats, output);
}

extern "C" __global__ void l2_service_four_sectors(
    const std::uint32_t* input, std::uint64_t lines, std::uint32_t repeats,
    std::uint32_t* output) {
  visit_lines<false>(input, lines, repeats, output);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || argc > 5) {
    std::fprintf(stderr,
                 "usage: l2-service-probe one|four [size_mib] [repeats] "
                 "[blocks]\n");
    return 2;
  }
  const bool one_sector = std::strcmp(argv[1], "one") == 0;
  if (!one_sector && std::strcmp(argv[1], "four") != 0) {
    std::fprintf(stderr, "mode must be one or four\n");
    return 2;
  }
  const std::uint32_t size_mib =
      argc > 2 ? static_cast<std::uint32_t>(std::strtoul(argv[2], nullptr, 10))
               : 24;
  const std::uint32_t repeats =
      argc > 3 ? static_cast<std::uint32_t>(std::strtoul(argv[3], nullptr, 10))
               : 512;
  const std::uint32_t blocks =
      argc > 4 ? static_cast<std::uint32_t>(std::strtoul(argv[4], nullptr, 10))
               : 768;
  const std::uint64_t bytes = static_cast<std::uint64_t>(size_mib) << 20;
  const std::uint64_t lines = bytes / (kLineWords * sizeof(std::uint32_t));
  const std::uint64_t warps = static_cast<std::uint64_t>(blocks) * kThreads / 32u;
  if (size_mib == 0 || repeats == 0 || blocks == 0 ||
      bytes % (kLineWords * sizeof(std::uint32_t)) != 0 ||
      lines % warps != 0) {
    std::fprintf(stderr,
                 "size must contain a whole number of 128-byte lines divisible "
                 "by blocks*8\n");
    return 2;
  }

  std::uint32_t* input = nullptr;
  std::uint32_t* output = nullptr;
  require(cudaMalloc(&input, bytes), "cudaMalloc input");
  require(cudaMalloc(&output, static_cast<std::uint64_t>(blocks) * kThreads *
                                  sizeof(std::uint32_t)),
          "cudaMalloc output");
  require(cudaMemset(input, 1, bytes), "cudaMemset input");

  if (one_sector) {
    warm_one_sector<<<blocks, kThreads>>>(input, lines, output);
  } else {
    warm_four_sectors<<<blocks, kThreads>>>(input, lines, output);
  }
  require(cudaGetLastError(), "warm launch");
  require(cudaDeviceSynchronize(), "warm sync");

  cudaEvent_t begin;
  cudaEvent_t end;
  require(cudaEventCreate(&begin), "cudaEventCreate begin");
  require(cudaEventCreate(&end), "cudaEventCreate end");
  require(cudaEventRecord(begin), "cudaEventRecord begin");
  if (one_sector) {
    l2_service_one_sector<<<blocks, kThreads>>>(input, lines, repeats, output);
  } else {
    l2_service_four_sectors<<<blocks, kThreads>>>(input, lines, repeats, output);
  }
  require(cudaGetLastError(), "service launch");
  require(cudaEventRecord(end), "cudaEventRecord end");
  require(cudaEventSynchronize(end), "service sync");

  float elapsed_ms = 0.0f;
  require(cudaEventElapsedTime(&elapsed_ms, begin, end), "cudaEventElapsedTime");
  const std::uint64_t requests = lines * repeats;
  const std::uint64_t sectors = requests * (one_sector ? 1u : 4u);
  std::printf(
      "mode=%s size_mib=%u repeats=%u blocks=%u requests=%llu sectors=%llu "
      "event_ms=%.6f\n",
      argv[1], size_mib, repeats, blocks,
      static_cast<unsigned long long>(requests),
      static_cast<unsigned long long>(sectors), elapsed_ms);

  require(cudaEventDestroy(end), "cudaEventDestroy end");
  require(cudaEventDestroy(begin), "cudaEventDestroy begin");
  require(cudaFree(output), "cudaFree output");
  require(cudaFree(input), "cudaFree input");
  return 0;
}
