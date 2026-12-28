// Tests whether the RTX 4090 LG and MIO queues admit and service requests
// independently. Target warp ids 0,4,... stay on one SMSP.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

constexpr unsigned kLanes = 32;
constexpr unsigned kCapacityTargets = 8;
constexpr unsigned kCapacityThreads = (4 * (kCapacityTargets - 1) + 1) * kLanes;
constexpr unsigned kThroughputTargets = 8;
constexpr unsigned kThroughputThreads = (4 * (kThroughputTargets - 1) + 1) * kLanes;
constexpr unsigned kValuesPerTarget = 128;
constexpr unsigned kBatches = kValuesPerTarget / 8;
constexpr unsigned kRepetitions = 15;
constexpr unsigned kWarmups = 3;

void require(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) {
    return;
  }
  std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
  std::exit(1);
}

#define WARM_GLOBAL_LINE(I)                                                        \
  asm volatile("{\n\t"                                                          \
               ".reg .pred selected;\n\t"                                       \
               ".reg .pred changed;\n\t"                                        \
               ".reg .u64 value;\n\t"                                          \
               "setp.eq.u32 selected, %0, " #I ";\n\t"                        \
               "@selected ld.global.ca.u64 value, [%1];\n\t"                  \
               "@selected setp.ne.u64 changed, value, 0;\n\t"                 \
               "@changed nanosleep.u32 1;\n\t"                                  \
               "bar.sync %2;\n\t"                                               \
               "}"                                                               \
               :                                                                  \
               : "r"(target), "l"(global_address), "r"(barrier)                \
               : "memory")

extern "C" __global__ void memory_queue_mixed_capacity(std::uint64_t* lines) {
  __shared__ std::uint32_t shared[kCapacityThreads];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5;
  if ((warp & 3u) != 0u) {
    return;
  }

  const std::uint32_t target = warp >> 2;
  const std::uint64_t* global_address = lines + target * 16u;
  const std::uint32_t shared_address =
      static_cast<std::uint32_t>(__cvta_generic_to_shared(&shared[tid]));
  const std::uint32_t barrier =
      static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(lines)) & 15u;

  WARM_GLOBAL_LINE(0);
  WARM_GLOBAL_LINE(1);
  WARM_GLOBAL_LINE(2);
  WARM_GLOBAL_LINE(3);

  if (target < 4u) {
    std::uint64_t value;
    asm volatile("ld.global.ca.u64 %0, [%1];\n\t"
                 "{\n\t"
                 ".reg .pred changed;\n\t"
                 "setp.ne.u64 changed, %0, 0;\n\t"
                 "@changed nanosleep.u32 1;\n\t"
                 "}"
                 : "=l"(value)
                 : "l"(global_address)
                 : "memory");
  } else {
    std::uint32_t value;
    asm volatile("ld.volatile.shared.b32 %0, [%1];\n\t"
                 "{\n\t"
                 ".reg .pred changed;\n\t"
                 "setp.ne.u32 changed, %0, 0;\n\t"
                 "@changed nanosleep.u32 1;\n\t"
                 "}"
                 : "=r"(value)
                 : "r"(shared_address)
                 : "memory");
  }
}

__device__ __forceinline__ std::uint64_t global_loads(const std::uint64_t* base) {
  std::uint64_t accumulated[8] = {};
#pragma unroll 1
  for (unsigned batch = 0; batch < kBatches; ++batch) {
    std::uint64_t value[8];
    const std::uint64_t* address = base + batch * 8u;
    asm volatile("ld.global.ca.u64 %0, [%8+0];\n\t"
                 "ld.global.ca.u64 %1, [%8+8];\n\t"
                 "ld.global.ca.u64 %2, [%8+16];\n\t"
                 "ld.global.ca.u64 %3, [%8+24];\n\t"
                 "ld.global.ca.u64 %4, [%8+32];\n\t"
                 "ld.global.ca.u64 %5, [%8+40];\n\t"
                 "ld.global.ca.u64 %6, [%8+48];\n\t"
                 "ld.global.ca.u64 %7, [%8+56];"
                 : "=l"(value[0]), "=l"(value[1]), "=l"(value[2]), "=l"(value[3]),
                   "=l"(value[4]), "=l"(value[5]), "=l"(value[6]), "=l"(value[7])
                 : "l"(address)
                 : "memory");
    for (unsigned i = 0; i < 8; ++i) {
      accumulated[i] += value[i];
    }
  }
  std::uint64_t sum = 0;
  for (unsigned i = 0; i < 8; ++i) {
    sum += accumulated[i];
  }
  return sum;
}

__device__ __forceinline__ std::uint64_t shared_loads(std::uint32_t address) {
  std::uint64_t accumulated[8] = {};
#pragma unroll 1
  for (unsigned batch = 0; batch < kBatches; ++batch) {
    std::uint32_t value[8];
    asm volatile("ld.volatile.shared.b32 %0, [%8+0];\n\t"
                 "ld.volatile.shared.b32 %1, [%8+4];\n\t"
                 "ld.volatile.shared.b32 %2, [%8+8];\n\t"
                 "ld.volatile.shared.b32 %3, [%8+12];\n\t"
                 "ld.volatile.shared.b32 %4, [%8+16];\n\t"
                 "ld.volatile.shared.b32 %5, [%8+20];\n\t"
                 "ld.volatile.shared.b32 %6, [%8+24];\n\t"
                 "ld.volatile.shared.b32 %7, [%8+28];"
                 : "=r"(value[0]), "=r"(value[1]), "=r"(value[2]), "=r"(value[3]),
                   "=r"(value[4]), "=r"(value[5]), "=r"(value[6]), "=r"(value[7])
                 : "r"(address)
                 : "memory");
    for (unsigned i = 0; i < 8; ++i) {
      accumulated[i] += value[i];
    }
  }
  std::uint64_t sum = 0;
  for (unsigned i = 0; i < 8; ++i) {
    sum += accumulated[i];
  }
  return sum;
}

extern "C" __global__ void memory_queue_service_overlap(std::uint64_t* lines,
                                                           std::uint64_t* durations,
                                                           std::uint32_t mode) {
  __shared__ std::uint32_t shared[kThroughputThreads + 7];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5;
  if ((warp & 3u) != 0u) {
    return;
  }

  const std::uint32_t target = warp >> 2;
  const bool use_lg = mode == 0u || (mode == 2u && target < kThroughputTargets / 2u);
  const std::uint64_t* global_address = lines + target * kValuesPerTarget;
  const std::uint32_t shared_address =
      static_cast<std::uint32_t>(__cvta_generic_to_shared(&shared[tid]));
  const std::uint32_t barrier =
      static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(lines)) & 15u;

  std::uint64_t checksum = 0;
  if (use_lg) {
    checksum = global_loads(global_address);
  }
  asm volatile("{\n\t"
               ".reg .pred changed;\n\t"
               "setp.ne.u64 changed, %0, 0;\n\t"
               "@changed nanosleep.u32 1;\n\t"
               "bar.sync %1;\n\t"
               "}"
               :
               : "l"(checksum), "r"(barrier)
               : "memory");

  std::uint64_t start;
  std::uint64_t finish;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(start));
  if (use_lg) {
    checksum += global_loads(global_address);
  } else {
    checksum += shared_loads(shared_address);
  }
  asm volatile("{\n\t"
               ".reg .pred changed;\n\t"
               "setp.ne.u64 changed, %0, 0;\n\t"
               "@changed nanosleep.u32 1;\n\t"
               "bar.sync %1;\n\t"
               "}"
               :
               : "l"(checksum), "r"(barrier)
               : "memory");
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(finish));

  if ((tid & 31u) == 0u) {
    durations[target] = finish - start;
    durations[target + kThroughputTargets] = checksum;
  }
}

void launch_capacity(std::uint64_t* lines) {
  memory_queue_mixed_capacity<<<1, kCapacityThreads>>>(lines);
  require(cudaDeviceSynchronize(), "mixed capacity synchronize");
}

void launch_throughput(std::uint64_t* lines, std::uint64_t* durations, std::uint32_t mode,
                       bool print) {
  memory_queue_service_overlap<<<1, kThroughputThreads>>>(lines, durations, mode);
  require(cudaDeviceSynchronize(), "service overlap synchronize");
  if (!print) {
    return;
  }
  std::uint64_t measured[2 * kThroughputTargets] = {};
  require(cudaMemcpy(measured, durations, sizeof(measured), cudaMemcpyDeviceToHost),
          "copy service durations");
  const std::pair<std::uint64_t*, std::uint64_t*> bounds =
      std::minmax_element(measured, measured + kThroughputTargets);
  std::printf("mode=%s min_cycles=%llu max_cycles=%llu\n",
              mode == 0u ? "lg" : (mode == 1u ? "mio" : "mix"),
              static_cast<unsigned long long>(*bounds.first),
              static_cast<unsigned long long>(*bounds.second));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: memory-queue-overlap-probe capacity|lg|mio|mix\n");
    return 2;
  }

  std::uint64_t* lines = nullptr;
  std::uint64_t* durations = nullptr;
  const std::size_t line_bytes =
      kThroughputTargets * kValuesPerTarget * sizeof(std::uint64_t);
  require(cudaMalloc(&lines, line_bytes), "cudaMalloc lines");
  require(cudaMemset(lines, 0, line_bytes), "cudaMemset lines");
  require(cudaMalloc(&durations, 2u * kThroughputTargets * sizeof(std::uint64_t)),
          "cudaMalloc durations");

  if (std::strcmp(argv[1], "capacity") == 0) {
    for (unsigned i = 0; i < kWarmups + kRepetitions; ++i) {
      launch_capacity(lines);
    }
    std::printf("mode=capacity lg_warps=4 mio_warps=4 repetitions=%u\n", kRepetitions);
  } else {
    const std::uint32_t mode = std::strcmp(argv[1], "lg") == 0
                                   ? 0u
                                   : (std::strcmp(argv[1], "mio") == 0 ? 1u : 2u);
    if (mode == 2u && std::strcmp(argv[1], "mix") != 0) {
      std::fprintf(stderr, "mode must be capacity, lg, mio, or mix\n");
      return 2;
    }
    for (unsigned i = 0; i < kWarmups; ++i) {
      launch_throughput(lines, durations, mode, false);
    }
    for (unsigned i = 0; i < kRepetitions; ++i) {
      launch_throughput(lines, durations, mode, true);
    }
  }

  cudaFree(durations);
  cudaFree(lines);
  return 0;
}
