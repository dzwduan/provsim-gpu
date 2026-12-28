// Direct pending-warp-access pressure probe for RTX 4090. The measured burst
// is split into 20-access waves: five warps per SMSP, equal to the independently
// measured LG instruction-queue capacity. The L2 form uses .cg throughout so L1
// miss-status entries cannot be the capacity that a retained result names.
// CUDA 12.6 currently folds the requested gap chains, so this source is a
// build-visible candidate and not a runnable measurement until the SASS gate
// accepts a future compiler result.

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr unsigned kLanes = 32;
constexpr unsigned kWarps = 20;
constexpr unsigned kThreads = kLanes * kWarps;
constexpr unsigned kMinAccesses = 60;
constexpr unsigned kCampaignMaxAccesses = 68;
constexpr unsigned kLineWords = 128 / sizeof(std::uint32_t);
constexpr unsigned kWarmups = 3;
constexpr unsigned kRepetitions = 15;

void require(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) {
    return;
  }
  std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
  std::exit(1);
}

template <bool L1Resident>
__device__ __forceinline__ std::uint32_t load_line(const std::uint32_t* address);

template <>
__device__ __forceinline__ std::uint32_t load_line<true>(const std::uint32_t* address) {
  std::uint32_t value;
  asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
  return value;
}

template <>
__device__ __forceinline__ std::uint32_t load_line<false>(const std::uint32_t* address) {
  std::uint32_t value;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
  return value;
}

#define RUN_MEASURED_REGION(SCOPE)                                                   \
  asm volatile("{\n\t"                                                             \
               ".reg .u64 a0, a1, a2, a3;\n\t"                                  \
               ".reg .u32 v0, v1, v2, v3, gap;\n\t"                              \
               ".reg .pred %%fourth;\n\t"                                           \
               "mad.wide.u32 a0, %4, 128, %3;\n\t"                                  \
               "add.u64 a1, a0, 2560;\n\t"                                         \
               "add.u64 a2, a1, 2560;\n\t"                                         \
               "add.u64 a3, a2, 2560;\n\t"                                         \
               "setp.lt.u32 %%fourth, %4, %5;\n\t"                                 \
               "mov.u32 gap, %6;\n\t"                                               \
               "mov.u32 v3, 0;\n\t"                                                 \
               "bar.sync 0;\n\t"                                                     \
               "mov.u64 %0, %%clock64;\n\t"                                          \
               "bar.sync 0;\n\t"                                                     \
               "ld.global." SCOPE ".u32 v0, [a0];\n\t"                              \
               "add.u32 gap, gap, %7;\n\t"                                         \
               "add.u32 gap, gap, %7;\n\t"                                         \
               "add.u32 gap, gap, %7;\n\t"                                         \
               "add.u32 gap, gap, %7;\n\t"                                         \
               "ld.global." SCOPE ".u32 v1, [a1];\n\t"                              \
               "add.u32 gap, gap, %7;\n\t"                                         \
               "add.u32 gap, gap, %7;\n\t"                                         \
               "add.u32 gap, gap, %7;\n\t"                                         \
               "add.u32 gap, gap, %7;\n\t"                                         \
               "ld.global." SCOPE ".u32 v2, [a2];\n\t"                              \
               "add.u32 gap, gap, %7;\n\t"                                         \
               "add.u32 gap, gap, %7;\n\t"                                         \
               "add.u32 gap, gap, %7;\n\t"                                         \
               "add.u32 gap, gap, %7;\n\t"                                         \
               "@%%fourth ld.global." SCOPE ".u32 v3, [a3];\n\t"             \
               "add.u32 %2, v0, v1;\n\t"                                           \
               "add.u32 %2, %2, v2;\n\t"                                           \
               "add.u32 %2, %2, v3;\n\t"                                           \
               "add.u32 %2, %2, gap;\n\t"                                          \
               "bar.sync 0;\n\t"                                                     \
               "mov.u64 %1, %%clock64;\n\t"                                          \
               "}"                                                                   \
               : "=l"(begin), "=l"(end), "=r"(checksum)                             \
               : "l"(lines), "r"(warp), "r"(remainder), "r"(initial_gap),          \
                 "r"(increment)                                                       \
               : "memory")

template <bool L1Resident>
__device__ __forceinline__ void run_probe(const std::uint32_t* lines,
                                          unsigned access_count,
                                          unsigned long long* elapsed,
                                          std::uint32_t* sink) {
  const unsigned tid = threadIdx.x;
  const unsigned warp = tid / kLanes;

  // Warm every target line serially. The dependent add precedes the barrier,
  // so each warm request has completed before another is admitted. It cannot
  // create a burst in the throttle counter collected for the whole kernel.
  std::uint32_t warm = 0;
  for (unsigned index = 0; index < access_count; ++index) {
    const unsigned owner_tid = (index % kWarps) * kLanes;
    if (tid == owner_tid) {
      warm += load_line<L1Resident>(lines + static_cast<std::size_t>(index) * kLineWords);
    }
    __syncthreads();
  }

  const std::uint32_t remainder = access_count - kMinAccesses;
  const std::uint32_t initial_gap = warm + tid;
  const std::uint32_t increment = 1;
  unsigned long long begin = 0;
  unsigned long long end = 0;
  std::uint32_t checksum = 0;
  if constexpr (L1Resident) {
    RUN_MEASURED_REGION("ca");
  } else {
    RUN_MEASURED_REGION("cg");
  }
  if (tid == 0) {
    elapsed[0] = end - begin;
    sink[0] = checksum;
  }
}

#undef RUN_MEASURED_REGION

}  // namespace

extern "C" __global__ void prt_capacity_l1(const std::uint32_t* lines,
                                             unsigned access_count,
                                             unsigned long long* elapsed,
                                             std::uint32_t* sink) {
  run_probe<true>(lines, access_count, elapsed, sink);
}

extern "C" __global__ void prt_capacity_l2(const std::uint32_t* lines,
                                             unsigned access_count,
                                             unsigned long long* elapsed,
                                             std::uint32_t* sink) {
  run_probe<false>(lines, access_count, elapsed, sink);
}

namespace {

unsigned parse_accesses(const char* text) {
  char* end = nullptr;
  const unsigned long value = std::strtoul(text, &end, 10);
  if (end == text || *end != '\0' || value < kMinAccesses ||
      value > kCampaignMaxAccesses) {
    return 0;
  }
  return static_cast<unsigned>(value);
}

void launch(bool l1, const std::uint32_t* lines, unsigned access_count,
            unsigned long long* elapsed, std::uint32_t* sink) {
  if (l1) {
    prt_capacity_l1<<<1, kThreads>>>(lines, access_count, elapsed, sink);
  } else {
    prt_capacity_l2<<<1, kThreads>>>(lines, access_count, elapsed, sink);
  }
  require(cudaGetLastError(), "PRT capacity probe launch");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: prt-capacity-probe l1|l2 ACCESS_COUNT\n");
    return 2;
  }
  const bool l1 = std::strcmp(argv[1], "l1") == 0;
  const bool l2 = std::strcmp(argv[1], "l2") == 0;
  const unsigned access_count = parse_accesses(argv[2]);
  if ((!l1 && !l2) || access_count == 0) {
    std::fprintf(stderr, "mode must be l1 or l2 and ACCESS_COUNT must be in 60..68\n");
    return 2;
  }

  const std::size_t trial_words =
      static_cast<std::size_t>(kCampaignMaxAccesses) * kLineWords;
  const unsigned trials = kWarmups + kRepetitions;
  std::vector<std::uint32_t> host(static_cast<std::size_t>(trials) * trial_words, 1u);

  std::uint32_t* lines = nullptr;
  unsigned long long* elapsed = nullptr;
  std::uint32_t* sink = nullptr;
  require(cudaMalloc(&lines, host.size() * sizeof(host[0])), "cudaMalloc lines");
  require(cudaMemcpy(lines, host.data(), host.size() * sizeof(host[0]),
                     cudaMemcpyHostToDevice),
          "cudaMemcpy lines");
  require(cudaMalloc(&elapsed, sizeof(*elapsed)), "cudaMalloc elapsed");
  require(cudaMalloc(&sink, sizeof(*sink)), "cudaMalloc sink");

  for (unsigned trial = 0; trial < trials; ++trial) {
    launch(l1, lines + static_cast<std::size_t>(trial) * trial_words, access_count,
           elapsed, sink);
    unsigned long long cycles = 0;
    require(cudaMemcpy(&cycles, elapsed, sizeof(cycles), cudaMemcpyDeviceToHost),
            "cudaMemcpy elapsed");
    if (trial >= kWarmups) {
      std::printf("mode=%s accesses=%u repetition=%u cycles=%llu\n", argv[1],
                  access_count, trial - kWarmups, cycles);
    }
  }

  cudaFree(sink);
  cudaFree(elapsed);
  cudaFree(lines);
  return 0;
}
