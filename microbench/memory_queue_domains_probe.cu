// Separates the per-SMSP queues used by global and shared loads on RTX 4090.
// Non-target warps exit before the barrier; warp ids 0,4,8,... remain on one
// SMSP and issue exactly one load immediately after the barrier.

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
namespace {

constexpr unsigned kLanes = 32;
constexpr unsigned kPoints = 8;
constexpr unsigned kRepetitions = 15;
constexpr unsigned kWarmups = 3;
constexpr unsigned kMaxThreads = 29 * kLanes;

void require(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) {
    return;
  }
  std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
  std::exit(1);
}

#define DEFINE_MIO_POINT(K)                                                         \
  extern "C" __global__ void memory_queue_mio_##K(std::uint64_t*, std::uint64_t) { \
    __shared__ std::uint32_t shared[kMaxThreads];                                   \
    const std::uint32_t tid = threadIdx.x;                                           \
    const std::uint32_t warp = tid >> 5;                                             \
    if ((warp & 3u) != 0u) return;                                                   \
    const std::uint32_t address =                                                    \
        static_cast<std::uint32_t>(__cvta_generic_to_shared(&shared[tid]));           \
    std::uint32_t value;                                                             \
    asm volatile("bar.sync 0;\n\tld.volatile.shared.b32 %0, [%1];"                 \
                 : "=r"(value)                                                      \
                 : "r"(address)                                                     \
                 : "memory");                                                       \
  }

#define WARM_LG_LINE(I)                                                             \
  asm volatile("{\n\t"                                                            \
               ".reg .pred selected;\n\t"                                          \
               ".reg .pred changed;\n\t"                                           \
               ".reg .u64 value;\n\t"                                             \
               "setp.eq.u32 selected, %0, " #I ";\n\t"                           \
               "@selected ld.global.ca.u64 value, [%1];\n\t"                     \
               "@selected setp.ne.u64 changed, value, 0;\n\t"                    \
               "@changed nanosleep.u32 1;\n\t"                                     \
               "bar.sync %2;\n\t"                                                  \
               "}"                                                               \
               :                                                                  \
               : "r"(target), "l"(address), "r"(barrier)                        \
               : "memory");

#define WARM_LG_1 WARM_LG_LINE(0)
#define WARM_LG_2 WARM_LG_1 WARM_LG_LINE(1)
#define WARM_LG_3 WARM_LG_2 WARM_LG_LINE(2)
#define WARM_LG_4 WARM_LG_3 WARM_LG_LINE(3)
#define WARM_LG_5 WARM_LG_4 WARM_LG_LINE(4)
#define WARM_LG_6 WARM_LG_5 WARM_LG_LINE(5)
#define WARM_LG_7 WARM_LG_6 WARM_LG_LINE(6)
#define WARM_LG_8 WARM_LG_7 WARM_LG_LINE(7)
#define WARM_LG_IMPL(K) WARM_LG_##K
#define WARM_LG(K) WARM_LG_IMPL(K)

#define DEFINE_LG_POINT(K)                                                           \
  extern "C" __global__ void memory_queue_lg_##K(std::uint64_t* lines,             \
                                                   std::uint64_t) {                   \
    const std::uint32_t warp = threadIdx.x >> 5;                                     \
    if ((warp & 3u) != 0u) return;                                                   \
    const std::uint32_t target = warp >> 2;                                          \
    const std::uint64_t* address = lines + target * 16u;                             \
    const std::uint32_t barrier =                                                    \
        static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(lines)) & 15u;   \
    WARM_LG(K)                                                                       \
    std::uint64_t value;                                                             \
    asm volatile("{\n\t"                                                            \
                 ".reg .pred changed;\n\t"                                           \
                 "ld.global.ca.u64 %0, [%1];\n\t"                                   \
                 "setp.ne.u64 changed, %0, 0;\n\t"                                   \
                 "@changed nanosleep.u32 1;\n\t"                                      \
                 "}"                                                                \
                 : "=l"(value)                                                      \
                 : "l"(address)                                                     \
                 : "memory");                                                       \
  }

DEFINE_MIO_POINT(1)
DEFINE_MIO_POINT(2)
DEFINE_MIO_POINT(3)
DEFINE_MIO_POINT(4)
DEFINE_MIO_POINT(5)
DEFINE_MIO_POINT(6)
DEFINE_MIO_POINT(7)
DEFINE_MIO_POINT(8)

DEFINE_LG_POINT(1)
DEFINE_LG_POINT(2)
DEFINE_LG_POINT(3)
DEFINE_LG_POINT(4)
DEFINE_LG_POINT(5)
DEFINE_LG_POINT(6)
DEFINE_LG_POINT(7)
DEFINE_LG_POINT(8)

using Probe = void (*)(std::uint64_t*, std::uint64_t);

const Probe kMio[kPoints] = {
    memory_queue_mio_1, memory_queue_mio_2, memory_queue_mio_3, memory_queue_mio_4,
    memory_queue_mio_5, memory_queue_mio_6, memory_queue_mio_7, memory_queue_mio_8,
};

const Probe kLg[kPoints] = {
    memory_queue_lg_1, memory_queue_lg_2, memory_queue_lg_3, memory_queue_lg_4,
    memory_queue_lg_5, memory_queue_lg_6, memory_queue_lg_7, memory_queue_lg_8,
};

unsigned threads_for(unsigned point) { return (4u * point + 1u) * kLanes; }

void launch(Probe probe, unsigned point, std::uint64_t* lines) {
  void* arguments[] = {&lines, nullptr};
  std::uint64_t zero = 0;
  arguments[1] = &zero;
  require(cudaLaunchKernel(reinterpret_cast<const void*>(probe), dim3(1),
                           dim3(threads_for(point)), arguments, 0, nullptr),
          "memory queue probe launch");
  require(cudaDeviceSynchronize(), "memory queue probe synchronize");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: memory-queue-domains-probe mio|lg K\n");
    return 2;
  }
  const bool mio = std::strcmp(argv[1], "mio") == 0;
  const bool lg = std::strcmp(argv[1], "lg") == 0;
  const unsigned point = static_cast<unsigned>(std::strtoul(argv[2], nullptr, 10));
  if ((!mio && !lg) || point == 0 || point > kPoints) {
    std::fprintf(stderr, "domain must be mio or lg and K must be in 1..8\n");
    return 2;
  }

  std::uint64_t* lines = nullptr;
  require(cudaMalloc(&lines, kPoints * 128u), "cudaMalloc lines");
  require(cudaMemset(lines, 0, kPoints * 128u), "cudaMemset lines");
  const Probe probe = (mio ? kMio : kLg)[point - 1];
  for (unsigned warmup = 0; warmup < kWarmups; ++warmup) {
    launch(probe, point - 1, lines);
  }
  for (unsigned repetition = 0; repetition < kRepetitions; ++repetition) {
    launch(probe, point - 1, lines);
    std::printf("domain=%s max_smsps_warps=%u repetition=%u\n", argv[1], point,
                repetition);
  }
  cudaFree(lines);
  return 0;
}
