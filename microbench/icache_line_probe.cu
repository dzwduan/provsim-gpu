// Direct instruction-line boundary probe. Every sample first walks a 265 KiB
// instruction footprint, warms one tiny function above the fixed target, then
// times the backward CALL/RET to that target. Final linked sm_89 addresses,
// rather than source order, decide which candidate line each pair shares.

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

#define TINY_FUNCTION(NAME)                                            \
  __device__ __noinline__ void NAME() {                                \
    std::uint32_t lane;                                                 \
    asm volatile("mov.u32 %0, %%laneid;" : "=r"(lane)::"memory");     \
  }

TINY_FUNCTION(line_slot_00)
TINY_FUNCTION(line_slot_01)
TINY_FUNCTION(line_slot_02)
TINY_FUNCTION(line_slot_03)
TINY_FUNCTION(line_slot_04)
TINY_FUNCTION(line_slot_05)
TINY_FUNCTION(line_slot_06)
TINY_FUNCTION(line_slot_07)
TINY_FUNCTION(line_slot_08)
TINY_FUNCTION(line_slot_09)
TINY_FUNCTION(line_slot_10)
TINY_FUNCTION(line_slot_11)
TINY_FUNCTION(line_slot_12)

#define RETAIN_TINY_FUNCTIONS  \
  line_slot_00();              \
  line_slot_01();              \
  line_slot_02();              \
  line_slot_03();              \
  line_slot_04();              \
  line_slot_05();              \
  line_slot_06();              \
  line_slot_07();              \
  line_slot_08();              \
  line_slot_09();              \
  line_slot_10();              \
  line_slot_11();              \
  line_slot_12();

// Match instruction_supply's proven eight-chain body shape. Thirty-two
// distinct instances retain about 530 sm_89 instructions apiece, enough to
// exceed both the measured (58.0, 66.3] KiB supply boundary and every modeled
// private instruction-cache level before each timed call.
#define TRASH_FUNCTION(NAME, T0, T1, T2, T3, T4, T5, T6, T7)                 \
  __device__ __noinline__ std::uint32_t NAME(std::uint32_t input) {          \
    const float a = __uint_as_float(input | 0x3f800000u);                    \
    const float b = 0.0f;                                                    \
    float x0 = a, x1 = a, x2 = a, x3 = a, x4 = a, x5 = a, x6 = a, x7 = a;  \
    asm volatile("add.f32 %0, %0, " T0 ";" : "+f"(x0));                   \
    asm volatile("add.f32 %0, %0, " T1 ";" : "+f"(x1));                   \
    asm volatile("add.f32 %0, %0, " T2 ";" : "+f"(x2));                   \
    asm volatile("add.f32 %0, %0, " T3 ";" : "+f"(x3));                   \
    asm volatile("add.f32 %0, %0, " T4 ";" : "+f"(x4));                   \
    asm volatile("add.f32 %0, %0, " T5 ";" : "+f"(x5));                   \
    asm volatile("add.f32 %0, %0, " T6 ";" : "+f"(x6));                   \
    asm volatile("add.f32 %0, %0, " T7 ";" : "+f"(x7));                   \
    _Pragma("unroll") for (int i = 0; i < 64; ++i) {                        \
      asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x0) : "f"(a), "f"(b)); \
      asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x1) : "f"(a), "f"(b)); \
      asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x2) : "f"(a), "f"(b)); \
      asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x3) : "f"(a), "f"(b)); \
      asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x4) : "f"(a), "f"(b)); \
      asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x5) : "f"(a), "f"(b)); \
      asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x6) : "f"(a), "f"(b)); \
      asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(x7) : "f"(a), "f"(b)); \
    }                                                                        \
    return __float_as_uint((((x0 + x1) + (x2 + x3)) +                       \
                            ((x4 + x5) + (x6 + x7))) * b + a);               \
  }

#define TRASH_INSTANCE(N, BASE)                                              \
  TRASH_FUNCTION(trash_##N, "0f3F80" BASE "01", "0f3F80" BASE "02",        \
                 "0f3F80" BASE "03", "0f3F80" BASE "04",                  \
                 "0f3F80" BASE "05", "0f3F80" BASE "06",                  \
                 "0f3F80" BASE "07", "0f3F80" BASE "08")

TRASH_INSTANCE(00, "00")
TRASH_INSTANCE(01, "01")
TRASH_INSTANCE(02, "02")
TRASH_INSTANCE(03, "03")
TRASH_INSTANCE(04, "04")
TRASH_INSTANCE(05, "05")
TRASH_INSTANCE(06, "06")
TRASH_INSTANCE(07, "07")
TRASH_INSTANCE(08, "08")
TRASH_INSTANCE(09, "09")
TRASH_INSTANCE(10, "0A")
TRASH_INSTANCE(11, "0B")
TRASH_INSTANCE(12, "0C")
TRASH_INSTANCE(13, "0D")
TRASH_INSTANCE(14, "0E")
TRASH_INSTANCE(15, "0F")
TRASH_INSTANCE(16, "10")
TRASH_INSTANCE(17, "11")
TRASH_INSTANCE(18, "12")
TRASH_INSTANCE(19, "13")
TRASH_INSTANCE(20, "14")
TRASH_INSTANCE(21, "15")
TRASH_INSTANCE(22, "16")
TRASH_INSTANCE(23, "17")
TRASH_INSTANCE(24, "18")
TRASH_INSTANCE(25, "19")
TRASH_INSTANCE(26, "1A")
TRASH_INSTANCE(27, "1B")
TRASH_INSTANCE(28, "1C")
TRASH_INSTANCE(29, "1D")
TRASH_INSTANCE(30, "1E")
TRASH_INSTANCE(31, "1F")

#define TRASH_CALL(N) value = trash_##N(value);
#define TRASH_CALLS       \
  TRASH_CALL(00)          \
  TRASH_CALL(01)          \
  TRASH_CALL(02)          \
  TRASH_CALL(03)          \
  TRASH_CALL(04)          \
  TRASH_CALL(05)          \
  TRASH_CALL(06)          \
  TRASH_CALL(07)          \
  TRASH_CALL(08)          \
  TRASH_CALL(09)          \
  TRASH_CALL(10)          \
  TRASH_CALL(11)          \
  TRASH_CALL(12)          \
  TRASH_CALL(13)          \
  TRASH_CALL(14)          \
  TRASH_CALL(15)          \
  TRASH_CALL(16)          \
  TRASH_CALL(17)          \
  TRASH_CALL(18)          \
  TRASH_CALL(19)          \
  TRASH_CALL(20)          \
  TRASH_CALL(21)          \
  TRASH_CALL(22)          \
  TRASH_CALL(23)          \
  TRASH_CALL(24)          \
  TRASH_CALL(25)          \
  TRASH_CALL(26)          \
  TRASH_CALL(27)          \
  TRASH_CALL(28)          \
  TRASH_CALL(29)          \
  TRASH_CALL(30)          \
  TRASH_CALL(31)

#define PROBE_KERNEL(NAME, WARM)                                             \
  extern "C" __global__ void NAME(std::uint32_t seed,                        \
                                    unsigned long long* cycles,                \
                                    std::uint32_t* sink) {                     \
    std::uint32_t value = seed;                                               \
    RETAIN_TINY_FUNCTIONS                                                     \
    TRASH_CALLS                                                               \
    WARM();                                                                    \
    const unsigned long long begin = probe_clock();                           \
    line_slot_01();                                                            \
    const unsigned long long end = probe_clock();                             \
    if (threadIdx.x == 0) {                                                    \
      *cycles = end - begin;                                                   \
      *sink = value;                                                           \
    }                                                                          \
  }

PROBE_KERNEL(icache_line_hot, line_slot_01)
PROBE_KERNEL(icache_line_plus_32, line_slot_02)
PROBE_KERNEL(icache_line_plus_64, line_slot_03)
PROBE_KERNEL(icache_line_plus_128, line_slot_05)

void run_point(const char* name, const void* kernel, unsigned long long* cycles,
               std::uint32_t* sink) {
  std::uint32_t seed = 17u;
  void* arguments[] = {&seed, &cycles, &sink};
  require(cudaLaunchKernel(kernel, dim3(1), dim3(32), arguments, 0, nullptr),
          "icache line launch");
  require(cudaDeviceSynchronize(), "icache line synchronize");
  for (int repetition = 0; repetition < kRepetitions; ++repetition) {
    require(cudaLaunchKernel(kernel, dim3(1), dim3(32), arguments, 0, nullptr),
            "icache line launch");
    unsigned long long elapsed = 0;
    require(cudaMemcpy(&elapsed, cycles, sizeof(elapsed), cudaMemcpyDeviceToHost),
            "copy elapsed cycles");
    std::printf("point=%s repetition=%d cycles=%llu\n", name, repetition, elapsed);
  }
}

}  // namespace

int main() {
  unsigned long long* cycles = nullptr;
  std::uint32_t* sink = nullptr;
  require(cudaMalloc(&cycles, sizeof(*cycles)), "allocate cycles");
  require(cudaMalloc(&sink, sizeof(*sink)), "allocate sink");

#define RUN_POINT(NAME)                                                                    \
  run_point(#NAME, reinterpret_cast<const void*>(icache_line_##NAME), cycles, sink)
  RUN_POINT(hot);
  RUN_POINT(plus_32);
  RUN_POINT(plus_64);
  RUN_POINT(plus_128);
#undef RUN_POINT

  cudaFree(sink);
  cudaFree(cycles);
  return 0;
}
