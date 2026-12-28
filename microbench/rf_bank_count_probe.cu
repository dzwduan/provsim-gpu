// Tests whether physical register number modulo two or modulo four predicts
// register-file read throughput. Final classifications come from stored SASS.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr unsigned kThreads = 32;
constexpr unsigned kTrials = 15;
constexpr unsigned kPasses = 256;
constexpr unsigned kInstructionsPerBody = 8;
constexpr unsigned kBodiesPerPass = 16;
constexpr unsigned kOperations =
    kPasses * kInstructionsPerBody * kBodiesPerPass;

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

#define RF_REPEAT_2(BODY) BODY BODY
#define RF_REPEAT_4(BODY) RF_REPEAT_2(BODY) RF_REPEAT_2(BODY)
#define RF_REPEAT_8(BODY) RF_REPEAT_4(BODY) RF_REPEAT_4(BODY)
#define RF_REPEAT_16(BODY) RF_REPEAT_8(BODY) RF_REPEAT_8(BODY)

#define RF_FLOAT_STATE                                                                 \
  const unsigned base = threadIdx.x * 24;                                             \
  float x0 = __uint_as_float(input[base + 0]);                                        \
  float x1 = __uint_as_float(input[base + 1]);                                        \
  float x2 = __uint_as_float(input[base + 2]);                                        \
  float x3 = __uint_as_float(input[base + 3]);                                        \
  float x4 = __uint_as_float(input[base + 4]);                                        \
  float x5 = __uint_as_float(input[base + 5]);                                        \
  float x6 = __uint_as_float(input[base + 6]);                                        \
  float x7 = __uint_as_float(input[base + 7]);                                        \
  float y0 = __uint_as_float(input[base + 8]);                                        \
  float y1 = __uint_as_float(input[base + 9]);                                        \
  float y2 = __uint_as_float(input[base + 10]);                                       \
  float y3 = __uint_as_float(input[base + 11]);                                       \
  float y4 = __uint_as_float(input[base + 12]);                                       \
  float y5 = __uint_as_float(input[base + 13]);                                       \
  float y6 = __uint_as_float(input[base + 14]);                                       \
  float y7 = __uint_as_float(input[base + 15]);                                       \
  float a0 = __uint_as_float(input[base + 16]);                                       \
  float a1 = __uint_as_float(input[base + 17]);                                       \
  float a2 = __uint_as_float(input[base + 18]);                                       \
  float a3 = __uint_as_float(input[base + 19]);                                       \
  float a4 = __uint_as_float(input[base + 20]);                                       \
  float a5 = __uint_as_float(input[base + 21]);                                       \
  float a6 = __uint_as_float(input[base + 22]);                                       \
  float a7 = __uint_as_float(input[base + 23])

#define RF_INTEGER_STATE                                                               \
  const unsigned base = threadIdx.x * 24;                                             \
  unsigned x0 = input[base + 0];                                                       \
  unsigned x1 = input[base + 1];                                                       \
  unsigned x2 = input[base + 2];                                                       \
  unsigned x3 = input[base + 3];                                                       \
  unsigned x4 = input[base + 4];                                                       \
  unsigned x5 = input[base + 5];                                                       \
  unsigned x6 = input[base + 6];                                                       \
  unsigned x7 = input[base + 7];                                                       \
  unsigned y0 = input[base + 8];                                                       \
  unsigned y1 = input[base + 9];                                                       \
  unsigned y2 = input[base + 10];                                                      \
  unsigned y3 = input[base + 11];                                                      \
  unsigned y4 = input[base + 12];                                                      \
  unsigned y5 = input[base + 13];                                                      \
  unsigned y6 = input[base + 14];                                                      \
  unsigned y7 = input[base + 15];                                                      \
  unsigned a0 = input[base + 16];                                                      \
  unsigned a1 = input[base + 17];                                                      \
  unsigned a2 = input[base + 18];                                                      \
  unsigned a3 = input[base + 19];                                                      \
  unsigned a4 = input[base + 20];                                                      \
  unsigned a5 = input[base + 21];                                                      \
  unsigned a6 = input[base + 22];                                                      \
  unsigned a7 = input[base + 23]

#define RF_FFMA(A, X, Y) \
  asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(A) : "f"(X), "f"(Y))
#define RF_IMAD(A, X, Y) \
  asm volatile("mad.lo.u32 %0, %1, %2, %0;" : "+r"(A) : "r"(X), "r"(Y))

#define RF_BODY_0(OP)                                                                  \
  OP(a0, x0, y0); OP(a1, x1, y1); OP(a2, x2, y2); OP(a3, x3, y3);                    \
  OP(a4, x4, y4); OP(a5, x5, y5); OP(a6, x6, y6); OP(a7, x7, y7);
#define RF_BODY_1(OP)                                                                  \
  OP(a0, x0, y1); OP(a1, x1, y2); OP(a2, x2, y3); OP(a3, x3, y4);                    \
  OP(a4, x4, y5); OP(a5, x5, y6); OP(a6, x6, y7); OP(a7, x7, y0);
#define RF_BODY_5(OP)                                                                  \
  OP(a0, x1, x2); OP(a1, x5, x6); OP(a2, y1, y2); OP(a3, y5, y6);                    \
  OP(a4, x1, x2); OP(a5, x5, x6); OP(a6, y1, y2); OP(a7, y5, y6);
#define RF_BODY_6(OP)                                                                  \
  OP(a0, x3, x0); OP(a1, y0, x4); OP(a2, y3, x7); OP(a3, y7, y4);                    \
  OP(a4, x3, x0); OP(a5, y0, x4); OP(a6, y3, x7); OP(a7, y7, y4);
#define RF_DEFINE_FFMA_KERNEL(ID)                                                       \
  extern "C" __global__ void rf_bank_ffma_##ID(const unsigned* input,                 \
                                                  unsigned long long* elapsed,          \
                                                  unsigned* sink) {                     \
    RF_FLOAT_STATE;                                                                    \
    const unsigned long long begin = probe_clock();                                    \
    _Pragma("unroll 1") for (unsigned pass = 0; pass < kPasses; ++pass) {              \
      RF_REPEAT_16(RF_BODY_##ID(RF_FFMA))                                              \
    }                                                                                  \
    const unsigned long long end = probe_clock();                                      \
    sink[threadIdx.x] = __float_as_uint(                                               \
        a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 +                                      \
        x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7 +                                      \
        y0 + y1 + y2 + y3 + y4 + y5 + y6 + y7);                                       \
    if (threadIdx.x == 0) *elapsed = end - begin;                                      \
  }

#define RF_DEFINE_IMAD_KERNEL(ID)                                                       \
  extern "C" __global__ void rf_bank_imad_##ID(const unsigned* input,                 \
                                                  unsigned long long* elapsed,          \
                                                  unsigned* sink) {                     \
    RF_INTEGER_STATE;                                                                  \
    const unsigned long long begin = probe_clock();                                    \
    _Pragma("unroll 1") for (unsigned pass = 0; pass < kPasses; ++pass) {              \
      RF_REPEAT_16(RF_BODY_##ID(RF_IMAD))                                              \
    }                                                                                  \
    const unsigned long long end = probe_clock();                                      \
    sink[threadIdx.x] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 +                      \
                         x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7 +                      \
                         y0 + y1 + y2 + y3 + y4 + y5 + y6 + y7;                        \
    if (threadIdx.x == 0) *elapsed = end - begin;                                      \
  }

RF_DEFINE_FFMA_KERNEL(0)
RF_DEFINE_FFMA_KERNEL(1)
RF_DEFINE_FFMA_KERNEL(5)
RF_DEFINE_FFMA_KERNEL(6)

RF_DEFINE_IMAD_KERNEL(0)
RF_DEFINE_IMAD_KERNEL(6)

using Probe = void (*)(const unsigned*, unsigned long long*, unsigned*);

struct ProbeEntry {
  const char* instruction;
  unsigned variant;
  Probe kernel;
};

const ProbeEntry kProbes[] = {
    {"ffma", 0, rf_bank_ffma_0}, {"ffma", 1, rf_bank_ffma_1},
    {"ffma", 5, rf_bank_ffma_5}, {"ffma", 6, rf_bank_ffma_6},
    {"imad", 0, rf_bank_imad_0}, {"imad", 6, rf_bank_imad_6},
};

}  // namespace

int main() {
  require(cudaSetDevice(0), "cudaSetDevice");
  cudaDeviceProp properties = {};
  require(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties");

  std::vector<unsigned> host(kThreads * 24);
  for (unsigned index = 0; index < host.size(); ++index) {
    host[index] = 0x3f000001u + index * 17u;
  }
  unsigned* input = nullptr;
  unsigned* sink = nullptr;
  unsigned long long* elapsed = nullptr;
  require(cudaMalloc(&input, host.size() * sizeof(host[0])), "cudaMalloc input");
  require(cudaMalloc(&sink, kThreads * sizeof(*sink)), "cudaMalloc sink");
  require(cudaMalloc(&elapsed, sizeof(*elapsed)), "cudaMalloc elapsed");
  require(cudaMemcpy(input, host.data(), host.size() * sizeof(host[0]),
                     cudaMemcpyHostToDevice),
          "cudaMemcpy input");

  std::printf("gpu=%s sm=%d.%d trials=%u operations=%u\n", properties.name,
              properties.major, properties.minor, kTrials, kOperations);
  std::printf("instruction,variant,min_cycles_per_instruction,"
              "median_cycles_per_instruction,max_cycles_per_instruction,samples\n");
  for (const ProbeEntry& probe : kProbes) {
    std::vector<unsigned long long> samples;
    for (unsigned trial = 0; trial < kTrials; ++trial) {
      probe.kernel<<<1, kThreads>>>(input, elapsed, sink);
      require(cudaGetLastError(), "probe launch");
      unsigned long long value = 0;
      require(cudaMemcpy(&value, elapsed, sizeof(value), cudaMemcpyDeviceToHost),
              "cudaMemcpy elapsed");
      samples.push_back(value);
    }
    std::sort(samples.begin(), samples.end());
    const double scale = static_cast<double>(kOperations);
    std::printf("%s,%u,%.6f,%.6f,%.6f,", probe.instruction, probe.variant,
                samples.front() / scale, samples[samples.size() / 2] / scale,
                samples.back() / scale);
    for (unsigned index = 0; index < samples.size(); ++index) {
      std::printf("%s%llu", index == 0 ? "" : ";",
                  static_cast<unsigned long long>(samples[index]));
    }
    std::printf("\n");
  }

  cudaFree(elapsed);
  cudaFree(sink);
  cudaFree(input);
  return 0;
}
