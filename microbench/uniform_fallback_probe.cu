// Exact-base uniform fallback candidates for RTX 4090. Source expressions are
// only requests to ptxas: the campaign accepts a result solely when retained
// sm_89 SASS contains the requested extra base opcode and no other extra
// uniform opcode between the target clock pair.

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

constexpr unsigned kWarmups = 3;
constexpr unsigned kRepetitions = 15;

enum class Form : unsigned {
  S2ur,
  Uimad,
  Uisetp,
  Ulea,
  Ulop3,
  Umov,
  Usel,
  Ushf,
  Count,
};

constexpr unsigned kFormCount = static_cast<unsigned>(Form::Count);
constexpr const char* kFormNames[kFormCount] = {
    "s2ur", "uimad", "uisetp", "ulea", "ulop3", "umov", "usel", "ushf",
};

void require(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) {
    return;
  }
  std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
  std::exit(1);
}

__device__ __forceinline__ unsigned long long probe_clock() {
  unsigned long long now;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(now)::"memory");
  return now;
}

template <int Slot>
__device__ __forceinline__ std::uint32_t special_value() {
  std::uint32_t value;
  if constexpr (Slot == 0) asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(value));
  if constexpr (Slot == 1) asm volatile("mov.u32 %0, %%ctaid.y;" : "=r"(value));
  if constexpr (Slot == 2) asm volatile("mov.u32 %0, %%ctaid.z;" : "=r"(value));
  if constexpr (Slot == 3) asm volatile("mov.u32 %0, %%ntid.x;" : "=r"(value));
  if constexpr (Slot == 4) asm volatile("mov.u32 %0, %%ntid.y;" : "=r"(value));
  if constexpr (Slot == 5) asm volatile("mov.u32 %0, %%ntid.z;" : "=r"(value));
  if constexpr (Slot == 6) asm volatile("mov.u32 %0, %%nctaid.x;" : "=r"(value));
  if constexpr (Slot == 7) asm volatile("mov.u32 %0, %%nctaid.y;" : "=r"(value));
  return value;
}

__device__ __forceinline__ std::uint32_t move_candidate(std::uint32_t value) {
  std::uint32_t copied;
  asm volatile("mov.u32 %0, %1;" : "=r"(copied) : "r"(value));
  return copied;
}

struct Prepared {
  std::uint32_t odd_multiplier;
  std::uint32_t addend;
  std::uint32_t threshold;
  std::uint32_t alternate;
  std::uint32_t lea_delta;
  std::uint32_t mask;
  std::uint32_t shift;
  std::uint32_t s2ur_control;
  bool choose;
};

template <Form Target, int Slot>
__device__ __forceinline__ std::uint32_t control_step(
    std::uint32_t value, const Prepared& prepared) {
  if constexpr (Target == Form::S2ur) {
    return __popc(value ^ prepared.s2ur_control);
  }
  if constexpr (Target == Form::Uisetp) {
    return __popc(prepared.choose ? value : prepared.alternate);
  }
  return __popc(value);
}

template <Form Target, int Slot>
__device__ __forceinline__ std::uint32_t target_step(
    std::uint32_t value, const Prepared& prepared) {
  if constexpr (Target == Form::S2ur) {
    return __popc(value ^ special_value<Slot>());
  }
  if constexpr (Target == Form::Uimad) {
    return __popc(value * prepared.odd_multiplier + prepared.addend);
  }
  if constexpr (Target == Form::Uisetp) {
    const bool selected = value < prepared.threshold;
    return __popc(selected ? value : prepared.alternate);
  }
  if constexpr (Target == Form::Ulea) {
    return __popc(value + prepared.lea_delta);
  }
  if constexpr (Target == Form::Ulop3) {
    return __popc((value & prepared.mask) | (~value & prepared.alternate));
  }
  if constexpr (Target == Form::Umov) {
    return __popc(move_candidate(value));
  }
  if constexpr (Target == Form::Usel) {
    return __popc(prepared.choose ? value : prepared.alternate);
  }
  return __popc(__funnelshift_l(value, prepared.mask, prepared.shift));
}

#define APPLY_EIGHT(STEP, TARGET, VALUES, PREPARED)                                    \
  VALUES[0] = STEP<TARGET, 0>(VALUES[0], PREPARED);                                    \
  VALUES[1] = STEP<TARGET, 1>(VALUES[1], PREPARED);                                    \
  VALUES[2] = STEP<TARGET, 2>(VALUES[2], PREPARED);                                    \
  VALUES[3] = STEP<TARGET, 3>(VALUES[3], PREPARED);                                    \
  VALUES[4] = STEP<TARGET, 4>(VALUES[4], PREPARED);                                    \
  VALUES[5] = STEP<TARGET, 5>(VALUES[5], PREPARED);                                    \
  VALUES[6] = STEP<TARGET, 6>(VALUES[6], PREPARED);                                    \
  VALUES[7] = STEP<TARGET, 7>(VALUES[7], PREPARED)

#define APPLY_CHAIN(STEP, TARGET, VALUE, PREPARED)                                      \
  VALUE = STEP<TARGET, 0>(VALUE, PREPARED);                                            \
  VALUE = STEP<TARGET, 1>(VALUE, PREPARED);                                            \
  VALUE = STEP<TARGET, 2>(VALUE, PREPARED);                                            \
  VALUE = STEP<TARGET, 3>(VALUE, PREPARED);                                            \
  VALUE = STEP<TARGET, 4>(VALUE, PREPARED);                                            \
  VALUE = STEP<TARGET, 5>(VALUE, PREPARED);                                            \
  VALUE = STEP<TARGET, 6>(VALUE, PREPARED);                                            \
  VALUE = STEP<TARGET, 7>(VALUE, PREPARED)

template <Form Target, bool Throughput, unsigned Passes>
__device__ __forceinline__ void run_probe(std::uint32_t seed, std::uint32_t salt,
                                          unsigned shift, std::uint32_t selector,
                                          unsigned long long* cycles, std::uint32_t* sink) {
  std::uint32_t control[8];
  std::uint32_t measured[8];
#pragma unroll
  for (int index = 0; index < 8; ++index) {
    const std::uint32_t initial = seed + static_cast<std::uint32_t>(index * 0x10203u);
    control[index] = initial;
    measured[index] = initial;
  }
  Prepared prepared;
  prepared.odd_multiplier = salt | 1u;
  prepared.addend = salt + 0x9e3779b9u;
  prepared.threshold = salt + 7u;
  prepared.alternate = salt ^ 0xa5a55a5au;
  prepared.lea_delta = salt << 2u;
  prepared.mask = salt ^ 0x7f4a7c15u;
  prepared.shift = shift & 31u;
  prepared.s2ur_control = selector ^ 0x10203u;
  prepared.choose = selector < salt;
  std::uint32_t prepared_fence =
      prepared.odd_multiplier + prepared.addend + prepared.threshold + prepared.alternate +
      prepared.lea_delta + prepared.mask + prepared.shift + prepared.s2ur_control +
      static_cast<std::uint32_t>(prepared.choose);
  asm volatile("" : "+r"(prepared_fence)::"memory");

  const unsigned long long control_begin = probe_clock();
#pragma unroll 1
  for (unsigned pass = 0; pass < Passes; ++pass) {
    if constexpr (Throughput) {
      APPLY_EIGHT(control_step, Target, control, prepared);
    } else {
      APPLY_CHAIN(control_step, Target, control[0], prepared);
    }
  }
  const unsigned long long control_end = probe_clock();

  const unsigned long long target_begin = probe_clock();
#pragma unroll 1
  for (unsigned pass = 0; pass < Passes; ++pass) {
    if constexpr (Throughput) {
      APPLY_EIGHT(target_step, Target, measured, prepared);
    } else {
      APPLY_CHAIN(target_step, Target, measured[0], prepared);
    }
  }
  const unsigned long long target_end = probe_clock();

  std::uint32_t total = 0;
#pragma unroll
  for (int index = 0; index < 8; ++index) {
    total += control[index] + measured[index];
  }
  sink[0] = total;
  cycles[0] = control_end - control_begin;
  cycles[1] = target_end - target_begin;
}

#define DEFINE_ENTRY(NAME, FORM, STYLE, THROUGHPUT, PASSES)                            \
  extern "C" __global__ void uniform_##NAME##_##STYLE##_##PASSES(                     \
      std::uint32_t seed, std::uint32_t salt, unsigned shift, std::uint32_t selector,  \
      unsigned long long* cycles, std::uint32_t* sink) {                               \
    run_probe<Form::FORM, THROUGHPUT, PASSES>(seed, salt, shift, selector, cycles,     \
                                               sink);                                   \
  }

#define DEFINE_STYLE(NAME, FORM, STYLE, THROUGHPUT)          \
  DEFINE_ENTRY(NAME, FORM, STYLE, THROUGHPUT, 64)            \
  DEFINE_ENTRY(NAME, FORM, STYLE, THROUGHPUT, 128)           \
  DEFINE_ENTRY(NAME, FORM, STYLE, THROUGHPUT, 192)

#define DEFINE_FORM(NAME, FORM)                    \
  DEFINE_STYLE(NAME, FORM, dependency, false)      \
  DEFINE_STYLE(NAME, FORM, throughput, true)

DEFINE_FORM(s2ur, S2ur)
DEFINE_FORM(uimad, Uimad)
DEFINE_FORM(uisetp, Uisetp)
DEFINE_FORM(ulea, Ulea)
DEFINE_FORM(ulop3, Ulop3)
DEFINE_FORM(umov, Umov)
DEFINE_FORM(usel, Usel)
DEFINE_FORM(ushf, Ushf)

#undef DEFINE_FORM
#undef DEFINE_STYLE
#undef DEFINE_ENTRY
#undef APPLY_CHAIN
#undef APPLY_EIGHT

using Probe = void (*)(std::uint32_t, std::uint32_t, unsigned, std::uint32_t,
                       unsigned long long*, std::uint32_t*);

struct ProbePoints {
  Probe pass64;
  Probe pass128;
  Probe pass192;
};

const ProbePoints kDependency[kFormCount] = {
    {uniform_s2ur_dependency_64, uniform_s2ur_dependency_128,
     uniform_s2ur_dependency_192},
    {uniform_uimad_dependency_64, uniform_uimad_dependency_128,
     uniform_uimad_dependency_192},
    {uniform_uisetp_dependency_64, uniform_uisetp_dependency_128,
     uniform_uisetp_dependency_192},
    {uniform_ulea_dependency_64, uniform_ulea_dependency_128,
     uniform_ulea_dependency_192},
    {uniform_ulop3_dependency_64, uniform_ulop3_dependency_128,
     uniform_ulop3_dependency_192},
    {uniform_umov_dependency_64, uniform_umov_dependency_128,
     uniform_umov_dependency_192},
    {uniform_usel_dependency_64, uniform_usel_dependency_128,
     uniform_usel_dependency_192},
    {uniform_ushf_dependency_64, uniform_ushf_dependency_128,
     uniform_ushf_dependency_192},
};

const ProbePoints kThroughput[kFormCount] = {
    {uniform_s2ur_throughput_64, uniform_s2ur_throughput_128,
     uniform_s2ur_throughput_192},
    {uniform_uimad_throughput_64, uniform_uimad_throughput_128,
     uniform_uimad_throughput_192},
    {uniform_uisetp_throughput_64, uniform_uisetp_throughput_128,
     uniform_uisetp_throughput_192},
    {uniform_ulea_throughput_64, uniform_ulea_throughput_128,
     uniform_ulea_throughput_192},
    {uniform_ulop3_throughput_64, uniform_ulop3_throughput_128,
     uniform_ulop3_throughput_192},
    {uniform_umov_throughput_64, uniform_umov_throughput_128,
     uniform_umov_throughput_192},
    {uniform_usel_throughput_64, uniform_usel_throughput_128,
     uniform_usel_throughput_192},
    {uniform_ushf_throughput_64, uniform_ushf_throughput_128,
     uniform_ushf_throughput_192},
};

int form_index(const char* name) {
  for (unsigned index = 0; index < kFormCount; ++index) {
    if (std::strcmp(name, kFormNames[index]) == 0) return static_cast<int>(index);
  }
  return -1;
}

unsigned parse_passes(const char* text) {
  char* end = nullptr;
  const unsigned long value = std::strtoul(text, &end, 10);
  if (end == text || *end != '\0' || (value != 64 && value != 128 && value != 192)) {
    return 0;
  }
  return static_cast<unsigned>(value);
}

Probe probe_for_passes(const ProbePoints& probes, unsigned passes) {
  if (passes == 64) return probes.pass64;
  if (passes == 128) return probes.pass128;
  return probes.pass192;
}

void launch(Probe probe, std::uint32_t seed, std::uint32_t salt, unsigned shift,
            std::uint32_t selector, unsigned long long* cycles, std::uint32_t* sink) {
  void* arguments[] = {&seed, &salt, &shift, &selector, &cycles, &sink};
  require(cudaLaunchKernel(reinterpret_cast<const void*>(probe), dim3(1), dim3(1),
                           arguments, 0, nullptr),
          "uniform fallback probe launch");
  require(cudaDeviceSynchronize(), "uniform fallback probe synchronize");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) {
    std::fprintf(stderr,
                 "usage: uniform-fallback-probe FORM dependency|throughput 64|128|192\n");
    return 2;
  }
  const int form = form_index(argv[1]);
  const bool dependency = std::strcmp(argv[2], "dependency") == 0;
  const bool throughput = std::strcmp(argv[2], "throughput") == 0;
  const unsigned passes = parse_passes(argv[3]);
  if (form < 0 || (!dependency && !throughput) || passes == 0) {
    std::fprintf(stderr, "unknown form/style or invalid pass count\n");
    return 2;
  }

  unsigned long long* device_cycles = nullptr;
  std::uint32_t* device_sink = nullptr;
  require(cudaMalloc(&device_cycles, 2 * sizeof(*device_cycles)), "cudaMalloc cycles");
  require(cudaMalloc(&device_sink, sizeof(*device_sink)), "cudaMalloc sink");
  const ProbePoints& points = (dependency ? kDependency : kThroughput)[form];
  const Probe probe = probe_for_passes(points, passes);

  for (unsigned trial = 0; trial < kWarmups + kRepetitions; ++trial) {
    const std::uint32_t seed = 0x1234567u + trial * 0x10203u;
    const std::uint32_t salt = 0x9e3779b9u + trial * 0x10001u;
    launch(probe, seed, salt, 7u + trial, trial ^ 0x55u, device_cycles, device_sink);
    unsigned long long sample[2] = {};
    require(cudaMemcpy(sample, device_cycles, sizeof(sample), cudaMemcpyDeviceToHost),
            "cudaMemcpy cycles");
    if (trial >= kWarmups) {
      std::printf(
          "form=%s style=%s passes=%u repetition=%u control_cycles=%llu "
          "target_cycles=%llu delta_cycles=%lld\n",
          argv[1], argv[2], passes, trial - kWarmups, sample[0], sample[1],
          static_cast<long long>(sample[1]) - static_cast<long long>(sample[0]));
    }
  }

  cudaFree(device_sink);
  cudaFree(device_cycles);
  return 0;
}
