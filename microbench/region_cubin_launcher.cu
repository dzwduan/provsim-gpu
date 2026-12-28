// Driver-API launcher for the rewritten frontend and uniform-seat cubins.
//
// scripts/frontend-rewrite-campaign.py rewrites the timed region of a template
// cubin and checks the result with cuobjdump before it reaches this program, so
// the executed device image is exactly the file named on the command line. Every
// kernel it launches has the signature
//
//     (uint32_t seed, int passes, unsigned long long* cycles, uint32_t* sink)
//
// and writes one cycle count per warp. The program reports the clock-lock
// attempt in the format of microbench/clock_lock.h; the cycle counts are SM
// clocks whether or not the lock succeeds.

#include <cuda.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "clock_lock.h"

namespace {

void check(CUresult result, const char* operation) {
  if (result == CUDA_SUCCESS) {
    return;
  }
  const char* text = nullptr;
  cuGetErrorString(result, &text);
  std::fprintf(stderr, "%s: %s\n", operation, text == nullptr ? "unknown CUDA error" : text);
  std::exit(1);
}

constexpr int kWarmups = 2;

int parse_positive(const char* text, const char* what) {
  char* end = nullptr;
  const long value = std::strtol(text, &end, 10);
  if (end == text || *end != '\0' || value <= 0 || value > (1L << 24)) {
    std::fprintf(stderr, "%s must be a positive integer: %s\n", what, text);
    std::exit(2);
  }
  return static_cast<int>(value);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 7) {
    std::fprintf(stderr,
                 "usage: region-cubin-launcher CUBIN KERNEL THREADS PASSES REPETITIONS LABEL\n");
    return 2;
  }
  const char* image = argv[1];
  const char* kernel = argv[2];
  const int threads = parse_positive(argv[3], "THREADS");
  int passes = parse_positive(argv[4], "PASSES");
  const int repetitions = parse_positive(argv[5], "REPETITIONS");
  const char* label = argv[6];
  if (threads % 32 != 0 || threads > 1024) {
    std::fprintf(stderr, "THREADS must be a multiple of 32 no larger than 1024\n");
    return 2;
  }
  const int warps = threads / 32;

  check(cuInit(0), "cuInit");
  CUdevice device = 0;
  check(cuDeviceGet(&device, 0), "cuDeviceGet");
  char bus_id[32] = {};
  check(cuDeviceGetPCIBusId(bus_id, sizeof(bus_id), device), "cuDeviceGetPCIBusId");
  std::string behaviour;
  const bool locked = nvarchsim::microbench::lock_clocks(bus_id, &behaviour);
  // nvidia-smi's refusal text spans several lines; keep the record on one.
  for (char& c : behaviour) {
    if (c == '\n' || c == '\r') c = ' ';
  }
  std::printf("clock=%s\n", behaviour.c_str());

  CUcontext context = nullptr;
  check(cuCtxCreate(&context, 0, device), "cuCtxCreate");
  CUmodule module = nullptr;
  check(cuModuleLoad(&module, image), "cuModuleLoad");
  CUfunction function = nullptr;
  check(cuModuleGetFunction(&function, module, kernel), "cuModuleGetFunction");

  CUdeviceptr cycles = 0;
  CUdeviceptr sink = 0;
  check(cuMemAlloc(&cycles, static_cast<std::size_t>(warps) * sizeof(unsigned long long)),
        "cuMemAlloc cycles");
  check(cuMemAlloc(&sink, static_cast<std::size_t>(threads) * sizeof(std::uint32_t)),
        "cuMemAlloc sink");

  std::uint32_t seed = 0x9e3779b9u;
  void* arguments[] = {&seed, &passes, &cycles, &sink};
  std::vector<unsigned long long> values(static_cast<std::size_t>(warps));
  for (int launch = 0; launch < kWarmups + repetitions; ++launch) {
    check(cuMemsetD8(cycles, 0, values.size() * sizeof(unsigned long long)), "cuMemsetD8");
    check(cuLaunchKernel(function, 1, 1, 1, static_cast<unsigned>(threads), 1, 1, 0, nullptr,
                         arguments, nullptr),
          "cuLaunchKernel");
    check(cuCtxSynchronize(), "cuCtxSynchronize");
    if (launch < kWarmups) {
      continue;
    }
    check(cuMemcpyDtoH(values.data(), cycles, values.size() * sizeof(unsigned long long)),
          "cuMemcpyDtoH");
    for (int warp = 0; warp < warps; ++warp) {
      std::printf("label=%s kernel=%s passes=%d repetition=%d warp=%d cycles=%llu\n", label,
                  kernel, passes, launch - kWarmups, warp, values[static_cast<std::size_t>(warp)]);
    }
  }

  check(cuMemFree(sink), "cuMemFree sink");
  check(cuMemFree(cycles), "cuMemFree cycles");
  check(cuModuleUnload(module), "cuModuleUnload");
  check(cuCtxDestroy(context), "cuCtxDestroy");
  if (locked) {
    nvarchsim::microbench::reset_clocks(bus_id);
  }
  return 0;
}
