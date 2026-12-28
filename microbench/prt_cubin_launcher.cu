// Driver-API launcher for a PRT probe cubin.
//
// The cubin may have SASS control fields patched after cuobjdump validation.
// Loading it through the Driver API avoids rebuilding or relinking the host
// executable and makes the executed device image explicit in the campaign.

#include <cuda.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

constexpr unsigned kMinAccesses = 60;
constexpr unsigned kMaxAccesses = 68;
constexpr unsigned kThreads = 640;
constexpr unsigned kLineWords = 128 / sizeof(std::uint32_t);
constexpr unsigned kWarmups = 3;
constexpr unsigned kRepetitions = 15;

void check(CUresult result, const char* operation) {
  if (result == CUDA_SUCCESS) {
    return;
  }
  const char* text = nullptr;
  cuGetErrorString(result, &text);
  std::fprintf(stderr, "%s: %s\n", operation,
               text == nullptr ? "unknown CUDA error" : text);
  std::exit(1);
}

const char* kernel_name(bool l1) {
  return l1 ? "prt_capacity_l1" : "prt_capacity_l2";
}

unsigned parse_accesses(const char* text) {
  char* end = nullptr;
  const unsigned long value = std::strtoul(text, &end, 10);
  if (end == text || *end != '\0' || value < kMinAccesses ||
      value > kMaxAccesses) {
    return 0;
  }
  return static_cast<unsigned>(value);
}

void launch(CUfunction function, CUdeviceptr lines, unsigned access_count,
            CUdeviceptr elapsed, CUdeviceptr sink) {
  void* arguments[] = {&lines, &access_count, &elapsed, &sink};
  check(cuLaunchKernel(function, 1, 1, 1, kThreads, 1, 1, 0, nullptr,
                       arguments, nullptr),
        "cuLaunchKernel");
  check(cuCtxSynchronize(), "cuCtxSynchronize");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 4 && argc != 5) {
    std::fprintf(stderr,
                 "usage: prt-cubin-launcher CUBIN l1|l2 ACCESS_COUNT [LABEL]\n");
    return 2;
  }
  const bool l1 = std::strcmp(argv[2], "l1") == 0;
  const bool l2 = std::strcmp(argv[2], "l2") == 0;
  const unsigned access_count = parse_accesses(argv[3]);
  if ((!l1 && !l2) || access_count == 0) {
    std::fprintf(stderr, "mode must be l1 or l2 and ACCESS_COUNT must be in 60..68\n");
    return 2;
  }
  const char* label = argc == 5 ? argv[4] : "patched";

  check(cuInit(0), "cuInit");
  CUdevice device = 0;
  check(cuDeviceGet(&device, 0), "cuDeviceGet");
  CUcontext context = nullptr;
  check(cuCtxCreate(&context, 0, device), "cuCtxCreate");

  CUmodule module = nullptr;
  check(cuModuleLoad(&module, argv[1]), "cuModuleLoad");
  CUfunction function = nullptr;
  check(cuModuleGetFunction(&function, module, kernel_name(l1)),
        "cuModuleGetFunction");

  const std::size_t line_count =
      static_cast<std::size_t>(kMaxAccesses) * kLineWords;
  CUdeviceptr lines = 0;
  CUdeviceptr elapsed = 0;
  CUdeviceptr sink = 0;
  check(cuMemAlloc(&lines, line_count * sizeof(std::uint32_t)),
        "cuMemAlloc lines");
  check(cuMemAlloc(&elapsed, sizeof(std::uint64_t)),
        "cuMemAlloc elapsed");
  check(cuMemAlloc(&sink, sizeof(std::uint32_t)), "cuMemAlloc sink");
  check(cuMemsetD32(lines, 1, line_count), "cuMemsetD32 lines");
  std::printf("image=%s mode=%s accesses=%u label=%s\n", argv[1], argv[2],
              access_count, label);

  for (unsigned trial = 0; trial < kWarmups + kRepetitions; ++trial) {
    launch(function, lines, access_count, elapsed, sink);
    std::uint64_t cycles = 0;
    check(cuMemcpyDtoH(&cycles, elapsed, sizeof(cycles)),
          "cuMemcpyDtoH elapsed");
    if (trial >= kWarmups) {
      std::printf("mode=%s accesses=%u repetition=%u cycles=%llu\n",
                  argv[2], access_count, trial - kWarmups,
                  static_cast<unsigned long long>(cycles));
    }
  }

  check(cuMemFree(sink), "cuMemFree sink");
  check(cuMemFree(elapsed), "cuMemFree elapsed");
  check(cuMemFree(lines), "cuMemFree lines");
  check(cuModuleUnload(module), "cuModuleUnload");
  check(cuCtxDestroy(context), "cuCtxDestroy");
  return 0;
}
