// Driver-API launcher for the stall-patched LSU front-end cubin.

#include <cuda.h>

#include <cstdio>
#include <cstdlib>
#include <limits>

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

constexpr int kFirstLoads = 0;
constexpr int kLastLoads = 32;
constexpr int kWarmups = 2;
constexpr int kSamples = 5;

const char* function_name(int loads) {
  static char name[64];
  std::snprintf(name, sizeof(name), "_Z9burst_ldgILi%dEEvPxPKf", loads);
  return name;
}

long long launch(CUmodule module, CUdeviceptr output, CUdeviceptr source, int loads) {
  CUfunction function = nullptr;
  check(cuModuleGetFunction(&function, module, function_name(loads)), "cuModuleGetFunction");
  void* arguments[] = {&output, &source};
  check(cuLaunchKernel(function, 1, 1, 1, 32, 1, 1, 0, nullptr, arguments, nullptr),
        "cuLaunchKernel");
  check(cuCtxSynchronize(), "cuCtxSynchronize");
  long long values[2] = {};
  check(cuMemcpyDtoH(values, output, sizeof(values)), "cuMemcpyDtoH");
  if (values[1] == std::numeric_limits<long long>::min()) {
    std::fprintf(stderr, "checksum sentinel reached at loads=%d\n", loads);
    std::exit(1);
  }
  return values[0];
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2 && argc != 3) {
    std::fprintf(stderr, "usage: lsu-frontend-launcher CUBIN [LABEL]\n");
    return 2;
  }
  const char* label = argc == 3 ? argv[2] : "variant";

  check(cuInit(0), "cuInit");
  CUdevice device = 0;
  check(cuDeviceGet(&device, 0), "cuDeviceGet");
  CUcontext context = nullptr;
  check(cuCtxCreate(&context, 0, device), "cuCtxCreate");

  CUmodule module = nullptr;
  check(cuModuleLoad(&module, argv[1]), "cuModuleLoad");

  constexpr std::size_t kBytes = 32u * 32u * 128u;
  CUdeviceptr source = 0;
  CUdeviceptr output = 0;
  check(cuMemAlloc(&source, kBytes), "cuMemAlloc source");
  check(cuMemAlloc(&output, 2u * sizeof(long long)), "cuMemAlloc output");
  check(cuMemsetD8(source, 1, kBytes), "cuMemsetD8 source");

  for (int loads = kFirstLoads; loads <= kLastLoads; ++loads) {
    for (int warmup = 0; warmup < kWarmups; ++warmup) {
      static_cast<void>(launch(module, output, source, loads));
    }
    for (int sample = 0; sample < kSamples; ++sample) {
      const long long cycles = launch(module, output, source, loads);
      std::printf("label=%s loads=%d sample=%d cycles=%lld\n",
                  label, loads, sample, cycles);
    }
  }

  check(cuMemFree(output), "cuMemFree output");
  check(cuMemFree(source), "cuMemFree source");
  check(cuModuleUnload(module), "cuModuleUnload");
  check(cuCtxDestroy(context), "cuCtxDestroy");
  return 0;
}
