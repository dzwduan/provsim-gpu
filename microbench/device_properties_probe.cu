#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace {

void require(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) {
    return;
  }
  std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
  std::exit(1);
}

int attribute(cudaDeviceAttr name, int device) {
  int value = 0;
  require(cudaDeviceGetAttribute(&value, name, device),
          "cudaDeviceGetAttribute");
  return value;
}

}  // namespace

int main(int argc, char** argv) {
  const int device = argc > 1 ? std::atoi(argv[1]) : 0;
  cudaDeviceProp properties;
  require(cudaGetDeviceProperties(&properties, device),
          "cudaGetDeviceProperties");

  std::printf("device.index = %d\n", device);
  std::printf("device.name = %s\n", properties.name);
  std::printf("device.compute_capability = %d%d\n", properties.major,
              properties.minor);
  std::printf("device.sm_count = %d\n", properties.multiProcessorCount);
  std::printf("device.warp_size = %d\n", properties.warpSize);
  std::printf("device.max_threads_per_block = %d\n",
              properties.maxThreadsPerBlock);
  std::printf("device.max_threads_per_sm = %d\n",
              properties.maxThreadsPerMultiProcessor);
  std::printf("device.max_warps_per_sm = %d\n",
              properties.maxThreadsPerMultiProcessor / properties.warpSize);
  std::printf("device.max_ctas_per_sm = %d\n",
              attribute(cudaDevAttrMaxBlocksPerMultiprocessor, device));
  std::printf("device.registers_per_sm = %d\n",
              properties.regsPerMultiprocessor);
  std::printf("device.shared_memory_per_sm_bytes = %zu\n",
              properties.sharedMemPerMultiprocessor);
  std::printf("device.shared_memory_per_block_optin_bytes = %zu\n",
              properties.sharedMemPerBlockOptin);
  std::printf("device.reserved_shared_memory_per_block_bytes = %zu\n",
              properties.reservedSharedMemPerBlock);
  std::printf("device.l2_bytes = %d\n", properties.l2CacheSize);
  std::printf("device.memory_bus_width_bits = %d\n",
              properties.memoryBusWidth);
  std::printf("device.memory_clock_khz = %d\n", properties.memoryClockRate);
  std::printf("device.sm_clock_khz = %d\n", properties.clockRate);
  std::printf("device.global_memory_bytes = %zu\n", properties.totalGlobalMem);
  return 0;
}
