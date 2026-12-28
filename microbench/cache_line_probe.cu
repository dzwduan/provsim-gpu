// Identifies the cache tag/request granularity separately from 32-byte sector
// traffic. Nsight Compute profiles each entry independently; the aligned warp
// covers bytes [0, 127], while the crossed warp covers bytes [4, 131].

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

void require(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    std::exit(1);
  }
}

template <bool CacheAll, unsigned WordOffset>
__device__ __forceinline__ std::uint32_t load_word(const std::uint32_t* input) {
  const std::uint32_t* address = input + WordOffset + threadIdx.x;
  std::uint32_t value;
  if constexpr (CacheAll) {
    asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
  } else {
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
  }
  return value;
}

}  // namespace

extern "C" __global__ void cache_line_ca_aligned(const std::uint32_t* input,
                                                   std::uint32_t* output) {
  output[threadIdx.x] = load_word<true, 0>(input);
}

extern "C" __global__ void cache_line_ca_cross(const std::uint32_t* input,
                                                 std::uint32_t* output) {
  output[threadIdx.x] = load_word<true, 1>(input);
}

extern "C" __global__ void cache_line_cg_aligned(const std::uint32_t* input,
                                                   std::uint32_t* output) {
  output[threadIdx.x] = load_word<false, 0>(input);
}

extern "C" __global__ void cache_line_cg_cross(const std::uint32_t* input,
                                                 std::uint32_t* output) {
  output[threadIdx.x] = load_word<false, 1>(input);
}

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr,
                 "usage: cache-line-probe ca-aligned|ca-cross|cg-aligned|cg-cross\n");
    return 2;
  }

  std::vector<std::uint32_t> input(128, 1);
  std::uint32_t* device_input = nullptr;
  std::uint32_t* device_output = nullptr;
  require(cudaMalloc(&device_input, input.size() * sizeof(input[0])), "cudaMalloc input");
  require(cudaMalloc(&device_output, 32 * sizeof(std::uint32_t)), "cudaMalloc output");
  std::printf("mode=%s input=%p mod256=%llu\n", argv[1],
              static_cast<void*>(device_input),
              static_cast<unsigned long long>(
                  reinterpret_cast<std::uintptr_t>(device_input) & 255u));
  require(cudaMemcpy(device_input, input.data(), input.size() * sizeof(input[0]),
                     cudaMemcpyHostToDevice),
          "cudaMemcpy input");

  if (std::strcmp(argv[1], "ca-aligned") == 0) {
    cache_line_ca_aligned<<<1, 32>>>(device_input, device_output);
  } else if (std::strcmp(argv[1], "ca-cross") == 0) {
    cache_line_ca_cross<<<1, 32>>>(device_input, device_output);
  } else if (std::strcmp(argv[1], "cg-aligned") == 0) {
    cache_line_cg_aligned<<<1, 32>>>(device_input, device_output);
  } else if (std::strcmp(argv[1], "cg-cross") == 0) {
    cache_line_cg_cross<<<1, 32>>>(device_input, device_output);
  } else {
    std::fprintf(stderr, "unknown mode %s\n", argv[1]);
    cudaFree(device_output);
    cudaFree(device_input);
    return 2;
  }

  require(cudaGetLastError(), "cache-line launch");
  require(cudaDeviceSynchronize(), "cache-line kernel");
  cudaFree(device_output);
  cudaFree(device_input);
  return 0;
}
