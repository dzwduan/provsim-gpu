// Measures the default global-store allocation and propagation policy with
// Nsight Compute sector counters. It adapts the write-policy probe from the
// modern-GPU microbenchmark suite into three independent groups whose ordering
// can be verified directly in the final SASS.

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <vector>

namespace {

cudaError_t check(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
  }
  return status;
}

template <bool UseL1>
__device__ __forceinline__ void run_probe(float* a, float* c) {
  float control;
  float fetched;
  if constexpr (UseL1) {
    asm volatile(
        "ld.global.ca.f32 %0, [%2];\n\t"
        "st.global.wb.f32 [%2], %0;\n\t"
        "st.global.wb.f32 [%3], %0;\n\t"
        "st.global.wb.f32 [%3 + 4], %0;\n\t"
        "st.global.wb.f32 [%3 + 128], %0;\n\t"
        "ld.global.ca.f32 %1, [%3 + 128];\n\t"
        "st.global.wb.f32 [%2 + 4], %1;"
        : "=&f"(control), "=&f"(fetched)
        : "l"(a), "l"(c)
        : "memory");
  } else {
    asm volatile(
        "ld.global.cg.f32 %0, [%2];\n\t"
        "st.global.wb.f32 [%2], %0;\n\t"
        "st.global.wb.f32 [%3], %0;\n\t"
        "st.global.wb.f32 [%3 + 4], %0;\n\t"
        "st.global.wb.f32 [%3 + 128], %0;\n\t"
        "membar.gl;\n\t"
        "ld.global.cg.f32 %1, [%3 + 128];\n\t"
        "st.global.wb.f32 [%2 + 4], %1;"
        : "=&f"(control), "=&f"(fetched)
        : "l"(a), "l"(c)
        : "memory");
  }
}

}  // namespace

extern "C" __global__ void store_policy_l1(float* a, float* c) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    run_probe<true>(a, c);
  }
}

extern "C" __global__ void store_policy_l2(float* a, float* c) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    run_probe<false>(a, c);
  }
}

int main(int argc, char** argv) {
  if (argc != 2 || (std::strcmp(argv[1], "l1") != 0 && std::strcmp(argv[1], "l2") != 0)) {
    std::fprintf(stderr, "usage: store-policy-probe l1|l2\n");
    return 2;
  }

  constexpr std::size_t kElements = 1024;
  std::vector<float> input(kElements, 0.0f);
  std::vector<float> output(kElements, 0.0f);
  input[0] = 1.0f;

  float* device_a = nullptr;
  float* device_c = nullptr;
  if (check(cudaMalloc(&device_a, kElements * sizeof(float)), "cudaMalloc A") != cudaSuccess ||
      check(cudaMalloc(&device_c, kElements * sizeof(float)), "cudaMalloc C") != cudaSuccess ||
      check(cudaMemcpy(device_a, input.data(), kElements * sizeof(float),
                       cudaMemcpyHostToDevice),
            "cudaMemcpy A to device") != cudaSuccess) {
    cudaFree(device_a);
    cudaFree(device_c);
    return 1;
  }

  if (std::strcmp(argv[1], "l1") == 0) {
    store_policy_l1<<<1, 1>>>(device_a, device_c);
  } else {
    store_policy_l2<<<1, 1>>>(device_a, device_c);
  }
  if (check(cudaGetLastError(), "store-policy kernel launch") != cudaSuccess ||
      check(cudaDeviceSynchronize(), "store-policy kernel") != cudaSuccess ||
      check(cudaMemcpy(input.data(), device_a, 2 * sizeof(float), cudaMemcpyDeviceToHost),
            "cudaMemcpy A to host") != cudaSuccess ||
      check(cudaMemcpy(output.data(), device_c, 33 * sizeof(float), cudaMemcpyDeviceToHost),
            "cudaMemcpy C to host") != cudaSuccess) {
    cudaFree(device_a);
    cudaFree(device_c);
    return 1;
  }

  std::printf("mode=%s A0=%.1f A1=%.1f C0=%.1f C1=%.1f C32=%.1f\n", argv[1],
              input[0], input[1], output[0], output[1], output[32]);
  cudaFree(device_a);
  cudaFree(device_c);
  return input[0] == 1.0f && input[1] == 1.0f && output[0] == 1.0f &&
                 output[1] == 1.0f && output[32] == 1.0f
             ? 0
             : 1;
}
