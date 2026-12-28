// The corpus kernel with no divergence, spec-02 section 12.
//
// Every warp of every launch executes the same instructions under a full active
// mask, so the container this produces is the one where the block partition, the
// warp identity and the allocation mapping can each be checked against a value
// that is known before the run: the dynamic instruction count is a multiple of
// the warp count, and every lane address falls in one of two allocations.
//
// The element count and the repeat count are arguments so that one binary
// serves both the correctness run and the throughput measurement. Nothing here
// depends on time, on a random seed or on the order the driver returns
// addresses in, which is what plan-t-tracer AC-4 needs: two runs of this
// program do the same work in the same order.

#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

__global__ void vector_add(const float* a, const float* b, float* c, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    c[i] = a[i] + b[i];
  }
}

int main(int argc, char** argv) {
  const int n = argc > 1 ? std::atoi(argv[1]) : 4096;
  const int repeats = argc > 2 ? std::atoi(argv[2]) : 1;
  if (n <= 0 || repeats <= 0) {
    std::fprintf(stderr, "usage: %s [elements] [repeats]\n", argv[0]);
    return 2;
  }

#ifdef NVARCHSIM_EXPECTED_COMPUTE_CAPABILITY
  cudaDeviceProp properties;
  const cudaError_t identified = cudaGetDeviceProperties(&properties, 0);
  if (identified != cudaSuccess) {
    std::fprintf(stderr, "vector_add: cannot identify device 0: %s\n",
                 cudaGetErrorString(identified));
    return 1;
  }
  const int compute_capability = properties.major * 10 + properties.minor;
  if (compute_capability != NVARCHSIM_EXPECTED_COMPUTE_CAPABILITY) {
    std::fprintf(stderr, "vector_add: expected sm_%d and found sm_%d\n",
                 NVARCHSIM_EXPECTED_COMPUTE_CAPABILITY, compute_capability);
    return 1;
  }
#endif

  const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(float);
  float* host = static_cast<float*>(std::malloc(bytes));
  for (int i = 0; i < n; ++i) {
    host[i] = static_cast<float>(i % 97);
  }

  float* a = nullptr;
  float* b = nullptr;
  float* c = nullptr;
  cudaMalloc(&a, bytes);
  cudaMalloc(&b, bytes);
  cudaMalloc(&c, bytes);
  cudaMemcpy(a, host, bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(b, host, bytes, cudaMemcpyHostToDevice);

  const int threads = 128;
  const int blocks = (n + threads - 1) / threads;
  for (int r = 0; r < repeats; ++r) {
    vector_add<<<blocks, threads>>>(a, b, c, n);
  }
  // The checksum below is what says the kernel ran, so a run whose kernel never
  // ran must not print one. This program is built for the tracer's selected
  // architecture. The launch error is read before synchronisation because a
  // launch rejected before it entered the stream leaves nothing for
  // the synchronisation to report and cudaDeviceSynchronize returns success --
  // which is what this program did on that host until it read both. Nothing
  // else is checked, because nothing else it calls can fail without the launch
  // failing first.
  cudaError_t launched = cudaGetLastError();
  if (launched == cudaSuccess) {
    launched = cudaDeviceSynchronize();
  }
  if (launched != cudaSuccess) {
    std::fprintf(stderr, "vector_add: the launch did not run: %s\n", cudaGetErrorString(launched));
    return 1;
  }

  cudaMemcpy(host, c, bytes, cudaMemcpyDeviceToHost);
  double sum = 0.0;
  for (int i = 0; i < n; ++i) {
    sum += host[i];
  }
  std::printf("vector_add: n %d repeats %d checksum %.1f\n", n, repeats, sum);

  cudaFree(a);
  cudaFree(b);
  cudaFree(c);
  std::free(host);
  return 0;
}
