// The corpus kernel with intra-warp divergence, plan-t-tracer AC-3.
//
// spec-02 section 5 rests on the active mask being constant across a basic
// block, and the property is checked on a corpus rather than proved. A corpus
// of kernels whose warps never diverge would check nothing: every block would
// be entered with a full mask and the invariant would hold for a reason that
// has nothing to do with the partition. So this kernel diverges three ways,
// each reconverging at a different point:
//
//   a branch on lane parity, where both sides are taken by the same warp;
//   a loop whose trip count is a function of the lane, so the warp leaves it
//     lane by lane;
//   an early exit for part of the warp, so some lanes reach the tail and some
//     do not.
//
// The container this produces is where the invariant is either observed to hold
// or observed to fail, and where a failure names an instruction. The negative
// case -- an instruction that changes the active mask inside a block -- is not
// reachable from a kernel, because the partition is NVBit's and NVBit ends a
// block at every control transfer; it is reached in tests/tracer with a spool
// that says so, which is the only way to establish that the check can fail.

#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

__global__ void divergent(const int* input, int* output, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }

  const int lane = threadIdx.x & 31;
  int value = input[i];

  if ((lane & 1) == 0) {
    value = value * 3 + 1;
  } else {
    value = value / 2;
  }

  for (int k = 0; k < (lane & 7); ++k) {
    value += input[(i + k) % n];
  }

  if (lane < 8) {
    output[i] = value;
    return;
  }
  output[i] = -value;
}

int main(int argc, char** argv) {
  const int n = argc > 1 ? std::atoi(argv[1]) : 4096;
  const int repeats = argc > 2 ? std::atoi(argv[2]) : 1;
  if (n <= 0 || repeats <= 0) {
    std::fprintf(stderr, "usage: %s [elements] [repeats]\n", argv[0]);
    return 2;
  }

  const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(int);
  int* host = static_cast<int*>(std::malloc(bytes));
  for (int i = 0; i < n; ++i) {
    host[i] = i % 101;
  }

  int* input = nullptr;
  int* output = nullptr;
  cudaMalloc(&input, bytes);
  cudaMalloc(&output, bytes);
  cudaMemcpy(input, host, bytes, cudaMemcpyHostToDevice);

  const int threads = 128;
  const int blocks = (n + threads - 1) / threads;
  for (int r = 0; r < repeats; ++r) {
    divergent<<<blocks, threads>>>(input, output, n);
  }
  // The checksum below is what says the kernel ran, so a run whose kernel never
  // ran must not print one. The launch error is read first and the
  // synchronisation second,
  // because a launch rejected before it entered the stream leaves nothing for
  // the synchronisation to report and cudaDeviceSynchronize returns success --
  // which is what this program did on that host until it read both. Nothing
  // else is checked, because nothing else it calls can fail without the launch
  // failing first.
  cudaError_t launched = cudaGetLastError();
  if (launched == cudaSuccess) {
    launched = cudaDeviceSynchronize();
  }
  if (launched != cudaSuccess) {
    std::fprintf(stderr, "divergent: the launch did not run: %s\n", cudaGetErrorString(launched));
    return 1;
  }

  cudaMemcpy(host, output, bytes, cudaMemcpyDeviceToHost);
  long long sum = 0;
  for (int i = 0; i < n; ++i) {
    sum += host[i];
  }
  std::printf("divergent: n %d repeats %d checksum %lld\n", n, repeats, sum);

  cudaFree(input);
  cudaFree(output);
  std::free(host);
  return 0;
}
