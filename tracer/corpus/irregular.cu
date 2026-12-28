// The corpus kernel whose warps present an irregular address stream, spec-01
// section 7.3.
//
// The three kernels beside this one all issue unit-stride accesses. vector_add
// reads a[i] and writes c[i]; divergent diverges three ways and still reads
// input[i] and writes output[i], so what varies there is which lanes are active
// and not where the active ones land; gemm is tiled and its warps walk rows and
// columns at a constant stride. On any of them the S3 stride predictor of
// spec-01 s.7.2 hits on nearly every access, and the byte budget of s.7.3 rests
// on exactly that hit rate: at 0.95 a memory instruction costs 0.25 x (0.95 +
// 0.05 x 80) bits and the whole trace fits in a fifth of the one-byte target,
// and s.7.3 states the failure mode in its own words -- an irregular access
// pattern collapses S3 toward eighty bits per memory instruction, which alone
// is 2.5 bytes per warp instruction. A corpus on which the predictor cannot
// miss confirms the budget by construction and measures nothing.
//
// So this kernel is irregular in the address stream a warp presents, which is
// the property S3 predicts over, and not in its control flow, which is what
// divergent already covers:
//
//   lane      0    1    2    3   ...   31
//   vector_add
//   offset   +0   +4   +8  +12   ...  +124     one stride, always hit
//   irregular
//   offset  +j0  +j1  +j2  +j3   ...  +j31     j from a scramble of the lane
//                                              index; no two differences equal
//
// It is a gather and a chase rather than only a gather. next[i] is read at unit
// stride, so the trace carries both kinds and the hit rate this kernel produces
// is a mixture rather than a floor; table[j] is the gather, whose thirty-two
// offsets within a warp are unrelated; and next[j] chases, so the address of
// the next access is a function of a value the run loaded rather than of the
// lane index, which is the case a predictor cannot reach even in principle.
//
// Determinism, which plan-t-tracer AC-4 requires of every corpus program: next
// is filled by an integer mixer over the index and by nothing else. No random
// seed, no clock, no dependence on the order the driver returns addresses in,
// no atomic and no write two threads can reach. Two runs do the same work in
// the same order and produce the same checksum.

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

__global__ void irregular_gather(const int* next, const float* table, float* output, int n,
                                 int hops) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  int j = next[i];
  float acc = 0.0f;
  for (int h = 0; h < hops; ++h) {
    acc += table[j];
    j = next[j];
  }
  output[i] = acc;
}

namespace {

// A bijective bit mixer over 32 bits, applied to the index and reduced modulo
// the element count. Every output bit depends on every input bit, so successive
// indices produce offsets with no common difference; an affine map would have
// been a permutation too and would have had one constant stride, which is the
// case this kernel exists to avoid.
std::uint32_t scramble(std::uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

// How many distinct 128-byte sectors the first warp's gather touches, out of
// the thirty-two elements it reads. A unit-stride warp reading four-byte
// elements touches one; this kernel is expected to touch close to thirty-two.
// It is computed and printed rather than asserted in a comment, so that the
// property the kernel is in the corpus for is a value of the run.
int sectors_of_first_warp(const int* next, int n) {
  const int lanes = n < 32 ? n : 32;
  std::uint64_t seen[32];
  int distinct = 0;
  for (int lane = 0; lane < lanes; ++lane) {
    const std::uint64_t sector = static_cast<std::uint64_t>(next[lane]) * sizeof(float) / 128;
    bool found = false;
    for (int s = 0; s < distinct; ++s) {
      found = found || seen[s] == sector;
    }
    if (!found) {
      seen[distinct] = sector;
      ++distinct;
    }
  }
  return distinct;
}

}  // namespace

int main(int argc, char** argv) {
  const int n = argc > 1 ? std::atoi(argv[1]) : 16384;
  const int hops = argc > 2 ? std::atoi(argv[2]) : 4;
  const int repeats = argc > 3 ? std::atoi(argv[3]) : 1;
  if (n <= 0 || hops <= 0 || repeats <= 0) {
    std::fprintf(stderr, "usage: %s [elements] [hops] [repeats]\n", argv[0]);
    return 2;
  }

  const std::size_t index_bytes = static_cast<std::size_t>(n) * sizeof(int);
  const std::size_t value_bytes = static_cast<std::size_t>(n) * sizeof(float);
  int* host_next = static_cast<int*>(std::malloc(index_bytes));
  float* host_values = static_cast<float*>(std::malloc(value_bytes));
  for (int i = 0; i < n; ++i) {
    host_next[i] = static_cast<int>(scramble(static_cast<std::uint32_t>(i)) % static_cast<std::uint32_t>(n));
    host_values[i] = static_cast<float>(i % 97);
  }

  int* next = nullptr;
  float* table = nullptr;
  float* output = nullptr;
  cudaMalloc(&next, index_bytes);
  cudaMalloc(&table, value_bytes);
  cudaMalloc(&output, value_bytes);
  cudaMemcpy(next, host_next, index_bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(table, host_values, value_bytes, cudaMemcpyHostToDevice);

  const int threads = 128;
  const int blocks = (n + threads - 1) / threads;
  for (int r = 0; r < repeats; ++r) {
    irregular_gather<<<blocks, threads>>>(next, table, output, n, hops);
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
    std::fprintf(stderr, "irregular: the launch did not run: %s\n", cudaGetErrorString(launched));
    return 1;
  }

  cudaMemcpy(host_values, output, value_bytes, cudaMemcpyDeviceToHost);
  double sum = 0.0;
  for (int i = 0; i < n; ++i) {
    sum += host_values[i];
  }
  std::printf("irregular: n %d hops %d repeats %d checksum %.1f\n", n, hops, repeats, sum);
  std::printf("irregular: the first warp's gather touches %d of 32 distinct 128-byte sectors\n",
              sectors_of_first_warp(host_next, n));

  cudaFree(next);
  cudaFree(table);
  cudaFree(output);
  std::free(host_next);
  std::free(host_values);
  return 0;
}
