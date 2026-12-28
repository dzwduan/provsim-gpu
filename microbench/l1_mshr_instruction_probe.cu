// Issues one-line L1 misses as separate warp instructions. This avoids the
// ambiguity of a single coalesced instruction carrying many sector requests.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr unsigned kThreads = 1024;
constexpr unsigned kWarps = kThreads / 32;
constexpr unsigned kLineWords = 128 / sizeof(std::uint32_t);
constexpr unsigned kTrials = 15;

void require(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    std::exit(1);
  }
}

__device__ __forceinline__ std::uint32_t load_cg(const std::uint32_t* address) {
  std::uint32_t value;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
  return value;
}

__device__ __forceinline__ std::uint32_t load_ca(const std::uint32_t* address) {
  std::uint32_t value;
  asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
  return value;
}

__device__ __forceinline__ unsigned long long probe_clock() {
  unsigned long long now;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(now)::"memory");
  return now;
}

template <int Loads>
__global__ void l1_mshr_instruction_batch(const std::uint32_t* data,
                                          unsigned long long* elapsed,
                                          std::uint32_t* sink) {
  __shared__ unsigned long long started;
  __shared__ std::uint32_t consumed[kThreads];
  const unsigned tid = threadIdx.x;
  const unsigned warp = tid / 32;
  const unsigned lane = tid % 32;
  const std::uint32_t* base = data + static_cast<std::size_t>(warp * Loads) * kLineWords;

  std::uint32_t values[Loads] = {};
  if (lane == 0) {
#pragma unroll
    for (int load = 0; load < Loads; ++load) {
      values[load] = load_cg(base + static_cast<std::size_t>(load) * kLineWords);
    }
  }
  std::uint32_t total = 0;
#pragma unroll
  for (int load = 0; load < Loads; ++load) {
    total += values[load];
  }
  consumed[tid] = total;
  __syncthreads();

  if (tid == 0) {
    started = probe_clock();
  }
  __syncthreads();
  if (lane == 0) {
#pragma unroll
    for (int load = 0; load < Loads; ++load) {
      values[load] = load_ca(base + static_cast<std::size_t>(load) * kLineWords);
    }
  }
  total = 0;
#pragma unroll
  for (int load = 0; load < Loads; ++load) {
    total += values[load];
  }
  consumed[tid] = total;
  __syncthreads();
  if (tid == 0) {
    elapsed[0] = probe_clock() - started;
    started = probe_clock();
  }
  __syncthreads();

  if (lane == 0) {
#pragma unroll
    for (int load = 0; load < Loads; ++load) {
      values[load] = load_ca(base + static_cast<std::size_t>(load) * kLineWords);
    }
  }
  total = 0;
#pragma unroll
  for (int load = 0; load < Loads; ++load) {
    total += values[load];
  }
  consumed[tid] = total;
  __syncthreads();
  if (tid == 0) {
    elapsed[1] = probe_clock() - started;
  }
  sink[tid] = consumed[tid];
}

template <int Loads>
void run_trials(const std::uint32_t* data, unsigned long long* elapsed,
                std::uint32_t* sink) {
  const std::size_t words_per_trial =
      static_cast<std::size_t>(kWarps) * Loads * kLineWords;
  std::vector<unsigned long long> miss;
  std::vector<unsigned long long> hit;
  for (unsigned trial = 0; trial < kTrials; ++trial) {
    l1_mshr_instruction_batch<Loads><<<1, kThreads>>>(
        data + trial * words_per_trial, elapsed, sink);
    require(cudaGetLastError(), "l1_mshr_instruction_batch launch");
    unsigned long long sample[2] = {};
    require(cudaMemcpy(sample, elapsed, sizeof(sample), cudaMemcpyDeviceToHost),
            "cudaMemcpy elapsed");
    miss.push_back(sample[0]);
    hit.push_back(sample[1]);
  }
  std::sort(miss.begin(), miss.end());
  std::sort(hit.begin(), hit.end());
  std::printf("loads_per_warp=%d line_miss_instructions=%d miss_min=%llu miss_median=%llu "
              "hit_min=%llu hit_median=%llu\n",
              Loads, Loads * static_cast<int>(kWarps), miss.front(), miss[miss.size() / 2],
              hit.front(), hit[hit.size() / 2]);
}

unsigned parse_loads(const char* text) {
  return static_cast<unsigned>(std::strtoul(text, nullptr, 10));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: l1-mshr-instruction-probe LOADS_PER_WARP\n");
    return 2;
  }
  const unsigned loads = parse_loads(argv[1]);
  if (loads == 0 || loads > 12) {
    std::fprintf(stderr, "LOADS_PER_WARP must be one of 1..12\n");
    return 2;
  }
  const std::size_t max_words_per_trial =
      static_cast<std::size_t>(kWarps) * 12 * kLineWords;
  std::vector<std::uint32_t> host(max_words_per_trial * kTrials, 1);
  std::uint32_t* data = nullptr;
  unsigned long long* elapsed = nullptr;
  std::uint32_t* sink = nullptr;
  require(cudaMalloc(&data, host.size() * sizeof(host[0])), "cudaMalloc data");
  require(cudaMemcpy(data, host.data(), host.size() * sizeof(host[0]),
                     cudaMemcpyHostToDevice),
          "cudaMemcpy data");
  require(cudaMalloc(&elapsed, 2 * sizeof(*elapsed)), "cudaMalloc elapsed");
  require(cudaMalloc(&sink, kThreads * sizeof(*sink)), "cudaMalloc sink");

  switch (loads) {
    case 1: run_trials<1>(data, elapsed, sink); break;
    case 2: run_trials<2>(data, elapsed, sink); break;
    case 3: run_trials<3>(data, elapsed, sink); break;
    case 4: run_trials<4>(data, elapsed, sink); break;
    case 5: run_trials<5>(data, elapsed, sink); break;
    case 6: run_trials<6>(data, elapsed, sink); break;
    case 7: run_trials<7>(data, elapsed, sink); break;
    case 8: run_trials<8>(data, elapsed, sink); break;
    case 9: run_trials<9>(data, elapsed, sink); break;
    case 10: run_trials<10>(data, elapsed, sink); break;
    case 11: run_trials<11>(data, elapsed, sink); break;
    case 12: run_trials<12>(data, elapsed, sink); break;
    default: break;
  }
  cudaFree(sink);
  cudaFree(elapsed);
  cudaFree(data);
  return 0;
}
