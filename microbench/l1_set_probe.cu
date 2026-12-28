// Separates whole-L1 capacity from set conflicts with a dependent .ca ring.
// Nsight Compute supplies the hit/miss counts; timing only locates the boundary.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

namespace {

constexpr unsigned kLineBytes = 128;
constexpr unsigned kWarmTraversals = 4;
constexpr unsigned kMeasuredTraversals = 64;
constexpr unsigned kDynamicSharedBytes = 16 * 1024;

void require(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    std::exit(1);
  }
}

__device__ __forceinline__ std::uint32_t load_ca(const std::uint32_t* address) {
  std::uint32_t value;
  asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
  return value;
}

extern "C" __global__ void l1_set_probe(const std::uint32_t* links, unsigned lines,
                                         std::uint64_t* cycles, std::uint32_t* sink) {
  extern __shared__ volatile std::uint32_t shared[];
  for (unsigned word = threadIdx.x; word < kDynamicSharedBytes / sizeof(std::uint32_t);
       word += blockDim.x) {
    shared[word] = word;
  }
  __syncthreads();

  if (threadIdx.x != 0) {
    return;
  }

  std::uint32_t index = 0;
  for (unsigned step = 0; step < lines * kWarmTraversals; ++step) {
    index = load_ca(links + index);
  }
  const std::uint64_t begin = clock64();
  for (unsigned step = 0; step < lines * kMeasuredTraversals; ++step) {
    index = load_ca(links + index);
  }
  const std::uint64_t end = clock64();
  *cycles = end - begin;
  *sink = index;
}

std::uint32_t next_random(std::uint32_t* state) {
  std::uint32_t value = *state;
  value ^= value << 13;
  value ^= value >> 17;
  value ^= value << 5;
  *state = value;
  return value;
}

std::vector<std::uint32_t> make_ring(unsigned stride_words, unsigned lines) {
  std::vector<unsigned> order(lines);
  std::iota(order.begin(), order.end(), 0u);
  std::uint32_t state = 0x89ada102u;
  for (unsigned remaining = lines; remaining > 1; --remaining) {
    const unsigned selected = next_random(&state) % remaining;
    std::swap(order[remaining - 1], order[selected]);
  }

  const std::size_t words = static_cast<std::size_t>(lines - 1) * stride_words + 1;
  std::vector<std::uint32_t> links(words, 0);
  for (unsigned position = 0; position < lines; ++position) {
    links[static_cast<std::size_t>(order[position]) * stride_words] =
        order[(position + 1) % lines] * stride_words;
  }
  return links;
}

unsigned parse_unsigned(const char* text) {
  return static_cast<unsigned>(std::strtoul(text, nullptr, 10));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3 || argc > 4) {
    std::fprintf(stderr, "usage: l1-set-probe STRIDE_BYTES LINES [REPETITIONS]\n");
    return 2;
  }
  const unsigned stride_bytes = parse_unsigned(argv[1]);
  const unsigned lines = parse_unsigned(argv[2]);
  const unsigned repetitions = argc == 4 ? parse_unsigned(argv[3]) : 5;
  if (stride_bytes < kLineBytes || stride_bytes % kLineBytes != 0 || lines == 0 ||
      repetitions == 0) {
    std::fprintf(stderr,
                 "stride must be a non-zero multiple of 128; lines and repetitions must "
                 "be non-zero\n");
    return 2;
  }

  require(cudaSetDevice(0), "cudaSetDevice");
  cudaDeviceProp properties = {};
  require(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties");

  const unsigned stride_words = stride_bytes / sizeof(std::uint32_t);
  std::vector<std::uint32_t> host = make_ring(stride_words, lines);
  std::uint32_t* device_links = nullptr;
  std::uint64_t* device_cycles = nullptr;
  std::uint32_t* device_sink = nullptr;
  require(cudaMalloc(&device_links, host.size() * sizeof(host[0])), "cudaMalloc links");
  require(cudaMalloc(&device_cycles, sizeof(*device_cycles)), "cudaMalloc cycles");
  require(cudaMalloc(&device_sink, sizeof(*device_sink)), "cudaMalloc sink");
  require(cudaMemcpy(device_links, host.data(), host.size() * sizeof(host[0]),
                     cudaMemcpyHostToDevice),
          "cudaMemcpy links");

  std::vector<double> samples;
  for (unsigned repetition = 0; repetition < repetitions; ++repetition) {
    l1_set_probe<<<1, 1024, kDynamicSharedBytes>>>(device_links, lines, device_cycles,
                                                   device_sink);
    require(cudaGetLastError(), "l1_set_probe launch");
    std::uint64_t elapsed = 0;
    require(cudaMemcpy(&elapsed, device_cycles, sizeof(elapsed), cudaMemcpyDeviceToHost),
            "cudaMemcpy cycles");
    samples.push_back(static_cast<double>(elapsed) /
                      static_cast<double>(lines * kMeasuredTraversals));
  }
  std::sort(samples.begin(), samples.end());

  std::printf("gpu=%s sm=%d.%d base_mod_4096=%llu dynamic_shared_bytes=%u\n",
              properties.name, properties.major, properties.minor,
              static_cast<unsigned long long>(
                  reinterpret_cast<std::uintptr_t>(device_links) & 4095u),
              kDynamicSharedBytes);
  std::printf("stride_bytes,lines,unique_bytes,span_bytes,median_cycles_per_load,"
              "min_cycles_per_load,max_cycles_per_load\n");
  std::printf("%u,%u,%u,%zu,%.3f,%.3f,%.3f\n", stride_bytes, lines,
              lines * kLineBytes, host.size() * sizeof(host[0]),
              samples[samples.size() / 2], samples.front(), samples.back());

  cudaFree(device_sink);
  cudaFree(device_cycles);
  cudaFree(device_links);
  return 0;
}
