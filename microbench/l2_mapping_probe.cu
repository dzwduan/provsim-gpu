#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

// NCU's per-instance LTS request maximum distinguishes whether these two .cg
// loads use one LTS instance. Arguments select a dense stride count, a 2 MiB
// region within the allocation, and the first 128-byte line in that region.

namespace {

void check(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) {
    return;
  }
  std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
  std::exit(1);
}

__device__ __forceinline__ std::uint32_t load_cg(const std::uint32_t* address) {
  std::uint32_t value = 0;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(value) : "l"(address));
  return value;
}

__global__ void l2_slice_pair(const std::uint32_t* first,
                              const std::uint32_t* second,
                              std::uint32_t iterations,
                              std::uint32_t* sink) {
  if (threadIdx.x != 0) {
    return;
  }
  std::uint32_t sum = 0;
  for (std::uint32_t i = 0; i < iterations; ++i) {
    sum += load_cg(first);
    sum += load_cg(second);
  }
  *sink = sum;
}

}  // namespace

int main(int argc, char** argv) {
  constexpr std::size_t kAllocationBytes = 16u * 1024u * 1024u;
  constexpr std::uintptr_t kPageBytes = 2u * 1024u * 1024u;
  constexpr std::uint32_t kIterations = 1;
  std::vector<std::uint32_t> strides = {
      0,    1,    2,    3,    4,    5,    6,     7,     8,     9,
      10,   11,   12,   13,   14,   15,   16,    17,    18,    19,
      20,   21,   22,   23,   24,   25,   26,    27,    28,    29,
      30,   31,   32,   33,   34,   35,   36,    37,    38,    39,
      40,   41,   42,   43,   44,   45,   46,    47,    48,    49,
      50,   51,   52,   53,   54,   55,   56,    57,    58,    59,
      60,   61,   62,   63,   64,   72,   96,    108,   128,   144,
      256,  288,  512,  576,  1024, 1152,  2048,  2304,  4096,  4608,
      8192, 9216, 16384, 18432, 32768};
  if (argc >= 2) {
    const std::uint32_t limit =
        static_cast<std::uint32_t>(std::strtoul(argv[1], nullptr, 10));
    strides.clear();
    strides.reserve(limit);
    for (std::uint32_t stride = 0; stride < limit; ++stride) {
      strides.push_back(stride);
    }
  }

  check(cudaSetDevice(0), "cudaSetDevice");
  std::uint32_t* allocation = nullptr;
  std::uint32_t* sink = nullptr;
  check(cudaMalloc(&allocation, kAllocationBytes), "cudaMalloc(allocation)");
  check(cudaMalloc(&sink, sizeof(*sink)), "cudaMalloc(sink)");
  check(cudaMemset(allocation, 1, kAllocationBytes), "cudaMemset(allocation)");

  const std::uintptr_t raw = reinterpret_cast<std::uintptr_t>(allocation);
  const std::uintptr_t page_aligned =
      (raw + kPageBytes - 1u) & ~(kPageBytes - 1u);
  const std::uint32_t page_index =
      argc >= 3 ? static_cast<std::uint32_t>(std::strtoul(argv[2], nullptr, 10)) : 0;
  const std::uint32_t first_line =
      argc >= 4 ? static_cast<std::uint32_t>(std::strtoul(argv[3], nullptr, 10)) : 0;
  const std::uintptr_t first_address =
      page_aligned + static_cast<std::uintptr_t>(page_index) * kPageBytes +
      static_cast<std::uintptr_t>(first_line) * 128u;
  const auto* first = reinterpret_cast<const std::uint32_t*>(first_address);
  std::printf("case_id,stride_lines,first,second\n");
  for (std::size_t case_id = 0; case_id < strides.size(); ++case_id) {
    const std::uintptr_t second_address =
        first_address + static_cast<std::uintptr_t>(strides[case_id]) * 128u;
    const auto* second = reinterpret_cast<const std::uint32_t*>(second_address);
    std::printf("%zu,%u,0x%llx,0x%llx\n", case_id, strides[case_id],
                static_cast<unsigned long long>(first_address),
                static_cast<unsigned long long>(second_address));
    l2_slice_pair<<<1, 1>>>(first, second, kIterations, sink);
    check(cudaDeviceSynchronize(), "l2_slice_pair");
  }

  check(cudaFree(sink), "cudaFree(sink)");
  check(cudaFree(allocation), "cudaFree(allocation)");
  return 0;
}
