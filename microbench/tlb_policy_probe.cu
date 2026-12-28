// Separates uTLB replacement behavior from cache data by mapping one physical
// allocation at many 2 MiB-spaced virtual aliases. One dependent chain flushes
// translation state, a second primes a declared working set, and one optional
// refresh plus one insertion selects the victim before a timed target load.

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr std::size_t kLineBytes = 128;
constexpr int kFlushPages = 64;
constexpr int kPrimePages = 16;
constexpr int kInsertPage = kFlushPages + kPrimePages;
constexpr int kMappedPages = kInsertPage + 1;
constexpr int kTrials = 256;

void require_driver(CUresult result, const char* operation) {
  if (result == CUDA_SUCCESS) return;
  const char* name = nullptr;
  const char* detail = nullptr;
  cuGetErrorName(result, &name);
  cuGetErrorString(result, &detail);
  std::fprintf(stderr, "%s: %s: %s\n", operation,
               name == nullptr ? "unknown" : name,
               detail == nullptr ? "unknown" : detail);
  std::exit(1);
}

void require_runtime(cudaError_t result, const char* operation) {
  if (result != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(result));
    std::exit(1);
  }
}

__device__ __forceinline__ std::uint64_t load_cg(std::uint64_t address) {
  std::uint64_t next = 0;
  asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(next) : "l"(address) : "memory");
  return next;
}

__device__ __forceinline__ std::uint64_t chase(std::uint64_t address,
                                                int hops) {
  for (int hop = 0; hop < hops; ++hop) {
    address = load_cg(address);
  }
  return address;
}

__global__ void tlb_policy_probe(std::uint64_t flush_start,
                                 std::uint64_t prime_start,
                                 std::uint64_t refresh_address,
                                 std::uint64_t refresh_to_insert_delta,
                                 int prime_pages,
                                 bool refresh,
                                 std::uint64_t* cycles,
                                 std::uint64_t* sink) {
  __shared__ std::uint64_t target_value;
  const unsigned mask = __activemask();
  for (int trial = 0; trial < kTrials; ++trial) {
    if (threadIdx.x == 0) {
      std::uint64_t address = chase(flush_start, kFlushPages);
      address = chase(address, prime_pages);
      if (refresh) {
        const std::uint64_t refreshed = load_cg(refresh_address);
        address = refreshed + refresh_to_insert_delta;
      }
      address = load_cg(address);
      target_value = address;
    }
    __syncwarp(mask);

    const std::uint64_t began = clock64();
    if (threadIdx.x == 0) {
      target_value = load_cg(target_value);
    }
    __syncwarp(mask);
    const std::uint64_t ended = clock64();
    if (threadIdx.x == 0) {
      cycles[trial] = ended - began;
    }
    __syncwarp(mask);
  }
  if (threadIdx.x == 0) sink[0] = target_value;
}

std::uint64_t alias_address(CUdeviceptr sparse, std::size_t mapping_bytes,
                            int page) {
  return static_cast<std::uint64_t>(sparse) +
         static_cast<std::uint64_t>(page) * mapping_bytes +
         static_cast<std::uint64_t>(page) * kLineBytes;
}

void set_next(std::vector<std::uint8_t>* image, int physical_line,
              std::uint64_t next) {
  std::memcpy(image->data() + static_cast<std::size_t>(physical_line) * kLineBytes,
              &next, sizeof(next));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) {
    std::fprintf(stderr,
                 "usage: tlb-policy-probe <prime-pages:15|16> "
                 "<refresh:none|p0..p15> <target:p0..p15>\n");
    return 2;
  }
  const int prime_pages = static_cast<int>(std::strtol(argv[1], nullptr, 0));
  const bool refresh = std::strcmp(argv[2], "none") != 0;
  const int refresh_page = refresh && argv[2][0] == 'p'
                               ? static_cast<int>(std::strtol(argv[2] + 1, nullptr, 0))
                               : -1;
  const int target = argv[3][0] == 'p'
                         ? static_cast<int>(std::strtol(argv[3] + 1, nullptr, 0))
                         : -1;
  if ((prime_pages != 15 && prime_pages != 16) ||
      (refresh && (refresh_page < 0 || refresh_page >= prime_pages)) ||
      (!refresh && std::strcmp(argv[2], "none") != 0) || target < 0 ||
      target >= prime_pages) {
    std::fprintf(stderr, "policy arguments are outside the declared matrix\n");
    return 2;
  }

  require_runtime(cudaSetDevice(0), "cudaSetDevice");
  require_runtime(cudaFree(nullptr), "initialize primary context");
  cudaDeviceProp device_properties = {};
  require_runtime(cudaGetDeviceProperties(&device_properties, 0),
                  "cudaGetDeviceProperties");

  CUdevice device = 0;
  require_driver(cuDeviceGet(&device, 0), "cuDeviceGet");
  CUmemAllocationProp properties = {};
  properties.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  properties.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  properties.location.id = device;
  std::size_t mapping_bytes = 0;
  require_driver(cuMemGetAllocationGranularity(&mapping_bytes, &properties,
                                                CU_MEM_ALLOC_GRANULARITY_MINIMUM),
                 "cuMemGetAllocationGranularity");
  if (static_cast<std::size_t>(kMappedPages) * kLineBytes > mapping_bytes) {
    std::fprintf(stderr, "one backing mapping cannot hold the policy lines\n");
    return 1;
  }

  CUmemGenericAllocationHandle backing = {};
  require_driver(cuMemCreate(&backing, mapping_bytes, &properties, 0),
                 "cuMemCreate");
  CUdeviceptr dense = 0;
  CUdeviceptr sparse = 0;
  require_driver(cuMemAddressReserve(&dense, mapping_bytes, mapping_bytes, 0, 0),
                 "cuMemAddressReserve dense");
  require_driver(cuMemAddressReserve(
                     &sparse, static_cast<std::size_t>(kMappedPages) * mapping_bytes,
                     mapping_bytes, 0, 0),
                 "cuMemAddressReserve sparse");
  require_driver(cuMemMap(dense, mapping_bytes, 0, backing, 0),
                 "cuMemMap dense");
  for (int page = 0; page < kMappedPages; ++page) {
    require_driver(cuMemMap(sparse + static_cast<std::size_t>(page) * mapping_bytes,
                            mapping_bytes, 0, backing, 0),
                   "cuMemMap sparse alias");
  }
  CUmemAccessDesc access = {};
  access.location = properties.location;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  require_driver(cuMemSetAccess(dense, mapping_bytes, &access, 1),
                 "cuMemSetAccess dense");
  require_driver(cuMemSetAccess(
                     sparse, static_cast<std::size_t>(kMappedPages) * mapping_bytes,
                     &access, 1),
                 "cuMemSetAccess sparse");

  std::vector<std::uint8_t> image(mapping_bytes, 0);
  for (int page = 0; page < kFlushPages - 1; ++page) {
    set_next(&image, page, alias_address(sparse, mapping_bytes, page + 1));
  }
  set_next(&image, kFlushPages - 1,
           alias_address(sparse, mapping_bytes, kFlushPages));
  for (int offset = 0; offset < prime_pages - 1; ++offset) {
    const int page = kFlushPages + offset;
    set_next(&image, page, alias_address(sparse, mapping_bytes, page + 1));
  }
  const std::uint64_t insert_address =
      alias_address(sparse, mapping_bytes, kInsertPage);
  set_next(&image, kFlushPages + prime_pages - 1, insert_address);
  set_next(&image, kInsertPage,
           alias_address(sparse, mapping_bytes, kFlushPages + target));
  require_runtime(cudaMemcpy(reinterpret_cast<void*>(dense), image.data(), image.size(),
                             cudaMemcpyHostToDevice),
                  "cudaMemcpy chain image");

  std::uint64_t* device_cycles = nullptr;
  std::uint64_t* device_sink = nullptr;
  require_runtime(cudaMalloc(&device_cycles, kTrials * sizeof(*device_cycles)),
                  "cudaMalloc cycles");
  require_runtime(cudaMalloc(&device_sink, sizeof(*device_sink)),
                  "cudaMalloc sink");
  const std::uint64_t p0 = alias_address(sparse, mapping_bytes, kFlushPages);
  const std::uint64_t refresh_address = alias_address(
      sparse, mapping_bytes, kFlushPages + (refresh ? refresh_page : 0));
  const std::uint64_t refresh_next = alias_address(
      sparse, mapping_bytes,
      kFlushPages + (refresh ? refresh_page + 1 : 1));
  tlb_policy_probe<<<1, 32>>>(
      alias_address(sparse, mapping_bytes, 0), p0, refresh_address,
      insert_address - refresh_next, prime_pages, refresh, device_cycles,
      device_sink);
  require_runtime(cudaGetLastError(), "tlb_policy_probe launch");
  require_runtime(cudaDeviceSynchronize(), "tlb_policy_probe");
  std::vector<std::uint64_t> cycles(kTrials, 0);
  require_runtime(cudaMemcpy(cycles.data(), device_cycles,
                             cycles.size() * sizeof(cycles[0]),
                             cudaMemcpyDeviceToHost),
                  "cudaMemcpy cycles");
  std::sort(cycles.begin(), cycles.end());

  std::printf("# schema=1 compute_capability=%d sm_count=%d mapping_bytes=%zu "
              "trials=%d prime_pages=%d refresh=%s target=p%d\n",
              device_properties.major * 10 + device_properties.minor,
              device_properties.multiProcessorCount, mapping_bytes, kTrials,
              prime_pages, refresh ? argv[2] : "none", target);
  std::printf("minimum,p10,median,p90,maximum\n");
  std::printf("%llu,%llu,%llu,%llu,%llu\n",
              static_cast<unsigned long long>(cycles.front()),
              static_cast<unsigned long long>(cycles[kTrials / 10]),
              static_cast<unsigned long long>(cycles[kTrials / 2]),
              static_cast<unsigned long long>(cycles[(kTrials * 9) / 10]),
              static_cast<unsigned long long>(cycles.back()));
  std::printf("sample,cycles\n");
  for (int sample = 0; sample < kTrials; ++sample) {
    std::printf("%d,%llu\n", sample,
                static_cast<unsigned long long>(cycles[sample]));
  }

  cudaFree(device_sink);
  cudaFree(device_cycles);
  require_driver(cuMemUnmap(dense, mapping_bytes), "cuMemUnmap dense");
  for (int page = 0; page < kMappedPages; ++page) {
    require_driver(cuMemUnmap(sparse + static_cast<std::size_t>(page) * mapping_bytes,
                              mapping_bytes),
                   "cuMemUnmap sparse alias");
  }
  require_driver(cuMemAddressFree(dense, mapping_bytes),
                 "cuMemAddressFree dense");
  require_driver(cuMemAddressFree(
                     sparse, static_cast<std::size_t>(kMappedPages) * mapping_bytes),
                   "cuMemAddressFree sparse");
  require_driver(cuMemRelease(backing), "cuMemRelease");
  return 0;
}
