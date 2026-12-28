// Keeps the physical L2 line sequence fixed while changing only the virtual
// mappings that name it. One 2 MiB VMM allocation is mapped once for the dense
// chain and repeatedly for the sparse chain; alias i uses physical line i.

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr std::size_t kLineBytes = 128;
constexpr int kMaxPoints = 2048;
constexpr int kWarmRounds = 8;
constexpr int kTimedRounds = 32;
constexpr int kRepetitions = 7;

void require_driver(CUresult result, const char* operation) {
  if (result == CUDA_SUCCESS) {
    return;
  }
  const char* name = nullptr;
  const char* detail = nullptr;
  cuGetErrorName(result, &name);
  cuGetErrorString(result, &detail);
  std::fprintf(stderr, "%s: %s: %s\n", operation, name == nullptr ? "unknown" : name,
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

__global__ void chase(std::uint64_t start, int warm_hops, int timed_hops,
                      std::uint64_t* result) {
  std::uint64_t address = start;
  for (int i = 0; i < warm_hops; ++i) {
    address = load_cg(address);
  }
  const std::uint64_t began = clock64();
  for (int i = 0; i < timed_hops; ++i) {
    address = load_cg(address);
  }
  const std::uint64_t ended = clock64();
  result[0] = ended - began;
  result[1] = address;
}

std::vector<int> cycle_order(int points, std::uint32_t seed) {
  std::vector<int> order(static_cast<std::size_t>(points));
  for (int i = 0; i < points; ++i) {
    order[static_cast<std::size_t>(i)] = i;
  }
  std::mt19937 generator(seed + static_cast<unsigned>(points));
  std::shuffle(order.begin(), order.end(), generator);
  return order;
}

std::uint64_t address_of(CUdeviceptr base, std::size_t mapping_bytes, int point,
                         bool sparse) {
  const std::uint64_t alias = sparse ? static_cast<std::uint64_t>(point) * mapping_bytes : 0;
  return static_cast<std::uint64_t>(base) + alias +
         static_cast<std::uint64_t>(point) * kLineBytes;
}

double measure_once(CUdeviceptr dense, CUdeviceptr sparse,
                    std::size_t mapping_bytes,
                    std::vector<std::uint8_t>* image, int points,
                    bool use_sparse, std::uint32_t seed,
                    std::uint64_t* device_result) {
  std::fill(image->begin(), image->end(), 0);
  const std::vector<int> order = cycle_order(points, seed);
  const CUdeviceptr base = use_sparse ? sparse : dense;
  for (int i = 0; i < points; ++i) {
    const int physical = order[static_cast<std::size_t>(i)];
    const int next = order[static_cast<std::size_t>((i + 1) % points)];
    const std::uint64_t next_address = address_of(base, mapping_bytes, next, use_sparse);
    std::memcpy(image->data() + static_cast<std::size_t>(physical) * kLineBytes,
                &next_address, sizeof(next_address));
  }
  require_runtime(cudaMemcpy(reinterpret_cast<void*>(dense), image->data(), image->size(),
                             cudaMemcpyHostToDevice),
                  "cudaMemcpy chain image");

  const std::uint64_t start = address_of(base, mapping_bytes, order.front(), use_sparse);
  const int warm_hops = points * kWarmRounds;
  const int timed_hops = points * kTimedRounds;
  chase<<<1, 1>>>(start, warm_hops, timed_hops, device_result);
  require_runtime(cudaGetLastError(), "chase launch");
  std::uint64_t host_result[2] = {};
  require_runtime(cudaMemcpy(host_result, device_result, sizeof(host_result),
                             cudaMemcpyDeviceToHost),
                  "cudaMemcpy result");
  if (host_result[1] != start) {
    std::fprintf(stderr, "chase did not close: got 0x%llx expected 0x%llx\n",
                 static_cast<unsigned long long>(host_result[1]),
                 static_cast<unsigned long long>(start));
    std::exit(1);
  }
  return static_cast<double>(host_result[0]) / timed_hops;
}

struct Measurement {
  double dense;
  double sparse;
  double delta;
};

Measurement measure_pair(CUdeviceptr dense, CUdeviceptr sparse,
                         std::size_t mapping_bytes,
                         std::vector<std::uint8_t>* image, int points,
                         std::uint32_t seed, std::uint64_t* device_result) {
  std::vector<double> dense_samples;
  std::vector<double> sparse_samples;
  std::vector<double> delta_samples;
  for (int repetition = 0; repetition < kRepetitions; ++repetition) {
    double dense_cycles = 0;
    double sparse_cycles = 0;
    if ((repetition & 1) == 0) {
      dense_cycles = measure_once(dense, sparse, mapping_bytes, image, points,
                                  false, seed, device_result);
      sparse_cycles = measure_once(dense, sparse, mapping_bytes, image, points,
                                   true, seed, device_result);
    } else {
      sparse_cycles = measure_once(dense, sparse, mapping_bytes, image, points,
                                   true, seed, device_result);
      dense_cycles = measure_once(dense, sparse, mapping_bytes, image, points,
                                  false, seed, device_result);
    }
    dense_samples.push_back(dense_cycles);
    sparse_samples.push_back(sparse_cycles);
    delta_samples.push_back(sparse_cycles - dense_cycles);
  }
  std::sort(dense_samples.begin(), dense_samples.end());
  std::sort(sparse_samples.begin(), sparse_samples.end());
  std::sort(delta_samples.begin(), delta_samples.end());
  const std::size_t middle = dense_samples.size() / 2;
  Measurement result = {dense_samples[middle], sparse_samples[middle],
                        delta_samples[middle]};
  return result;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 1 && argc != 2 && argc != 4) {
    std::fprintf(stderr,
                 "usage: tlb-alias-probe [seed [points dense|sparse]]\n");
    return 2;
  }
  const std::uint32_t seed = argc == 2
                                 ? static_cast<std::uint32_t>(
                                       std::strtoul(argv[1], nullptr, 0))
                                 : (argc == 4
                                        ? static_cast<std::uint32_t>(
                                              std::strtoul(argv[1], nullptr, 0))
                                        : 0x5eedu);
  const int selected_points =
      argc == 4 ? static_cast<int>(std::strtol(argv[2], nullptr, 0)) : 0;
  const bool selected_sparse = argc == 4 && std::strcmp(argv[3], "sparse") == 0;
  if (argc == 4 && (selected_points <= 0 || selected_points > kMaxPoints ||
                    (!selected_sparse && std::strcmp(argv[3], "dense") != 0))) {
    std::fprintf(stderr, "single-point mode requires 1..%d and dense or sparse\n",
                 kMaxPoints);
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
  std::size_t recommended_bytes = 0;
  require_driver(cuMemGetAllocationGranularity(&mapping_bytes, &properties,
                                                CU_MEM_ALLOC_GRANULARITY_MINIMUM),
                 "cuMemGetAllocationGranularity minimum");
  require_driver(cuMemGetAllocationGranularity(&recommended_bytes, &properties,
                                                CU_MEM_ALLOC_GRANULARITY_RECOMMENDED),
                 "cuMemGetAllocationGranularity recommended");
  if (static_cast<std::size_t>(kMaxPoints) * kLineBytes > mapping_bytes) {
    std::fprintf(stderr, "one backing mapping cannot hold %d cache lines\n", kMaxPoints);
    return 1;
  }

  CUmemGenericAllocationHandle backing = {};
  require_driver(cuMemCreate(&backing, mapping_bytes, &properties, 0), "cuMemCreate");
  CUdeviceptr dense = 0;
  CUdeviceptr sparse = 0;
  require_driver(cuMemAddressReserve(&dense, mapping_bytes, mapping_bytes, 0, 0),
                 "cuMemAddressReserve dense");
  require_driver(cuMemAddressReserve(&sparse, static_cast<std::size_t>(kMaxPoints) * mapping_bytes,
                                     mapping_bytes, 0, 0),
                 "cuMemAddressReserve sparse");
  require_driver(cuMemMap(dense, mapping_bytes, 0, backing, 0), "cuMemMap dense");
  for (int i = 0; i < kMaxPoints; ++i) {
    require_driver(cuMemMap(sparse + static_cast<std::size_t>(i) * mapping_bytes,
                            mapping_bytes, 0, backing, 0),
                   "cuMemMap sparse alias");
  }
  CUmemAccessDesc access = {};
  access.location = properties.location;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  require_driver(cuMemSetAccess(dense, mapping_bytes, &access, 1), "cuMemSetAccess dense");
  require_driver(cuMemSetAccess(sparse, static_cast<std::size_t>(kMaxPoints) * mapping_bytes,
                                &access, 1),
                 "cuMemSetAccess sparse");

  std::uint64_t* device_result = nullptr;
  require_runtime(cudaMalloc(&device_result, 2 * sizeof(std::uint64_t)), "cudaMalloc result");
  std::vector<std::uint8_t> image(mapping_bytes, 0);
  const int point_counts[] = {1,   2,   4,   8,   15,  16,  17,  18,  19,  20,  21,
                              22,  23,  24,  32,  64,  128, 256, 512, 1024, 2048};
  std::printf("# schema=3 seed=%u compute_capability=%d sm_count=%d\n", seed,
              device_properties.major * 10 + device_properties.minor,
              device_properties.multiProcessorCount);
  std::printf("minimum_mapping_bytes=%zu recommended_mapping_bytes=%zu\n", mapping_bytes,
              recommended_bytes);
  if (argc == 4) {
    const double cycles = measure_once(
        dense, sparse, mapping_bytes, &image, selected_points, selected_sparse,
        seed, device_result);
    std::printf("single_points=%d path=%s cycles=%.3f\n", selected_points,
                selected_sparse ? "sparse" : "dense", cycles);
  } else {
    std::printf("points,dense_cycles,sparse_cycles,delta_cycles\n");
    for (int points : point_counts) {
      const Measurement measured = measure_pair(
          dense, sparse, mapping_bytes, &image, points, seed, device_result);
      std::printf("%d,%.3f,%.3f,%.3f\n", points, measured.dense,
                  measured.sparse, measured.delta);
    }
  }

  require_runtime(cudaFree(device_result), "cudaFree result");
  require_driver(cuMemUnmap(dense, mapping_bytes), "cuMemUnmap dense");
  for (int i = 0; i < kMaxPoints; ++i) {
    require_driver(cuMemUnmap(sparse + static_cast<std::size_t>(i) * mapping_bytes,
                              mapping_bytes),
                   "cuMemUnmap sparse alias");
  }
  require_driver(cuMemAddressFree(dense, mapping_bytes), "cuMemAddressFree dense");
  require_driver(cuMemAddressFree(sparse, static_cast<std::size_t>(kMaxPoints) * mapping_bytes),
                 "cuMemAddressFree sparse");
  require_driver(cuMemRelease(backing), "cuMemRelease");
  return 0;
}
