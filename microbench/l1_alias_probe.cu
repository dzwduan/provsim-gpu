// Distinguishes translated/physical L1 identity from virtual-address aliases.
// The dense and sparse ranges map the same backing allocation and therefore
// name the same physical cache lines through different virtual addresses.

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {

constexpr std::size_t kLineBytes = 128;
constexpr unsigned kPoints = 256;
constexpr unsigned kTranslationWarmRounds = 4;
constexpr unsigned kWarmRounds = 4;
constexpr unsigned kMeasuredRounds = 64;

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

__device__ __forceinline__ std::uint32_t load_ca(std::uint64_t address) {
  std::uint32_t next = 0;
  asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(next) : "l"(address) : "memory");
  return next;
}

__device__ __forceinline__ std::uint32_t load_cg(std::uint64_t address) {
  std::uint32_t next = 0;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(next) : "l"(address) : "memory");
  return next;
}

__device__ __forceinline__ std::uint64_t address_of(std::uint64_t base,
                                                     std::uint64_t alias_stride,
                                                     std::uint32_t line) {
  return base + static_cast<std::uint64_t>(line) * (alias_stride + kLineBytes);
}

extern "C" __global__ void l1_alias_probe(std::uint64_t dense, std::uint64_t measured,
                                           std::uint64_t alias_stride,
                                           std::uint32_t start,
                                           std::uint64_t* result) {
  std::uint32_t line = start;
  for (unsigned hop = 0; hop < kPoints * kTranslationWarmRounds; ++hop) {
    line = load_cg(address_of(measured, alias_stride, line));
  }
  for (unsigned hop = 0; hop < kPoints * kWarmRounds; ++hop) {
    line = load_ca(address_of(dense, 0, line));
  }

  const std::uint64_t begin = clock64();
  for (unsigned hop = 0; hop < kPoints; ++hop) {
    line = load_ca(address_of(measured, alias_stride, line));
  }
  const std::uint64_t end = clock64();
  result[0] = end - begin;
  result[1] = line;
}

extern "C" __global__ void l1_alias_reuse_probe(std::uint64_t sparse,
                                                 std::uint64_t alias_stride,
                                                 unsigned points,
                                                 std::uint64_t* result) {
  std::uint32_t sink = 0;
  for (unsigned round = 0; round < kTranslationWarmRounds; ++round) {
    for (unsigned alias = 0; alias < points; ++alias) {
      sink += load_cg(sparse + static_cast<std::uint64_t>(alias) * alias_stride);
    }
  }
  for (unsigned round = 0; round < kWarmRounds; ++round) {
    for (unsigned alias = 0; alias < points; ++alias) {
      sink += load_ca(sparse + static_cast<std::uint64_t>(alias) * alias_stride);
    }
  }

  const std::uint64_t begin = clock64();
  for (unsigned round = 0; round < kMeasuredRounds; ++round) {
    for (unsigned alias = 0; alias < points; ++alias) {
      sink += load_ca(sparse + static_cast<std::uint64_t>(alias) * alias_stride);
    }
  }
  const std::uint64_t end = clock64();
  result[0] = end - begin;
  result[1] = sink;
}

std::vector<unsigned> cycle_order() {
  std::vector<unsigned> order(kPoints);
  std::iota(order.begin(), order.end(), 0u);
  std::mt19937 generator(0x89a11a5u);
  std::shuffle(order.begin(), order.end(), generator);
  return order;
}

}  // namespace

int main(int argc, char** argv) {
  const bool pair_mode = argc == 2 &&
                         (std::strcmp(argv[1], "dense") == 0 ||
                          std::strcmp(argv[1], "alias") == 0);
  const bool reuse_mode = argc == 3 && std::strcmp(argv[1], "reuse") == 0;
  const unsigned reuse_points = reuse_mode
                                    ? static_cast<unsigned>(std::strtoul(argv[2], nullptr, 10))
                                    : 0;
  if ((!pair_mode && !reuse_mode) || (reuse_mode && reuse_points == 0)) {
    std::fprintf(stderr, "usage: l1-alias-probe {dense|alias|reuse POINTS}\n");
    return 2;
  }
  const bool use_alias = pair_mode && std::strcmp(argv[1], "alias") == 0;
  const unsigned alias_count = reuse_mode ? reuse_points : kPoints;

  require_runtime(cudaSetDevice(0), "cudaSetDevice");
  require_runtime(cudaFree(nullptr), "initialize primary context");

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
  if (kPoints * kLineBytes > mapping_bytes) {
    std::fprintf(stderr, "one VMM mapping cannot hold the probe lines\n");
    return 1;
  }

  CUmemGenericAllocationHandle backing = {};
  require_driver(cuMemCreate(&backing, mapping_bytes, &properties, 0), "cuMemCreate");
  CUdeviceptr dense = 0;
  CUdeviceptr sparse = 0;
  require_driver(cuMemAddressReserve(&dense, mapping_bytes, mapping_bytes, 0, 0),
                 "cuMemAddressReserve dense");
  require_driver(cuMemAddressReserve(&sparse, alias_count * mapping_bytes, mapping_bytes, 0, 0),
                 "cuMemAddressReserve sparse");
  require_driver(cuMemMap(dense, mapping_bytes, 0, backing, 0), "cuMemMap dense");
  for (unsigned alias = 0; alias < alias_count; ++alias) {
    require_driver(cuMemMap(sparse + alias * mapping_bytes, mapping_bytes, 0, backing, 0),
                   "cuMemMap sparse alias");
  }

  CUmemAccessDesc access = {};
  access.location = properties.location;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  require_driver(cuMemSetAccess(dense, mapping_bytes, &access, 1),
                 "cuMemSetAccess dense");
  require_driver(cuMemSetAccess(sparse, alias_count * mapping_bytes, &access, 1),
                 "cuMemSetAccess sparse");

  const std::vector<unsigned> order = cycle_order();
  std::vector<std::uint8_t> image(mapping_bytes, 0);
  for (unsigned position = 0; position < kPoints; ++position) {
    const unsigned line = order[position];
    const unsigned next = order[(position + 1) % kPoints];
    std::memcpy(image.data() + line * kLineBytes, &next, sizeof(next));
  }
  std::uint32_t line_zero_value = 0;
  std::memcpy(&line_zero_value, image.data(), sizeof(line_zero_value));
  require_runtime(cudaMemcpy(reinterpret_cast<void*>(dense), image.data(), image.size(),
                             cudaMemcpyHostToDevice),
                  "cudaMemcpy ring");

  std::uint64_t* device_result = nullptr;
  require_runtime(cudaMalloc(&device_result, 2 * sizeof(std::uint64_t)),
                  "cudaMalloc result");
  if (reuse_mode) {
    l1_alias_reuse_probe<<<1, 1>>>(sparse, mapping_bytes, reuse_points, device_result);
  } else {
    const std::uint64_t measured = use_alias ? sparse : dense;
    const std::uint64_t alias_stride = use_alias ? mapping_bytes : 0;
    l1_alias_probe<<<1, 1>>>(dense, measured, alias_stride, order.front(), device_result);
  }
  require_runtime(cudaGetLastError(), "L1 alias probe launch");
  std::uint64_t host_result[2] = {};
  require_runtime(cudaMemcpy(host_result, device_result, sizeof(host_result),
                             cudaMemcpyDeviceToHost),
                  "cudaMemcpy result");
  if (pair_mode && host_result[1] != order.front()) {
    std::fprintf(stderr, "ring did not close: got %llu expected %u\n",
                 static_cast<unsigned long long>(host_result[1]), order.front());
    return 1;
  }
  const std::uint32_t expected_reuse_sink =
      line_zero_value * (kTranslationWarmRounds + kWarmRounds + kMeasuredRounds) *
      reuse_points;
  if (reuse_mode && host_result[1] != expected_reuse_sink) {
    std::fprintf(stderr, "alias reuse returned %llu expected %u\n",
                 static_cast<unsigned long long>(host_result[1]), expected_reuse_sink);
    return 1;
  }

  cudaDeviceProp device_properties = {};
  require_runtime(cudaGetDeviceProperties(&device_properties, 0),
                  "cudaGetDeviceProperties");
  if (reuse_mode) {
    const unsigned measured_requests = reuse_points * kMeasuredRounds;
    std::printf("gpu=%s sm=%d.%d mode=reuse lines=%u mapping_bytes=%zu cycles=%llu "
                "cycles_per_request=%.3f\n",
                device_properties.name, device_properties.major, device_properties.minor,
                reuse_points, mapping_bytes,
                static_cast<unsigned long long>(host_result[0]),
                static_cast<double>(host_result[0]) / measured_requests);
  } else {
    std::printf("gpu=%s sm=%d.%d mode=%s lines=%u mapping_bytes=%zu cycles=%llu "
                "cycles_per_load=%.3f\n",
                device_properties.name, device_properties.major, device_properties.minor,
                use_alias ? "alias" : "dense", kPoints, mapping_bytes,
                static_cast<unsigned long long>(host_result[0]),
                static_cast<double>(host_result[0]) / kPoints);
  }

  require_runtime(cudaFree(device_result), "cudaFree result");
  require_driver(cuMemUnmap(dense, mapping_bytes), "cuMemUnmap dense");
  for (unsigned alias = 0; alias < alias_count; ++alias) {
    require_driver(cuMemUnmap(sparse + alias * mapping_bytes, mapping_bytes),
                   "cuMemUnmap sparse alias");
  }
  require_driver(cuMemAddressFree(dense, mapping_bytes), "cuMemAddressFree dense");
  require_driver(cuMemAddressFree(sparse, alias_count * mapping_bytes),
                 "cuMemAddressFree sparse");
  require_driver(cuMemRelease(backing), "cuMemRelease");
  return 0;
}
