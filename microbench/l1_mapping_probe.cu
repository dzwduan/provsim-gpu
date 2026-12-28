// Direct data-L1 prime/probe experiment for a selected NVIDIA target's set
// mapping and replacement. A retained target listing must prove that the timed region contains exactly one
// .ca load before any result from this executable is used as hardware evidence.

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr std::size_t kLineBytes = 128;
constexpr std::size_t kDenseBytes = 8u * 1024u * 1024u;
constexpr unsigned kDynamicSharedBytes = 16u * 1024u;

struct Case {
  std::string id;
  std::string role;
  std::string layout;
  unsigned base_line = 0;
  unsigned stride_lines = 0;
  unsigned candidates = 0;
  std::string order;
  int refresh_after = -1;
  unsigned repetitions = 0;
};

void require_runtime(cudaError_t result, const char* operation) {
  if (result == cudaSuccess) {
    return;
  }
  std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(result));
  std::exit(1);
}

void require_driver(CUresult result, const char* operation) {
  if (result == CUDA_SUCCESS) {
    return;
  }
  const char* name = nullptr;
  const char* detail = nullptr;
  cuGetErrorName(result, &name);
  cuGetErrorString(result, &detail);
  std::fprintf(stderr, "%s: %s: %s\n", operation,
               name == nullptr ? "unknown" : name,
               detail == nullptr ? "unknown" : detail);
  std::exit(1);
}

unsigned parse_unsigned(const std::string& text, const char* field) {
  char* end = nullptr;
  const unsigned long value = std::strtoul(text.c_str(), &end, 10);
  if (text.empty() || end == nullptr || *end != '\0' ||
      value > std::numeric_limits<unsigned>::max()) {
    std::fprintf(stderr, "invalid %s: %s\n", field, text.c_str());
    std::exit(2);
  }
  return static_cast<unsigned>(value);
}

std::vector<std::string> split_csv(const std::string& line) {
  std::vector<std::string> fields;
  std::istringstream input(line);
  std::string field;
  while (std::getline(input, field, ',')) {
    fields.push_back(field);
  }
  if (!line.empty() && line.back() == ',') {
    fields.emplace_back();
  }
  return fields;
}

std::vector<Case> read_plan(const char* path) {
  std::ifstream input(path);
  if (!input) {
    std::fprintf(stderr, "cannot read plan: %s\n", path);
    std::exit(2);
  }
  std::string line;
  if (!std::getline(input, line) ||
      line != "case_id,role,layout,base_line,stride_lines,candidates,order,"
              "refresh_after,repetitions,mod4_lru_prediction") {
    std::fprintf(stderr, "plan has an unexpected header: %s\n", path);
    std::exit(2);
  }

  std::vector<Case> cases;
  unsigned line_number = 1;
  while (std::getline(input, line)) {
    ++line_number;
    if (line.empty()) {
      continue;
    }
    const std::vector<std::string> fields = split_csv(line);
    if (fields.size() != 10) {
      std::fprintf(stderr, "%s:%u: expected 10 CSV fields\n", path, line_number);
      std::exit(2);
    }
    Case item;
    item.id = fields[0];
    item.role = fields[1];
    item.layout = fields[2];
    item.base_line = parse_unsigned(fields[3], "base_line");
    item.stride_lines = parse_unsigned(fields[4], "stride_lines");
    item.candidates = parse_unsigned(fields[5], "candidates");
    item.order = fields[6];
    item.refresh_after = fields[7] == "none"
                             ? -1
                             : static_cast<int>(parse_unsigned(fields[7], "refresh_after"));
    item.repetitions = parse_unsigned(fields[8], "repetitions");

    const bool layout_ok = item.layout == "hot" || item.layout == "dense" ||
                           item.layout == "alias";
    const bool order_ok = item.order == "forward" || item.order == "reverse";
    if (item.id.empty() || !layout_ok || !order_ok || item.repetitions == 0 ||
        (item.layout == "hot" && item.candidates != 0) ||
        (item.layout == "dense" && item.stride_lines == 0) ||
        (item.refresh_after >= 0 &&
         static_cast<unsigned>(item.refresh_after) >= item.candidates)) {
      std::fprintf(stderr, "%s:%u: invalid L1 mapping case\n", path, line_number);
      std::exit(2);
    }
    cases.push_back(std::move(item));
  }
  if (cases.empty()) {
    std::fprintf(stderr, "plan contains no cases: %s\n", path);
    std::exit(2);
  }
  return cases;
}

__device__ __forceinline__ std::uint32_t load_ca(std::uint64_t address) {
  std::uint32_t value = 0;
  asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
  return value;
}

__device__ __forceinline__ std::uint64_t load_cg(const std::uint64_t* address) {
  std::uint64_t value = 0;
  asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(value) : "l"(address) : "memory");
  return value;
}

__device__ __forceinline__ std::uint64_t timed_load_ca(std::uint64_t target,
                                                        std::uint32_t predecessor,
                                                        std::uint32_t* value) {
  std::uint64_t begin = 0;
  std::uint64_t end = 0;
  std::uint32_t loaded = 0;
  asm volatile("{\n\t"
               ".reg .pred predecessor_nonzero, loaded_nonzero;\n\t"
               "setp.ne.u32 predecessor_nonzero, %4, 0;\n\t"
               "@predecessor_nonzero nanosleep.u32 1;\n\t"
               "mov.u64 %0, %%clock64;\n\t"
               "ld.global.ca.u32 %2, [%3];\n\t"
               "setp.ne.u32 loaded_nonzero, %2, 0;\n\t"
               "@loaded_nonzero nanosleep.u32 1;\n\t"
               "mov.u64 %1, %%clock64;\n\t"
               "}"
               : "=&l"(begin), "=l"(end), "=r"(loaded)
               : "l"(target), "r"(predecessor)
               : "memory");
  *value = loaded;
  return end - begin;
}

extern "C" __global__ void l1_mapping_prime_probe(
    std::uint64_t target, const std::uint64_t* candidate_addresses,
    unsigned candidate_count, int refresh_after, unsigned repetitions,
    std::uint64_t* elapsed, std::uint32_t* sink) {
  extern __shared__ std::uint64_t samples[];
  if (threadIdx.x != 0 || blockIdx.x != 0) {
    return;
  }

  std::uint32_t dependency = 0;
  for (unsigned repetition = 0; repetition < repetitions; ++repetition) {
    dependency = load_ca(target + dependency);
#pragma unroll 1
    for (unsigned position = 0; position < candidate_count; ++position) {
      const unsigned selected = position;
      const std::uint64_t candidate = load_cg(candidate_addresses + selected);
      dependency = load_ca(candidate + dependency);
      if (static_cast<int>(position + 1) == refresh_after) {
        dependency = load_ca(target + dependency);
      }
    }
    samples[repetition] = timed_load_ca(target, dependency, &dependency);
  }

  for (unsigned repetition = 0; repetition < repetitions; ++repetition) {
    elapsed[repetition] = samples[repetition];
  }
  *sink = dependency;
}

std::vector<std::uint64_t> make_addresses(const Case& item, std::uint64_t dense,
                                          std::uint64_t alias_dense,
                                          std::uint64_t alias_sparse,
                                          std::size_t mapping_bytes,
                                          std::uint64_t* target) {
  std::vector<std::uint64_t> addresses;
  addresses.reserve(item.candidates);
  if (item.layout == "alias") {
    if ((static_cast<std::size_t>(item.base_line) + 1) * kLineBytes > mapping_bytes) {
      std::fprintf(stderr, "%s: alias base_line is outside one VMM mapping\n",
                   item.id.c_str());
      std::exit(2);
    }
    *target = alias_dense + static_cast<std::uint64_t>(item.base_line) * kLineBytes;
    for (unsigned candidate = 0; candidate < item.candidates; ++candidate) {
      addresses.push_back(alias_sparse +
                          static_cast<std::uint64_t>(candidate) * mapping_bytes +
                          static_cast<std::uint64_t>(item.base_line) * kLineBytes);
    }
  } else {
    *target = dense + static_cast<std::uint64_t>(item.base_line) * kLineBytes;
    for (unsigned candidate = 0; candidate < item.candidates; ++candidate) {
      const std::uint64_t line = static_cast<std::uint64_t>(item.base_line) +
                                 static_cast<std::uint64_t>(candidate + 1) *
                                     item.stride_lines;
      if ((line + 1) * kLineBytes > kDenseBytes) {
        std::fprintf(stderr, "%s: dense candidate is outside the allocation\n",
                     item.id.c_str());
        std::exit(2);
      }
      addresses.push_back(dense + line * kLineBytes);
    }
  }
  if (item.order == "reverse") {
    std::reverse(addresses.begin(), addresses.end());
  }
  return addresses;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: l1-mapping-probe PLAN.csv\n");
    return 2;
  }
  const std::vector<Case> cases = read_plan(argv[1]);
  unsigned max_candidates = 0;
  unsigned max_repetitions = 0;
  for (const Case& item : cases) {
    max_candidates = std::max(max_candidates, item.candidates);
    max_repetitions = std::max(max_repetitions, item.repetitions);
  }
  // A hot control has no candidate addresses, but the VMM alias reservation
  // still needs one mapping-sized slot so a single-case direct run is valid.
  max_candidates = std::max(1u, max_candidates);
  if (max_repetitions * sizeof(std::uint64_t) > kDynamicSharedBytes) {
    std::fprintf(stderr, "plan repetitions exceed the shared sample buffer\n");
    return 2;
  }

  require_runtime(cudaSetDevice(0), "cudaSetDevice");
  require_runtime(cudaFree(nullptr), "initialize primary context");
  cudaDeviceProp device_properties = {};
  require_runtime(cudaGetDeviceProperties(&device_properties, 0),
                  "cudaGetDeviceProperties");

  std::uint8_t* dense_allocation = nullptr;
  require_runtime(cudaMalloc(&dense_allocation, kDenseBytes), "cudaMalloc dense");
  require_runtime(cudaMemset(dense_allocation, 0, kDenseBytes), "cudaMemset dense");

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
  CUmemGenericAllocationHandle backing = {};
  require_driver(cuMemCreate(&backing, mapping_bytes, &properties, 0), "cuMemCreate");

  CUdeviceptr alias_dense = 0;
  CUdeviceptr alias_sparse = 0;
  require_driver(cuMemAddressReserve(&alias_dense, mapping_bytes, mapping_bytes, 0, 0),
                 "cuMemAddressReserve alias dense");
  require_driver(cuMemAddressReserve(&alias_sparse,
                                     static_cast<std::size_t>(max_candidates) *
                                         mapping_bytes,
                                     mapping_bytes, 0, 0),
                 "cuMemAddressReserve alias sparse");
  require_driver(cuMemMap(alias_dense, mapping_bytes, 0, backing, 0),
                 "cuMemMap alias dense");
  for (unsigned alias = 0; alias < max_candidates; ++alias) {
    require_driver(cuMemMap(alias_sparse + static_cast<std::size_t>(alias) * mapping_bytes,
                            mapping_bytes, 0, backing, 0),
                   "cuMemMap alias sparse");
  }
  CUmemAccessDesc access = {};
  access.location = properties.location;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  require_driver(cuMemSetAccess(alias_dense, mapping_bytes, &access, 1),
                 "cuMemSetAccess alias dense");
  require_driver(cuMemSetAccess(alias_sparse,
                                static_cast<std::size_t>(max_candidates) * mapping_bytes,
                                &access, 1),
                 "cuMemSetAccess alias sparse");
  std::vector<std::uint8_t> zeros(mapping_bytes, 0);
  require_runtime(cudaMemcpy(reinterpret_cast<void*>(alias_dense), zeros.data(),
                             zeros.size(), cudaMemcpyHostToDevice),
                  "cudaMemcpy alias image");

  std::uint64_t* device_addresses = nullptr;
  std::uint64_t* device_elapsed = nullptr;
  std::uint32_t* device_sink = nullptr;
  require_runtime(cudaMalloc(&device_addresses,
                             std::max(1u, max_candidates) * sizeof(*device_addresses)),
                  "cudaMalloc candidate addresses");
  require_runtime(cudaMalloc(&device_elapsed,
                             max_repetitions * sizeof(*device_elapsed)),
                  "cudaMalloc elapsed");
  require_runtime(cudaMalloc(&device_sink, sizeof(*device_sink)), "cudaMalloc sink");

  std::printf("# gpu=%s sm=%d.%d mapping_bytes=%zu dense_base=0x%llx "
              "alias_dense=0x%llx alias_sparse=0x%llx dynamic_shared_bytes=%u\n",
              device_properties.name, device_properties.major, device_properties.minor,
              mapping_bytes,
              static_cast<unsigned long long>(
                  reinterpret_cast<std::uintptr_t>(dense_allocation)),
              static_cast<unsigned long long>(alias_dense),
              static_cast<unsigned long long>(alias_sparse), kDynamicSharedBytes);
  std::printf("case_id,role,layout,base_line,stride_lines,candidates,order,"
              "refresh_after,repetition,target_address,cycles\n");
  for (const Case& item : cases) {
    std::uint64_t target = 0;
    const std::vector<std::uint64_t> addresses = make_addresses(
        item, reinterpret_cast<std::uint64_t>(dense_allocation), alias_dense,
        alias_sparse, mapping_bytes, &target);
    if (!addresses.empty()) {
      require_runtime(cudaMemcpy(device_addresses, addresses.data(),
                                 addresses.size() * sizeof(addresses[0]),
                                 cudaMemcpyHostToDevice),
                      "cudaMemcpy candidate addresses");
    }
    l1_mapping_prime_probe<<<1, 1, kDynamicSharedBytes>>>(
        target, device_addresses, item.candidates, item.refresh_after,
        item.repetitions, device_elapsed, device_sink);
    require_runtime(cudaGetLastError(), "l1_mapping_prime_probe launch");
    std::vector<std::uint64_t> elapsed(item.repetitions, 0);
    std::uint32_t sink = 1;
    require_runtime(cudaMemcpy(elapsed.data(), device_elapsed,
                               elapsed.size() * sizeof(elapsed[0]),
                               cudaMemcpyDeviceToHost),
                    "cudaMemcpy elapsed");
    require_runtime(cudaMemcpy(&sink, device_sink, sizeof(sink), cudaMemcpyDeviceToHost),
                    "cudaMemcpy sink");
    if (sink != 0) {
      std::fprintf(stderr, "%s: dependent load chain returned %u, expected zero\n",
                   item.id.c_str(), sink);
      return 1;
    }
    for (unsigned repetition = 0; repetition < item.repetitions; ++repetition) {
      std::printf("%s,%s,%s,%u,%u,%u,%s,%s,%u,0x%llx,%llu\n", item.id.c_str(),
                  item.role.c_str(), item.layout.c_str(), item.base_line,
                  item.stride_lines, item.candidates, item.order.c_str(),
                  item.refresh_after < 0 ? "none" : std::to_string(item.refresh_after).c_str(),
                  repetition, static_cast<unsigned long long>(target),
                  static_cast<unsigned long long>(elapsed[repetition]));
    }
  }

  require_runtime(cudaFree(device_sink), "cudaFree sink");
  require_runtime(cudaFree(device_elapsed), "cudaFree elapsed");
  require_runtime(cudaFree(device_addresses), "cudaFree candidate addresses");
  require_driver(cuMemUnmap(alias_dense, mapping_bytes), "cuMemUnmap alias dense");
  for (unsigned alias = 0; alias < max_candidates; ++alias) {
    require_driver(cuMemUnmap(alias_sparse + static_cast<std::size_t>(alias) * mapping_bytes,
                              mapping_bytes),
                   "cuMemUnmap alias sparse");
  }
  require_driver(cuMemAddressFree(alias_dense, mapping_bytes),
                 "cuMemAddressFree alias dense");
  require_driver(cuMemAddressFree(alias_sparse,
                                  static_cast<std::size_t>(max_candidates) * mapping_bytes),
                 "cuMemAddressFree alias sparse");
  require_driver(cuMemRelease(backing), "cuMemRelease");
  require_runtime(cudaFree(dense_allocation), "cudaFree dense");
  return 0;
}
