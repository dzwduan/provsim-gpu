// Identifies the sharing domain of Ampere LTP uTLBs. A prime CTA touches 16
// VMM aliases of one physical allocation. The timed load is then issued by the
// same CTA, another CTA on the same SM, or consecutive physical SM ids. Host
// validation rejects any launch whose observed SM placement does not match the
// selected relation.

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr int kFlushPages = 64;
constexpr int kPrimePages = 16;
constexpr int kMappedPages = kFlushPages + kPrimePages;
constexpr int kTrials = 64;
constexpr std::size_t kLineBytes = 128;
constexpr std::size_t kFlagOffset = 4096;
constexpr std::size_t kRoleOffset = 8192;
constexpr std::uint64_t kWaitCycles = 200000000ull;

enum Mode : int {
  kSelf = 0,
  kSameSm = 1,
  kAdjacentSm = 2,
};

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

__device__ __forceinline__ std::uint32_t read_smid() {
  std::uint32_t value = 0;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(value));
  return value;
}

__device__ __forceinline__ std::uint64_t load_cg(std::uint64_t address) {
  std::uint64_t next = 0;
  asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(next) : "l"(address) : "memory");
  return next;
}

__device__ __forceinline__ std::uint64_t chase(std::uint64_t address,
                                                int hops) {
  for (int hop = 0; hop < hops; ++hop) address = load_cg(address);
  return address;
}

__device__ __forceinline__ bool wait_until(
    volatile std::uint32_t* address, std::uint32_t expected) {
  const std::uint64_t began = clock64();
  while (*address != expected) {
    if (clock64() - began >= kWaitCycles) return false;
  }
  return true;
}

__global__ void tlb_topology_probe(std::uint64_t flush_start,
                                   std::uint64_t target,
                                   std::uint64_t flag_base,
                                   std::uint64_t role_base,
                                   int mode,
                                   std::uint64_t* cold_cycles,
                                   std::uint64_t* warm_cycles,
                                   std::uint64_t* values,
                                   std::uint32_t* smids,
                                   std::uint32_t* roles,
                                   std::uint32_t* faults) {
  __shared__ std::uint64_t target_value;
  __shared__ std::uint32_t shared_role;
  __shared__ std::uint32_t shared_fault;
  const bool leader = threadIdx.x == 0;
  const unsigned mask = __activemask();
  const std::uint32_t smid = read_smid();
  const std::uint32_t group = mode == kSameSm ? smid : smid / 2;
  std::uint32_t role = smid % 2;
  if (mode == kSameSm && leader) {
    shared_role = atomicAdd(reinterpret_cast<std::uint32_t*>(role_base) + smid, 1u);
  }
  if (leader) shared_fault = 0;
  __syncwarp(mask);
  if (mode == kSameSm) role = shared_role;
  volatile std::uint32_t* flag = reinterpret_cast<volatile std::uint32_t*>(
      flag_base + static_cast<std::uint64_t>(group) * 3 * sizeof(std::uint32_t));
  volatile std::uint32_t* primed = flag + 1;
  volatile std::uint32_t* acknowledged = flag + 2;

  std::uint64_t cold_total = 0;
  std::uint64_t warm_total = 0;
  std::uint64_t value_accum = 0;
  for (int trial = 0; trial < kTrials; ++trial) {
    if (mode != kSelf && role == 0) {
      if (leader) {
        if (!wait_until(flag, static_cast<std::uint32_t>(trial + 1))) {
          shared_fault = 1;
        } else {
          target_value = chase(target, kPrimePages);
          if (target_value != target) shared_fault = 2;
          __threadfence();
          *primed = static_cast<std::uint32_t>(trial + 1);
          if (!wait_until(acknowledged,
                          static_cast<std::uint32_t>(trial + 1))) {
            shared_fault = 3;
          }
        }
      }
      __syncwarp(mask);
      if (shared_fault != 0) break;
      continue;
    }

    if (leader) {
      target_value = chase(flush_start, kFlushPages);
      value_accum ^= target_value + static_cast<std::uint64_t>(trial);
      target_value = target;
    }
    __syncwarp(mask);
    const std::uint64_t began = clock64();
    if (leader) target_value = load_cg(target_value);
    __syncwarp(mask);
    const std::uint64_t ended = clock64();
    if (leader) {
      cold_total += ended - began;
      value_accum ^= target_value + static_cast<std::uint64_t>(trial);
      target_value = chase(flush_start, kFlushPages);
      value_accum ^= target_value + static_cast<std::uint64_t>(trial + 1);
      if (mode == kSelf) {
        target_value = chase(target, kPrimePages);
      } else {
        __threadfence();
        *flag = static_cast<std::uint32_t>(trial + 1);
        if (!wait_until(primed, static_cast<std::uint32_t>(trial + 1))) {
          shared_fault = 4;
        }
        target_value = target;
      }
    }
    __syncwarp(mask);
    if (shared_fault != 0) break;
    const std::uint64_t warm_began = clock64();
    if (leader) target_value = load_cg(target_value);
    __syncwarp(mask);
    const std::uint64_t warm_ended = clock64();
    if (leader) {
      warm_total += warm_ended - warm_began;
      value_accum ^= target_value + static_cast<std::uint64_t>(trial + 2);
      if (mode != kSelf) {
        __threadfence();
        *acknowledged = static_cast<std::uint32_t>(trial + 1);
      }
    }
  }
  if (leader) {
    cold_cycles[blockIdx.x] = cold_total;
    warm_cycles[blockIdx.x] = warm_total;
    values[blockIdx.x] = value_accum;
    smids[blockIdx.x] = smid;
    roles[blockIdx.x] = role;
    faults[blockIdx.x] = shared_fault;
  }
}

std::uint64_t alias_address(CUdeviceptr sparse, std::size_t mapping_bytes,
                            int page, std::size_t offset = 0) {
  return static_cast<std::uint64_t>(sparse) +
         static_cast<std::uint64_t>(page) * mapping_bytes +
         static_cast<std::uint64_t>(page) * kLineBytes + offset;
}

const char* mode_name(int mode) {
  switch (mode) {
    case kSelf: return "self";
    case kSameSm: return "same-sm";
    case kAdjacentSm: return "adjacent-sm";
  }
  return "unknown";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: tlb-topology-probe <self|same-sm|adjacent-sm>\n");
    return 2;
  }
  int mode = -1;
  for (int candidate = kSelf; candidate <= kAdjacentSm; ++candidate) {
    if (std::strcmp(argv[1], mode_name(candidate)) == 0) mode = candidate;
  }
  if (mode < 0) {
    std::fprintf(stderr, "unknown topology mode: %s\n", argv[1]);
    return 2;
  }

  require_runtime(cudaSetDevice(0), "cudaSetDevice");
  require_runtime(cudaFree(nullptr), "initialize primary context");
  cudaDeviceProp device_properties = {};
  require_runtime(cudaGetDeviceProperties(&device_properties, 0),
                  "cudaGetDeviceProperties");
  if ((device_properties.multiProcessorCount % 2) != 0) {
    std::fprintf(stderr, "topology probe requires an even SM count\n");
    return 1;
  }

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
  if (kRoleOffset + static_cast<std::size_t>(device_properties.multiProcessorCount) *
                        sizeof(std::uint32_t) > mapping_bytes) {
    std::fprintf(stderr, "flag table does not fit the VMM allocation\n");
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
  for (int page = 0; page < kFlushPages; ++page) {
    const std::uint64_t next = alias_address(
        sparse, mapping_bytes, (page + 1) % kFlushPages);
    std::memcpy(image.data() + static_cast<std::size_t>(page) * kLineBytes,
                &next, sizeof(next));
  }
  for (int offset = 0; offset < kPrimePages; ++offset) {
    const int page = kFlushPages + offset;
    const std::uint64_t next = alias_address(
        sparse, mapping_bytes, kFlushPages + (offset + 1) % kPrimePages);
    std::memcpy(image.data() + static_cast<std::size_t>(page) * kLineBytes,
                &next, sizeof(next));
  }
  require_runtime(cudaMemcpy(reinterpret_cast<void*>(dense), image.data(), image.size(),
                             cudaMemcpyHostToDevice),
                  "cudaMemcpy image");

  const int requested_capacity = mode == kSameSm ? 2 : 1;
  cudaFuncAttributes function_attributes = {};
  require_runtime(cudaFuncGetAttributes(&function_attributes, tlb_topology_probe),
                  "cudaFuncGetAttributes");
  const std::size_t max_dynamic_shared =
      static_cast<std::size_t>(device_properties.sharedMemPerBlockOptin) -
      function_attributes.sharedSizeBytes;
  require_runtime(cudaFuncSetAttribute(
                      tlb_topology_probe,
                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                      static_cast<int>(max_dynamic_shared)),
                  "cudaFuncSetAttribute max dynamic shared");
  std::size_t dynamic_shared = 0;
  bool capacity_found = false;
  for (std::size_t bytes = 0;
       bytes <= max_dynamic_shared;
       bytes += 128) {
    int capacity = 0;
    require_runtime(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                        &capacity, tlb_topology_probe, 32, bytes),
                    "cudaOccupancyMaxActiveBlocksPerMultiprocessor");
    if (capacity == requested_capacity) {
      dynamic_shared = bytes;
      capacity_found = true;
      break;
    }
  }
  if (!capacity_found) {
    std::fprintf(stderr, "cannot realize resident capacity %d\n",
                 requested_capacity);
    return 1;
  }

  const std::uint32_t blocks = static_cast<std::uint32_t>(
      device_properties.multiProcessorCount * requested_capacity);
  std::uint64_t* device_cold_cycles = nullptr;
  std::uint64_t* device_warm_cycles = nullptr;
  std::uint64_t* device_values = nullptr;
  std::uint32_t* device_smids = nullptr;
  std::uint32_t* device_roles = nullptr;
  std::uint32_t* device_faults = nullptr;
  require_runtime(cudaMalloc(&device_cold_cycles,
                             blocks * sizeof(*device_cold_cycles)),
                  "cudaMalloc cold cycles");
  require_runtime(cudaMalloc(&device_warm_cycles,
                             blocks * sizeof(*device_warm_cycles)),
                  "cudaMalloc warm cycles");
  require_runtime(cudaMalloc(&device_values, blocks * sizeof(*device_values)),
                  "cudaMalloc values");
  require_runtime(cudaMalloc(&device_smids, blocks * sizeof(*device_smids)),
                  "cudaMalloc smids");
  require_runtime(cudaMalloc(&device_roles, blocks * sizeof(*device_roles)),
                  "cudaMalloc roles");
  require_runtime(cudaMalloc(&device_faults, blocks * sizeof(*device_faults)),
                  "cudaMalloc faults");

  const std::uint64_t flag_base =
      alias_address(sparse, mapping_bytes, kMappedPages - 1, kFlagOffset);
  const std::uint64_t role_base =
      alias_address(sparse, mapping_bytes, kMappedPages - 1, kRoleOffset);
  tlb_topology_probe<<<blocks, 32, dynamic_shared>>>(
      alias_address(sparse, mapping_bytes, 0),
      alias_address(sparse, mapping_bytes, kFlushPages), flag_base, role_base,
      mode, device_cold_cycles, device_warm_cycles, device_values,
      device_smids, device_roles, device_faults);
  require_runtime(cudaGetLastError(), "tlb_topology_probe launch");
  require_runtime(cudaDeviceSynchronize(), "tlb_topology_probe");

  std::vector<std::uint64_t> cold_cycles(blocks, 0);
  std::vector<std::uint64_t> warm_cycles(blocks, 0);
  std::vector<std::uint32_t> smids(blocks, 0);
  std::vector<std::uint32_t> roles(blocks, 0);
  std::vector<std::uint32_t> faults(blocks, 0);
  require_runtime(cudaMemcpy(cold_cycles.data(), device_cold_cycles,
                             cold_cycles.size() * sizeof(cold_cycles[0]),
                             cudaMemcpyDeviceToHost),
                  "cudaMemcpy cold cycles");
  require_runtime(cudaMemcpy(warm_cycles.data(), device_warm_cycles,
                             warm_cycles.size() * sizeof(warm_cycles[0]),
                             cudaMemcpyDeviceToHost),
                  "cudaMemcpy warm cycles");
  require_runtime(cudaMemcpy(smids.data(), device_smids,
                             smids.size() * sizeof(smids[0]),
                             cudaMemcpyDeviceToHost),
                  "cudaMemcpy smids");
  require_runtime(cudaMemcpy(roles.data(), device_roles,
                             roles.size() * sizeof(roles[0]),
                             cudaMemcpyDeviceToHost),
                  "cudaMemcpy roles");
  require_runtime(cudaMemcpy(faults.data(), device_faults,
                             faults.size() * sizeof(faults[0]),
                             cudaMemcpyDeviceToHost),
                  "cudaMemcpy faults");

  std::vector<std::uint32_t> per_sm(device_properties.multiProcessorCount, 0);
  std::vector<std::uint32_t> prime_per_sm(device_properties.multiProcessorCount, 0);
  std::vector<std::uint32_t> probe_per_sm(device_properties.multiProcessorCount, 0);
  bool eligible = true;
  std::uint32_t fault_count = 0;
  for (std::uint32_t block = 0; block < blocks; ++block) {
    if (faults[block] != 0) {
      eligible = false;
      ++fault_count;
    }
    if (smids[block] >= per_sm.size()) {
      eligible = false;
      continue;
    }
    per_sm[smids[block]] += 1;
    if (roles[block] == 0) prime_per_sm[smids[block]] += 1;
    if (roles[block] == 1) probe_per_sm[smids[block]] += 1;
    if (mode == kSameSm && roles[block] > 1) eligible = false;
    if ((mode == kAdjacentSm) && roles[block] != smids[block] % 2) eligible = false;
  }
  for (std::uint32_t count : per_sm) {
    if (count != static_cast<std::uint32_t>(requested_capacity)) eligible = false;
  }
  if (mode == kSameSm) {
    for (std::size_t sm = 0; sm < per_sm.size(); ++sm) {
      if (prime_per_sm[sm] != 1 || probe_per_sm[sm] != 1) eligible = false;
    }
  }

  std::vector<std::uint64_t> cold_samples;
  std::vector<std::uint64_t> warm_samples;
  std::vector<std::int64_t> delta_samples;
  for (std::uint32_t block = 0; block < blocks; ++block) {
    if ((mode == kSameSm || mode == kAdjacentSm) && roles[block] == 0) continue;
    const std::uint64_t cold = cold_cycles[block] / kTrials;
    const std::uint64_t warm = warm_cycles[block] / kTrials;
    cold_samples.push_back(cold);
    warm_samples.push_back(warm);
    delta_samples.push_back(static_cast<std::int64_t>(warm) -
                            static_cast<std::int64_t>(cold));
  }
  std::sort(cold_samples.begin(), cold_samples.end());
  std::sort(warm_samples.begin(), warm_samples.end());
  std::sort(delta_samples.begin(), delta_samples.end());
  std::printf("# schema=1 mode=%s compute_capability=%d sm_count=%d blocks=%u "
              "resident_capacity=%d dynamic_shared_bytes=%zu mapping_bytes=%zu "
              "samples=%zu placement_eligible=%d faults=%u\n",
              mode_name(mode), device_properties.major * 10 + device_properties.minor,
              device_properties.multiProcessorCount, blocks, requested_capacity,
              dynamic_shared, mapping_bytes, cold_samples.size(),
              eligible ? 1 : 0, fault_count);
  std::printf("kind,minimum,p10,median,p90,maximum\n");
  const auto print_unsigned = [](const char* kind,
                                 const std::vector<std::uint64_t>& samples) {
    std::printf("%s,%llu,%llu,%llu,%llu,%llu\n", kind,
                static_cast<unsigned long long>(samples.front()),
                static_cast<unsigned long long>(samples[samples.size() / 10]),
                static_cast<unsigned long long>(samples[samples.size() / 2]),
                static_cast<unsigned long long>(samples[(samples.size() * 9) / 10]),
                static_cast<unsigned long long>(samples.back()));
  };
  print_unsigned("cold", cold_samples);
  print_unsigned("warm", warm_samples);
  std::printf("delta,%lld,%lld,%lld,%lld,%lld\n",
              static_cast<long long>(delta_samples.front()),
              static_cast<long long>(delta_samples[delta_samples.size() / 10]),
              static_cast<long long>(delta_samples[delta_samples.size() / 2]),
              static_cast<long long>(delta_samples[(delta_samples.size() * 9) / 10]),
              static_cast<long long>(delta_samples.back()));
  std::printf("sm_id,cold,warm,delta\n");
  for (std::uint32_t block = 0; block < blocks; ++block) {
    if ((mode == kSameSm || mode == kAdjacentSm) && roles[block] == 0) continue;
    const std::uint64_t cold = cold_cycles[block] / kTrials;
    const std::uint64_t warm = warm_cycles[block] / kTrials;
    std::printf("%u,%llu,%llu,%lld\n", smids[block],
                static_cast<unsigned long long>(cold),
                static_cast<unsigned long long>(warm),
                static_cast<long long>(warm) - static_cast<long long>(cold));
  }

  cudaFree(device_faults);
  cudaFree(device_roles);
  cudaFree(device_smids);
  cudaFree(device_values);
  cudaFree(device_warm_cycles);
  cudaFree(device_cold_cycles);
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
  return eligible ? 0 : 1;
}
