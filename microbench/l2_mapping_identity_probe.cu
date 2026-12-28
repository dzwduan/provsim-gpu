#include <cuda.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

// One kernel launch names one L2 line with one retained .cg load.  The matrix
// changes either a bit inside a 2 MiB VMM backing or a high virtual-address bit
// of an alias that names the same backing line.

namespace {

constexpr std::size_t kLineBytes = 128;
constexpr std::size_t kMappingBytes = 2u * 1024u * 1024u;
constexpr unsigned kPhysicalLineBits = 14;
constexpr unsigned kLogicalAliasBits = 8;
constexpr unsigned kBackingCount = 4;
constexpr unsigned kTrainingBackings = 3;
constexpr std::array<std::uint32_t, 2> kAnchorLines = {0u, 257u};
constexpr std::array<std::uint32_t, 5> kHeldOutPhysicalMasks = {
    0x3u, 0x5u, 0x81u, 0x421u, 0x1555u};
constexpr std::uint32_t kLogicalCompositeMask = 0xa5u;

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
  if (result == cudaSuccess) {
    return;
  }
  std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(result));
  std::exit(1);
}

extern "C" __global__ void l2_slice_identity(const std::uint32_t* address,
                                               std::uint32_t* sink) {
  std::uint32_t value = 0;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
  *sink = value;
}

struct Backing {
  CUmemGenericAllocationHandle handle = {};
  CUdeviceptr virtual_region = 0;
};

std::vector<std::uint32_t> logical_masks() {
  std::vector<std::uint32_t> masks = {0u};
  for (unsigned bit = 0; bit < kLogicalAliasBits; ++bit) {
    masks.push_back(1u << bit);
  }
  masks.push_back(kLogicalCompositeMask);
  return masks;
}

void launch_case(std::size_t case_id, const char* split, unsigned base_id,
                 unsigned backing_id, std::uint32_t anchor_line, const char* axis,
                 std::uint32_t mask, std::uint32_t backing_line,
                 CUdeviceptr virtual_address, std::uint32_t* sink) {
  std::printf("%zu,%s,%u,%u,%u,%s,%u,%u,%llu,0x%llx,%zu\n", case_id, split,
              base_id, backing_id, anchor_line, axis, mask, backing_line,
              static_cast<unsigned long long>(virtual_address / kLineBytes),
              static_cast<unsigned long long>(virtual_address), kMappingBytes);
  std::fflush(stdout);
  l2_slice_identity<<<1, 1>>>(reinterpret_cast<const std::uint32_t*>(virtual_address), sink);
  require_runtime(cudaGetLastError(), "l2_slice_identity launch");
  require_runtime(cudaDeviceSynchronize(), "l2_slice_identity completion");
}

}  // namespace

int main() {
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
  if (mapping_bytes != kMappingBytes) {
    std::fprintf(stderr, "expected a 2 MiB VMM granularity, found %zu bytes\n", mapping_bytes);
    return 1;
  }

  const std::size_t reserve_bytes = kMappingBytes << kLogicalAliasBits;
  const std::vector<std::uint32_t> alias_masks = logical_masks();
  CUmemAccessDesc access = {};
  access.location = properties.location;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

  std::array<Backing, kBackingCount> backings = {};
  for (Backing& backing : backings) {
    require_driver(cuMemCreate(&backing.handle, kMappingBytes, &properties, 0),
                   "cuMemCreate");
    require_driver(cuMemAddressReserve(&backing.virtual_region, reserve_bytes, reserve_bytes,
                                       0, 0),
                   "cuMemAddressReserve");
    for (std::uint32_t mask : alias_masks) {
      const CUdeviceptr alias = backing.virtual_region + mask * kMappingBytes;
      require_driver(cuMemMap(alias, kMappingBytes, 0, backing.handle, 0), "cuMemMap alias");
      require_driver(cuMemSetAccess(alias, kMappingBytes, &access, 1), "cuMemSetAccess alias");
    }
    require_driver(cuMemsetD32(backing.virtual_region, 0x01010101u,
                              kMappingBytes / sizeof(std::uint32_t)),
                   "cuMemsetD32 backing");
  }
  require_driver(cuCtxSynchronize(), "initialize backings");

  std::uint32_t* sink = nullptr;
  require_runtime(cudaMalloc(&sink, sizeof(*sink)), "cudaMalloc sink");

  std::printf("case_id,split,base_id,backing_id,anchor_line,axis,mask,backing_line,"
              "virtual_line,virtual_address,mapping_bytes\n");
  std::size_t case_id = 0;
  for (unsigned backing_id = 0; backing_id < kBackingCount; ++backing_id) {
    const char* split = backing_id < kTrainingBackings ? "train" : "holdout";
    const CUdeviceptr region = backings[backing_id].virtual_region;
    for (unsigned anchor_index = 0; anchor_index < kAnchorLines.size(); ++anchor_index) {
      const std::uint32_t anchor_line = kAnchorLines[anchor_index];
      const unsigned base_id = backing_id * kAnchorLines.size() + anchor_index;
      launch_case(case_id++, split, base_id, backing_id, anchor_line, "anchor", 0,
                  anchor_line, region + anchor_line * kLineBytes, sink);

      for (unsigned bit = 0; bit < kPhysicalLineBits; ++bit) {
        const std::uint32_t mask = 1u << bit;
        const std::uint32_t backing_line = anchor_line ^ mask;
        launch_case(case_id++, split, base_id, backing_id, anchor_line, "physical", mask,
                    backing_line, region + backing_line * kLineBytes, sink);
      }
      if (backing_id >= kTrainingBackings) {
        for (std::uint32_t mask : kHeldOutPhysicalMasks) {
          const std::uint32_t backing_line = anchor_line ^ mask;
          launch_case(case_id++, split, base_id, backing_id, anchor_line, "physical", mask,
                      backing_line, region + backing_line * kLineBytes, sink);
        }
      }

      for (unsigned bit = 0; bit < kLogicalAliasBits; ++bit) {
        const std::uint32_t mask = 1u << bit;
        launch_case(case_id++, split, base_id, backing_id, anchor_line, "logical", mask,
                    anchor_line, region + mask * kMappingBytes + anchor_line * kLineBytes,
                    sink);
      }
      launch_case(case_id++, split, base_id, backing_id, anchor_line, "logical",
                  kLogicalCompositeMask, anchor_line,
                  region + kLogicalCompositeMask * kMappingBytes + anchor_line * kLineBytes,
                  sink);
    }
  }

  require_runtime(cudaFree(sink), "cudaFree sink");
  for (Backing& backing : backings) {
    for (std::uint32_t mask : alias_masks) {
      require_driver(cuMemUnmap(backing.virtual_region + mask * kMappingBytes, kMappingBytes),
                     "cuMemUnmap alias");
    }
    require_driver(cuMemAddressFree(backing.virtual_region, reserve_bytes),
                   "cuMemAddressFree");
    require_driver(cuMemRelease(backing.handle), "cuMemRelease");
  }
  return 0;
}
