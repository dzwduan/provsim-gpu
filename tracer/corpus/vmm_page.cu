#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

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

}  // namespace

__global__ void vmm_page_increment(std::uint32_t* value) {
  if (threadIdx.x == 0) value[0] += 1;
}

int main() {
  require_runtime(cudaSetDevice(0), "cudaSetDevice");
  require_runtime(cudaFree(nullptr), "initialize primary context");
  CUdevice device = 0;
  require_driver(cuDeviceGet(&device, 0), "cuDeviceGet");

  CUmemAllocationProp properties = {};
  properties.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  properties.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  properties.location.id = device;
  std::size_t granularity = 0;
  require_driver(cuMemGetAllocationGranularity(
                     &granularity, &properties,
                     CU_MEM_ALLOC_GRANULARITY_MINIMUM),
                 "cuMemGetAllocationGranularity");
  if (granularity != 2u * 1024u * 1024u) {
    std::fprintf(stderr, "vmm_page: expected 2 MiB granularity, found %zu\n",
                 granularity);
    return 1;
  }

  CUmemGenericAllocationHandle handle = {};
  require_driver(cuMemCreate(&handle, granularity, &properties, 0),
                 "cuMemCreate");
  CUdeviceptr address = 0;
  require_driver(cuMemAddressReserve(&address, granularity, granularity, 0, 0),
                 "cuMemAddressReserve");
  require_driver(cuMemMap(address, granularity, 0, handle, 0), "cuMemMap");
  CUmemAccessDesc access = {};
  access.location = properties.location;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  require_driver(cuMemSetAccess(address, granularity, &access, 1),
                 "cuMemSetAccess");

  const std::uint32_t initial = 41;
  require_driver(cuMemcpyHtoD(address, &initial, sizeof(initial)),
                 "cuMemcpyHtoD");
  vmm_page_increment<<<1, 32>>>(
      reinterpret_cast<std::uint32_t*>(static_cast<std::uintptr_t>(address)));
  require_runtime(cudaGetLastError(), "vmm_page_increment launch");
  require_runtime(cudaDeviceSynchronize(), "vmm_page_increment");
  std::uint32_t result = 0;
  require_driver(cuMemcpyDtoH(&result, address, sizeof(result)),
                 "cuMemcpyDtoH");
  if (result != 42) {
    std::fprintf(stderr, "vmm_page: result %u, expected 42\n", result);
    return 1;
  }
  std::printf("vmm_page: granularity %zu result %u\n", granularity, result);

  require_driver(cuMemUnmap(address, granularity), "cuMemUnmap");
  require_driver(cuMemAddressFree(address, granularity), "cuMemAddressFree");
  require_driver(cuMemRelease(handle), "cuMemRelease");
  return 0;
}
