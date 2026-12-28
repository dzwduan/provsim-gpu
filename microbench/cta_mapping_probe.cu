// Records the measured Ada CTA-to-SM mapping without treating it as a PTX
// guarantee. CUDA 12.6 PTX ISA 8.5 makes %smid a volatile diagnostic sample,
// so the entry and exit values are both retained and changed samples are
// ineligible for placement inference.

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct CtaStamp {
  std::uint32_t x;
  std::uint32_t y;
  std::uint32_t z;
  std::uint32_t sm_entry;
  std::uint32_t sm_exit;
  std::uint32_t ticket;
  std::uint64_t timer_entry;
  std::uint64_t timer_exit;
};

namespace {

void require(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    std::exit(1);
  }
}

__device__ __forceinline__ std::uint32_t read_smid() {
  std::uint32_t value;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(value) : : "memory");
  return value;
}

__device__ __forceinline__ std::uint32_t read_ctaid_x() {
  std::uint32_t value;
  asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(value));
  return value;
}

__device__ __forceinline__ std::uint32_t read_ctaid_y() {
  std::uint32_t value;
  asm volatile("mov.u32 %0, %%ctaid.y;" : "=r"(value));
  return value;
}

__device__ __forceinline__ std::uint32_t read_ctaid_z() {
  std::uint32_t value;
  asm volatile("mov.u32 %0, %%ctaid.z;" : "=r"(value));
  return value;
}

__device__ __forceinline__ std::uint64_t read_globaltimer() {
  std::uint64_t value;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value) : : "memory");
  return value;
}

}  // namespace

extern "C" __global__ void cta_mapping_probe(std::uint32_t* next,
                                               CtaStamp* stamps,
                                               std::uint32_t* sink,
                                               std::uint64_t hold_cycles) {
  const std::uint32_t local =
      threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
  const std::uint32_t threads = blockDim.x * blockDim.y * blockDim.z;
  const bool leader = local == 0;
  const std::uint32_t x = read_ctaid_x();
  const std::uint32_t y = read_ctaid_y();
  const std::uint32_t z = read_ctaid_z();
  const std::uint32_t linear = x + gridDim.x * (y + gridDim.y * z);

  if (leader) {
    CtaStamp stamp = {};
    stamp.x = x;
    stamp.y = y;
    stamp.z = z;
    stamp.sm_entry = read_smid();
    stamp.ticket = atomicAdd(next, 1u);
    stamp.timer_entry = read_globaltimer();
    stamps[linear] = stamp;
  }
  __syncthreads();

  const std::uint64_t begin = clock64();
  std::uint32_t value = linear ^ local;
  while (clock64() - begin < hold_cycles) {
    value = value * 1664525u + 1013904223u;
  }
  sink[static_cast<std::size_t>(linear) * threads + local] = value;
  __syncthreads();

  if (leader) {
    CtaStamp stamp = stamps[linear];
    stamp.sm_exit = read_smid();
    stamp.timer_exit = read_globaltimer();
    stamps[linear] = stamp;
  }
}

int main(int argc, char** argv) {
  if (argc != 8 && argc != 9) {
    std::fprintf(
        stderr,
        "usage: cta-mapping-probe <gx> <gy> <gz> <bx> <by> <bz> <hold-cycles> "
        "[resident-capacity]\n");
    return 2;
  }
  const dim3 grid(static_cast<unsigned>(std::strtoul(argv[1], nullptr, 10)),
                  static_cast<unsigned>(std::strtoul(argv[2], nullptr, 10)),
                  static_cast<unsigned>(std::strtoul(argv[3], nullptr, 10)));
  const dim3 block(static_cast<unsigned>(std::strtoul(argv[4], nullptr, 10)),
                   static_cast<unsigned>(std::strtoul(argv[5], nullptr, 10)),
                   static_cast<unsigned>(std::strtoul(argv[6], nullptr, 10)));
  const std::uint64_t hold_cycles = std::strtoull(argv[7], nullptr, 10);
  const std::uint32_t requested_capacity =
      argc == 9 ? static_cast<std::uint32_t>(std::strtoul(argv[8], nullptr, 10)) : 0;
  const std::uint64_t blocks64 =
      static_cast<std::uint64_t>(grid.x) * grid.y * grid.z;
  const std::uint64_t threads64 =
      static_cast<std::uint64_t>(block.x) * block.y * block.z;
  if (blocks64 == 0 || blocks64 > 0xFFFFFFFFu || threads64 == 0 || threads64 > 1024) {
    std::fprintf(stderr, "grid/block dimensions are outside probe limits\n");
    return 2;
  }
  const std::uint32_t blocks = static_cast<std::uint32_t>(blocks64);
  const std::uint32_t threads = static_cast<std::uint32_t>(threads64);

  cudaDeviceProp properties = {};
  require(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties");
  std::size_t dynamic_shared_bytes = 0;
  int resident_capacity = 0;
  if (requested_capacity != 0) {
    require(cudaFuncSetAttribute(cta_mapping_probe,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(properties.sharedMemPerBlockOptin)),
            "cudaFuncSetAttribute max dynamic shared");
    bool found = false;
    for (std::size_t bytes = 0;
         bytes <= static_cast<std::size_t>(properties.sharedMemPerBlockOptin);
         bytes += 128) {
      int capacity = 0;
      require(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                  &capacity, cta_mapping_probe, static_cast<int>(threads), bytes),
              "cudaOccupancyMaxActiveBlocksPerMultiprocessor");
      if (capacity == static_cast<int>(requested_capacity)) {
        dynamic_shared_bytes = bytes;
        resident_capacity = capacity;
        found = true;
        break;
      }
    }
    if (!found) {
      std::fprintf(stderr, "cannot realize requested resident capacity %u\n",
                   requested_capacity);
      return 2;
    }
  } else {
    require(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &resident_capacity, cta_mapping_probe, static_cast<int>(threads), 0),
            "cudaOccupancyMaxActiveBlocksPerMultiprocessor");
  }

  std::uint32_t* device_next = nullptr;
  CtaStamp* device_stamps = nullptr;
  std::uint32_t* device_sink = nullptr;
  require(cudaMalloc(&device_next, sizeof(*device_next)), "cudaMalloc next");
  require(cudaMalloc(&device_stamps, blocks * sizeof(*device_stamps)),
          "cudaMalloc stamps");
  require(cudaMalloc(&device_sink,
                     static_cast<std::size_t>(blocks) * threads *
                         sizeof(*device_sink)),
          "cudaMalloc sink");
  require(cudaMemset(device_next, 0, sizeof(*device_next)), "cudaMemset next");
  require(cudaMemset(device_stamps, 0, blocks * sizeof(*device_stamps)),
          "cudaMemset stamps");

  cta_mapping_probe<<<grid, block, dynamic_shared_bytes>>>(
      device_next, device_stamps, device_sink, hold_cycles);
  require(cudaGetLastError(), "cta_mapping_probe launch");
  require(cudaDeviceSynchronize(), "cta_mapping_probe");
  std::vector<CtaStamp> stamps(blocks);
  require(cudaMemcpy(stamps.data(), device_stamps,
                     stamps.size() * sizeof(stamps[0]), cudaMemcpyDeviceToHost),
          "cudaMemcpy stamps");

  std::printf("# schema=1 grid_total=%u threads_per_cta=%u requested_capacity=%u "
              "resident_capacity=%d dynamic_shared_bytes=%zu sm_count=%d "
              "hold_cycles=%llu\n",
              blocks, threads, requested_capacity, resident_capacity,
              dynamic_shared_bytes, properties.multiProcessorCount,
              static_cast<unsigned long long>(hold_cycles));
  std::printf(
      "x,y,z,linear,sm_entry,sm_exit,migrated,ticket,timer_entry,timer_exit\n");
  for (std::uint32_t linear = 0; linear < blocks; ++linear) {
    const CtaStamp& stamp = stamps[linear];
    std::printf("%u,%u,%u,%u,%u,%u,%u,%u,%llu,%llu\n", stamp.x, stamp.y,
                stamp.z, linear, stamp.sm_entry, stamp.sm_exit,
                stamp.sm_entry != stamp.sm_exit ? 1u : 0u, stamp.ticket,
                static_cast<unsigned long long>(stamp.timer_entry),
                static_cast<unsigned long long>(stamp.timer_exit));
  }

  cudaFree(device_sink);
  cudaFree(device_stamps);
  cudaFree(device_next);
  return 0;
}
