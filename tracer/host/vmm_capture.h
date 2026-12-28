#ifndef NVARCHSIM_TRACER_VMM_CAPTURE_H
#define NVARCHSIM_TRACER_VMM_CAPTURE_H

#include <cstddef>
#include <cstdint>
#include <vector>

#include "trace/trace_seam.h"

namespace nvarchsim {
namespace tracer {

// CUDA-free copy of the fields that select VMM allocation granularity. The
// NVBit callback converts CUmemAllocationProp into this form; tests can then
// verify the causal query/create/map chain without CUDA or NVBit.
struct VmmAllocationProperties {
  std::uint32_t type;
  std::uint32_t requested_handle_types;
  std::uint32_t location_type;
  std::int32_t location_id;
  std::uint8_t compression_type;
  std::uint8_t gpu_direct_rdma_capable;
  std::uint16_t usage;
};

class VmmCapture {
 public:
  VmmCapture();

  void clear();
  void observe_minimum_granularity(const VmmAllocationProperties& properties,
                                   std::size_t bytes);
  void observe_create(std::uint64_t handle, std::uint64_t bytes,
                      const VmmAllocationProperties& properties);
  void observe_release(std::uint64_t handle);

  trace::AllocationPageClass page_class_for_map(
      std::uint64_t handle, std::uint64_t offset,
      std::uint64_t bytes) const;

 private:
  struct Granularity {
    VmmAllocationProperties properties;
    std::size_t bytes;
  };

  struct Handle {
    std::uint64_t value;
    std::uint64_t bytes;
    std::size_t granularity;
  };

  std::vector<Granularity> granularities_;
  std::vector<Handle> handles_;
};

}  // namespace tracer
}  // namespace nvarchsim

#endif  // NVARCHSIM_TRACER_VMM_CAPTURE_H
