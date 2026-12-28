#include "tracer/host/vmm_capture.h"

#include <algorithm>

namespace nvarchsim {
namespace tracer {

namespace {

bool equal_properties(const VmmAllocationProperties& left,
                      const VmmAllocationProperties& right) {
  return left.type == right.type &&
         left.requested_handle_types == right.requested_handle_types &&
         left.location_type == right.location_type &&
         left.location_id == right.location_id &&
         left.compression_type == right.compression_type &&
         left.gpu_direct_rdma_capable == right.gpu_direct_rdma_capable &&
         left.usage == right.usage;
}

}  // namespace

VmmCapture::VmmCapture() : granularities_(), handles_() {}

void VmmCapture::clear() {
  granularities_.clear();
  handles_.clear();
}

void VmmCapture::observe_minimum_granularity(
    const VmmAllocationProperties& properties, std::size_t bytes) {
  for (Granularity& row : granularities_) {
    if (equal_properties(row.properties, properties)) {
      row.bytes = bytes;
      return;
    }
  }
  granularities_.push_back(Granularity{properties, bytes});
}

void VmmCapture::observe_create(
    std::uint64_t handle, std::uint64_t bytes,
    const VmmAllocationProperties& properties) {
  std::size_t granularity = 0;
  for (const Granularity& row : granularities_) {
    if (equal_properties(row.properties, properties)) {
      granularity = row.bytes;
      break;
    }
  }
  observe_release(handle);
  handles_.push_back(Handle{handle, bytes, granularity});
}

void VmmCapture::observe_release(std::uint64_t handle) {
  handles_.erase(
      std::remove_if(handles_.begin(), handles_.end(),
                     [handle](const Handle& row) {
                       return row.value == handle;
                     }),
      handles_.end());
}

trace::AllocationPageClass VmmCapture::page_class_for_map(
    std::uint64_t handle, std::uint64_t offset,
    std::uint64_t bytes) const {
  const std::uint64_t page_2mib = 2ull * 1024ull * 1024ull;
  for (const Handle& row : handles_) {
    if (row.value != handle) continue;
    if (row.granularity != page_2mib || bytes == 0 ||
        offset % page_2mib != 0 || bytes % page_2mib != 0 ||
        offset > row.bytes || bytes > row.bytes - offset) {
      return trace::AllocationPageClass::Unknown;
    }
    return trace::AllocationPageClass::Page2MiB;
  }
  return trace::AllocationPageClass::Unknown;
}

}  // namespace tracer
}  // namespace nvarchsim
