#include <cstdint>

#include "check.h"
#include "trace/trace_seam.h"
#include "tracer/host/vmm_capture.h"

namespace {

using nvarchsim::test::Failures;
using nvarchsim::trace::AllocationPageClass;
using nvarchsim::tracer::VmmAllocationProperties;
using nvarchsim::tracer::VmmCapture;

VmmAllocationProperties properties(std::int32_t device = 0,
                                   std::uint8_t compression = 0) {
  VmmAllocationProperties value = {};
  value.type = 1;
  value.requested_handle_types = 0;
  value.location_type = 1;
  value.location_id = device;
  value.compression_type = compression;
  value.gpu_direct_rdma_capable = 0;
  value.usage = 0;
  return value;
}

}  // namespace

int main() {
  Failures failures;
  const std::uint64_t page = 2ull * 1024ull * 1024ull;
  VmmCapture capture;
  const VmmAllocationProperties device0 = properties();
  const VmmAllocationProperties device1 = properties(1);

  capture.observe_create(1, 2 * page, device0);
  NVARCHSIM_CHECK(failures,
                  capture.page_class_for_map(1, 0, page) ==
                      AllocationPageClass::Unknown);

  capture.observe_minimum_granularity(device1, page);
  capture.observe_create(2, 2 * page, device0);
  NVARCHSIM_CHECK(failures,
                  capture.page_class_for_map(2, 0, page) ==
                      AllocationPageClass::Unknown);

  capture.observe_minimum_granularity(device0, page);
  capture.observe_create(3, 2 * page, device0);
  NVARCHSIM_CHECK(failures,
                  capture.page_class_for_map(3, 0, page) ==
                      AllocationPageClass::Page2MiB);
  NVARCHSIM_CHECK(failures,
                  capture.page_class_for_map(3, page, page) ==
                      AllocationPageClass::Page2MiB);
  NVARCHSIM_CHECK(failures,
                  capture.page_class_for_map(3, 128, page) ==
                      AllocationPageClass::Unknown);
  NVARCHSIM_CHECK(failures,
                  capture.page_class_for_map(3, 0, page / 2) ==
                      AllocationPageClass::Unknown);
  NVARCHSIM_CHECK(failures,
                  capture.page_class_for_map(3, 2 * page, page) ==
                      AllocationPageClass::Unknown);

  capture.observe_release(3);
  NVARCHSIM_CHECK(failures,
                  capture.page_class_for_map(3, 0, page) ==
                      AllocationPageClass::Unknown);

  const VmmAllocationProperties compressed = properties(0, 1);
  capture.observe_create(4, page, compressed);
  NVARCHSIM_CHECK(failures,
                  capture.page_class_for_map(4, 0, page) ==
                      AllocationPageClass::Unknown);

  capture.clear();
  NVARCHSIM_CHECK(failures,
                  capture.page_class_for_map(2, 0, page) ==
                      AllocationPageClass::Unknown);

  return failures.report("tracer-vmm-capture");
}
