#include <cstdint>
#include <string>
#include <vector>

#include "check.h"
#include "tracer/host/cubin_target.h"

namespace {

using nvarchsim::test::Failures;

std::vector<std::uint8_t> cubin_header(std::uint8_t abi,
                                       std::uint32_t flags) {
  std::vector<std::uint8_t> bytes(52, 0);
  bytes[0] = 0x7f;
  bytes[1] = 'E';
  bytes[2] = 'L';
  bytes[3] = 'F';
  bytes[4] = 2;
  bytes[5] = 1;
  bytes[8] = abi;
  bytes[18] = static_cast<std::uint8_t>(nvarchsim::tracer::kElfMachineCuda);
  bytes[19] = static_cast<std::uint8_t>(nvarchsim::tracer::kElfMachineCuda >> 8);
  for (unsigned i = 0; i < 4; ++i) {
    bytes[48 + i] = static_cast<std::uint8_t>((flags >> (8 * i)) & 0xffu);
  }
  return bytes;
}

void check_abi_layouts(Failures& failures) {
  struct Case {
    std::uint8_t abi;
    std::uint32_t flags;
    std::uint32_t expected;
  };
  const Case cases[] = {
      {7, 0x00500550u, 80},
      {7, 0x00560556u, 86},
      {7, 0x00590559u, 89},
      {8, 0x06005904u, 89},
      {8, 0x06007802u, 120},
  };
  for (const Case& held : cases) {
    const std::vector<std::uint8_t> bytes = cubin_header(held.abi, held.flags);
    std::uint32_t sm = 0;
    const nvarchsim::support::Status status =
        nvarchsim::tracer::read_cubin_target(bytes.data(), bytes.size(), &sm);
    NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
    NVARCHSIM_CHECK(failures, sm == held.expected);
  }
}

void check_registry_mapping(Failures& failures) {
  std::uint32_t target = 0;
  NVARCHSIM_CHECK(failures,
                  nvarchsim::tracer::container_target_id(80, &target).is_ok());
  NVARCHSIM_CHECK(failures, target == 3);
  NVARCHSIM_CHECK(failures,
                  nvarchsim::tracer::container_target_id(86, &target).is_ok());
  NVARCHSIM_CHECK(failures, target == 4);
  NVARCHSIM_CHECK(failures,
                  nvarchsim::tracer::container_target_id(89, &target).is_ok());
  NVARCHSIM_CHECK(failures, target == 1);
  NVARCHSIM_CHECK(failures,
                  nvarchsim::tracer::container_target_id(120, &target).is_ok());
  NVARCHSIM_CHECK(failures, target == 2);
  NVARCHSIM_CHECK(failures,
                  !nvarchsim::tracer::container_target_id(90, &target).is_ok());
}

}  // namespace

int main() {
  Failures failures;
  check_abi_layouts(failures);
  check_registry_mapping(failures);
  return failures.report("tracer-cubin-target");
}
