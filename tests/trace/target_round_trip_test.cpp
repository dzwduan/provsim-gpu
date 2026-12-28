#include <cstdint>
#include <string>
#include <vector>

#include "check.h"
#include "sample_program.h"
#include "support/config_tree.h"
#include "trace/target.h"
#include "trace/v1_layout.h"
#include "trace/v1_reader.h"
#include "trace/v1_writer.h"
#include "trace/v2_layout.h"
#include "trace/v2_reader.h"
#include "trace/v2_writer.h"

namespace {

using nvarchsim::support::ConfigTree;
using nvarchsim::support::Status;
using nvarchsim::test::Failures;
using nvarchsim::trace::StaticTableStorage;

std::string describe(const Status& status) {
  return status.is_ok() ? "ok"
                        : std::string(status.identifier()) + ": " + status.detail();
}

ConfigTree load_reader(const std::string& path, Status* status) {
  std::vector<std::string> paths(1, path);
  ConfigTree config;
  *status = nvarchsim::support::load_config(paths, &config);
  return config;
}

void check_registry(Failures& failures) {
  const nvarchsim::trace::TraceTargetDescriptor* sm80 =
      nvarchsim::trace::trace_target_by_sm_version(80);
  const nvarchsim::trace::TraceTargetDescriptor* sm89 =
      nvarchsim::trace::trace_target_by_sm_version(89);
  NVARCHSIM_CHECK(failures, sm80 != nullptr && sm80->target_id == 3);
  NVARCHSIM_CHECK(failures, sm89 != nullptr && sm89->target_id == 1);
  NVARCHSIM_CHECK(failures, sm80 != sm89);
  NVARCHSIM_CHECK(failures,
                  sm80 != nullptr && sm89 != nullptr &&
                      sm80->control_encoding == sm89->control_encoding);
  NVARCHSIM_CHECK(failures,
                  nvarchsim::trace::trace_target_by_sm_version(90) == nullptr);
}

void check_sm80_containers(Failures& failures, const ConfigTree& config) {
  StaticTableStorage statics;
  nvarchsim::trace::V1WriteRequest v1_request;
  Status status = nvarchsim::test::build_sample_request(
      0, &statics, &v1_request, nvarchsim::trace::kTargetSm80);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), describe(status));
  if (!status.is_ok()) {
    return;
  }
  NVARCHSIM_CHECK(failures,
                  statics.tables().target_id == nvarchsim::trace::kTargetSm80);

  std::vector<std::uint8_t> v1_bytes;
  status = nvarchsim::trace::write_v1_container(v1_request, &v1_bytes);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), describe(status));
  if (!status.is_ok()) {
    return;
  }
  NVARCHSIM_CHECK(
      failures,
      nvarchsim::trace::v1::load_u32(
          v1_bytes.data() + nvarchsim::trace::v1::kHeaderTargetId) ==
          nvarchsim::trace::kTargetSm80);

  nvarchsim::trace::V1Reader v1_reader(config);
  status = v1_reader.open_bytes(v1_bytes, "sm80 v1 sample");
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), describe(status));
  if (status.is_ok()) {
    NVARCHSIM_CHECK(failures,
                    v1_reader.statics().target_id ==
                        nvarchsim::trace::kTargetSm80);
  }

  nvarchsim::trace::V2WriteRequest v2_request;
  v2_request.statics = &statics;
  v2_request.producer_id = v1_request.producer_id;
  v2_request.producer_version = v1_request.producer_version;
  v2_request.warp_keys = v1_request.warp_keys;
  v2_request.events = v1_request.events;
  v2_request.stages = {};
  v2_request.stages.block_index = nvarchsim::trace::v2::kBlockIndexSorted;
  v2_request.warps_per_block = 2;

  std::vector<std::uint8_t> v2_bytes;
  status = nvarchsim::trace::write_v2_container(v2_request, &v2_bytes);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), describe(status));
  if (!status.is_ok()) {
    return;
  }
  NVARCHSIM_CHECK(
      failures,
      nvarchsim::trace::v1::load_u32(
          v2_bytes.data() + nvarchsim::trace::v1::kHeaderTargetId) ==
          nvarchsim::trace::kTargetSm80);

  nvarchsim::trace::V2Reader v2_reader(config);
  status = v2_reader.open_bytes(v2_bytes, "sm80 v2 sample");
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), describe(status));
  if (status.is_ok()) {
    NVARCHSIM_CHECK(failures,
                    v2_reader.statics().target_id ==
                        nvarchsim::trace::kTargetSm80);
  }
}

}  // namespace

int main(int argc, char** argv) {
  Failures failures;
  if (argc != 2) {
    NVARCHSIM_CHECK_MSG(failures, false,
                        "expected the sm80 reader configuration");
    return failures.report("trace-target-round-trip");
  }
  Status loaded;
  const ConfigTree config = load_reader(argv[1], &loaded);
  NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), describe(loaded));
  check_registry(failures);
  if (loaded.is_ok()) {
    check_sm80_containers(failures, config);
  }
  return failures.report("trace-target-round-trip");
}
