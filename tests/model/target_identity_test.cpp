#include <cstdio>
#include <string>
#include <vector>

#include "check.h"
#include "model/target_identity.h"
#include "support/diagnostic.h"

namespace {

using nvarchsim::model::ReplayTargetIdentity;
using nvarchsim::support::ConfigTree;
using nvarchsim::support::Status;
using nvarchsim::test::Failures;

bool is_error(const Status& status, const char* identifier) {
  return !status.is_ok() && std::string(status.identifier()) == identifier;
}

ConfigTree target_config(const std::string& scratch, std::uint32_t sm,
                         Status* status) {
  const std::string path = scratch + "/target-" + std::to_string(sm) + ".txt";
  const std::string body =
      "target.compute_capability = " + std::to_string(sm) + "\n";
  std::FILE* file = std::fopen(path.c_str(), "wb");
  if (file != nullptr) {
    std::fwrite(body.data(), 1, body.size(), file);
    std::fclose(file);
  }
  std::vector<std::string> paths(1, path);
  ConfigTree config;
  *status = nvarchsim::support::load_config(paths, &config);
  return config;
}

void check_legacy(Failures& failures) {
  ConfigTree config;
  nvarchsim::trace::StaticTables statics = {};
  statics.target_id = nvarchsim::trace::kTargetSm89;
  ReplayTargetIdentity identity = {};
  Status status = nvarchsim::model::resolve_replay_target(
      config, statics, true, &identity);
  NVARCHSIM_CHECK(failures, status.is_ok());
  NVARCHSIM_CHECK(failures, !identity.configured && identity.sm_version == 89);

  statics.target_id = nvarchsim::trace::kTargetSm80;
  status = nvarchsim::model::resolve_replay_target(
      config, statics, true, &identity);
  NVARCHSIM_CHECK(failures,
                  is_error(status,
                           nvarchsim::support::diagnostic_id::kTargetMismatch));
}

void check_configured(Failures& failures, const std::string& scratch) {
  Status loaded;
  const ConfigTree sm80 = target_config(scratch, 80, &loaded);
  NVARCHSIM_CHECK(failures, loaded.is_ok());
  if (!loaded.is_ok()) {
    return;
  }
  nvarchsim::trace::StaticTables statics = {};
  statics.target_id = nvarchsim::trace::kTargetSm80;
  ReplayTargetIdentity identity = {};
  Status status = nvarchsim::model::resolve_replay_target(
      sm80, statics, false, &identity);
  NVARCHSIM_CHECK(failures, status.is_ok());
  NVARCHSIM_CHECK(failures, identity.configured && identity.sm_version == 80);

  statics.target_id = nvarchsim::trace::kTargetSm89;
  status = nvarchsim::model::resolve_replay_target(
      sm80, statics, false, &identity);
  NVARCHSIM_CHECK(failures,
                  is_error(status,
                           nvarchsim::support::diagnostic_id::kTargetMismatch));

  const ConfigTree sm90 = target_config(scratch, 90, &loaded);
  NVARCHSIM_CHECK(failures, loaded.is_ok());
  statics.target_id = nvarchsim::trace::kTargetSm80;
  status = nvarchsim::model::resolve_replay_target(
      sm90, statics, false, &identity);
  NVARCHSIM_CHECK(failures,
                  is_error(status,
                           nvarchsim::support::diagnostic_id::kFidelityUnavailable));

  nvarchsim::trace::FunctionRow function = {};
  function.name = "incompatible_sm89_function";
  function.target_id = nvarchsim::trace::kTargetSm89;
  statics.target_id = nvarchsim::trace::kTargetSm80;
  statics.functions = &function;
  statics.function_count = 1;
  status = nvarchsim::model::resolve_replay_target(
      sm80, statics, false, &identity);
  NVARCHSIM_CHECK(failures,
                  is_error(status,
                           nvarchsim::support::diagnostic_id::kTargetMismatch));

  function.target_id = nvarchsim::trace::kTargetSm80;
  statics.target_id = nvarchsim::trace::kTargetSm89;
  const ConfigTree sm89_config = target_config(scratch, 89, &loaded);
  NVARCHSIM_CHECK(failures, loaded.is_ok());
  status = nvarchsim::model::resolve_replay_target(
      sm89_config, statics, false, &identity);
  NVARCHSIM_CHECK(failures, status.is_ok());
}

}  // namespace

int main(int argc, char** argv) {
  Failures failures;
  NVARCHSIM_CHECK_MSG(failures, argc == 2, "expected a scratch directory");
  check_legacy(failures);
  if (argc == 2) {
    check_configured(failures, argv[1]);
  }
  return failures.report("model-target-identity");
}
