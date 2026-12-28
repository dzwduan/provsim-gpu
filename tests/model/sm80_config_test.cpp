#include <memory>
#include <string>
#include <vector>

#include "check.h"
#include "engine/engine_seam.h"
#include "model/gpu_task_engine.h"
#include "model/memory_environment.h"
#include "model/sm_core.h"
#include "model/sm_parameters.h"
#include "model/target_identity.h"
#include "model/tensor_params.h"
#include "support/config_tree.h"

namespace {

using nvarchsim::support::ConfigTree;
using nvarchsim::support::Status;
using nvarchsim::test::Failures;

std::string describe(const Status& status) {
  return status.is_ok() ? "ok"
                        : std::string(status.identifier()) + ": " + status.detail();
}

}  // namespace

int main(int argc, char** argv) {
  Failures failures;
  NVARCHSIM_CHECK_MSG(failures, argc == 8, "expected seven configuration files");
  if (argc != 8) {
    return failures.report("model-sm80-config");
  }

  std::vector<std::string> paths;
  for (int i = 1; i < argc; ++i) {
    paths.push_back(argv[i]);
  }
  ConfigTree config;
  Status status = nvarchsim::support::load_config(paths, &config);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), describe(status));
  if (!status.is_ok()) {
    return failures.report("model-sm80-config");
  }

  nvarchsim::model::ReplayTargetIdentity target = {};
  nvarchsim::trace::StaticTables statics = {};
  statics.target_id = nvarchsim::trace::kTargetSm80;
  status = nvarchsim::model::resolve_replay_target(
      config, statics, false, &target);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), describe(status));
  NVARCHSIM_CHECK(failures, target.sm_version == 80);

  nvarchsim::model::SmParameters sm;
  status = nvarchsim::model::load_sm_parameters(config, &sm);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), describe(status));
  if (status.is_ok()) {
    NVARCHSIM_CHECK(failures, sm.warps_per_sm == 64);
    NVARCHSIM_CHECK(failures,
                    sm.interval_of(nvarchsim::model::ExecPipe::Fma) == 2);
    NVARCHSIM_CHECK(failures,
                    sm.interval_of(nvarchsim::model::ExecPipe::DoublePrecision) == 1);
  }

  std::unique_ptr<nvarchsim::model::TensorPipeParams> tensor;
  status = nvarchsim::model::TensorPipeParams::build(
      config, nvarchsim::model::TensorTarget::Sm80, &tensor);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), describe(status));
  if (status.is_ok()) {
    NVARCHSIM_CHECK(failures,
                    tensor->target() == nvarchsim::model::TensorTarget::Sm80);
  }

  nvarchsim::model::GpuTaskEngine task;
  status = task.configure(config);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), describe(status));
  if (status.is_ok()) {
    NVARCHSIM_CHECK(failures, task.parameters().sm_count == 108);
    NVARCHSIM_CHECK(failures,
                    task.parameters().shared_carveout_bytes.size() == 7);
    NVARCHSIM_CHECK(failures, std::string(task.placement_kind()) == "cwd_feedback");
    NVARCHSIM_CHECK(failures, task.parameters().cta_raster_bundle_max == 2);
  }

  nvarchsim::engine::Engine engine;
  nvarchsim::model::SmEnvironmentRegistry registry(engine);
  std::unique_ptr<nvarchsim::model::SmEnvironment> environment;
  status = registry.create(config, &environment);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), describe(status));
  if (status.is_ok()) {
    nvarchsim::model::SmPipeline pipeline;
    status = pipeline.configure(config, *environment, 0, target.sm_version);
    NVARCHSIM_CHECK_MSG(failures, status.is_ok(), describe(status));
  }

  return failures.report("model-sm80-config");
}
