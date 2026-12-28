#include <cstdio>
#include <vector>

#include "check.h"
#include "model/gpu_task_engine.h"
#include "support/config_tree.h"
#include "support/diagnostic.h"

namespace {

using nvarchsim::model::CtaAllocation;
using nvarchsim::model::CtaDescriptor;
using nvarchsim::model::GpuTaskEngine;
using nvarchsim::support::ConfigTree;
using nvarchsim::support::Status;
using nvarchsim::test::Failures;

Status load_target(const char* path, ConfigTree* out) {
  std::vector<std::string> paths;
  paths.push_back(path);
  return nvarchsim::support::load_config(paths, out);
}

CtaDescriptor cta(std::uint32_t threads, std::uint32_t registers,
                  std::uint32_t shared_bytes) {
  CtaDescriptor request = {};
  request.launch_seq = 1;
  request.block[0] = threads;
  request.block[1] = 1;
  request.block[2] = 1;
  request.register_count = registers;
  request.shared_bytes = shared_bytes;
  return request;
}

std::uint32_t physical_sm(std::uint32_t rank) {
  return rank < 64 ? rank * 2 : (rank - 64) * 2 + 1;
}

}  // namespace

int main(int argc, char** argv) {
  Failures failures;
  if (argc != 3) {
    std::fprintf(stderr,
                 "usage: %s <config/target_rtx4090.txt> <config/target_rtx5090.txt>\n",
                 argv[0]);
    return 2;
  }

  ConfigTree config;
  const Status loaded = load_target(argv[1], &config);
  NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), loaded.detail());
  if (!loaded.is_ok()) {
    return failures.report("model/gpu-task-engine");
  }

  GpuTaskEngine engine;
  const Status configured = engine.configure(config);
  NVARCHSIM_CHECK_MSG(failures, configured.is_ok(), configured.detail());
  if (!configured.is_ok()) {
    return failures.report("model/gpu-task-engine");
  }
  NVARCHSIM_CHECK(failures, engine.parameters().sm_count == 128);

  std::uint32_t carveout = 0;
  NVARCHSIM_CHECK(failures, engine.select_shared_carveout(cta(32, 24, 0), &carveout).is_ok());
  NVARCHSIM_CHECK(failures, carveout == 32768);
  NVARCHSIM_CHECK(failures,
                  engine.select_shared_carveout(cta(32, 24, 1024), &carveout).is_ok());
  NVARCHSIM_CHECK(failures, carveout == 65536);
  NVARCHSIM_CHECK(failures,
                  engine.select_shared_carveout(cta(32, 24, 2048), &carveout).is_ok());
  NVARCHSIM_CHECK(failures, carveout == 102400);
  NVARCHSIM_CHECK(failures,
                  engine.select_shared_carveout(cta(1024, 24, 16384), &carveout).is_ok());
  NVARCHSIM_CHECK(failures, carveout == 32768);

  // The measured 528-CTA/capacity-12 envelope uses a three-CTA raster bundle,
  // floor-or-ceiling quotas in physical TPC-lane order, and no feedback because
  // the complete grid fits in the first resident wave.
  CtaDescriptor grouped = cta(128, 18, 0);
  NVARCHSIM_CHECK(failures, engine.begin_launch(grouped, 528).is_ok());
  NVARCHSIM_CHECK(failures, engine.current_empty_sm_capacity() == 12);
  NVARCHSIM_CHECK(failures, engine.current_raster_bundle() == 3);
  NVARCHSIM_CHECK(failures, engine.current_initial_wave_ctas() == 528);
  std::vector<CtaAllocation> grouped_allocations;
  for (std::uint32_t i = 0; i < 528; ++i) {
    CtaAllocation allocation;
    NVARCHSIM_CHECK(failures, engine.admit(grouped, &allocation));
    std::uint32_t rank = 0;
    if (i < 384) {
      rank = i / 3;
    } else if (i < 416) {
      rank = (i - 384) / 2;
    } else {
      rank = 16 + (i - 416);
    }
    NVARCHSIM_CHECK(failures, allocation.slot.sm_id == physical_sm(rank));
    NVARCHSIM_CHECK(
        failures,
        allocation.placement_phase ==
            CtaAllocation::PlacementPhase::InitialWave);
    grouped_allocations.push_back(allocation);
  }
  for (const CtaAllocation& allocation : grouped_allocations) {
    engine.release(allocation);
  }
  NVARCHSIM_CHECK(failures, engine.end_launch(grouped.launch_seq).is_ok());

  // 256 threads consume eight warps, so thread and warp capacity admit six
  // CTAs per SM. CTA 768 lies beyond the 768-CTA first wave and is assigned to
  // the SM whose completion releases the next CWD credit.
  CtaDescriptor feedback = cta(256, 32, 0);
  feedback.launch_seq = 2;
  NVARCHSIM_CHECK(failures, engine.begin_launch(feedback, 769).is_ok());
  NVARCHSIM_CHECK(failures, engine.current_empty_sm_capacity() == 6);
  NVARCHSIM_CHECK(failures, engine.current_raster_bundle() == 3);
  NVARCHSIM_CHECK(failures, engine.current_initial_wave_ctas() == 768);
  std::vector<CtaAllocation> allocations;
  std::uint32_t early_release_sm = 0;
  for (std::uint32_t i = 0; i < 768; ++i) {
    CtaAllocation allocation;
    NVARCHSIM_CHECK(failures, engine.admit(feedback, &allocation));
    const std::uint32_t rank = (i % 384) / 3;
    NVARCHSIM_CHECK(failures, allocation.slot.sm_id == physical_sm(rank));
    if (i == 0) {
      early_release_sm = allocation.slot.sm_id;
      engine.release(allocation);
    } else {
      allocations.push_back(allocation);
    }
  }
  // The first completion precedes the rest of the initial-prefix admissions.
  // Its historical target remains FIFO-head and still has capacity once the
  // prefix has consumed that SM's remaining planned quota.
  CtaAllocation replacement;
  NVARCHSIM_CHECK(failures, engine.admit(feedback, &replacement));
  NVARCHSIM_CHECK(failures, replacement.slot.sm_id == early_release_sm);
  NVARCHSIM_CHECK(
      failures,
      replacement.placement_phase == CtaAllocation::PlacementPhase::Feedback);
  for (std::size_t i = 0; i < allocations.size(); ++i) {
    engine.release(allocations[i]);
  }
  engine.release(replacement);
  NVARCHSIM_CHECK(failures, engine.end_launch(feedback.launch_seq).is_ok());
  NVARCHSIM_CHECK(failures, engine.stats().initial_wave_admissions == 1296);
  NVARCHSIM_CHECK(failures, engine.stats().feedback_admissions == 1);

  CtaAllocation impossible;
  NVARCHSIM_CHECK(failures, !engine.admit(cta(2048, 1, 0), &impossible));
  NVARCHSIM_CHECK(failures, !engine.last_status().is_ok());

  // A release is tied to the slot identity returned by admit. Releasing it a
  // second time must not subtract another CTA or leave a plausible but corrupt
  // resource total.
  GpuTaskEngine integrity;
  const Status integrity_configured = integrity.configure(config, 1);
  NVARCHSIM_CHECK_MSG(failures, integrity_configured.is_ok(),
                      integrity_configured.detail());
  if (integrity_configured.is_ok()) {
    CtaDescriptor one = cta(32, 24, 0);
    one.launch_seq = 8;
    NVARCHSIM_CHECK(failures, integrity.begin_launch(one, 1).is_ok());
    CtaAllocation live;
    NVARCHSIM_CHECK(failures, integrity.admit(one, &live));
    NVARCHSIM_CHECK(failures, integrity.release(live).is_ok());
    const Status duplicate_release = integrity.release(live);
    NVARCHSIM_CHECK(failures,
                    !duplicate_release.is_ok() &&
                        std::string(duplicate_release.identifier()) ==
                            nvarchsim::support::diagnostic_id::kIntegrity);
    NVARCHSIM_CHECK(failures, integrity.stats().released_ctas == 1);
  }

  // A whole workload may be scheduled through one modeled SM without
  // rewriting the physical target configuration. The resource limits remain
  // those of one SM and a released slot can admit the next CTA.
  GpuTaskEngine single;
  const Status single_configured = single.configure(config, 1);
  NVARCHSIM_CHECK_MSG(failures, single_configured.is_ok(),
                      single_configured.detail());
  if (single_configured.is_ok()) {
    CtaDescriptor single_request = cta(256, 32, 0);
    single_request.launch_seq = 4;
    NVARCHSIM_CHECK(failures, single.begin_launch(single_request, 7).is_ok());
    std::vector<CtaAllocation> single_allocations;
    for (std::uint32_t i = 0; i < 6; ++i) {
      CtaAllocation allocation;
      NVARCHSIM_CHECK(failures, single.admit(single_request, &allocation));
      NVARCHSIM_CHECK(failures, allocation.slot.sm_id == 0);
      single_allocations.push_back(allocation);
    }
    CtaAllocation single_refused;
    NVARCHSIM_CHECK(failures, !single.admit(single_request, &single_refused));
    NVARCHSIM_CHECK(failures, single.last_status().is_ok());
    single.release(single_allocations[0]);
    CtaAllocation single_replacement;
    NVARCHSIM_CHECK(failures,
                    single.admit(single_request, &single_replacement));
    NVARCHSIM_CHECK(failures, single_replacement.slot.sm_id == 0);
    for (std::size_t i = 1; i < single_allocations.size(); ++i) {
      single.release(single_allocations[i]);
    }
    single.release(single_replacement);
    NVARCHSIM_CHECK(failures, single.end_launch(single_request.launch_seq).is_ok());
    NVARCHSIM_CHECK(failures, single.parameters().sm_count == 128);
    NVARCHSIM_CHECK(failures, single.modeled_sm_count() == 1);
  }

  GpuTaskEngine oversized;
  const Status oversized_status = oversized.configure(config, 129);
  NVARCHSIM_CHECK(failures, !oversized_status.is_ok());
  NVARCHSIM_CHECK(failures,
                  !oversized_status.is_ok() &&
                      std::string(oversized_status.identifier()) ==
                      nvarchsim::support::diagnostic_id::kParameterDomain);

  GpuTaskEngine partial_tpc;
  const Status partial_tpc_status = partial_tpc.configure(config, 3);
  NVARCHSIM_CHECK(failures, !partial_tpc_status.is_ok());
  NVARCHSIM_CHECK(failures,
                  !partial_tpc_status.is_ok() &&
                      std::string(partial_tpc_status.identifier()) ==
                      nvarchsim::support::diagnostic_id::kParameterDomain);

  ConfigTree blackwell_config;
  const Status blackwell_loaded = load_target(argv[2], &blackwell_config);
  NVARCHSIM_CHECK_MSG(failures, blackwell_loaded.is_ok(), blackwell_loaded.detail());
  GpuTaskEngine blackwell;
  if (blackwell_loaded.is_ok()) {
    const Status blackwell_configured = blackwell.configure(blackwell_config);
    NVARCHSIM_CHECK_MSG(failures, blackwell_configured.is_ok(),
                        blackwell_configured.detail());
    if (blackwell_configured.is_ok()) {
      const std::uint32_t expected[] = {8192, 16384, 32768, 65536, 102400};
      NVARCHSIM_CHECK(failures, blackwell.parameters().sm_count == 170);
      NVARCHSIM_CHECK(failures,
                      blackwell.parameters().shared_carveout_bytes ==
                          std::vector<std::uint32_t>(expected, expected + 5));
      NVARCHSIM_CHECK(failures,
                      blackwell.select_shared_carveout(cta(1024, 24, 0),
                                                       &carveout).is_ok());
      NVARCHSIM_CHECK(failures, carveout == 8192);

      // Preserve the legacy cyclic path used by Blackwell bring-up: six
      // capacity rounds, one refusal at a full GPU, then cyclic traversal
      // resumes at the released SM.
      CtaDescriptor legacy = cta(256, 32, 0);
      legacy.launch_seq = 3;
      const std::uint32_t legacy_sms = blackwell.parameters().sm_count;
      const std::uint32_t legacy_resident = 6;
      const std::uint32_t legacy_full = legacy_sms * legacy_resident;
      NVARCHSIM_CHECK(failures,
                      blackwell.begin_launch(legacy, legacy_full + 1u).is_ok());
      std::vector<CtaAllocation> legacy_allocations;
      for (std::uint32_t i = 0; i < legacy_full; ++i) {
        CtaAllocation allocation;
        NVARCHSIM_CHECK(failures, blackwell.admit(legacy, &allocation));
        const std::uint32_t rank = i % legacy_sms;
        const std::uint32_t tpcs = legacy_sms / 2u;
        const std::uint32_t expected_sm =
            rank < tpcs ? rank * 2u : (rank - tpcs) * 2u + 1u;
        NVARCHSIM_CHECK(failures, allocation.slot.sm_id == expected_sm);
        NVARCHSIM_CHECK(
            failures,
            allocation.placement_phase == CtaAllocation::PlacementPhase::Legacy);
        legacy_allocations.push_back(allocation);
      }
      CtaAllocation legacy_refused;
      NVARCHSIM_CHECK(failures,
                      !blackwell.admit(legacy, &legacy_refused));
      NVARCHSIM_CHECK(failures, blackwell.last_status().is_ok());
      blackwell.release(legacy_allocations[0]);
      CtaAllocation legacy_replacement;
      NVARCHSIM_CHECK(failures,
                      blackwell.admit(legacy, &legacy_replacement));
      NVARCHSIM_CHECK(failures, legacy_replacement.slot.sm_id == 0);
      for (std::size_t i = 1; i < legacy_allocations.size(); ++i) {
        blackwell.release(legacy_allocations[i]);
      }
      blackwell.release(legacy_replacement);
      NVARCHSIM_CHECK(failures,
                      blackwell.end_launch(legacy.launch_seq).is_ok());
    }
  }

  return failures.report("model/gpu-task-engine");
}
