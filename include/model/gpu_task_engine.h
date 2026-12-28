#ifndef NVARCHSIM_MODEL_GPU_TASK_ENGINE_H
#define NVARCHSIM_MODEL_GPU_TASK_ENGINE_H

#include <cstdint>
#include <deque>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "model/model_seam.h"
#include "support/config_tree.h"
#include "support/status.h"

namespace nvarchsim {
namespace model {

enum class CtaPlacementKind : std::uint8_t {
  TpcCyclic = 0,
  CwdFeedback = 1,
};

struct GpuTargetParameters {
  std::uint32_t sm_count;
  std::uint32_t sms_per_tpc;
  std::uint32_t warp_size;
  std::uint32_t max_threads_per_block;
  std::uint32_t max_threads_per_sm;
  std::uint32_t max_warps_per_sm;
  std::uint32_t max_ctas_per_sm;
  std::uint32_t registers_per_sm;
  std::uint32_t register_allocation_granularity;
  std::uint32_t register_subpartitions;
  std::uint32_t shared_memory_per_sm_bytes;
  std::uint32_t shared_allocation_granularity;
  std::uint32_t reserved_shared_memory_per_block_bytes;
  std::uint32_t shared_memory_per_block_optin_bytes;
  std::vector<std::uint32_t> shared_carveout_bytes;
  std::uint32_t kernel_activation_cycles;
  CtaPlacementKind cta_placement_kind;
  std::uint32_t cta_raster_bundle_max;
};

support::Status load_gpu_target_parameters(const support::ConfigTree& config,
                                           GpuTargetParameters* out);

struct CtaAllocation {
  enum class PlacementPhase : std::uint8_t {
    Legacy = 0,
    InitialWave = 1,
    Feedback = 2,
  };

  CtaSlot slot;
  std::uint32_t launch_seq;
  std::uint32_t threads;
  std::uint32_t warps;
  std::uint32_t shared_bytes;
  std::uint32_t subcore_base;
  std::uint32_t registers_per_warp;
  std::vector<std::uint32_t> warps_per_subpartition;
  std::vector<std::uint32_t> registers_per_subpartition;
  PlacementPhase placement_phase;
};

struct GpuTaskStats {
  GpuTaskStats();

  std::uint64_t admission_attempts;
  std::uint64_t admitted_ctas;
  std::uint64_t capacity_refusals;
  std::uint64_t permanent_refusals;
  std::uint64_t released_ctas;
  std::uint64_t initial_wave_admissions;
  std::uint64_t feedback_admissions;
};

// Resource-aware CTA placement for one GPU. A target may provide a bounded
// first prefix and completion feedback relation; exact quota and same-cycle
// order remain simulator policy. This class owns no SM pipeline and no trace
// cursor.
class GpuTaskEngine {
 public:
  GpuTaskEngine();

  // modeled_sm_count limits this run without changing the physical target
  // recorded in config. Zero models the complete target; another value is one
  // SM or a whole number of target TPCs.
  support::Status configure(const support::ConfigTree& config,
                            std::uint32_t modeled_sm_count = 0);

  // A full-GPU launch is serialized with respect to the preceding launch. The
  // task engine therefore receives one empty-GPU launch envelope before its
  // first CTA and closes it after the last CTA releases its resources.
  support::Status begin_launch(const CtaDescriptor& request,
                               std::uint64_t cta_count);
  support::Status end_launch(std::uint32_t launch_seq);

  // False with an ok last_status means every SM is currently full and a later
  // release can make the request admissible. False with a non-ok status means
  // the CTA cannot fit even on an empty SM.
  bool admit(const CtaDescriptor& request, CtaAllocation* out);
  // Releases exactly the allocation returned by admit. A stale, duplicate or
  // mismatched allocation is an integrity fault and leaves resource state
  // unchanged.
  support::Status release(const CtaAllocation& allocation);

  // Selects the per-kernel L1/shared mode from the CTA resources. The result is
  // independent of current placement: it uses the maximum residency the
  // thread/register limits would permit before shared memory is applied.
  support::Status select_shared_carveout(const CtaDescriptor& request,
                                         std::uint32_t* carveout_bytes) const;

  // Result of the most recent operation that can fail, including release().
  const support::Status& last_status() const { return last_status_; }
  const GpuTargetParameters& parameters() const { return parameters_; }
  std::uint32_t modeled_sm_count() const { return modeled_sm_count_; }
  const GpuTaskStats& stats() const { return stats_; }
  const char* placement_kind() const;
  std::uint32_t current_empty_sm_capacity() const {
    return empty_sm_capacity_;
  }
  std::uint32_t current_raster_bundle() const { return raster_bundle_; }
  std::uint64_t current_initial_wave_ctas() const {
    return initial_targets_.size();
  }

  std::uint32_t resident_ctas(std::uint32_t sm_id) const;

 private:
  struct SmResources {
    std::uint32_t ctas;
    std::uint32_t threads;
    std::uint32_t warps;
    std::uint32_t shared_bytes;
    std::vector<std::uint32_t> warps_per_subpartition;
    std::vector<std::uint32_t> registers;
    std::uint32_t next_slot;
    std::uint32_t next_subpartition;
  };

  support::Status resources_for(const CtaDescriptor& request, CtaAllocation* out) const;
  void place_on_subpartition(std::uint32_t base, CtaAllocation* allocation) const;
  bool fits_resources(const SmResources& sm, const CtaAllocation& allocation,
                      bool include_shared) const;
  bool fits(std::uint32_t sm_id, const CtaAllocation& allocation) const;
  std::uint32_t resident_capacity(const CtaAllocation& allocation,
                                  bool include_shared) const;
  bool admit_to_sm(std::uint32_t sm_id, CtaAllocation* allocation);
  bool admit_to_sm_recorded(std::uint32_t sm_id, CtaAllocation* allocation);
  void build_initial_targets(std::uint64_t cta_count,
                             std::uint32_t resident_capacity);
  support::Status integrity_error(const std::string& detail);
  static bool same_allocation(const CtaAllocation& left,
                              const CtaAllocation& right);

  GpuTargetParameters parameters_;
  std::uint32_t modeled_sm_count_;
  std::vector<SmResources> sms_;
  std::vector<std::uint32_t> sm_order_;
  std::uint32_t next_sm_order_;
  bool launch_active_;
  std::uint32_t launch_seq_;
  std::uint64_t launch_cta_count_;
  std::uint64_t launch_admitted_;
  std::uint32_t empty_sm_capacity_;
  std::uint32_t raster_bundle_;
  std::vector<std::uint32_t> initial_targets_;
  std::deque<std::uint32_t> feedback_targets_;
  std::map<std::pair<std::uint32_t, std::uint32_t>, CtaAllocation>
      live_allocations_;
  support::Status last_status_;
  GpuTaskStats stats_;
};

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_GPU_TASK_ENGINE_H
