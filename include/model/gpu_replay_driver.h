#ifndef NVARCHSIM_MODEL_GPU_REPLAY_DRIVER_H
#define NVARCHSIM_MODEL_GPU_REPLAY_DRIVER_H

#include <cstdint>
#include <memory>
#include <vector>

#include "engine/engine_seam.h"
#include "engine/statistics.h"
#include "model/sm_stats.h"
#include "support/config_tree.h"
#include "support/status.h"
#include "trace/trace_seam.h"

namespace nvarchsim {
namespace model {

struct GpuLaunchStats {
  GpuLaunchStats();

  std::uint32_t launch_seq;
  std::uint64_t ctas;
  std::uint64_t instructions;
  std::uint64_t ctas_admitted;
  std::uint64_t ctas_completed;
  std::uint64_t placement_initial_wave_ctas;
  std::uint64_t placement_initial_wave_admitted;
  std::uint64_t placement_feedback_admitted;
  std::uint32_t placement_empty_sm_capacity;
  std::uint32_t placement_raster_bundle;
  engine::Cycle ready_at;
  engine::Cycle first_dispatch;
  engine::Cycle completed_at;
  engine::Cycle activation_cycles;
  std::uint32_t shared_carveout_bytes;
  std::uint32_t l1_capacity_bytes;
  std::uint64_t memcpy_htod_bytes_before;
  std::uint64_t memcpy_dtoh_bytes_before;
};

struct GpuReplayStats {
  GpuReplayStats();

  std::uint64_t rows_loaded;
  std::uint64_t lane_addresses_loaded;
  std::uint64_t operand_values_loaded;
  std::uint64_t warps;
  std::uint64_t ctas;
  std::uint64_t dispatch_cycles_blocked;
  std::uint64_t tick_events;
  std::uint64_t wake_events;
  std::uint64_t stale_wake_events;
  std::uint64_t idle_cycles_skipped;
  std::uint64_t sm_tick_events;
  std::uint64_t sm_wait_cycles_skipped;
  std::uint64_t sm_prt_wait_cycles_skipped;
  std::uint64_t sm_port_wait_cycles_skipped;
  std::uint64_t sm_address_wait_cycles_skipped;
  std::uint64_t sm_execution_wait_cycles_skipped;
  std::uint64_t sm_warp_timer_wait_cycles_skipped;
  std::uint64_t sm_supplied_row_wait_cycles_skipped;
  std::uint64_t sm_issue_wait_cycles_skipped;
  std::uint64_t sm_decode_wait_cycles_skipped;
  std::uint64_t live_warp_cursors;
  std::uint64_t peak_live_warp_cursors;
  std::uint64_t topology_bytes;
  std::uint64_t runtime_stream_count;
  std::uint64_t runtime_cross_stream_edges;
  bool runtime_dependency_records;
  std::uint64_t placement_initial_wave_admissions;
  std::uint64_t placement_feedback_admissions;
  std::vector<GpuLaunchStats> launches;
};

// Whole-workload owner: launch order, CTA placement, the requested number of SM
// pipelines, and their shared timeline and shared two-level memory hierarchy.
class GpuReplayDriver : public engine::Component {
 public:
  enum class LifecycleState : std::uint8_t {
    Constructed = 0,
    Configured,
    Running,
    Finished,
    Faulted,
  };

  explicit GpuReplayDriver(engine::Engine& engine);
  ~GpuReplayDriver() override;

  support::Status configure(const support::ConfigTree& config,
                            trace::TraceReader& reader,
                            std::uint32_t modeled_sm_count = 0);
  // Starts exactly once after a successful configure(). A driver is
  // intentionally single-shot because Engine has no event cancellation API;
  // callers create a new driver for a new trace.
  support::Status start();

  // Explicitly commits any issue-class accounting accumulated since the last
  // tick. All statistics getters are observational and do not flush state.
  void finalize_statistics();

  const char* name() const override;
  void on_event(engine::Engine& engine, engine::Cycle now,
                const engine::EventTag& tag) override;

  const support::Status& fault() const;
  LifecycleState state() const;
  support::Status stall_status() const;
  const GpuReplayStats& stats() const;
  engine::Cycle cycles() const;
  bool finished() const;
  std::uint32_t modeled_sm_count() const;
  const char* placement_kind() const;
  std::uint32_t placement_raster_bundle_max() const;
  const char* translation_kind() const;
  std::uint64_t sm_stat_total(SmStats::Id id) const;
  std::uint64_t issue_row_cache_hits() const;
  std::uint64_t issue_row_cache_misses() const;
  std::uint64_t issue_cycles() const;
  std::uint64_t issue_slot_reclassifications() const;
  std::uint64_t issue_candidate_materializations() const;
  std::uint64_t fetch_candidate_materializations() const;
  std::uint64_t decode_candidate_materializations() const;
  std::uint64_t resident_warp_visits() const;
  std::uint64_t inflight_records_visited() const;
  std::uint64_t completion_records_visited() const;
  std::uint64_t inflight_max_size() const;
  std::uint64_t completion_max_size() const;
  // Emits the front-end/coalescer statistics of every SM that accepted memory
  // traffic, followed by the one shared two-level hierarchy.
  void emit_memory_statistics(engine::StatisticsSink& sink) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_GPU_REPLAY_DRIVER_H
