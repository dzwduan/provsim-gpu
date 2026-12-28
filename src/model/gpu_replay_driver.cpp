#include "model/gpu_replay_driver.h"

#include <algorithm>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include <sstream>
#include <utility>

#include "model/gpu_task_engine.h"
#include "model/memory_environment.h"
#include "model/memory_latency.h"
#include "model/memory_params.h"
#include "model/runtime_dependency_graph.h"
#include "model/replay_supply.h"
#include "model/sm_core.h"
#include "model/target_identity.h"
#include "support/diagnostic.h"
#include "trace/semantic_validation.h"

namespace nvarchsim {
namespace model {
namespace {

constexpr std::uint32_t kGpuTickEvent = 1;
constexpr std::uint32_t kNoCursor = std::numeric_limits<std::uint32_t>::max();

engine::EventTag tick_tag(std::uint64_t generation) {
  engine::EventTag tag;
  tag.kind = kGpuTickEvent;
  tag.payload = generation;
  return tag;
}

const char* lifecycle_state_name(GpuReplayDriver::LifecycleState state) {
  switch (state) {
    case GpuReplayDriver::LifecycleState::Constructed: return "Constructed";
    case GpuReplayDriver::LifecycleState::Configured: return "Configured";
    case GpuReplayDriver::LifecycleState::Running: return "Running";
    case GpuReplayDriver::LifecycleState::Finished: return "Finished";
    case GpuReplayDriver::LifecycleState::Faulted: return "Faulted";
  }
  return "Unknown";
}

support::Status lifecycle_error(const char* operation,
                                GpuReplayDriver::LifecycleState state) {
  std::ostringstream detail;
  detail << operation << " is not valid while the GPU replay driver is in state "
         << lifecycle_state_name(state);
  return support::Status::error(support::diagnostic_id::kLifecycle, detail.str());
}

class SmMask {
 public:
  SmMask() : size_(0), count_(0), words_() {}

  void reset(std::size_t size) {
    size_ = size;
    count_ = 0;
    words_.assign((size + 63u) / 64u, 0);
  }

  void set(std::size_t id) {
    const std::uint64_t bit = std::uint64_t{1} << (id & 63u);
    std::uint64_t& word = words_[id >> 6u];
    if ((word & bit) == 0) {
      word |= bit;
      ++count_;
    }
  }

  void clear(std::size_t id) {
    const std::uint64_t bit = std::uint64_t{1} << (id & 63u);
    std::uint64_t& word = words_[id >> 6u];
    if ((word & bit) != 0) {
      word &= ~bit;
      --count_;
    }
  }

  bool empty() const { return count_ == 0; }

  std::size_t next_set(std::size_t from) const {
    if (from >= size_) return size_;
    std::size_t word_index = from >> 6u;
    std::uint64_t bits =
        words_[word_index] & (~std::uint64_t{0} << (from & 63u));
    for (;;) {
      if (bits != 0) {
        const std::size_t bit =
            static_cast<std::size_t>(__builtin_ctzll(bits));
        const std::size_t id = (word_index << 6u) + bit;
        return id < size_ ? id : size_;
      }
      ++word_index;
      if (word_index >= words_.size()) return size_;
      bits = words_[word_index];
    }
  }

 private:
  std::size_t size_;
  std::size_t count_;
  std::vector<std::uint64_t> words_;
};

struct StoredWarp {
  StoredWarp()
      : handle(0),
        cursor_slot(kNoCursor),
        launch_index(std::numeric_limits<std::uint32_t>::max()),
        cta_index(std::numeric_limits<std::uint32_t>::max()),
        ended(false) {}

  trace::WarpHandle handle;
  std::uint32_t cursor_slot;
  std::uint32_t launch_index;
  std::uint32_t cta_index;
  bool ended;
};

struct StoredMemcpy {
  bool to_device;
  std::uint32_t allocation_id;
  std::uint64_t offset;
  std::uint64_t length;
};

struct StoredCta {
  StoredCta()
      : coordinate{0, 0, 0},
        warp_first(0),
        warp_count(0),
        remaining_warps(0),
        admitted(false),
        completed(false),
        allocation() {}

  std::uint32_t coordinate[3];
  trace::WarpHandle warp_first;
  std::size_t warp_count;
  std::size_t remaining_warps;
  bool admitted;
  bool completed;
  CtaAllocation allocation;
};

struct StoredLaunch {
  StoredLaunch()
      : begin(),
        ended(false),
        cache_configured(false),
        copies_before(),
        ctas(),
        next_cta(0),
        active_ctas(0),
        stats_index(0) {}

  trace::TraceEvent::LaunchBegin begin;
  bool ended;
  bool cache_configured;
  std::vector<StoredMemcpy> copies_before;
  std::vector<StoredCta> ctas;
  std::size_t next_cta;
  std::size_t active_ctas;
  std::size_t stats_index;
};

}  // namespace

GpuLaunchStats::GpuLaunchStats()
    : launch_seq(0),
      ctas(0),
      instructions(0),
      ctas_admitted(0),
      ctas_completed(0),
      placement_initial_wave_ctas(0),
      placement_initial_wave_admitted(0),
      placement_feedback_admitted(0),
      placement_empty_sm_capacity(0),
      placement_raster_bundle(0),
      ready_at(0),
      first_dispatch(0),
      completed_at(0),
      activation_cycles(0),
      shared_carveout_bytes(0),
      l1_capacity_bytes(0),
      memcpy_htod_bytes_before(0),
      memcpy_dtoh_bytes_before(0) {}

GpuReplayStats::GpuReplayStats()
    : rows_loaded(0),
      lane_addresses_loaded(0),
      operand_values_loaded(0),
      warps(0),
      ctas(0),
      dispatch_cycles_blocked(0),
      tick_events(0),
      wake_events(0),
      stale_wake_events(0),
      idle_cycles_skipped(0),
      sm_tick_events(0),
      sm_wait_cycles_skipped(0),
      sm_prt_wait_cycles_skipped(0),
      sm_port_wait_cycles_skipped(0),
      sm_address_wait_cycles_skipped(0),
      sm_execution_wait_cycles_skipped(0),
      sm_warp_timer_wait_cycles_skipped(0),
      sm_supplied_row_wait_cycles_skipped(0),
      sm_issue_wait_cycles_skipped(0),
      sm_decode_wait_cycles_skipped(0),
      live_warp_cursors(0),
      peak_live_warp_cursors(0),
      topology_bytes(0),
      runtime_stream_count(0),
      runtime_cross_stream_edges(0),
      runtime_dependency_records(false),
      placement_initial_wave_admissions(0),
      placement_feedback_admissions(0),
      launches() {}

struct GpuReplayDriver::Impl {
  struct SmState;

  struct CursorSlot {
    trace::WarpCursor cursor;
  };

  struct LocalWake {
    engine::Cycle at;
    std::uint32_t sm_id;
    std::uint64_t generation;
  };

  struct LaterLocalWake {
    bool operator()(const LocalWake& left, const LocalWake& right) const {
      return left.at > right.at ||
             (left.at == right.at && left.sm_id > right.sm_id);
    }
  };

  struct CompletionSink : public MemoryCompletionSink,
                          public EnvironmentFaultSink {
    CompletionSink() : pipeline(nullptr), owner(nullptr), sm_id(0) {}
    void on_memory_complete(engine::Cycle now, const MemoryCompletion& completion) override {
      const bool delivered = pipeline->on_memory_complete(now, completion);
      if (owner == nullptr) {
        return;
      }
      if (!pipeline->fault().is_ok()) {
        owner->fail(pipeline->fault());
      } else if (delivered) {
        owner->wake_sm(sm_id, now);
      }
    }
    void on_environment_fault(const support::Status& status) override {
      if (owner != nullptr) {
        owner->fail(status);
      }
    }
    SmPipeline* pipeline;
    Impl* owner;
    std::uint32_t sm_id;
  };

  struct SmState {
    SmState()
        : environment(),
          pipeline(),
          completion(),
          single(nullptr),
          supply_warps(),
          supply_next(0),
          supply_generation(0),
          runnable(false),
          quiescent(false),
          quiescent_from(0),
          local_wake_pending(false),
          local_wake_at(0),
          local_wake_generation(0),
          quiescent_profile() {
      quiescent_profile.memory_queue_stall_sub_cores = 0;
      quiescent_profile.memory_environment_stall_sub_cores = 0;
      quiescent_profile.address_calculation_stall_sub_cores = 0;
      quiescent_profile.admission_block = MemoryAdmissionBlock::None;
      quiescent_profile.supplied_rows = false;
      quiescent_profile.has_local_wake = false;
      quiescent_profile.local_wake = 0;
      quiescent_profile.issue_local_wake = false;
      quiescent_profile.decode_local_wake = false;
      quiescent_profile.address_local_wake = false;
      quiescent_profile.execution_local_wake = false;
      quiescent_profile.warp_timer_local_wake = false;
    }
    std::unique_ptr<SmEnvironment> environment;
    SmPipeline pipeline;
    CompletionSink completion;
    SingleClientEnvironment* single;
    std::vector<trace::WarpHandle> supply_warps;
    std::size_t supply_next;
    std::uint64_t supply_generation;
    bool runnable;
    bool quiescent;
    engine::Cycle quiescent_from;
    bool local_wake_pending;
    engine::Cycle local_wake_at;
    std::uint64_t local_wake_generation;
    SmPipeline::QuiescentProfile quiescent_profile;
  };

  explicit Impl(engine::Engine& engine_in, GpuReplayDriver* owner_in)
      : engine(&engine_in),
        owner(owner_in),
        reader(nullptr),
        config(nullptr),
        task(),
        dependencies(),
        two_level_state(),
        translation_state(),
        release_map(),
        sms(),
        active_sms(),
        runnable_sms(),
        serviced_sms(),
        local_wakes(),
        cursor_slots(),
        free_cursor_slots(),
        warps(),
        launches(),
        current_launch(0),
        supply_parameters(),
        supply_events(),
        supply_addrs(),
        supply_operands(),
        supply_batch(),
        stats(),
        fault(),
        cycles(0),
        wake_at(0),
        wake_generation(0),
        wake_scheduled(false),
        tick_seen(false),
        last_tick(0),
        dispatch_waiting(false),
        dispatch_wait_from(0),
        state(GpuReplayDriver::LifecycleState::Constructed) {
    supply_batch.events = nullptr;
    supply_batch.event_capacity = 0;
    supply_batch.event_count = 0;
    supply_batch.addrs = nullptr;
    supply_batch.addr_capacity = 0;
    supply_batch.addr_count = 0;
    supply_batch.operands = nullptr;
    supply_batch.operand_capacity = 0;
    supply_batch.operand_count = 0;
  }

  void request_wake(engine::Cycle at) {
    if (state != GpuReplayDriver::LifecycleState::Running || owner == nullptr) {
      return;
    }
    // A completion delivered after this cycle's GPU event cannot make the GPU
    // run twice in one cycle. Before the GPU event, an existing wake at now is
    // retained and preserves the event queue's insertion order.
    if (tick_seen && last_tick == at) {
      at += 1;
    }
    if (wake_scheduled && wake_at <= at) {
      return;
    }
    wake_generation += 1;
    wake_at = at;
    wake_scheduled = true;
    stats.wake_events += 1;
    engine->schedule(at, owner, tick_tag(wake_generation));
  }

  void wake_sm(std::uint32_t sm_id, engine::Cycle at) {
    if (sm_id < sms.size()) {
      cancel_local_wake(sm_id);
      mark_sm_runnable(sm_id);
    }
    request_wake(at);
  }

  void cancel_local_wake(std::uint32_t sm_id) {
    SmState& sm = *sms[sm_id];
    if (sm.local_wake_pending) {
      sm.local_wake_pending = false;
      sm.local_wake_generation += 1;
    }
  }

  void schedule_local_wake(std::uint32_t sm_id, engine::Cycle at) {
    SmState& sm = *sms[sm_id];
    sm.local_wake_generation += 1;
    sm.local_wake_pending = true;
    sm.local_wake_at = at;
    local_wakes.push(LocalWake{at, sm_id, sm.local_wake_generation});
  }

  void release_local_wakes(engine::Cycle now) {
    while (!local_wakes.empty() && local_wakes.top().at <= now) {
      const LocalWake wake = local_wakes.top();
      local_wakes.pop();
      SmState& sm = *sms[wake.sm_id];
      if (!sm.local_wake_pending ||
          sm.local_wake_generation != wake.generation ||
          sm.local_wake_at != wake.at) {
        continue;
      }
      sm.local_wake_pending = false;
      mark_sm_runnable(wake.sm_id);
    }
  }

  bool next_local_wake(engine::Cycle* at) {
    while (!local_wakes.empty()) {
      const LocalWake& wake = local_wakes.top();
      const SmState& sm = *sms[wake.sm_id];
      if (sm.local_wake_pending &&
          sm.local_wake_generation == wake.generation &&
          sm.local_wake_at == wake.at) {
        *at = wake.at;
        return true;
      }
      local_wakes.pop();
    }
    return false;
  }

  bool consume_wake(engine::Cycle now, const engine::EventTag& tag) {
    if (!wake_scheduled || tag.kind != kGpuTickEvent ||
        tag.payload != wake_generation || now != wake_at) {
      stats.stale_wake_events += 1;
      return false;
    }
    wake_scheduled = false;
    if (tick_seen && now > last_tick + 1) {
      stats.idle_cycles_skipped += now - last_tick - 1;
    }
    stats.tick_events += 1;
    tick_seen = true;
    last_tick = now;
    return true;
  }

  void settle_dispatch_wait(engine::Cycle now) {
    if (dispatch_waiting && now > dispatch_wait_from) {
      stats.dispatch_cycles_blocked += now - dispatch_wait_from;
    }
    dispatch_waiting = false;
  }

  support::Status acquire_cursor(StoredWarp& stored) {
    if (stored.cursor_slot != kNoCursor) {
      return support::Status::ok();
    }
    std::uint32_t slot = 0;
    if (free_cursor_slots.empty()) {
      slot = static_cast<std::uint32_t>(cursor_slots.size());
      cursor_slots.push_back(CursorSlot());
    } else {
      slot = free_cursor_slots.back();
      free_cursor_slots.pop_back();
    }
    const support::Status sought =
        reader->seek_warp(stored.handle, &cursor_slots[slot].cursor);
    if (!sought.is_ok()) {
      free_cursor_slots.push_back(slot);
      return sought;
    }
    stored.cursor_slot = slot;
    ++stats.live_warp_cursors;
    stats.peak_live_warp_cursors =
        std::max(stats.peak_live_warp_cursors, stats.live_warp_cursors);
    return support::Status::ok();
  }

  void release_cursor(StoredWarp& stored) {
    if (stored.cursor_slot == kNoCursor) {
      return;
    }
    free_cursor_slots.push_back(stored.cursor_slot);
    stored.cursor_slot = kNoCursor;
    --stats.live_warp_cursors;
  }

  void schedule_next(engine::Cycle now) {
    if (any_sm_runnable()) {
      request_wake(now + 1);
      return;
    }

    bool has_candidate = false;
    engine::Cycle candidate = 0;
    engine::Cycle local_wake = 0;
    if (next_local_wake(&local_wake)) {
      has_candidate = true;
      candidate = local_wake;
    }
    const auto note_candidate = [&has_candidate, &candidate](engine::Cycle at) {
      if (!has_candidate || at < candidate) {
        has_candidate = true;
        candidate = at;
      }
    };

    if (current_launch < launches.size()) {
      const StoredLaunch& launch = launches[current_launch];
      if (launch.next_cta < launch.ctas.size()) {
        const GpuLaunchStats& launch_stats = stats.launches[launch.stats_index];
        const engine::Cycle activation_ready =
            launch_stats.ready_at + launch_stats.activation_cycles;
        if (activation_ready > now + 1) {
          note_candidate(activation_ready);
        } else if (!dispatch_waiting) {
          // A CTA was admitted, or reap advanced to a new ready launch.
          // Dispatch remains one CTA per cycle.
          note_candidate(now + 1);
        }
      }
    }
    // A capacity-blocked dispatch is woken by the completion that lets a CTA
    // drain and releases its task-engine slot. When every CTA is resident or
    // draining, those same completions own the next dispatch opportunity.
    if (has_candidate) request_wake(candidate);
  }

  support::Status load_trace(trace::TraceReader& source) {
    dependencies.clear();
    if (!source.supports_warp_access()) {
      return support::Status::error(
          support::diagnostic_id::kAccessModeUnavailable,
          "full-GPU replay requires the indexed warp access of a v2 block index");
    }
    if (!source.supports_global_event_access()) {
      return support::Status::error(
          support::diagnostic_id::kAccessModeUnavailable,
          "full-GPU replay requires direct access to the indexed container prologue");
    }
    support::Status status = load_replay_supply_parameters(*config, &supply_parameters);
    if (!status.is_ok()) {
      return status;
    }
    supply_events.resize(supply_parameters.batch_events);
    supply_addrs.resize(supply_parameters.batch_addresses);
    supply_operands.resize(supply_parameters.batch_operands);
    supply_batch.events = supply_events.data();
    supply_batch.event_capacity = supply_events.size();
    supply_batch.event_count = 0;
    supply_batch.addrs = supply_addrs.data();
    supply_batch.addr_capacity = supply_addrs.size();
    supply_batch.addr_count = 0;
    supply_batch.operands = supply_operands.data();
    supply_batch.operand_capacity = supply_operands.size();
    supply_batch.operand_count = 0;

    warps.resize(source.warp_count());
    for (std::size_t i = 0; i < warps.size(); ++i) {
      warps[i].handle = static_cast<trace::WarpHandle>(i);
    }

    std::vector<StoredMemcpy> copies_before;
    std::map<std::uint32_t, std::size_t> launch_by_seq;
    const trace::GlobalEventRange globals = source.global_events();
    for (std::size_t i = 0; i < globals.count; ++i) {
      const trace::TraceEvent& event = globals.events[i];
      if (event.kind == trace::EventKind::MemcpyHtoD ||
          event.kind == trace::EventKind::MemcpyDtoH) {
        StoredMemcpy copy;
        copy.to_device = event.kind == trace::EventKind::MemcpyHtoD;
        copy.allocation_id = event.memcpy.allocation_id;
        copy.offset = event.memcpy.offset;
        copy.length = event.memcpy.length;
        copies_before.push_back(copy);
        continue;
      }
      if (event.kind == trace::EventKind::LaunchBegin) {
        if (launch_by_seq.find(event.launch_begin.launch_seq) != launch_by_seq.end()) {
          return support::Status::error(
              support::diagnostic_id::kIntegrity,
              "trace contains LaunchBegin twice for launch " +
                  std::to_string(event.launch_begin.launch_seq));
        }
        StoredLaunch launch;
        launch.begin = event.launch_begin;
        launch.copies_before.swap(copies_before);
        status = dependencies.add_node(event.launch_begin.launch_seq,
                                       event.launch_begin.stream);
        if (!status.is_ok()) return status;
        launch_by_seq[event.launch_begin.launch_seq] = launches.size();
        launches.push_back(launch);
        continue;
      }
      if (event.kind == trace::EventKind::LaunchEnd) {
        const std::map<std::uint32_t, std::size_t>::iterator at =
            launch_by_seq.find(event.launch_end.launch_seq);
        if (at == launch_by_seq.end()) {
          return support::Status::error(support::diagnostic_id::kIntegrity,
                                        "LaunchEnd has no LaunchBegin");
        }
        launches[at->second].ended = true;
        continue;
      }
    }
    status = dependencies.finalize();
    if (!status.is_ok()) return status;
    if (dependencies.requires_dependency_records()) {
      return support::Status::error(
          support::diagnostic_id::kFidelityUnavailable,
          "trace contains multiple CUDA streams but no event dependency records; "
          "CTA placement cannot substitute for runtime ordering");
    }
    stats.runtime_stream_count = dependencies.stream_count();
    stats.runtime_cross_stream_edges = dependencies.cross_stream_edge_count();
    stats.runtime_dependency_records = dependencies.dependency_record_count() != 0;

    // A small chunk lets every resident warp receive rows before one warp can
    // consume the whole per-SM supply budget. The side arrays remain at their
    // configured capacities, so a 32-lane memory event always fits.
    supply_batch.event_capacity = std::min<std::size_t>(64, supply_events.size());
    supply_batch.event_count = 0;

    for (std::size_t w = 0; w < warps.size(); ++w) {
      const trace::WarpKey key =
          source.warp_key(static_cast<trace::WarpHandle>(w));
      const std::map<std::uint32_t, std::size_t>::const_iterator at =
          launch_by_seq.find(key.launch_seq);
      if (at == launch_by_seq.end()) {
        return support::Status::error(support::diagnostic_id::kIntegrity,
                                      "warp index names a launch with no LaunchBegin");
      }
      StoredLaunch& launch = launches[at->second];
      if (launch.ctas.empty() ||
          launch.ctas.back().coordinate[0] != key.cta[0] ||
          launch.ctas.back().coordinate[1] != key.cta[1] ||
          launch.ctas.back().coordinate[2] != key.cta[2]) {
        StoredCta added;
        added.coordinate[0] = key.cta[0];
        added.coordinate[1] = key.cta[1];
        added.coordinate[2] = key.cta[2];
        added.warp_first = static_cast<trace::WarpHandle>(w);
        launch.ctas.push_back(added);
      }
      const std::size_t cta = launch.ctas.size() - 1;
      StoredCta& stored_cta = launch.ctas[cta];
      if (static_cast<std::size_t>(stored_cta.warp_first) +
              stored_cta.warp_count !=
          w) {
        return support::Status::error(support::diagnostic_id::kIntegrity,
                                      "CTA warp handles are not contiguous in index order");
      }
      ++stored_cta.warp_count;
      warps[w].launch_index = static_cast<std::uint32_t>(at->second);
    }

    stats.warps = warps.size();
    std::vector<trace::WarpKey> topology_keys;
    for (std::size_t l = 0; l < launches.size(); ++l) {
      if (!launches[l].ended) {
        return support::Status::error(support::diagnostic_id::kIntegrity,
                                      "launch has no LaunchEnd");
      }
      topology_keys.clear();
      for (std::size_t cta = 0; cta < launches[l].ctas.size(); ++cta) {
        const StoredCta& stored_cta = launches[l].ctas[cta];
        for (std::size_t warp = 0; warp < stored_cta.warp_count; ++warp) {
          topology_keys.push_back(
              source.warp_key(stored_cta.warp_first +
                              static_cast<trace::WarpHandle>(warp)));
        }
      }
      trace::LaunchGeometry geometry;
      const support::Status topology = trace::validate_complete_launch_topology(
          launches[l].begin, topology_keys.data(), topology_keys.size(),
          "launch " + std::to_string(launches[l].begin.launch_seq), &geometry);
      if (!topology.is_ok()) {
        return topology;
      }

      // Trace indices use their encoding's canonical coordinate comparator.
      // CWD consumes CUDA's x-fastest linear CTA ids instead, so dispatch order
      // is derived from the validated launch geometry rather than index order.
      StoredLaunch& launch = launches[l];
      const std::uint64_t grid_x = launch.begin.grid[0];
      const std::uint64_t grid_y = launch.begin.grid[1];
      std::sort(launch.ctas.begin(), launch.ctas.end(),
                [grid_x, grid_y](const StoredCta& a, const StoredCta& b) {
                  const std::uint64_t a_linear =
                      a.coordinate[0] +
                      grid_x * (a.coordinate[1] + grid_y * a.coordinate[2]);
                  const std::uint64_t b_linear =
                      b.coordinate[0] +
                      grid_x * (b.coordinate[1] + grid_y * b.coordinate[2]);
                  return a_linear < b_linear;
                });
      GpuLaunchStats launch_stats;
      launch_stats.launch_seq = launch.begin.launch_seq;
      launch_stats.ctas = geometry.cta_count;
      for (std::size_t c = 0; c < launch.ctas.size(); ++c) {
        StoredCta& stored_cta = launch.ctas[c];
        stored_cta.remaining_warps = stored_cta.warp_count;
        for (std::size_t warp = 0; warp < stored_cta.warp_count; ++warp) {
          warps[stored_cta.warp_first + warp].cta_index =
              static_cast<std::uint32_t>(c);
        }
      }
      launch.stats_index = stats.launches.size();
      stats.ctas += geometry.cta_count;
      stats.launches.push_back(launch_stats);
    }
    stats.topology_bytes =
        warps.capacity() * sizeof(StoredWarp) +
        launches.capacity() * sizeof(StoredLaunch);
    for (std::size_t l = 0; l < launches.size(); ++l) {
      stats.topology_bytes +=
          launches[l].ctas.capacity() * sizeof(StoredCta) +
          launches[l].copies_before.capacity() * sizeof(StoredMemcpy);
    }
    return support::Status::ok();
  }

  void clear_run_state() {
    reader = nullptr;
    config = nullptr;
    task = GpuTaskEngine();
    dependencies = RuntimeDependencyGraph();
    // Environments retain raw pointers to these device-scope objects. Destroy
    // the environments before releasing the pointed-to state.
    sms.clear();
    two_level_state.reset();
    translation_state.reset();
    release_map.reset();
    active_sms.reset(0);
    runnable_sms.reset(0);
    serviced_sms.clear();
    local_wakes = decltype(local_wakes)();
    cursor_slots.clear();
    free_cursor_slots.clear();
    warps.clear();
    launches.clear();
    current_launch = 0;
    supply_parameters = ReplaySupplyParameters();
    supply_events.clear();
    supply_addrs.clear();
    supply_operands.clear();
    supply_batch.events = nullptr;
    supply_batch.event_capacity = 0;
    supply_batch.event_count = 0;
    supply_batch.addrs = nullptr;
    supply_batch.addr_capacity = 0;
    supply_batch.addr_count = 0;
    supply_batch.operands = nullptr;
    supply_batch.operand_capacity = 0;
    supply_batch.operand_count = 0;
    stats = GpuReplayStats();
    fault = support::Status::ok();
    cycles = 0;
    wake_at = 0;
    wake_generation = 0;
    wake_scheduled = false;
    tick_seen = false;
    last_tick = 0;
    dispatch_waiting = false;
    dispatch_wait_from = 0;
    state = GpuReplayDriver::LifecycleState::Constructed;
  }

  struct ConfigureGuard {
    explicit ConfigureGuard(Impl* owner_in)
        : owner(owner_in), committed(false) {}
    ~ConfigureGuard() {
      if (!committed) {
        owner->clear_run_state();
      }
    }
    void commit() { committed = true; }

    Impl* owner;
    bool committed;
  };

  void fail(const support::Status& status) {
    if (status.is_ok()) {
      return;
    }
    if (fault.is_ok()) {
      fault = status;
    }
    for (std::size_t i = 0; i < sms.size(); ++i) {
      sms[i]->pipeline.finalize_statistics();
    }
    state = GpuReplayDriver::LifecycleState::Faulted;
  }

  void finish() {
    if (!fault.is_ok()) {
      state = GpuReplayDriver::LifecycleState::Faulted;
      return;
    }
    for (std::size_t i = 0; i < sms.size(); ++i) {
      sms[i]->pipeline.finalize_statistics();
    }
    state = GpuReplayDriver::LifecycleState::Finished;
  }

  CtaDescriptor descriptor(const StoredLaunch& launch, const StoredCta& cta) const {
    CtaDescriptor request = {};
    request.launch_seq = launch.begin.launch_seq;
    request.cta[0] = cta.coordinate[0];
    request.cta[1] = cta.coordinate[1];
    request.cta[2] = cta.coordinate[2];
    request.block[0] = launch.begin.block[0];
    request.block[1] = launch.begin.block[1];
    request.block[2] = launch.begin.block[2];
    request.shared_bytes = launch.begin.shared_bytes;
    if (launch.begin.function_id < reader->statics().function_count) {
      const trace::FunctionRow& function = reader->statics().functions[launch.begin.function_id];
      request.shared_bytes += function.shared_bytes;
      request.register_count = function.register_count;
    }
    return request;
  }

  support::Status supply_cta(StoredCta& cta) {
    SmState& sm = *sms[cta.allocation.slot.sm_id];
    SmPipeline& pipeline = sm.pipeline;
    for (std::size_t w = 0; w < cta.warp_count; ++w) {
      const support::Status acquired = acquire_cursor(warps[cta.warp_first + w]);
      if (!acquired.is_ok()) {
        for (std::size_t held = 0; held < w; ++held) {
          release_cursor(warps[cta.warp_first + held]);
        }
        return acquired;
      }
    }
    pipeline.register_cta(cta.allocation.slot.slot_index, cta.warp_first,
                          cta.warp_count);
    for (std::size_t w = 0; w < cta.warp_count; ++w) {
      StoredWarp& stored = warps[cta.warp_first + w];
      const trace::WarpKey key = reader->warp_key(stored.handle);
      const std::uint32_t warp_identifier =
          cta.allocation.subcore_base + key.warp_in_cta;
      if (!pipeline.launch_warp(stored.handle, warp_identifier)) {
        return support::Status::error(support::diagnostic_id::kCtaNotAdmitted,
                                      "task engine admitted a CTA whose subcore has no warp slot");
      }
      sm.supply_warps.push_back(stored.handle);
    }
    activate_sm(cta.allocation.slot.sm_id);
    return support::Status::ok();
  }

  void activate_sm(std::uint32_t sm_id) {
    cancel_local_wake(sm_id);
    mark_sm_runnable(sm_id);
    active_sms.set(sm_id);
  }

  void deactivate_sm(std::uint32_t sm_id) {
    cancel_local_wake(sm_id);
    sms[sm_id]->runnable = false;
    sms[sm_id]->quiescent = false;
    runnable_sms.clear(sm_id);
    active_sms.clear(sm_id);
  }

  support::Status service_sm(std::uint32_t sm_id, engine::Cycle now) {
    SmState& sm = *sms[sm_id];
    serviced_sms.push_back(sm_id);
    if (sm.quiescent) {
      if (now > sm.quiescent_from) {
        const engine::Cycle skipped = now - sm.quiescent_from;
        sm.pipeline.account_quiescent_wait(skipped,
                                           sm.quiescent_profile);
        stats.sm_wait_cycles_skipped += skipped;
        if (sm.quiescent_profile.admission_block ==
            MemoryAdmissionBlock::PrtFull) {
          stats.sm_prt_wait_cycles_skipped += skipped;
        } else if (sm.quiescent_profile.admission_block ==
                   MemoryAdmissionBlock::PortBusy) {
          stats.sm_port_wait_cycles_skipped += skipped;
        }
        if (sm.quiescent_profile.address_local_wake) {
          stats.sm_address_wait_cycles_skipped += skipped;
        }
        if (sm.quiescent_profile.execution_local_wake) {
          stats.sm_execution_wait_cycles_skipped += skipped;
        }
        if (sm.quiescent_profile.warp_timer_local_wake) {
          stats.sm_warp_timer_wait_cycles_skipped += skipped;
        }
        if (sm.quiescent_profile.supplied_rows) {
          stats.sm_supplied_row_wait_cycles_skipped += skipped;
        }
        if (sm.quiescent_profile.issue_local_wake) {
          stats.sm_issue_wait_cycles_skipped += skipped;
        }
        if (sm.quiescent_profile.decode_local_wake) {
          stats.sm_decode_wait_cycles_skipped += skipped;
        }
      }
      sm.quiescent = false;
    }
    support::Status status = pump_sm(sm_id);
    if (!status.is_ok()) {
      return status;
    }
    if (sm.pipeline.resident_warps() != 0) {
      sm.pipeline.tick(now);
      stats.sm_tick_events += 1;
    }
    if (!sm.pipeline.fault().is_ok()) {
      return sm.pipeline.fault();
    }
    if (!sm.environment->fault().is_ok()) {
      return sm.environment->fault();
    }
    sm.runnable = true;
    SmPipeline::QuiescentProfile profile = {};
    if (sm.pipeline.resident_warps() != 0 &&
        sm.supply_generation == sm.pipeline.supply_generation() &&
        sm.pipeline.quiescent_profile(now + 1, &profile)) {
      sm.runnable = false;
      sm.quiescent = true;
      sm.quiescent_from = now + 1;
      sm.quiescent_profile = profile;
      if (profile.has_local_wake) {
        schedule_local_wake(sm_id, profile.local_wake);
      }
    }
    return support::Status::ok();
  }

  support::Status supply_warp_chunk(SmState& sm, StoredWarp& stored,
                                    std::size_t* rows_added) {
    *rows_added = 0;
    supply_batch.event_count = 0;
    supply_batch.addr_count = 0;
    supply_batch.operand_count = 0;
    if (stored.cursor_slot == kNoCursor) {
      return support::Status::error(support::diagnostic_id::kIntegrity,
                                    "resident warp has no trace cursor");
    }
    support::Status status = reader->next_in_warp(
        &cursor_slots[stored.cursor_slot].cursor, &supply_batch);
    if (!status.is_ok()) {
      return status;
    }
    if (supply_batch.event_count == 0) {
      release_cursor(stored);
      stored.ended = true;
      sm.pipeline.end_of_stream(stored.handle);
      return support::Status::ok();
    }

    std::vector<trace::LaneAddress>* lanes = sm.pipeline.lane_store(stored.handle);
    if (lanes == nullptr) {
      return support::Status::error(support::diagnostic_id::kIntegrity,
                                    "indexed supply selected a non-resident warp");
    }
    const trace::StaticTables& statics = reader->statics();
    const std::string no_context;
    for (std::size_t e = 0; e < supply_batch.event_count; ++e) {
      const trace::TraceEvent& event = supply_batch.events[e];
      if (event.kind == trace::EventKind::SpinloopOperand) {
        if (event.spinloop_operand.warp != stored.handle ||
            event.spinloop_operand.operand_count == 0) {
          return support::Status::error(support::diagnostic_id::kIntegrity,
                                        "indexed spinloop operand does not belong to its cursor");
        }
        sm.pipeline.supply_spinloop_operand(
            stored.handle, event.spinloop_operand.static_id,
            supply_batch.operands[event.spinloop_operand.operand_first].value);
        stats.operand_values_loaded += event.spinloop_operand.operand_count;
        continue;
      }
      if (event.kind != trace::EventKind::Instruction ||
          event.instruction.warp != stored.handle ||
          event.instruction.static_id >= statics.instruction_count) {
        return support::Status::error(support::diagnostic_id::kIntegrity,
                                      "indexed warp cursor returned an invalid dynamic event");
      }
      const StoredLaunch& launch = launches[stored.launch_index];
      support::Status semantic = trace::validate_instruction_semantics(
          statics, launch.begin, event.instruction, no_context);
      if (!semantic.is_ok()) {
        return support::Status::error(
            semantic.identifier(),
            "indexed instruction of launch " +
                std::to_string(launch.begin.launch_seq) + semantic.detail());
      }
      for (std::size_t address = 0; address < event.instruction.addr_count;
           ++address) {
        semantic = trace::validate_lane_address_semantics(
            statics, launch.begin, event.instruction,
            supply_batch.addrs[event.instruction.addr_first + address],
            no_context);
        if (!semantic.is_ok()) {
          return support::Status::error(
              semantic.identifier(),
              "indexed instruction address of launch " +
                  std::to_string(launch.begin.launch_seq) + semantic.detail());
        }
      }
      WarpInstruction row;
      row.row = &statics.instructions[event.instruction.static_id];
      row.static_id = event.instruction.static_id;
      row.warp_ordinal = event.instruction.warp_ordinal;
      row.active_mask = event.instruction.active_mask;
      row.predicate_mask = event.instruction.predicate_mask;
      row.lane_first = sm.pipeline.lane_store_end(stored.handle);
      row.lane_count = event.instruction.addr_count;
      const trace::LaneAddress* first =
          supply_batch.addrs + event.instruction.addr_first;
      lanes->insert(lanes->end(), first, first + event.instruction.addr_count);
      if (!sm.pipeline.supply(stored.handle, row)) {
        return support::Status::error(support::diagnostic_id::kIntegrity,
                                      "resident warp refused its indexed instruction");
      }
      stats.rows_loaded += 1;
      stats.launches[stored.launch_index].instructions += 1;
      stats.lane_addresses_loaded += event.instruction.addr_count;
      *rows_added += 1;
    }
    return support::Status::ok();
  }

  support::Status pump_sm(std::uint32_t sm_id) {
    SmState& sm = *sms[sm_id];
    if (sm.supply_warps.empty()) {
      return support::Status::ok();
    }
    std::size_t depth = sm.pipeline.supplied_depth();
    const std::uint64_t generation = sm.pipeline.supply_generation();
    if (sm.supply_generation != generation) {
      sm.supply_generation = generation;
      // Admission, draining a warp's last buffered row, and releasing an empty
      // barrier participant are the only transitions that can create an empty
      // resident stream. Scan for priority refills only after one of them.
      for (;;) {
        bool found = false;
        for (std::size_t searched = 0; searched < sm.supply_warps.size(); ++searched) {
          if (sm.supply_next >= sm.supply_warps.size()) {
            sm.supply_next = 0;
          }
          StoredWarp& stored = warps[sm.supply_warps[sm.supply_next++]];
          if (stored.ended) {
            continue;
          }
          const SmPipeline::WarpSupplyState supply =
              sm.pipeline.warp_supply_state(stored.handle);
          if (!supply.resident || supply.waits_at_cta_barrier || supply.supplied_depth != 0) {
            continue;
          }
          std::size_t added = 0;
          const support::Status status = supply_warp_chunk(sm, stored, &added);
          if (!status.is_ok()) {
            return status;
          }
          depth += added;
          found = true;
          break;
        }
        if (!found) {
          break;
        }
      }
    }

    for (;;) {
      bool found = false;

      if (depth >= supply_parameters.rows_ahead) {
        trace::WarpHandle blocked = 0;
        if (sm.pipeline.waits_for_supply(&blocked)) {
          const trace::WarpKey key = reader->warp_key(blocked);
          std::ostringstream detail;
          detail << "the per-SM supply budget replay.supply.rows_ahead = "
                 << supply_parameters.rows_ahead
                 << " is full of rows held behind cross-warp waits, and warp "
                 << key.warp_in_cta << " of cta (" << key.cta[0] << "," << key.cta[1]
                 << "," << key.cta[2] << ") in launch " << key.launch_seq
                 << " has no independently executable path";
          return support::Status::error(
              support::diagnostic_id::kTraceSupplyExhausted, detail.str());
        }
        break;
      }

      for (std::size_t searched = 0; searched < sm.supply_warps.size(); ++searched) {
        if (sm.supply_next >= sm.supply_warps.size()) {
          sm.supply_next = 0;
        }
        StoredWarp& stored = warps[sm.supply_warps[sm.supply_next++]];
        if (stored.ended) {
          continue;
        }
        const SmPipeline::WarpSupplyState supply =
            sm.pipeline.warp_supply_state(stored.handle);
        if (!supply.resident || supply.waits_at_cta_barrier) {
          continue;
        }
        found = true;
        std::size_t added = 0;
        const support::Status status = supply_warp_chunk(sm, stored, &added);
        if (!status.is_ok()) {
          return status;
        }
        depth += added;
        break;
      }
      if (!found) {
        break;
      }
    }
    return support::Status::ok();
  }

  support::Status reap_ctas(engine::Cycle now) {
    std::vector<trace::WarpHandle> drained;
    for (std::size_t i = 0; i < serviced_sms.size(); ++i) {
      sms[serviced_sms[i]]->pipeline.take_drained_warps(&drained);
    }
    for (std::size_t d = 0; d < drained.size(); ++d) {
      StoredWarp& stored = warps[drained[d]];
      if (stored.launch_index >= launches.size() ||
          stored.cta_index >= launches[stored.launch_index].ctas.size()) {
        return support::Status::error(support::diagnostic_id::kIntegrity,
                                      "drained warp has no owning CTA");
      }
      StoredLaunch& launch = launches[stored.launch_index];
      StoredCta& cta = launch.ctas[stored.cta_index];
      if (!cta.admitted || cta.completed || cta.remaining_warps == 0) {
        return support::Status::error(support::diagnostic_id::kIntegrity,
                                      "drained warp reached an inactive CTA");
      }
      cta.remaining_warps -= 1;
      if (cta.remaining_warps != 0) {
        continue;
      }
      GpuLaunchStats& launch_stats = stats.launches[launch.stats_index];
      sms[cta.allocation.slot.sm_id]->pipeline.unregister_cta(
          cta.allocation.slot.slot_index);
      SmState& sm = *sms[cta.allocation.slot.sm_id];
      const std::size_t launch_index = stored.launch_index;
      const std::size_t cta_index = stored.cta_index;
      sm.supply_warps.erase(
          std::remove_if(sm.supply_warps.begin(), sm.supply_warps.end(),
                         [this, launch_index, cta_index](trace::WarpHandle handle) {
                           return warps[handle].launch_index == launch_index &&
                                  warps[handle].cta_index == cta_index;
                         }),
          sm.supply_warps.end());
      if (sm.supply_next >= sm.supply_warps.size()) {
        sm.supply_next = 0;
      }
      const support::Status released = task.release(cta.allocation);
      if (!released.is_ok()) {
        return released;
      }
      // Dispatch ran before retirement this cycle. A refusal it observed is no
      // longer stable once this slot is released, so retry exactly next cycle.
      dispatch_waiting = false;
      cta.completed = true;
      launch.active_ctas -= 1;
      launch_stats.ctas_completed += 1;
      if (sm.pipeline.resident_warps() == 0) {
        deactivate_sm(cta.allocation.slot.sm_id);
      }
    }
    if (current_launch >= launches.size()) {
      return support::Status::ok();
    }
    StoredLaunch& launch = launches[current_launch];
    GpuLaunchStats& launch_stats = stats.launches[launch.stats_index];
    if (launch_stats.ctas_completed == launch_stats.ctas && launch.active_ctas == 0) {
      // Topology validation rejects zero-sized launches, so dispatch has opened
      // a matching placement envelope before a launch can reach this state.
      const support::Status ended = task.end_launch(launch.begin.launch_seq);
      if (!ended.is_ok()) {
        return ended;
      }
      launch_stats.completed_at = now;
      current_launch += 1;
      if (current_launch < launches.size()) {
        stats.launches[launches[current_launch].stats_index].ready_at = now;
      }
    }
    return support::Status::ok();
  }

  support::Status dispatch_one(engine::Cycle now) {
    settle_dispatch_wait(now);
    if (current_launch >= launches.size()) {
      return support::Status::ok();
    }
    StoredLaunch& launch = launches[current_launch];
    if (launch.next_cta >= launch.ctas.size()) {
      return support::Status::ok();
    }
    StoredCta& cta = launch.ctas[launch.next_cta];
    const CtaDescriptor request = descriptor(launch, cta);
    GpuLaunchStats& launch_stats = stats.launches[launch.stats_index];
    if (!launch.cache_configured) {
      launch_stats.activation_cycles = task.parameters().kernel_activation_cycles;
      support::Status selected =
          task.select_shared_carveout(request, &launch_stats.shared_carveout_bytes);
      if (!selected.is_ok()) {
        return selected;
      }
      if (two_level_state) {
        selected = two_level_state->configure_l1_carveout(
            launch_stats.shared_carveout_bytes, &launch_stats.l1_capacity_bytes);
        if (!selected.is_ok()) {
          return selected;
        }
      }
      for (std::size_t m = 0; m < launch.copies_before.size(); ++m) {
        const StoredMemcpy& copy = launch.copies_before[m];
        if (copy.allocation_id >= reader->statics().allocation_count) {
          return support::Status::error(support::diagnostic_id::kIntegrity,
                                        "memcpy names an absent allocation");
        }
        trace::TraceEvent::Memcpy semantic_copy;
        semantic_copy.allocation_id = copy.allocation_id;
        semantic_copy.offset = copy.offset;
        semantic_copy.length = copy.length;
        const support::Status valid_copy = trace::validate_memcpy_semantics(
            reader->statics(), semantic_copy, "memcpy before launch " +
                std::to_string(launch.begin.launch_seq));
        if (!valid_copy.is_ok()) {
          return valid_copy;
        }
        if (two_level_state) {
          two_level_state->observe_memcpy(now, copy.to_device, copy.allocation_id,
                                          copy.offset, copy.length);
        }
        if (copy.to_device) {
          launch_stats.memcpy_htod_bytes_before += copy.length;
        } else {
          launch_stats.memcpy_dtoh_bytes_before += copy.length;
        }
      }
      selected = task.begin_launch(request, launch.ctas.size());
      if (!selected.is_ok()) {
        return selected;
      }
      launch_stats.placement_initial_wave_ctas =
          task.current_initial_wave_ctas();
      launch_stats.placement_empty_sm_capacity =
          task.current_empty_sm_capacity();
      launch_stats.placement_raster_bundle = task.current_raster_bundle();
      launch.cache_configured = true;
    }
    if (now < launch_stats.ready_at + launch_stats.activation_cycles) {
      return support::Status::ok();
    }
    CtaAllocation allocation;
    if (!task.admit(request, &allocation)) {
      if (!task.last_status().is_ok()) {
        return task.last_status();
      }
      stats.dispatch_cycles_blocked += 1;
      dispatch_waiting = true;
      dispatch_wait_from = now + 1;
      return support::Status::ok();
    }
    cta.allocation = allocation;
    cta.admitted = true;
    const support::Status supplied = supply_cta(cta);
    if (!supplied.is_ok()) {
      return supplied;
    }
    launch.next_cta += 1;
    launch.active_ctas += 1;
    if (launch_stats.ctas_admitted == 0) {
      launch_stats.first_dispatch = now;
    }
    launch_stats.ctas_admitted += 1;
    if (allocation.placement_phase ==
        CtaAllocation::PlacementPhase::InitialWave) {
      launch_stats.placement_initial_wave_admitted += 1;
      stats.placement_initial_wave_admissions += 1;
    } else if (allocation.placement_phase ==
               CtaAllocation::PlacementPhase::Feedback) {
      launch_stats.placement_feedback_admitted += 1;
      stats.placement_feedback_admissions += 1;
    }
    return support::Status::ok();
  }

  bool any_sm_resident() const {
    return !active_sms.empty();
  }

  bool any_sm_runnable() const {
    return !runnable_sms.empty();
  }

  void mark_sm_runnable(std::uint32_t sm_id) {
    SmState& sm = *sms[sm_id];
    sm.runnable = true;
    runnable_sms.set(sm_id);
  }

  engine::Engine* engine;
  GpuReplayDriver* owner;
  trace::TraceReader* reader;
  const support::ConfigTree* config;
  GpuTaskEngine task;
  RuntimeDependencyGraph dependencies;
  std::shared_ptr<TwoLevelMemoryState> two_level_state;
  std::unique_ptr<TranslationState> translation_state;
  std::unique_ptr<SpinloopReleaseMap> release_map;
  std::vector<std::unique_ptr<SmState> > sms;
  SmMask active_sms;
  SmMask runnable_sms;
  // Only a serviced SM can have produced a drained warp in this owner event.
  std::vector<std::uint32_t> serviced_sms;
  std::priority_queue<LocalWake, std::vector<LocalWake>, LaterLocalWake>
      local_wakes;
  std::vector<CursorSlot> cursor_slots;
  std::vector<std::uint32_t> free_cursor_slots;
  std::vector<StoredWarp> warps;
  std::vector<StoredLaunch> launches;
  std::size_t current_launch;
  ReplaySupplyParameters supply_parameters;
  std::vector<trace::TraceEvent> supply_events;
  std::vector<trace::LaneAddress> supply_addrs;
  std::vector<trace::LaneOperand> supply_operands;
  trace::EventBatch supply_batch;
  GpuReplayStats stats;
  support::Status fault;
  engine::Cycle cycles;
  engine::Cycle wake_at;
  std::uint64_t wake_generation;
  bool wake_scheduled;
  bool tick_seen;
  engine::Cycle last_tick;
  bool dispatch_waiting;
  engine::Cycle dispatch_wait_from;
  GpuReplayDriver::LifecycleState state;
};

GpuReplayDriver::GpuReplayDriver(engine::Engine& engine) : impl_(new Impl(engine, this)) {}

GpuReplayDriver::~GpuReplayDriver() {}

support::Status GpuReplayDriver::configure(const support::ConfigTree& config,
                                           trace::TraceReader& reader,
                                           std::uint32_t modeled_sm_count) {
  if (impl_->state != LifecycleState::Constructed) {
    return lifecycle_error("configure", impl_->state);
  }
  // No engine event can exist before configure succeeds, so a failed
  // configuration can be retried without carrying topology or statistics from
  // the failed attempt.
  impl_->clear_run_state();
  Impl::ConfigureGuard configuration_guard(impl_.get());
  impl_->config = &config;
  impl_->reader = &reader;
  ReplayTargetIdentity target = {};
  support::Status status =
      resolve_replay_target(config, reader.statics(), false, &target);
  if (!status.is_ok()) {
    return status;
  }
  status = impl_->task.configure(config, modeled_sm_count);
  if (!status.is_ok()) {
    return status;
  }
  status = impl_->load_trace(reader);
  if (!status.is_ok()) {
    return status;
  }

  impl_->sms.clear();
  impl_->active_sms.reset(impl_->task.modeled_sm_count());
  impl_->runnable_sms.reset(impl_->task.modeled_sm_count());
  impl_->serviced_sms.clear();
  impl_->serviced_sms.reserve(impl_->task.modeled_sm_count());
  std::string memory_kind;
  status = config.get_str("memory.kind", &memory_kind);
  if (!status.is_ok()) {
    return status;
  }
  std::shared_ptr<TwoLevelMemoryState> two_level;
  MemoryParams memory_params;
  LatencyTable latency_table;
  status = load_memory_params(config, &memory_params);
  if (!status.is_ok()) {
    return status;
  }
  impl_->release_map.reset(new SpinloopReleaseMap(memory_params.release_map_max_entries));
  TranslationParams translation_params;
  status = load_translation_params(config, &translation_params);
  if (!status.is_ok()) {
    return status;
  }
  impl_->translation_state.reset(new TranslationState(
      translation_params, impl_->task.modeled_sm_count()));
  status = impl_->translation_state->configure_allocations(reader.statics());
  if (!status.is_ok()) {
    return status;
  }
  if (memory_kind == "two_level") {
    status = TwoLevelMemoryState::create(
        *impl_->engine, config, &two_level,
        impl_->task.modeled_sm_count());
    if (!status.is_ok()) {
      return status;
    }
    impl_->two_level_state = two_level;
    status = two_level->configure_allocations(reader.statics());
    if (!status.is_ok()) {
      return status;
    }
    status = latency_table.load(config);
    if (!status.is_ok()) {
      return status;
    }
  }
  for (std::uint32_t sm_id = 0; sm_id < impl_->task.modeled_sm_count(); ++sm_id) {
    std::unique_ptr<Impl::SmState> sm(new Impl::SmState());
    if (memory_kind == "two_level") {
      std::unique_ptr<MemoryModel> view(new TwoLevelMemory(two_level, sm_id));
      sm->environment.reset(new SingleClientEnvironment(
          *impl_->engine, memory_params, latency_table, std::move(view)));
    } else {
      SmEnvironmentRegistry registry(*impl_->engine);
      status = registry.create(config, &sm->environment);
      if (!status.is_ok()) {
        return status;
      }
    }
    sm->single = dynamic_cast<SingleClientEnvironment*>(sm->environment.get());
    if (sm->single == nullptr) {
      return support::Status::error(
          support::diagnostic_id::kFidelityUnavailable,
          "full-GPU driver requires a per-SM front end backed by fixed_latency or two_level");
    }
    sm->single->bind_release_map(impl_->release_map.get());
    sm->single->bind_translation_state(impl_->translation_state.get());
    sm->pipeline.enable_cta_barriers();
    status = sm->pipeline.configure(config, *sm->environment, sm_id,
                                    target.sm_version);
    if (!status.is_ok()) {
      return status;
    }
    sm->pipeline.set_static_tables(&reader.statics());
    sm->pipeline.bind_constant_caches(&sm->single->constant_caches());
    sm->completion.pipeline = &sm->pipeline;
    sm->completion.owner = impl_.get();
    sm->completion.sm_id = sm_id;
    if (!sm->environment->fault().is_ok()) {
      return sm->environment->fault();
    }
    sm->environment->attach(sm_id, &sm->completion);
    sm->environment->bind_fault_sink(&sm->completion);
    impl_->sms.push_back(std::move(sm));
  }
  impl_->state = LifecycleState::Configured;
  configuration_guard.commit();
  return support::Status::ok();
}

support::Status GpuReplayDriver::start() {
  if (impl_->state != LifecycleState::Configured) {
    return lifecycle_error("start", impl_->state);
  }
  impl_->state = LifecycleState::Running;
  impl_->request_wake(impl_->engine->now());
  return support::Status::ok();
}

void GpuReplayDriver::finalize_statistics() {
  for (std::size_t i = 0; i < impl_->sms.size(); ++i) {
    impl_->sms[i]->pipeline.finalize_statistics();
  }
}

const char* GpuReplayDriver::name() const { return "gpu_replay_driver"; }

void GpuReplayDriver::on_event(engine::Engine& engine, engine::Cycle now,
                               const engine::EventTag& tag) {
  if (impl_->state != LifecycleState::Running ||
      !impl_->consume_wake(now, tag)) {
    return;
  }

  impl_->release_local_wakes(now);

  support::Status status = impl_->dispatch_one(now);
  if (!status.is_ok()) {
    impl_->fail(status);
    return;
  }

  impl_->serviced_sms.clear();
  if (!impl_->runnable_sms.empty()) {
    const std::size_t start = static_cast<std::size_t>(now % impl_->sms.size());
    for (std::size_t sm_id = impl_->runnable_sms.next_set(start);
         sm_id < impl_->sms.size();
         sm_id = impl_->runnable_sms.next_set(sm_id + 1)) {
      status = impl_->service_sm(static_cast<std::uint32_t>(sm_id), now);
      if (!status.is_ok()) {
        impl_->fail(status);
        return;
      }
      if (!impl_->sms[sm_id]->runnable) {
        impl_->runnable_sms.clear(sm_id);
      }
    }
    for (std::size_t sm_id = impl_->runnable_sms.next_set(0);
         sm_id < start;
         sm_id = impl_->runnable_sms.next_set(sm_id + 1)) {
      status = impl_->service_sm(static_cast<std::uint32_t>(sm_id), now);
      if (!status.is_ok()) {
        impl_->fail(status);
        return;
      }
      if (!impl_->sms[sm_id]->runnable) {
        impl_->runnable_sms.clear(sm_id);
      }
    }
  }
  status = impl_->reap_ctas(now + 1);
  if (!status.is_ok()) {
    impl_->fail(status);
    return;
  }
  impl_->cycles = now + 1;

  if (impl_->current_launch >= impl_->launches.size() && !impl_->any_sm_resident()) {
    impl_->finish();
    return;
  }
  static_cast<void>(engine);
  impl_->schedule_next(now);
}

const support::Status& GpuReplayDriver::fault() const {
  if (!impl_->fault.is_ok()) {
    return impl_->fault;
  }
  for (std::size_t i = 0; i < impl_->sms.size(); ++i) {
    if (!impl_->sms[i]->environment->fault().is_ok()) {
      return impl_->sms[i]->environment->fault();
    }
  }
  static const support::Status kNoFault = support::Status::ok();
  return kNoFault;
}

GpuReplayDriver::LifecycleState GpuReplayDriver::state() const {
  return impl_->state;
}

support::Status GpuReplayDriver::stall_status() const {
  if (!fault().is_ok()) return fault();
  if (finished()) return support::Status::ok();
  for (std::size_t i = 0; i < impl_->sms.size(); ++i) {
    const std::string pending = impl_->sms[i]->pipeline.pending_barrier_detail();
    if (!pending.empty()) {
      return support::Status::error(
          support::diagnostic_id::kFidelityUnavailable,
          "full-GPU replay has no scheduled transition; SM " +
              std::to_string(i) + " " + pending);
    }
  }
  for (std::size_t i = 0; i < impl_->sms.size(); ++i) {
    const Impl::SmState& sm = *impl_->sms[i];
    const std::size_t residents = sm.pipeline.resident_warps();
    if (residents == 0) continue;

    std::size_t ended = 0;
    for (trace::WarpHandle handle : sm.supply_warps) {
      if (impl_->warps[handle].ended) ++ended;
    }
    std::uint32_t active = 0;
    std::uint32_t buffer_empty = 0;
    std::uint32_t cta_barrier = 0;
    std::uint32_t stall_counter = 0;
    std::uint32_t yield_rule = 0;
    std::uint32_t wait_mask = 0;
    std::uint32_t async_copy = 0;
    std::uint32_t pipe_busy = 0;
    std::uint32_t memory_queue_full = 0;
    std::uint32_t tensor_pipe_busy = 0;
    for (std::size_t sub_core = 0; sub_core < kSubCoreCount; ++sub_core) {
      const SubCore::QuiescentProfile& profile =
          sm.quiescent_profile.sub_core[sub_core];
      active += profile.active;
      buffer_empty += profile.buffer_empty;
      cta_barrier += profile.cta_barrier;
      stall_counter += profile.stall_counter;
      yield_rule += profile.yield_rule;
      wait_mask += profile.wait_mask;
      async_copy += profile.async_copy;
      pipe_busy += profile.pipe_busy;
      memory_queue_full += profile.memory_queue_full;
      tensor_pipe_busy += profile.tensor_pipe_busy;
    }
    std::ostringstream detail;
    detail << "full-GPU replay has no scheduled transition; SM " << i
           << " has " << residents << " resident warps, " << ended << " of "
           << sm.supply_warps.size() << " supplied warps at end of stream, "
           << sm.pipeline.supplied_depth() << " supplied rows, and current issue"
           << " classes active=" << active << " buffer_empty=" << buffer_empty
           << " cta_barrier=" << cta_barrier
           << " stall_counter=" << stall_counter << " yield_rule=" << yield_rule
           << " wait_mask=" << wait_mask << " async_copy=" << async_copy
           << " pipe_busy=" << pipe_busy
           << " memory_queue_full=" << memory_queue_full
           << " tensor_pipe_busy=" << tensor_pipe_busy;
    return support::Status::error(
        support::diagnostic_id::kFidelityUnavailable, detail.str());
  }
  return support::Status::error(
      support::diagnostic_id::kFidelityUnavailable,
      "full-GPU replay has no scheduled transition before every launch completed");
}

const GpuReplayStats& GpuReplayDriver::stats() const { return impl_->stats; }

engine::Cycle GpuReplayDriver::cycles() const { return impl_->cycles; }

bool GpuReplayDriver::finished() const {
  return impl_->state == LifecycleState::Finished ||
         impl_->state == LifecycleState::Faulted;
}

std::uint32_t GpuReplayDriver::modeled_sm_count() const {
  return impl_->task.modeled_sm_count();
}

const char* GpuReplayDriver::placement_kind() const {
  return impl_->task.placement_kind();
}

std::uint32_t GpuReplayDriver::placement_raster_bundle_max() const {
  return impl_->task.parameters().cta_raster_bundle_max;
}

const char* GpuReplayDriver::translation_kind() const {
  return impl_->translation_state ? impl_->translation_state->kind_name()
                                  : "unconfigured";
}

std::uint64_t GpuReplayDriver::sm_stat_total(SmStats::Id id) const {
  std::uint64_t total = 0;
  for (std::size_t s = 0; s < impl_->sms.size(); ++s) {
    total += impl_->sms[s]->pipeline.stats().value(id);
  }
  return total;
}

std::uint64_t GpuReplayDriver::issue_row_cache_hits() const {
  std::uint64_t total = 0;
  for (const std::unique_ptr<Impl::SmState>& sm : impl_->sms) {
    total += sm->pipeline.issue_row_cache_hits();
  }
  return total;
}

std::uint64_t GpuReplayDriver::issue_row_cache_misses() const {
  std::uint64_t total = 0;
  for (const std::unique_ptr<Impl::SmState>& sm : impl_->sms) {
    total += sm->pipeline.issue_row_cache_misses();
  }
  return total;
}

std::uint64_t GpuReplayDriver::issue_cycles() const {
  std::uint64_t total = 0;
  for (const std::unique_ptr<Impl::SmState>& sm : impl_->sms) {
    total += sm->pipeline.issue_cycles();
  }
  return total;
}

std::uint64_t GpuReplayDriver::issue_slot_reclassifications() const {
  std::uint64_t total = 0;
  for (const std::unique_ptr<Impl::SmState>& sm : impl_->sms) {
    total += sm->pipeline.issue_slot_reclassifications();
  }
  return total;
}

std::uint64_t GpuReplayDriver::issue_candidate_materializations() const {
  std::uint64_t total = 0;
  for (const std::unique_ptr<Impl::SmState>& sm : impl_->sms) {
    total += sm->pipeline.issue_candidate_materializations();
  }
  return total;
}

std::uint64_t GpuReplayDriver::fetch_candidate_materializations() const {
  std::uint64_t total = 0;
  for (const std::unique_ptr<Impl::SmState>& sm : impl_->sms) {
    total += sm->pipeline.fetch_candidate_materializations();
  }
  return total;
}

std::uint64_t GpuReplayDriver::decode_candidate_materializations() const {
  std::uint64_t total = 0;
  for (const std::unique_ptr<Impl::SmState>& sm : impl_->sms) {
    total += sm->pipeline.decode_candidate_materializations();
  }
  return total;
}

std::uint64_t GpuReplayDriver::resident_warp_visits() const {
  std::uint64_t total = 0;
  for (const std::unique_ptr<Impl::SmState>& sm : impl_->sms) {
    total += sm->pipeline.resident_warp_visits();
  }
  return total;
}

std::uint64_t GpuReplayDriver::inflight_records_visited() const {
  std::uint64_t total = 0;
  for (const std::unique_ptr<Impl::SmState>& sm : impl_->sms) {
    total += sm->pipeline.inflight_records_visited();
  }
  return total;
}

std::uint64_t GpuReplayDriver::completion_records_visited() const {
  std::uint64_t total = 0;
  for (const std::unique_ptr<Impl::SmState>& sm : impl_->sms) {
    total += sm->pipeline.completion_records_visited();
  }
  return total;
}

std::uint64_t GpuReplayDriver::inflight_max_size() const {
  std::uint64_t total = 0;
  for (const std::unique_ptr<Impl::SmState>& sm : impl_->sms) {
    total += sm->pipeline.inflight_max_size();
  }
  return total;
}

std::uint64_t GpuReplayDriver::completion_max_size() const {
  std::uint64_t total = 0;
  for (const std::unique_ptr<Impl::SmState>& sm : impl_->sms) {
    total += sm->pipeline.completion_max_size();
  }
  return total;
}

void GpuReplayDriver::emit_memory_statistics(engine::StatisticsSink& sink) const {
  for (std::size_t sm_id = 0; sm_id < impl_->sms.size(); ++sm_id) {
    const SingleClientEnvironment* environment = impl_->sms[sm_id]->single;
    if (environment->stats().accesses.value() == 0) {
      continue;
    }
    const std::string component = "memory.sm_" + std::to_string(sm_id);
    environment->stats().emit(component.c_str(), sink);
  }
  if (impl_->two_level_state) {
    impl_->two_level_state->emit(sink);
  }
  if (impl_->translation_state) {
    impl_->translation_state->emit(sink);
  }
}

}  // namespace model
}  // namespace nvarchsim
