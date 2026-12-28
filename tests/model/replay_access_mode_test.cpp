// The two access modes of spec-01 s.3.8 replaying one run, the statistic the
// sequential one's budget is reported under, and the one container shape the
// indexed one refuses.
//
// The refusal is here for the same reason the equality is: it is a statement
// about a container this project writes, and stating it needs the v2 writer, the
// v2 reader's index and the model over both. The last case below builds the
// container it is about; every other case shares the one RunContainers builds.
//
// plan-l3-smcore AC-9 states the comparison this subject is: one SmCore
// configuration, fed by a reader answering supports_warp_access true and by one
// answering false, over containers of the same run, produces identical cycle
// counts and identical model statistics. It needs both encodings, which is why
// it is here and not among the scripted rows of replay_driver_test.cpp: a
// scripted reader can answer either way, but a scripted reader answering true
// would be this subject's own idea of what an index carries, and the property
// under test is that the model's two paths agree over the containers this
// project actually writes.
//
// Three containers and not two. The third is the same run as v2 with the block
// index stage null, which spec-01 section 7 requires to be selectable and which
// plan-l1-v2-stages AC-1 commits to; a reader answers supports_warp_access false
// over it, so the model reads it sequentially. It is the only leg in which one
// container is read through the path the other container's encoding does not
// use, and it is what decides that a v2 container's stored order -- which puts
// every launch record ahead of every block -- reaches the model as the schema
// order of spec-01 s.3.6 rather than as stored. Read as stored, LaunchEnd
// arrives before the first row of the launch it ends and the whole run replays
// as rows_before_launch, which no other check in this project can see: the s.7.5
// procedure buckets launches separately from per-warp events and compares
// neither against the other's position.
//
// That the containers hold one run is certified by the conformance procedure of
// spec-01 s.7.5 and not by comparing bytes, which is what it is for: the
// encodings differ in the interleaving of different warps' events and in the
// numbering of warp handles, and those are exactly the two differences the model
// is required not to see.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "conformance.h"
#include "engine/engine_seam.h"
#include "model/model_seam.h"
#include "model/replay_driver.h"
#include "model/sm_stats.h"
#include "region_reader.h"
#include "sample_program.h"
#include "sm_test_support.h"
#include "support/config_tree.h"
#include "support/diagnostic.h"
#include "support/status.h"
#include "trace/static_tables.h"
#include "trace/trace_seam.h"
#include "trace/v1_reader.h"
#include "trace/v1_writer.h"
#include "trace/v2_layout.h"
#include "trace/v2_reader.h"
#include "trace/v2_writer.h"

namespace {

using nvarchsim::engine::Cycle;
using nvarchsim::model::ReplayDriver;
using nvarchsim::model::SmStats;
using nvarchsim::model_test::compose_sm_config;
using nvarchsim::model_test::sm_run_keys;
using nvarchsim::model_test::with_overrides;
using nvarchsim::test::DrainedTrace;
using nvarchsim::test::Failures;

namespace trace = nvarchsim::trace;
namespace model = nvarchsim::model;
namespace support = nvarchsim::support;
namespace engine = nvarchsim::engine;
namespace tools = nvarchsim::tools;

constexpr Cycle kMemoryLatency = 30;
constexpr std::uint32_t kLaunchSeq = 1;
constexpr std::size_t kWarpCount = 4;
constexpr std::size_t kRowsPerWarp = 5;

std::string g_sm_config;
std::string g_replay_config;
std::string g_tensor_config;
std::string g_reader_config;
std::string g_writer_config;
std::string g_scratch;

using Overrides = std::vector<std::pair<std::string, std::string> >;

Overrides key(const char* name, const char* value) {
  Overrides out;
  out.push_back(std::make_pair(std::string(name), std::string(value)));
  return out;
}

support::ConfigTree load_one(const std::string& path, support::Status* status) {
  std::vector<std::string> paths;
  paths.push_back(path);
  support::ConfigTree tree;
  *status = support::load_config(paths, &tree);
  return tree;
}

// The memory hierarchy of replay_driver_test.cpp, reduced to what this subject
// needs: a fixed completion latency answered on the engine, and one CTA slot.
// It is a fixture and not the shipped environment because what is compared here
// is two supply paths, and a comparison that also varied the memory hierarchy
// could not say which of the two produced a difference.
class ScheduledEnvironment : public model::SmEnvironment, public engine::Component {
 public:
  ScheduledEnvironment(engine::Engine& engine, Cycle latency)
      : engine_(&engine), latency_(latency), sink_(nullptr), sm_id_(0), live_(), slots_(1) {}

  void attach(std::uint32_t sm_id, model::MemoryCompletionSink* sink) override {
    sm_id_ = sm_id;
    sink_ = sink;
  }

  model::MemoryAdmission admission(std::uint32_t) const override {
    return model::MemoryAdmission{true, model::MemoryAdmissionBlock::None,
                                  true, engine_->now()};
  }
  void account_admission_wait(model::MemoryAdmissionBlock,
                              engine::Cycle) override {}

  support::Status submit(const model::MemoryAccess& access) override {
    Live entry;
    entry.token = access.token;
    entry.due = engine_->now() + latency_;
    live_.push_back(entry);
    engine::EventTag tag;
    tag.kind = 1;
    tag.payload = 0;
    engine_->schedule(entry.due, this, tag);
    return support::Status::ok();
  }

  void invalidate_l1(Cycle, std::uint32_t) override {}

  bool acquire_cta_slot(const model::CtaDescriptor&, model::CtaSlot* out) override {
    if (slots_ == 0) {
      return false;
    }
    slots_ -= 1;
    out->sm_id = sm_id_;
    out->slot_index = 0;
    return true;
  }

  void release_cta_slot(const model::CtaSlot&) override { slots_ = 1; }

  void publish_release(Cycle, std::uint32_t, std::uint64_t, std::uint64_t) override {}

  bool observe_release(Cycle, std::uint32_t, std::uint64_t, std::uint64_t*) const override {
    return false;
  }

  const char* name() const override { return "scheduled_environment"; }

  void on_event(engine::Engine&, Cycle now, const engine::EventTag&) override {
    std::size_t keep = 0;
    for (std::size_t i = 0; i < live_.size(); ++i) {
      if (live_[i].due > now) {
        live_[keep] = live_[i];
        keep += 1;
        continue;
      }
      model::MemoryCompletion completion;
      completion.token = live_[i].token;
      completion.lines = 1;
      completion.issued = live_[i].due > latency_ ? live_[i].due - latency_ : 0;
      sink_->on_memory_complete(now, completion);
    }
    live_.resize(keep);
  }

 private:
  struct Live {
    model::RequestToken token;
    Cycle due;
  };

  engine::Engine* engine_;
  Cycle latency_;
  model::MemoryCompletionSink* sink_;
  std::uint32_t sm_id_;
  std::vector<Live> live_;
  std::uint32_t slots_;
};

// One launch of one CTA, four warps, each running the same five rows: two
// shared loads with their lane addresses, the adds that wait on them, and an
// exit.
//
// Two properties of the shape are load-bearing rather than incidental. The four
// warps carry warp_in_cta 0 to 3, so spec-04 section 2 puts each in its own
// sub-core at its own first free slot and the placement does not depend on the
// order the warps become resident -- the one thing the two access modes
// genuinely present differently, since the sequential path sees the container's
// interleaving and the indexed path sees a warp's whole run at once. And the
// rows carry lane addresses, so the batch's address side array of spec-01
// s.3.7 is re-indexed on both paths rather than only on the one this project
// had first.
//
// The static tables are the trace layer's sample program. The events are not:
// the sample's dynamic side is two launches over two CTAs, and a second CTA is
// counted and dropped by ReplayDelivery, which would make the comparison run
// over rows neither SM executed.
class RunContainers {
 public:
  RunContainers() : statics_(), warp_keys_(), events_(), v1_(), v2_(), v2_null_() {}

  support::Status build() {
    support::Status status = nvarchsim::test::build_sample_statics(0, &statics_);
    if (!status.is_ok()) {
      return status;
    }
    const trace::StaticTables& tables = statics_.tables();
    const std::uint32_t load = nvarchsim::test::sample_static_id(tables, "reduce_sum", 0x00);
    const std::uint32_t add = nvarchsim::test::sample_static_id(tables, "reduce_sum", 0x10);
    const std::uint32_t exit = nvarchsim::test::sample_static_id(tables, "reduce_sum", 0x30);
    // Read from the row rather than assumed: canonical order decides it.
    const std::uint32_t function_id = tables.instructions[load].function_id;

    for (std::size_t warp = 0; warp < kWarpCount; ++warp) {
      trace::WarpKey warp_key;
      warp_key.launch_seq = kLaunchSeq;
      warp_key.cta[0] = 0;
      warp_key.cta[1] = 0;
      warp_key.cta[2] = 0;
      warp_key.warp_in_cta = static_cast<std::uint16_t>(warp);
      warp_keys_.push_back(warp_key);
    }

    push_memcpy(trace::EventKind::MemcpyHtoD, 0, 4096);
    push_launch_begin(function_id, 128);
    // Round-robin, so the two encodings really do store these events in
    // different orders: v1 keeps the stream and v2 groups each warp's run.
    std::vector<std::uint32_t> ordinals(kWarpCount, 0);
    for (std::size_t step = 0; step < kRowsPerWarp; ++step) {
      const std::uint32_t static_id = (step == 0 || step == 2) ? load
                                      : (step == 1 || step == 3) ? add
                                                                 : exit;
      for (std::size_t warp = 0; warp < kWarpCount; ++warp) {
        std::vector<trace::LaneAddress> addrs;
        if (static_id == load) {
          for (std::uint8_t lane = 0; lane < 4; ++lane) {
            trace::LaneAddress address;
            address.lane = lane;
            address.allocation_id = 1;  // the shared allocation of the sample
            address.offset = static_cast<std::uint64_t>(warp) * 64 + lane * 4;
            addrs.push_back(address);
          }
        }
        push_instruction(static_cast<trace::WarpHandle>(warp), static_id, ordinals[warp], addrs);
        ordinals[warp] += 1;
      }
    }
    push_launch_end();
    push_memcpy(trace::EventKind::MemcpyDtoH, 0, 4096);

    trace::V1WriteRequest v1_request;
    v1_request.statics = &statics_;
    v1_request.producer_id = 0x6E76736D63757231ull;  // "nvsmcur1"
    v1_request.producer_version = 1;
    v1_request.warp_keys = warp_keys_;
    v1_request.events = events_;
    status = trace::write_v1_container(v1_request, &v1_);
    if (!status.is_ok()) {
      return status;
    }

    support::Status loaded;
    const support::ConfigTree writer_config = load_one(g_writer_config, &loaded);
    if (!loaded.is_ok()) {
      return loaded;
    }
    trace::V2WriteRequest v2_request;
    v2_request.statics = &statics_;
    v2_request.producer_id = 0x6E76736D63757232ull;  // "nvsmcur2"
    v2_request.producer_version = 2;
    v2_request.warp_keys = warp_keys_;
    v2_request.events = events_;
    status = trace::load_v2_write_options(writer_config, &v2_request.stages,
                                          &v2_request.warps_per_block);
    if (!status.is_ok()) {
      return status;
    }
    // Two warps per block, so the four runs are tiled across more than one
    // block and a cursor has to name the block it is in. The shipped bound is
    // above the warp count and would put the whole run in one block.
    v2_request.warps_per_block = 2;
    status = trace::write_v2_container(v2_request, &v2_);
    if (!status.is_ok()) {
      return status;
    }

    // The same request with the index stage null. Only that selection differs,
    // so the third container's dynamic section holds the same records in the
    // same block order as v2_ and differs from it only in carrying no index and
    // no block headers -- which is exactly the difference that decides which
    // access mode a reader offers over it.
    v2_request.stages.block_index = trace::v2::kStageNull;
    return trace::write_v2_container(v2_request, &v2_null_);
  }

  const std::vector<std::uint8_t>& v1() const { return v1_; }
  const std::vector<std::uint8_t>& v2() const { return v2_; }
  const std::vector<std::uint8_t>& v2_null() const { return v2_null_; }

 private:
  void push_memcpy(trace::EventKind kind, std::uint32_t allocation_id, std::uint64_t length) {
    trace::V1Event held;
    held.event.kind = kind;
    held.event.memcpy.allocation_id = allocation_id;
    held.event.memcpy.offset = 0;
    held.event.memcpy.length = length;
    events_.push_back(held);
  }

  void push_launch_begin(std::uint32_t function_id, std::uint32_t threads) {
    trace::V1Event held;
    held.event.kind = trace::EventKind::LaunchBegin;
    held.event.launch_begin.function_id = function_id;
    held.event.launch_begin.launch_seq = kLaunchSeq;
    held.event.launch_begin.grid[0] = 1;
    held.event.launch_begin.grid[1] = 1;
    held.event.launch_begin.grid[2] = 1;
    held.event.launch_begin.block[0] = threads;
    held.event.launch_begin.block[1] = 1;
    held.event.launch_begin.block[2] = 1;
    held.event.launch_begin.shared_bytes = 1024;
    held.event.launch_begin.stream = 0;
    events_.push_back(held);
  }

  void push_launch_end() {
    trace::V1Event held;
    held.event.kind = trace::EventKind::LaunchEnd;
    held.event.launch_end.launch_seq = kLaunchSeq;
    events_.push_back(held);
  }

  void push_instruction(trace::WarpHandle warp, std::uint32_t static_id, std::uint32_t ordinal,
                        const std::vector<trace::LaneAddress>& addrs) {
    trace::V1Event held;
    held.event.kind = trace::EventKind::Instruction;
    held.event.instruction.warp = warp;
    held.event.instruction.static_id = static_id;
    held.event.instruction.warp_ordinal = ordinal;
    held.event.instruction.active_mask = 0xFFFFFFFFu;
    held.event.instruction.predicate_mask = 0xFFFFFFFFu;
    held.event.instruction.addr_first = 0;
    held.event.instruction.addr_count = static_cast<std::uint16_t>(addrs.size());
    held.addrs = addrs;
    events_.push_back(held);
  }

  trace::StaticTableStorage statics_;
  std::vector<trace::WarpKey> warp_keys_;
  std::vector<trace::V1Event> events_;
  std::vector<std::uint8_t> v1_;
  std::vector<std::uint8_t> v2_;
  std::vector<std::uint8_t> v2_null_;
};

// What one run produced, in the form the comparison reads.
struct RunResult {
  RunResult() : cycles(0), sm(SmStats::kIdCount, 0), delivery(), supply() {}

  Cycle cycles;
  std::vector<std::uint64_t> sm;
  model::ReplayDeliveryStats delivery;
  model::ReplaySupplyStats supply;
};

// One run, to the end of the engine. The fault is returned rather than checked,
// because the last case below states a container the indexed path refuses and
// that refusal is its subject; run_over is the form every other caller wants,
// where a fault is a failure of the run.
bool run_driver(Failures& failures, const char* config_name, const Overrides& stated,
                trace::TraceReader& reader, RunResult* out, support::Status* fault) {
  std::vector<std::string> bases;
  bases.push_back(g_sm_config);
  bases.push_back(g_replay_config);
  bases.push_back(g_tensor_config);
  support::ConfigTree config;
  const support::Status loaded = compose_sm_config(bases, g_scratch, config_name, stated, &config);
  NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), loaded.detail());
  if (!loaded.is_ok()) {
    return false;
  }

  engine::Engine engine;
  ScheduledEnvironment environment(engine, kMemoryLatency);
  ReplayDriver driver;
  const support::Status configured = driver.configure(config, environment, reader, 0);
  NVARCHSIM_CHECK_MSG(failures, configured.is_ok(), configured.detail());
  if (!configured.is_ok()) {
    return false;
  }
  driver.start(engine);
  engine.run();

  // Whether it ended on a fault or on the container being spent, it ended: the
  // driver stops scheduling in both cases and an engine that returned with the
  // run unfinished is a different failure from either.
  NVARCHSIM_CHECK(failures, driver.finished());

  out->cycles = driver.cycles();
  for (int id = 0; id < SmStats::kIdCount; ++id) {
    out->sm[static_cast<std::size_t>(id)] = driver.stats().value(static_cast<SmStats::Id>(id));
  }
  out->delivery = driver.delivery_stats();
  out->supply = driver.supply_stats();
  *fault = driver.fault();
  return true;
}

bool run_over(Failures& failures, const char* config_name, const Overrides& stated,
              trace::TraceReader& reader, RunResult* out) {
  support::Status fault;
  if (!run_driver(failures, config_name, stated, reader, out, &fault)) {
    return false;
  }
  NVARCHSIM_CHECK_MSG(failures, fault.is_ok(), fault.detail());
  return fault.is_ok();
}

support::Status build_many_frame_v2(std::vector<std::uint8_t>* out) {
  trace::StaticTableStorage statics;
  trace::V1WriteRequest base;
  support::Status status = nvarchsim::test::build_sample_request(0, &statics, &base);
  if (!status.is_ok()) {
    return status;
  }

  trace::V1Event begin;
  trace::V1Event end;
  std::vector<trace::V1Event> rows;
  for (std::size_t i = 0; i < base.events.size(); ++i) {
    const trace::V1Event& held = base.events[i];
    if (held.event.kind == trace::EventKind::LaunchBegin &&
        held.event.launch_begin.launch_seq == 1) {
      begin = held;
    } else if (held.event.kind == trace::EventKind::LaunchEnd &&
               held.event.launch_end.launch_seq == 1) {
      end = held;
    } else if (held.event.kind == trace::EventKind::Instruction &&
               held.event.instruction.warp == 0) {
      rows.push_back(held);
    }
  }
  begin.event.launch_begin.grid[0] = 6;

  trace::V2WriteRequest request = {};
  request.statics = &statics;
  request.producer_id = base.producer_id;
  request.producer_version = base.producer_version;
  request.events.push_back(begin);
  for (std::uint32_t cta = 0; cta < 6; ++cta) {
    for (std::uint16_t warp = 0; warp < 2; ++warp) {
      trace::WarpKey key = {};
      key.launch_seq = 1;
      key.cta[0] = cta;
      key.warp_in_cta = warp;
      const trace::WarpHandle handle =
          static_cast<trace::WarpHandle>(request.warp_keys.size());
      request.warp_keys.push_back(key);
      for (std::size_t row = 0; row < rows.size(); ++row) {
        trace::V1Event copy = rows[row];
        copy.event.instruction.warp = handle;
        request.events.push_back(copy);
      }
    }
  }
  request.events.push_back(end);
  request.stages.block_index = trace::v2::kBlockIndexSorted;
  request.warps_per_block = 1;
  return trace::write_v2_container(request, out);
}

void indexed_supply_seeks_warps_just_in_time(Failures& failures) {
  std::vector<std::uint8_t> bytes;
  const support::Status built = build_many_frame_v2(&bytes);
  NVARCHSIM_CHECK_MSG(failures, built.is_ok(), built.detail());
  if (!built.is_ok()) {
    return;
  }
  support::Status loaded;
  const support::ConfigTree reader_config = load_one(g_reader_config, &loaded);
  NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), loaded.detail());
  if (!loaded.is_ok()) {
    return;
  }
  trace::V2Reader reader(reader_config);
  const support::Status opened = reader.open_bytes(bytes, "many-frame-indexed");
  NVARCHSIM_CHECK_MSG(failures, opened.is_ok(), opened.detail());
  if (!opened.is_ok()) {
    return;
  }
  NVARCHSIM_CHECK(failures, reader.block_count() == 12);

  RunResult run;
  if (!run_over(failures, "many_frame_indexed.txt", sm_run_keys("zero_cost"),
                reader, &run)) {
    return;
  }
  const trace::TraceReaderStats reader_stats = reader.performance_stats();
  NVARCHSIM_CHECK(failures, run.supply.warps_sought == 12);
  NVARCHSIM_CHECK(failures, reader_stats.frames_decoded == 12);
  NVARCHSIM_CHECK(failures, reader_stats.peak_decoded_frames <= 9);
}

// Every member of ReplayDeliveryStats, named, so a difference reports which one.
// Listed rather than compared with memcmp: a member added to the struct and
// forgotten here is a member this comparison stops covering, and the list is
// what makes that visible in review.
std::vector<std::pair<const char*, std::uint64_t> > delivery_values(
    const model::ReplayDeliveryStats& stats) {
  std::vector<std::pair<const char*, std::uint64_t> > out;
  out.push_back(std::make_pair("launches", stats.launches));
  out.push_back(std::make_pair("warps_launched", stats.warps_launched));
  out.push_back(std::make_pair("rows_delivered", stats.rows_delivered));
  out.push_back(std::make_pair("lane_addresses_delivered", stats.lane_addresses_delivered));
  out.push_back(std::make_pair("operands_delivered", stats.operands_delivered));
  out.push_back(std::make_pair("warps_outside_resident_cta", stats.warps_outside_resident_cta));
  out.push_back(std::make_pair("rows_outside_resident_cta", stats.rows_outside_resident_cta));
  out.push_back(std::make_pair("launches_without_end", stats.launches_without_end));
  out.push_back(std::make_pair("rows_before_launch", stats.rows_before_launch));
  out.push_back(std::make_pair("rows_unknown_static_id", stats.rows_unknown_static_id));
  out.push_back(std::make_pair("operands_for_absent_warp", stats.operands_for_absent_warp));
  out.push_back(std::make_pair("memcpy_events", stats.memcpy_events));
  out.push_back(std::make_pair("events_without_side_arrays", stats.events_without_side_arrays));
  return out;
}

std::string number(std::uint64_t value) { return std::to_string(value); }

// The cycle count, every SM counter and every delivery counter. The supply
// statistics are not here: they are the declared exception of plan-master AC-5
// and differ by construction, and each caller checks them for the difference it
// expects rather than for a match.
void compare(Failures& failures, const char* label, const RunResult& reference,
             const RunResult& other) {
  NVARCHSIM_CHECK_MSG(failures, reference.cycles == other.cycles,
                      std::string(label) + ": " + number(reference.cycles) + " cycles against " +
                          number(other.cycles));
  for (std::size_t id = 0; id < reference.sm.size(); ++id) {
    NVARCHSIM_CHECK_MSG(failures, reference.sm[id] == other.sm[id],
                        std::string(label) + ": SmStats id " + number(id) + " is " +
                            number(reference.sm[id]) + " against " + number(other.sm[id]));
  }
  const std::vector<std::pair<const char*, std::uint64_t> > a = delivery_values(reference.delivery);
  const std::vector<std::pair<const char*, std::uint64_t> > b = delivery_values(other.delivery);
  for (std::size_t i = 0; i < a.size(); ++i) {
    NVARCHSIM_CHECK_MSG(failures, a[i].second == b[i].second,
                        std::string(label) + ": delivery." + a[i].first + " is " +
                            number(a[i].second) + " against " + number(b[i].second));
  }
}

// AC-9's equality row. The supply statistics are the declared exception and are
// checked for the difference rather than for the match: the two paths read the
// container differently by construction, and the numbers below are what says
// which path each run took.
void the_two_access_modes_replay_one_run_alike(Failures& failures) {
  RunContainers containers;
  const support::Status built = containers.build();
  NVARCHSIM_CHECK_MSG(failures, built.is_ok(), built.detail());
  if (!built.is_ok()) {
    return;
  }

  support::Status loaded;
  const support::ConfigTree reader_config = load_one(g_reader_config, &loaded);
  NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), loaded.detail());
  if (!loaded.is_ok()) {
    return;
  }

  // The three containers are one run, by the procedure of spec-01 s.7.5. All
  // three readers are spent by the drain, so the runs below open their own.
  {
    trace::V1Reader v1(reader_config);
    trace::V2Reader v2(reader_config);
    trace::V2Reader v2_null(reader_config);
    const support::Status opened_v1 = v1.open_bytes(containers.v1(), "v1");
    const support::Status opened_v2 = v2.open_bytes(containers.v2(), "v2");
    const support::Status opened_null = v2_null.open_bytes(containers.v2_null(), "v2-null-index");
    NVARCHSIM_CHECK_MSG(failures, opened_v1.is_ok(), opened_v1.detail());
    NVARCHSIM_CHECK_MSG(failures, opened_v2.is_ok(), opened_v2.detail());
    NVARCHSIM_CHECK_MSG(failures, opened_null.is_ok(), opened_null.detail());
    if (!opened_v1.is_ok() || !opened_v2.is_ok() || !opened_null.is_ok()) {
      return;
    }
    NVARCHSIM_CHECK(failures, !v1.supports_warp_access());
    NVARCHSIM_CHECK(failures, v2.supports_warp_access());
    NVARCHSIM_CHECK(failures, v2.warp_count() == kWarpCount);
    // The selection and the answer, together: the third container is v2 by
    // schema version and sequential by access mode.
    NVARCHSIM_CHECK(failures, !v2_null.supports_warp_access());
    NVARCHSIM_CHECK(failures, v2_null.warp_count() == kWarpCount);

    std::string difference;
    NVARCHSIM_CHECK_MSG(failures, nvarchsim::test::statics_equal(v1.statics(), v2.statics(),
                                                                 &difference),
                        difference);
    NVARCHSIM_CHECK_MSG(failures, nvarchsim::test::statics_equal(v1.statics(), v2_null.statics(),
                                                                 &difference),
                        difference);
    DrainedTrace drained_v1;
    DrainedTrace drained_v2;
    DrainedTrace drained_null;
    std::string failure;
    NVARCHSIM_CHECK_MSG(failures, nvarchsim::test::drain(&v1, &drained_v1, &failure), failure);
    NVARCHSIM_CHECK_MSG(failures, nvarchsim::test::drain(&v2, &drained_v2, &failure), failure);
    NVARCHSIM_CHECK_MSG(failures, nvarchsim::test::drain(&v2_null, &drained_null, &failure),
                        failure);
    NVARCHSIM_CHECK_MSG(
        failures, nvarchsim::test::drained_equal(drained_v1, drained_v2, &difference), difference);
    NVARCHSIM_CHECK_MSG(
        failures, nvarchsim::test::drained_equal(drained_v1, drained_null, &difference), difference);
  }

  // Twice: once with the batch sizes the project ships, and once with a batch
  // that holds fewer events than one warp's run. The second is not a repetition
  // -- it is the only configuration in which either path has to resume a read,
  // and resuming is where the side arrays are re-indexed.
  for (std::size_t pass = 0; pass < 2; ++pass) {
    Overrides stated = sm_run_keys("zero_cost");
    const char* label = "shipped batch";
    const char* null_label = "shipped batch, null index";
    const char* sequential_name = "access_mode_wide_v1.txt";
    const char* indexed_name = "access_mode_wide_v2.txt";
    const char* null_index_name = "access_mode_wide_v2_null.txt";
    if (pass == 1) {
      Overrides narrow;
      narrow.push_back(std::make_pair(std::string("replay.batch.events"), std::string("3")));
      narrow.push_back(std::make_pair(std::string("replay.batch.addresses"), std::string("5")));
      stated = with_overrides(stated, narrow);
      label = "batch of three events";
      null_label = "batch of three events, null index";
      sequential_name = "access_mode_narrow_v1.txt";
      indexed_name = "access_mode_narrow_v2.txt";
      null_index_name = "access_mode_narrow_v2_null.txt";
    }

    trace::V1Reader v1(reader_config);
    trace::V2Reader v2(reader_config);
    trace::V2Reader v2_null(reader_config);
    const support::Status opened_v1 = v1.open_bytes(containers.v1(), "v1");
    const support::Status opened_v2 = v2.open_bytes(containers.v2(), "v2");
    const support::Status opened_null = v2_null.open_bytes(containers.v2_null(), "v2-null-index");
    NVARCHSIM_CHECK_MSG(failures, opened_v1.is_ok(), opened_v1.detail());
    NVARCHSIM_CHECK_MSG(failures, opened_v2.is_ok(), opened_v2.detail());
    NVARCHSIM_CHECK_MSG(failures, opened_null.is_ok(), opened_null.detail());
    if (!opened_v1.is_ok() || !opened_v2.is_ok() || !opened_null.is_ok()) {
      return;
    }

    RunResult sequential;
    RunResult indexed;
    RunResult null_index;
    if (!run_over(failures, sequential_name, stated, v1, &sequential)) {
      return;
    }
    if (!run_over(failures, indexed_name, stated, v2, &indexed)) {
      return;
    }
    if (!run_over(failures, null_index_name, stated, v2_null, &null_index)) {
      return;
    }
    compare(failures, label, sequential, indexed);
    compare(failures, null_label, sequential, null_index);

    // The run reached the SM at all, so the equality above is between two runs
    // that ran rather than between two that did nothing.
    NVARCHSIM_CHECK(failures, sequential.delivery.rows_delivered == kWarpCount * kRowsPerWarp);
    NVARCHSIM_CHECK(failures, sequential.delivery.warps_launched == kWarpCount);
    NVARCHSIM_CHECK(failures, sequential.sm[SmStats::kMemorySubmitted] != 0);

    // Stated for the null-index run on its own and not left to compare above.
    // The whole defect this leg exists for shows up as every row arriving before
    // the launch is open, and the two numbers below are what that state reads as.
    NVARCHSIM_CHECK(failures, null_index.delivery.rows_delivered == kWarpCount * kRowsPerWarp);
    NVARCHSIM_CHECK(failures, null_index.delivery.rows_before_launch == 0);

    // The declared exception, and the evidence that the model asked the reader
    // instead of assuming: the indexed run sought every warp and reached no
    // budget, the two sequential runs sought none.
    NVARCHSIM_CHECK(failures, indexed.supply.warps_sought == kWarpCount);
    NVARCHSIM_CHECK(failures, sequential.supply.warps_sought == 0);
    NVARCHSIM_CHECK(failures, null_index.supply.warps_sought == 0);
    NVARCHSIM_CHECK(failures, indexed.supply.cycles_at_budget == 0);
    NVARCHSIM_CHECK(failures, sequential.supply.cycles_at_budget == 0);
    NVARCHSIM_CHECK(failures, null_index.supply.cycles_at_budget == 0);
  }
}

void a_region_replay_is_independent_of_the_supply_budget(Failures& failures) {
  RunContainers containers;
  const support::Status built = containers.build();
  NVARCHSIM_CHECK_MSG(failures, built.is_ok(), built.detail());
  if (!built.is_ok()) {
    return;
  }

  support::Status loaded;
  const support::ConfigTree reader_config = load_one(g_reader_config, &loaded);
  NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), loaded.detail());
  if (!loaded.is_ok()) {
    return;
  }

  tools::RegionBounds bounds;
  bounds.function = "reduce_sum";
  bounds.open_pc = 0x00;
  bounds.close_pc = 0x30;

  RunResult runs[2];
  tools::RegionFilterStats filtered[2];
  for (std::size_t pass = 0; pass < 2; ++pass) {
    trace::V2Reader inner(reader_config);
    const support::Status opened = inner.open_bytes(containers.v2(), "indexed-region");
    NVARCHSIM_CHECK_MSG(failures, opened.is_ok(), opened.detail());
    if (!opened.is_ok()) {
      return;
    }
    tools::RegionReader region(&inner, bounds);

    Overrides stated = sm_run_keys("zero_cost");
    const char* name = "region_budget_wide.txt";
    if (pass == 1) {
      Overrides narrow;
      narrow.push_back(std::make_pair(std::string("replay.batch.events"), std::string("1")));
      narrow.push_back(std::make_pair(std::string("replay.supply.rows_ahead"), std::string("1")));
      stated = with_overrides(stated, narrow);
      name = "region_budget_one.txt";
    }
    if (!run_over(failures, name, stated, region, &runs[pass])) {
      return;
    }
    filtered[pass] = region.stats();
  }

  compare(failures, "indexed region under a one-row supply budget", runs[0], runs[1]);
  for (std::size_t pass = 0; pass < 2; ++pass) {
    NVARCHSIM_CHECK(failures, filtered[pass].warps_with_region == kWarpCount);
    NVARCHSIM_CHECK(failures, filtered[pass].warps_unclosed == 0);
    NVARCHSIM_CHECK(failures, filtered[pass].rows_in_region == 3 * kWarpCount);
  }
}

// AC-9's back-pressure row. The condition is the supply budget being full while
// the container still holds events, and it is reported under a statistic of its
// own so that it can never be read as a stall in the model.
//
// The third run is what states that the indexed path has no budget at all: it
// is given the same tight bound and is not affected by it.
void the_budget_reports_its_own_back_pressure(Failures& failures) {
  RunContainers containers;
  const support::Status built = containers.build();
  NVARCHSIM_CHECK_MSG(failures, built.is_ok(), built.detail());
  if (!built.is_ok()) {
    return;
  }
  support::Status loaded;
  const support::ConfigTree reader_config = load_one(g_reader_config, &loaded);
  NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), loaded.detail());
  if (!loaded.is_ok()) {
    return;
  }

  const Overrides wide = sm_run_keys("zero_cost");
  const Overrides tight = with_overrides(wide, key("replay.supply.rows_ahead", "1"));

  RunResult wide_run;
  RunResult tight_run;
  RunResult indexed_run;
  {
    trace::V1Reader reader(reader_config);
    const support::Status opened = reader.open_bytes(containers.v1(), "v1");
    NVARCHSIM_CHECK_MSG(failures, opened.is_ok(), opened.detail());
    if (!opened.is_ok() || !run_over(failures, "back_pressure_wide.txt", wide, reader, &wide_run)) {
      return;
    }
  }
  {
    trace::V1Reader reader(reader_config);
    const support::Status opened = reader.open_bytes(containers.v1(), "v1");
    NVARCHSIM_CHECK_MSG(failures, opened.is_ok(), opened.detail());
    if (!opened.is_ok() ||
        !run_over(failures, "back_pressure_tight.txt", tight, reader, &tight_run)) {
      return;
    }
  }
  {
    trace::V2Reader reader(reader_config);
    const support::Status opened = reader.open_bytes(containers.v2(), "v2");
    NVARCHSIM_CHECK_MSG(failures, opened.is_ok(), opened.detail());
    if (!opened.is_ok() ||
        !run_over(failures, "back_pressure_indexed.txt", tight, reader, &indexed_run)) {
      return;
    }
  }


  // The budget was reached, and reaching it is not the condition the supply
  // reports when the SM refuses what it holds -- those are two states and two
  // statistics.
  NVARCHSIM_CHECK(failures, wide_run.supply.cycles_at_budget == 0);
  NVARCHSIM_CHECK_MSG(failures, tight_run.supply.cycles_at_budget != 0,
                      "a budget of one row was never reached");
  NVARCHSIM_CHECK(failures, tight_run.supply.cycles_blocked == 0);

  // And it went nowhere else. Every counter the model reports is compared and
  // not a chosen list of memory stalls: with the budget at one row this run has
  // hundreds of back-pressure cycles and every other number it produces is the
  // unthrottled run's, which is a stronger statement than any subset and is the
  // one spec-03 section 8 asks for.
  compare(failures, "budget of one row, sequential", wide_run, tight_run);

  // The indexed path consults no budget: the same bound leaves it unchanged,
  // and it reports no back-pressure because it has none to report.
  NVARCHSIM_CHECK(failures, indexed_run.supply.cycles_at_budget == 0);
  NVARCHSIM_CHECK(failures, indexed_run.supply.warps_sought == kWarpCount);
  compare(failures, "budget of one row, indexed", wide_run, indexed_run);
}

// Two launches of one warp each, one row apiece. It is built here rather than by
// RunContainers because that builder's four warps are one launch by
// construction, and it is the smallest container that carries two launch_seq
// values into the index: the writer orders warp runs by key with launch_seq
// first and stores that field in every index entry, so two warps of two launches
// are all it takes. A larger one is refused at the same point and states nothing
// further.
support::Status build_two_launch_v2(std::vector<std::uint8_t>* out) {
  trace::StaticTableStorage statics;
  support::Status status = nvarchsim::test::build_sample_statics(0, &statics);
  if (!status.is_ok()) {
    return status;
  }
  const trace::StaticTables& tables = statics.tables();
  const std::uint32_t exit_row = nvarchsim::test::sample_static_id(tables, "reduce_sum", 0x30);
  // Read from the row rather than assumed: canonical order decides it.
  const std::uint32_t function_id = tables.instructions[exit_row].function_id;

  std::vector<trace::WarpKey> warp_keys;
  std::vector<trace::V1Event> events;
  for (std::uint32_t launch = 1; launch <= 2; ++launch) {
    // The same CTA and the same warp_in_cta in both launches, which is the
    // numbering a trace really carries: CTA identity restarts with each launch,
    // and it is exactly why the second launch's rows cannot be told apart from
    // the first's once they are delivered inside it.
    trace::WarpKey warp_key;
    warp_key.launch_seq = launch;
    warp_key.cta[0] = 0;
    warp_key.cta[1] = 0;
    warp_key.cta[2] = 0;
    warp_key.warp_in_cta = 0;
    const trace::WarpHandle handle = static_cast<trace::WarpHandle>(warp_keys.size());
    warp_keys.push_back(warp_key);

    trace::V1Event begin;
    begin.event.kind = trace::EventKind::LaunchBegin;
    begin.event.launch_begin.function_id = function_id;
    begin.event.launch_begin.launch_seq = launch;
    begin.event.launch_begin.grid[0] = 1;
    begin.event.launch_begin.grid[1] = 1;
    begin.event.launch_begin.grid[2] = 1;
    begin.event.launch_begin.block[0] = 32;
    begin.event.launch_begin.block[1] = 1;
    begin.event.launch_begin.block[2] = 1;
    begin.event.launch_begin.shared_bytes = 0;
    begin.event.launch_begin.stream = 0;
    events.push_back(begin);

    trace::V1Event row;
    row.event.kind = trace::EventKind::Instruction;
    row.event.instruction.warp = handle;
    row.event.instruction.static_id = exit_row;
    row.event.instruction.warp_ordinal = 0;
    row.event.instruction.active_mask = 0xFFFFFFFFu;
    row.event.instruction.predicate_mask = 0xFFFFFFFFu;
    row.event.instruction.addr_first = 0;
    row.event.instruction.addr_count = 0;
    events.push_back(row);

    trace::V1Event end;
    end.event.kind = trace::EventKind::LaunchEnd;
    end.event.launch_end.launch_seq = launch;
    events.push_back(end);
  }

  support::Status loaded;
  const support::ConfigTree writer_config = load_one(g_writer_config, &loaded);
  if (!loaded.is_ok()) {
    return loaded;
  }
  trace::V2WriteRequest request;
  request.statics = &statics;
  request.producer_id = 0x6E76736D6D756C74ull;  // "nvsmmult"
  request.producer_version = 2;
  request.warp_keys = warp_keys;
  request.events = events;
  status = trace::load_v2_write_options(writer_config, &request.stages, &request.warps_per_block);
  if (!status.is_ok()) {
    return status;
  }
  // One run per block, so the two launches are not in a block together and the
  // refusal cannot be reading a property of the tiling.
  request.warps_per_block = 1;
  return trace::write_v2_container(request, out);
}

// Two launches whose CTA and warp numbering restart, as real CUDA launches do.
// The indexed supply must close and drain the first envelope before it opens
// the second; otherwise both rows appear to belong to one launch even though
// every total below remains superficially plausible.
void the_indexed_path_serves_launches_in_order(Failures& failures) {
  std::vector<std::uint8_t> container;
  const support::Status built = build_two_launch_v2(&container);
  NVARCHSIM_CHECK_MSG(failures, built.is_ok(), built.detail());
  if (!built.is_ok()) {
    return;
  }

  support::Status loaded;
  const support::ConfigTree reader_config = load_one(g_reader_config, &loaded);
  NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), loaded.detail());
  if (!loaded.is_ok()) {
    return;
  }
  trace::V2Reader reader(reader_config);
  const support::Status opened = reader.open_bytes(container, "v2-two-launch");
  NVARCHSIM_CHECK_MSG(failures, opened.is_ok(), opened.detail());
  if (!opened.is_ok()) {
    return;
  }

  // The container is the shape the refusal is about, stated before the run: read
  // through the index, and holding one warp of each of two launches. Without
  // these a container that took the sequential path, or that lost the second
  // launch in the writer, would report as a defect in the model instead.
  NVARCHSIM_CHECK(failures, reader.supports_warp_access());
  NVARCHSIM_CHECK(failures, reader.warp_count() == 2);
  NVARCHSIM_CHECK(failures, reader.warp_key(0).launch_seq != reader.warp_key(1).launch_seq);

  RunResult replayed;
  support::Status fault;
  if (!run_driver(failures, "multi_launch_v2.txt", sm_run_keys("zero_cost"), reader, &replayed,
                  &fault)) {
    return;
  }

  NVARCHSIM_CHECK_MSG(failures, fault.is_ok(), fault.detail());
  NVARCHSIM_CHECK(failures, replayed.delivery.launches == 2);
  NVARCHSIM_CHECK(failures, replayed.delivery.warps_launched == 2);
  NVARCHSIM_CHECK(failures, replayed.delivery.rows_delivered == 2);
  NVARCHSIM_CHECK(failures, replayed.delivery.rows_before_launch == 0);
  NVARCHSIM_CHECK(failures, replayed.delivery.launches_without_end == 0);
  NVARCHSIM_CHECK(failures, replayed.delivery.warps_outside_resident_cta == 0);
  NVARCHSIM_CHECK(failures, replayed.supply.warps_sought == 2);
  NVARCHSIM_CHECK(failures, replayed.sm[SmStats::kIssuedInstructions] == 2);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 7) {
    std::fprintf(stderr,
                 "usage: %s <config/sm_core.txt> <config/sm_replay.txt> "
                 "<config/tensor_pipe.txt> <config/trace_reader.txt> "
                 "<config/trace_v2_writer.txt> <scratch-dir>\n",
                 argv[0]);
    return 2;
  }
  g_sm_config = argv[1];
  g_replay_config = argv[2];
  g_tensor_config = argv[3];
  g_reader_config = argv[4];
  g_writer_config = argv[5];
  g_scratch = argv[6];

  Failures failures;
  the_two_access_modes_replay_one_run_alike(failures);
  a_region_replay_is_independent_of_the_supply_budget(failures);
  the_budget_reports_its_own_back_pressure(failures);
  the_indexed_path_serves_launches_in_order(failures);
  indexed_supply_seeks_warps_just_in_time(failures);
  return failures.report("model/replay-access-mode");
}
