#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "engine/engine_seam.h"
#include "model/model_seam.h"
#include "model/replay_driver.h"
#include "model/sm_stats.h"
#include "sm_test_support.h"
#include "support/config_tree.h"
#include "support/diagnostic.h"

// The Stage 4 driver's committed rows. What is checked here is the path from a
// container's event stream to the SM's own calls, and the two properties that
// path has to have: the whole stream reaches the SM, and the run ends.
//
// The mechanisms the rows travel through are checked in the SM's own subjects
// against hand-built rows. This subject has a reader in front of them, which is
// the one thing those cannot have: the batch's side arrays, the CTA admission
// and the end of the container are the driver's, and none of them exists until
// an event stream does.

namespace {

using nvarchsim::engine::Cycle;
using nvarchsim::model::ReplayDriver;
using nvarchsim::model::SmStats;
using nvarchsim::model_test::arithmetic;
using nvarchsim::model_test::blank_row;
using nvarchsim::model_test::compose_sm_config;
using nvarchsim::model_test::Program;
using nvarchsim::model_test::sm_run_keys;
using nvarchsim::model_test::with_overrides;
using nvarchsim::test::Failures;

namespace trace = nvarchsim::trace;
namespace model = nvarchsim::model;
namespace support = nvarchsim::support;
namespace engine = nvarchsim::engine;

constexpr std::uint32_t kOpcodeFfma = 29;
constexpr std::uint32_t kOpcodeIadd3 = 45;
constexpr Cycle kMemoryLatency = 30;

std::string g_sm_config;
std::string g_replay_config;
std::string g_tensor_config;
std::string g_scratch;

// A reader over a script the fixture writes. It is a fixture and not a second
// container: what the driver needs from a reader is the event stream, the side
// arrays it indexes and the warp keys behind the handles, and building those
// directly is what keeps this subject independent of either encoding. The two
// real readers are checked against the container in their own subjects.
//
// next() is where the fixture has to be exact rather than convenient: it
// re-indexes each event's addr_first and operand_first into the caller's arrays
// and stops at whichever of the three capacities is reached first, which is the
// contract of spec-01 section 3.7 and the reason the driver may not ask for a
// second batch before the first is spent.
class ScriptedReader : public trace::TraceReader {
 public:
  ScriptedReader() : tables_(), events_(), addrs_(), operands_(), keys_(), at_(0) {}

  void set_tables(const trace::StaticTables& tables) { tables_ = tables; }

  trace::WarpHandle add_warp(std::uint32_t launch_seq, std::uint32_t cta_x,
                             std::uint16_t warp_in_cta) {
    trace::WarpKey key;
    key.launch_seq = launch_seq;
    key.cta[0] = cta_x;
    key.cta[1] = 0;
    key.cta[2] = 0;
    key.warp_in_cta = warp_in_cta;
    keys_.push_back(key);
    return static_cast<trace::WarpHandle>(keys_.size() - 1);
  }

  void launch_begin(std::uint32_t function_id, std::uint32_t launch_seq, std::uint32_t threads) {
    trace::TraceEvent event;
    event.kind = trace::EventKind::LaunchBegin;
    event.launch_begin.function_id = function_id;
    event.launch_begin.launch_seq = launch_seq;
    event.launch_begin.grid[0] = 1;
    event.launch_begin.grid[1] = 1;
    event.launch_begin.grid[2] = 1;
    event.launch_begin.block[0] = threads;
    event.launch_begin.block[1] = 1;
    event.launch_begin.block[2] = 1;
    event.launch_begin.shared_bytes = 0;
    event.launch_begin.stream = 0;
    events_.push_back(event);
  }

  void launch_end(std::uint32_t launch_seq) {
    trace::TraceEvent event;
    event.kind = trace::EventKind::LaunchEnd;
    event.launch_end.launch_seq = launch_seq;
    events_.push_back(event);
  }

  void instruction(trace::WarpHandle warp, std::uint32_t static_id, std::uint32_t ordinal,
                   const std::vector<trace::LaneAddress>& lanes) {
    trace::TraceEvent event;
    event.kind = trace::EventKind::Instruction;
    event.instruction.warp = warp;
    event.instruction.static_id = static_id;
    event.instruction.warp_ordinal = ordinal;
    event.instruction.active_mask = 0xFFFFFFFFu;
    event.instruction.predicate_mask = 0xFFFFFFFFu;
    event.instruction.addr_first = static_cast<std::uint32_t>(addrs_.size());
    event.instruction.addr_count = static_cast<std::uint16_t>(lanes.size());
    for (std::size_t i = 0; i < lanes.size(); ++i) {
      addrs_.push_back(lanes[i]);
    }
    events_.push_back(event);
  }

  void spinloop_operand(trace::WarpHandle warp, std::uint32_t static_id, std::uint64_t value) {
    trace::LaneOperand operand;
    operand.lane = 0;
    operand.slot = 0;
    operand.value = value;
    trace::TraceEvent event;
    event.kind = trace::EventKind::SpinloopOperand;
    event.spinloop_operand.warp = warp;
    event.spinloop_operand.static_id = static_id;
    event.spinloop_operand.operand_first = static_cast<std::uint32_t>(operands_.size());
    event.spinloop_operand.operand_count = 1;
    operands_.push_back(operand);
    events_.push_back(event);
  }

  std::size_t scripted_events() const { return events_.size(); }

  support::Status open(const std::string&) override { return support::Status::ok(); }
  const trace::StaticTables& statics() const override { return tables_; }
  std::size_t warp_count() const override { return keys_.size(); }
  trace::WarpKey warp_key(trace::WarpHandle handle) const override { return keys_[handle]; }

  support::Status next(trace::EventBatch* batch) override {
    batch->event_count = 0;
    batch->addr_count = 0;
    batch->operand_count = 0;
    while (at_ < events_.size() && batch->event_count < batch->event_capacity) {
      const trace::TraceEvent& source = events_[at_];
      std::size_t addrs_needed = 0;
      std::size_t operands_needed = 0;
      if (source.kind == trace::EventKind::Instruction) {
        addrs_needed = source.instruction.addr_count;
      } else if (source.kind == trace::EventKind::SpinloopOperand) {
        operands_needed = source.spinloop_operand.operand_count;
      }
      if (batch->addr_count + addrs_needed > batch->addr_capacity ||
          batch->operand_count + operands_needed > batch->operand_capacity) {
        if (batch->event_count == 0) {
          return support::Status::error(support::diagnostic_id::kLimitExceeded,
                                        "the caller's batch cannot hold one event's payload");
        }
        break;
      }

      trace::TraceEvent copy = source;
      if (addrs_needed != 0) {
        for (std::size_t i = 0; i < addrs_needed; ++i) {
          batch->addrs[batch->addr_count + i] = addrs_[source.instruction.addr_first + i];
        }
        copy.instruction.addr_first = static_cast<std::uint32_t>(batch->addr_count);
        batch->addr_count += addrs_needed;
      }
      if (operands_needed != 0) {
        for (std::size_t i = 0; i < operands_needed; ++i) {
          batch->operands[batch->operand_count + i] =
              operands_[source.spinloop_operand.operand_first + i];
        }
        copy.spinloop_operand.operand_first = static_cast<std::uint32_t>(batch->operand_count);
        batch->operand_count += operands_needed;
      }
      batch->events[batch->event_count] = copy;
      batch->event_count += 1;
      at_ += 1;
    }
    return support::Status::ok();
  }

  bool supports_warp_access() const override { return false; }

  support::Status seek_warp(trace::WarpHandle, trace::WarpCursor*) override {
    return support::Status::error(support::diagnostic_id::kAccessModeUnavailable, "scripted");
  }

  support::Status next_in_warp(trace::WarpCursor*, trace::EventBatch*) override {
    return support::Status::error(support::diagnostic_id::kAccessModeUnavailable, "scripted");
  }

  support::Status status() const override { return support::Status::ok(); }

 private:
  trace::StaticTables tables_;
  std::vector<trace::TraceEvent> events_;
  std::vector<trace::LaneAddress> addrs_;
  std::vector<trace::LaneOperand> operands_;
  std::vector<trace::WarpKey> keys_;
  std::size_t at_;
};

// A memory hierarchy that answers on the engine rather than beside it. The SM's
// own subjects pump completions from the fixture because they tick the pipeline
// directly; the driver runs on the engine, and a completion that did not travel
// through the queue would not check that the driver and the memory hierarchy
// share one timeline.
class ScheduledEnvironment : public model::SmEnvironment, public engine::Component {
 public:
  ScheduledEnvironment(engine::Engine& engine, Cycle latency)
      : engine_(&engine),
        latency_(latency),
        sink_(nullptr),
        sm_id_(0),
        live_(),
        releases_(),
        submitted_(0),
        first_lane_offset_(0),
        first_lane_count_(0),
        slots_(1),
        refuse_(false),
        acquired_(0),
        last_request_() {
    last_request_.launch_seq = 0;
    last_request_.cta[0] = 0;
    last_request_.cta[1] = 0;
    last_request_.cta[2] = 0;
    last_request_.block[0] = 0;
    last_request_.block[1] = 0;
    last_request_.block[2] = 0;
    last_request_.shared_bytes = 0;
    last_request_.register_count = 0;
  }

  void refuse_cta_slots() { refuse_ = true; }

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
    if (submitted_ == 0 && access.lane_count != 0) {
      first_lane_offset_ = access.lanes[0].offset;
      first_lane_count_ = access.lane_count;
    }
    submitted_ += 1;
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

  bool acquire_cta_slot(const model::CtaDescriptor& request, model::CtaSlot* out) override {
    last_request_ = request;
    if (refuse_ || slots_ == 0) {
      return false;
    }
    slots_ -= 1;
    acquired_ += 1;
    out->sm_id = sm_id_;
    out->slot_index = 0;
    return true;
  }

  void release_cta_slot(const model::CtaSlot&) override { slots_ = 1; }

  // The release map of spec-04 section 10.4, kept because one row needs a
  // waiting warp to be able to leave its loop: the release becomes visible at
  // the cycle the store completed, and a fixture that answered "never" would
  // make every run of that container end the same way whatever its budget was.
  void publish_release(Cycle now, std::uint32_t allocation_id, std::uint64_t offset,
                       std::uint64_t value) override {
    Release entry;
    entry.allocation_id = allocation_id;
    entry.offset = offset;
    entry.value = value;
    entry.visible_at = now;
    releases_.push_back(entry);
  }

  bool observe_release(Cycle now, std::uint32_t allocation_id, std::uint64_t offset,
                       std::uint64_t* out) const override {
    for (std::size_t i = 0; i < releases_.size(); ++i) {
      const Release& entry = releases_[i];
      if (entry.allocation_id == allocation_id && entry.offset == offset &&
          entry.visible_at <= now) {
        *out = entry.value;
        return true;
      }
    }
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

  std::uint64_t submitted() const { return submitted_; }
  std::uint64_t first_lane_offset() const { return first_lane_offset_; }
  std::uint16_t first_lane_count() const { return first_lane_count_; }
  std::uint32_t acquired() const { return acquired_; }
  std::size_t releases() const { return releases_.size(); }
  const model::CtaDescriptor& last_request() const { return last_request_; }

 private:
  struct Live {
    model::RequestToken token;
    Cycle due;
  };

  struct Release {
    std::uint32_t allocation_id;
    std::uint64_t offset;
    std::uint64_t value;
    Cycle visible_at;
  };

  engine::Engine* engine_;
  Cycle latency_;
  model::MemoryCompletionSink* sink_;
  std::uint32_t sm_id_;
  std::vector<Live> live_;
  std::vector<Release> releases_;
  std::uint64_t submitted_;
  std::uint64_t first_lane_offset_;
  std::uint16_t first_lane_count_;
  std::uint32_t slots_;
  bool refuse_;
  std::uint32_t acquired_;
  model::CtaDescriptor last_request_;
};

std::vector<std::pair<std::string, std::string> > replay_keys() {
  return sm_run_keys("zero_cost");
}

support::Status configure(const std::string& name,
                          const std::vector<std::pair<std::string, std::string> >& stated,
                          support::ConfigTree* config) {
  std::vector<std::string> bases;
  bases.push_back(g_sm_config);
  bases.push_back(g_replay_config);
  bases.push_back(g_tensor_config);
  return compose_sm_config(bases, g_scratch, name, stated, config);
}

trace::LaneAddress lane(std::uint8_t index, std::uint64_t offset) {
  trace::LaneAddress address;
  address.lane = index;
  address.allocation_id = 0;
  address.offset = offset;
  return address;
}

// The whole container reaches the SM: every scripted row is decoded and issued,
// the CTA slot is taken once and given back, and the engine's queue drains on
// its own rather than by a limit.
void a_scripted_launch_runs_to_the_end(Failures& failures) {
  Program program;
  const std::uint32_t add = program.add(arithmetic(kOpcodeFfma, 1));
  const std::uint32_t mul = program.add(arithmetic(kOpcodeIadd3, 1));
  const trace::StaticTables& tables = program.tables();

  ScriptedReader reader;
  reader.set_tables(tables);
  // Handles 0 and 1, warps 0 and 3 of the CTA. The two disagree on purpose:
  // spec-04 section 2 assigns the sub-core from the index within the CTA, and
  // the handle is a dense identifier the reader assigns in the order it first
  // saw a warp. A driver that took the sub-core from the handle would put this
  // second warp in sub-core 1.
  const trace::WarpHandle warp0 = reader.add_warp(7, 0, 0);
  const trace::WarpHandle warp1 = reader.add_warp(7, 0, 3);
  reader.launch_begin(0, 7, 128);
  const std::size_t rows_per_warp = 12;
  for (std::size_t i = 0; i < rows_per_warp; ++i) {
    const std::uint32_t id = (i % 2 == 0) ? add : mul;
    reader.instruction(warp0, id, static_cast<std::uint32_t>(i), std::vector<trace::LaneAddress>());
    reader.instruction(warp1, id, static_cast<std::uint32_t>(i), std::vector<trace::LaneAddress>());
  }
  reader.launch_end(7);

  support::ConfigTree config;
  const support::Status loaded = configure("replay_run.txt", replay_keys(), &config);
  NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), loaded.detail());
  if (!loaded.is_ok()) {
    return;
  }

  engine::Engine engine;
  ScheduledEnvironment environment(engine, kMemoryLatency);
  ReplayDriver driver;
  const support::Status premature_start = driver.start(engine);
  NVARCHSIM_CHECK(failures,
                  !premature_start.is_ok() &&
                      std::string(premature_start.identifier()) ==
                          nvarchsim::support::diagnostic_id::kLifecycle);
  std::vector<std::pair<std::string, std::string> > invalid_keys = replay_keys();
  for (std::size_t i = 0; i < invalid_keys.size(); ++i) {
    if (invalid_keys[i].first == "sm.arbiter.kind") {
      invalid_keys[i].second = "not_registered";
    }
  }
  support::ConfigTree invalid_config;
  const support::Status invalid_loaded =
      configure("replay_invalid_then_retry.txt", invalid_keys, &invalid_config);
  NVARCHSIM_CHECK_MSG(failures, invalid_loaded.is_ok(), invalid_loaded.detail());
  if (!invalid_loaded.is_ok()) {
    return;
  }
  const support::Status invalid = driver.configure(invalid_config, environment, reader, 0);
  NVARCHSIM_CHECK(failures, !invalid.is_ok());
  NVARCHSIM_CHECK(failures,
                  driver.state() == ReplayDriver::LifecycleState::Constructed);
  const support::Status configured = driver.configure(config, environment, reader, 0);
  NVARCHSIM_CHECK_MSG(failures, configured.is_ok(), configured.detail());
  if (!configured.is_ok()) {
    return;
  }
  const support::Status started = driver.start(engine);
  NVARCHSIM_CHECK_MSG(failures, started.is_ok(), started.detail());
  const support::Status duplicate_start = driver.start(engine);
  NVARCHSIM_CHECK(failures,
                  !duplicate_start.is_ok() &&
                      std::string(duplicate_start.identifier()) ==
                          nvarchsim::support::diagnostic_id::kLifecycle);
  engine.run();

  NVARCHSIM_CHECK(failures, driver.finished());
  NVARCHSIM_CHECK(failures,
                  driver.state() == ReplayDriver::LifecycleState::Finished);
  const support::Status duplicate_configure = driver.configure(config, environment, reader, 0);
  NVARCHSIM_CHECK(failures,
                  !duplicate_configure.is_ok() &&
                      std::string(duplicate_configure.identifier()) ==
                          nvarchsim::support::diagnostic_id::kLifecycle);
  NVARCHSIM_CHECK_MSG(failures, driver.fault().is_ok(), driver.fault().detail());
  NVARCHSIM_CHECK(failures, driver.delivery_stats().launches == 1);
  NVARCHSIM_CHECK(failures, driver.delivery_stats().warps_launched == 2);
  NVARCHSIM_CHECK(failures, driver.delivery_stats().rows_delivered == 2 * rows_per_warp);
  NVARCHSIM_CHECK(failures, driver.stats().value(SmStats::kDecodedInstructions) ==
                                2 * rows_per_warp);
  NVARCHSIM_CHECK(failures, driver.stats().value(SmStats::kIssuedInstructions) ==
                                2 * rows_per_warp);
  NVARCHSIM_CHECK(failures, driver.supply_stats().events_routed == reader.scripted_events());
  NVARCHSIM_CHECK(failures, driver.stats().value(SmStats::kIssuedSubCore0) == rows_per_warp);
  NVARCHSIM_CHECK(failures, driver.stats().value(SmStats::kIssuedSubCore3) == rows_per_warp);
  NVARCHSIM_CHECK(failures, driver.stats().value(SmStats::kIssuedSubCore1) == 0);
  NVARCHSIM_CHECK(failures, environment.acquired() == 1);
  NVARCHSIM_CHECK(failures, environment.last_request().launch_seq == 7);
  NVARCHSIM_CHECK(failures, environment.last_request().block[0] == 128);
  // The register count comes from the function row rather than from the event,
  // because the event does not carry it and the CTA descriptor needs it.
  NVARCHSIM_CHECK(failures, environment.last_request().register_count == 64);
  NVARCHSIM_CHECK(failures, driver.cycles() > 2 * rows_per_warp);
}

// The supply budget and the batch size decide how much of the container is in
// memory at once and nothing else. A run that reads four events at a time and
// keeps four rows ahead of the SM has to deliver the same rows and issue the
// same instructions as one that reads the whole script in one batch; only the
// cycles may differ, because a warp the supply has not reached yet has nothing
// to fetch.
void the_supply_budget_changes_no_count(Failures& failures) {
  Program program;
  const std::uint32_t add = program.add(arithmetic(kOpcodeFfma, 1));
  const std::uint32_t mul = program.add(arithmetic(kOpcodeIadd3, 1));
  const trace::StaticTables& tables = program.tables();

  const std::size_t rows_per_warp = 20;
  std::uint64_t issued[2] = {0, 0};
  std::uint64_t decoded[2] = {0, 0};
  std::uint64_t delivered[2] = {0, 0};
  std::uint64_t batches[2] = {0, 0};

  for (std::size_t run = 0; run < 2; ++run) {
    ScriptedReader reader;
    reader.set_tables(tables);
    const trace::WarpHandle warp0 = reader.add_warp(1, 0, 0);
    const trace::WarpHandle warp1 = reader.add_warp(1, 0, 5);
    reader.launch_begin(0, 1, 192);
    for (std::size_t i = 0; i < rows_per_warp; ++i) {
      const std::uint32_t id = (i % 2 == 0) ? add : mul;
      reader.instruction(warp0, id, static_cast<std::uint32_t>(i),
                         std::vector<trace::LaneAddress>());
      reader.instruction(warp1, id, static_cast<std::uint32_t>(i),
                         std::vector<trace::LaneAddress>());
    }
    reader.launch_end(1);

    std::vector<std::pair<std::string, std::string> > stated = replay_keys();
    if (run == 1) {
      std::vector<std::pair<std::string, std::string> > narrow;
      narrow.push_back(std::make_pair(std::string("replay.batch.events"), std::string("4")));
      narrow.push_back(std::make_pair(std::string("replay.supply.rows_ahead"), std::string("4")));
      stated = with_overrides(stated, narrow);
    }
    support::ConfigTree config;
    const support::Status loaded =
        configure(run == 0 ? "replay_budget_wide.txt" : "replay_budget_narrow.txt", stated,
                  &config);
    NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), loaded.detail());
    if (!loaded.is_ok()) {
      return;
    }

    engine::Engine engine;
    ScheduledEnvironment environment(engine, kMemoryLatency);
    ReplayDriver driver;
    const support::Status configured = driver.configure(config, environment, reader, 0);
    NVARCHSIM_CHECK_MSG(failures, configured.is_ok(), configured.detail());
    if (!configured.is_ok()) {
      return;
    }
    driver.start(engine);
    engine.run();

    NVARCHSIM_CHECK(failures, driver.finished());
    NVARCHSIM_CHECK_MSG(failures, driver.fault().is_ok(), driver.fault().detail());
    issued[run] = driver.stats().value(SmStats::kIssuedInstructions);
    decoded[run] = driver.stats().value(SmStats::kDecodedInstructions);
    delivered[run] = driver.delivery_stats().rows_delivered;
    batches[run] = driver.supply_stats().batches;
  }

  NVARCHSIM_CHECK(failures, delivered[0] == 2 * rows_per_warp);
  NVARCHSIM_CHECK(failures, delivered[1] == delivered[0]);
  NVARCHSIM_CHECK(failures, issued[1] == issued[0]);
  NVARCHSIM_CHECK(failures, decoded[1] == decoded[0]);
  NVARCHSIM_CHECK(failures, issued[0] == 2 * rows_per_warp);
  // The wide run reads the whole script and then the end of it; the narrow one
  // cannot, and a supply that ignored its budget would read the same number of
  // batches as the wide one.
  NVARCHSIM_CHECK(failures, batches[0] == 2);
  NVARCHSIM_CHECK(failures, batches[1] > batches[0]);
}

// A load's lane addresses travel in the batch's side array, and the access the
// memory hierarchy receives has to carry them. This is the one path in the
// driver that the SM's own subjects cannot exercise, because they build a
// WarpInstruction with its lane store already filled.
void a_load_reaches_the_environment_with_its_addresses(Failures& failures) {
  Program program;
  trace::StaticInstruction load = blank_row();
  load.klass = trace::InstructionClass::Memory;
  load.space = trace::MemorySpace::Global;
  load.access = trace::AccessKind::Load;
  load.access_width_log2 = 2;
  load.stall_count = 1;
  load.write_barrier = 0;
  const std::uint32_t load_id = program.add(load);
  // Waits on the barrier the load writes, so the row after the load cannot
  // issue until the completion has travelled the engine's queue and come back.
  trace::StaticInstruction waiter = arithmetic(kOpcodeFfma, 1);
  waiter.wait_mask = 1 << 0;
  const std::uint32_t wait = program.add(waiter);
  const trace::StaticTables& tables = program.tables();

  ScriptedReader reader;
  reader.set_tables(tables);
  const trace::WarpHandle warp = reader.add_warp(1, 0, 0);
  reader.launch_begin(0, 1, 32);
  std::vector<trace::LaneAddress> lanes;
  for (std::uint8_t i = 0; i < 32; ++i) {
    lanes.push_back(lane(i, 4096 + static_cast<std::uint64_t>(i) * 4));
  }
  reader.instruction(warp, load_id, 0, lanes);
  reader.instruction(warp, wait, 1, std::vector<trace::LaneAddress>());
  reader.launch_end(1);

  support::ConfigTree config;
  const support::Status loaded = configure("replay_load.txt", replay_keys(), &config);
  NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), loaded.detail());
  if (!loaded.is_ok()) {
    return;
  }

  engine::Engine engine;
  ScheduledEnvironment environment(engine, kMemoryLatency);
  ReplayDriver driver;
  const support::Status configured = driver.configure(config, environment, reader, 0);
  NVARCHSIM_CHECK_MSG(failures, configured.is_ok(), configured.detail());
  if (!configured.is_ok()) {
    return;
  }
  driver.start(engine);
  engine.run();

  NVARCHSIM_CHECK(failures, driver.finished());
  NVARCHSIM_CHECK_MSG(failures, driver.fault().is_ok(), driver.fault().detail());
  NVARCHSIM_CHECK(failures, driver.delivery_stats().lane_addresses_delivered == 32);
  NVARCHSIM_CHECK(failures, environment.submitted() == 1);
  NVARCHSIM_CHECK(failures, environment.first_lane_count() == 32);
  NVARCHSIM_CHECK(failures, environment.first_lane_offset() == 4096);
  NVARCHSIM_CHECK(failures, driver.stats().value(SmStats::kMemoryCompletions) == 1);
  // The completion travelled the engine's queue, so the row waiting on the
  // load's barrier cannot have issued before it arrived.
  NVARCHSIM_CHECK(failures, driver.cycles() > kMemoryLatency);
}

// The single-SM stage has one CTA slot. A launch of more than one CTA is
// replayed for the first and the rest are counted, because a run that silently
// dropped them would report the cycles of a fraction of the launch as the
// cycles of the launch.
void a_second_cta_is_counted_and_not_run(Failures& failures) {
  Program program;
  const std::uint32_t add = program.add(arithmetic(kOpcodeFfma, 1));
  const trace::StaticTables& tables = program.tables();

  ScriptedReader reader;
  reader.set_tables(tables);
  const trace::WarpHandle first = reader.add_warp(3, 0, 0);
  const trace::WarpHandle second = reader.add_warp(3, 1, 0);
  reader.launch_begin(0, 3, 32);
  const std::size_t rows_per_warp = 6;
  for (std::size_t i = 0; i < rows_per_warp; ++i) {
    reader.instruction(first, add, static_cast<std::uint32_t>(i),
                       std::vector<trace::LaneAddress>());
    reader.instruction(second, add, static_cast<std::uint32_t>(i),
                       std::vector<trace::LaneAddress>());
  }
  reader.launch_end(3);

  support::ConfigTree config;
  const support::Status loaded = configure("replay_two_ctas.txt", replay_keys(), &config);
  NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), loaded.detail());
  if (!loaded.is_ok()) {
    return;
  }

  engine::Engine engine;
  ScheduledEnvironment environment(engine, kMemoryLatency);
  ReplayDriver driver;
  const support::Status configured = driver.configure(config, environment, reader, 0);
  NVARCHSIM_CHECK_MSG(failures, configured.is_ok(), configured.detail());
  if (!configured.is_ok()) {
    return;
  }
  driver.start(engine);
  engine.run();

  NVARCHSIM_CHECK(failures, driver.finished());
  NVARCHSIM_CHECK_MSG(failures, driver.fault().is_ok(), driver.fault().detail());
  NVARCHSIM_CHECK(failures, driver.delivery_stats().warps_launched == 1);
  NVARCHSIM_CHECK(failures, driver.delivery_stats().warps_outside_resident_cta == 1);
  NVARCHSIM_CHECK(failures, driver.delivery_stats().rows_outside_resident_cta == rows_per_warp);
  NVARCHSIM_CHECK(failures, driver.stats().value(SmStats::kIssuedInstructions) == rows_per_warp);
}

// A CTA the environment will not admit ends the run instead of repeating a
// cycle that cannot change. The engine has no cycle limit by design, so this is
// the driver's own condition and the only thing standing between a bad pairing
// of trace and configuration and a run that never returns.
void a_refused_cta_ends_the_run(Failures& failures) {
  Program program;
  const std::uint32_t add = program.add(arithmetic(kOpcodeFfma, 1));
  const trace::StaticTables& tables = program.tables();

  ScriptedReader reader;
  reader.set_tables(tables);
  const trace::WarpHandle warp = reader.add_warp(2, 0, 0);
  reader.launch_begin(0, 2, 32);
  for (std::size_t i = 0; i < 4; ++i) {
    reader.instruction(warp, add, static_cast<std::uint32_t>(i), std::vector<trace::LaneAddress>());
  }
  reader.launch_end(2);

  support::ConfigTree config;
  const support::Status loaded = configure("replay_refused.txt", replay_keys(), &config);
  NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), loaded.detail());
  if (!loaded.is_ok()) {
    return;
  }

  engine::Engine engine;
  ScheduledEnvironment environment(engine, kMemoryLatency);
  environment.refuse_cta_slots();
  ReplayDriver driver;
  const support::Status configured = driver.configure(config, environment, reader, 0);
  NVARCHSIM_CHECK_MSG(failures, configured.is_ok(), configured.detail());
  if (!configured.is_ok()) {
    return;
  }
  driver.start(engine);
  engine.run();

  NVARCHSIM_CHECK(failures, driver.finished());
  NVARCHSIM_CHECK(failures, !driver.fault().is_ok());
  // The reason the run ends is the reason the CTA was not admitted, and not
  // spec-03 section 8's supply budget, which this run never approaches: the
  // environment refused the slot, so nothing was ever supplied and the depth
  // stayed at zero. The detail says which of the two refusals it was, because
  // acquire_cta_slot answers bool and launch_warp answers bool.
  NVARCHSIM_CHECK(failures, driver.fault().identifier() ==
                                std::string(support::diagnostic_id::kCtaNotAdmitted));
  NVARCHSIM_CHECK(failures,
                  driver.fault().detail().find("refused the CTA a slot") != std::string::npos);
  NVARCHSIM_CHECK(failures, driver.stats().value(SmStats::kIssuedInstructions) == 0);
}

// spec-03 section 8's supply budget, on the container that reaches it: warp 0
// spins on a flag that warp 1 stores, and every one of warp 1's events is
// behind every one of warp 0's. The same container is replayed twice and only
// the budget differs.
//
//   rows_ahead = 2048   the store is read, it completes, the release becomes
//                       visible, the loop leaves and the run ends
//   rows_ahead = 1      warp 0's reissued iterations hold the one row the
//                       budget allows, so the store is never read and the
//                       release never arrives
//
// The second run is the row's condition and not a deadlock: the reader has no
// way to skip forward to warp 1 and the model has no way to wait for an event
// it cannot store, so the run ends on NVSIM-E-TRACE-SUPPLY-EXHAUSTED naming
// both. What it must not end on is the spinloop's extra-iteration bound, which
// would be the model counting rather than deciding, or a raised budget, which
// spec-03 section 8 rules out in the same sentence that names the failure.
void a_budget_that_cannot_reach_the_release_names_it(Failures& failures) {
  Program program;
  trace::SpinloopRegion region;
  region.function_id = 0;
  region.entry_pc = 0;
  region.exit_test_pc = 16;
  region.back_edge_pc = 32;
  region.operand_count = 1;
  const std::uint16_t region_index = program.add_region(region);

  trace::StaticInstruction poll = blank_row();
  poll.klass = trace::InstructionClass::Memory;
  poll.space = trace::MemorySpace::Global;
  poll.access = trace::AccessKind::Load;
  poll.access_width_log2 = 2;
  poll.write_barrier = 0;
  poll.spinloop_region = region_index;
  poll.spinloop_role = model::kSpinloopRolePollLoad;
  const std::uint32_t poll_id = program.add(poll);

  // The exit test writes a predicate, which is the shape the operand-driven
  // policy requires before it will read the release rather than the count.
  trace::StaticInstruction exit_test = arithmetic(kOpcodeIadd3, 1);
  exit_test.wait_mask = 1u << 0;
  exit_test.dst_count = 1;
  exit_test.dst[0].kind = trace::OperandKind::PredReg;
  exit_test.dst[0].index = 0;
  exit_test.dst[0].width_regs = 1;
  exit_test.dst[0].value = 0;
  exit_test.spinloop_region = region_index;
  exit_test.spinloop_role = model::kSpinloopRoleExitTest;
  const std::uint32_t test_id = program.add(exit_test);

  trace::StaticInstruction edge = blank_row();
  edge.klass = trace::InstructionClass::Branch;
  edge.stall_count = 1;
  edge.branch_target_pc = 0;
  edge.spinloop_region = region_index;
  edge.spinloop_role = model::kSpinloopRoleBackEdge;
  const std::uint32_t edge_id = program.add(edge);

  const std::uint32_t after_id = program.add(arithmetic(kOpcodeIadd3, 1));

  trace::StaticInstruction store = blank_row();
  store.klass = trace::InstructionClass::Memory;
  store.space = trace::MemorySpace::Global;
  store.access = trace::AccessKind::Store;
  store.access_width_log2 = 2;
  store.read_barrier = 1;
  store.spinloop_role = model::kSpinloopRoleReleaseSite;
  const std::uint32_t store_id = program.add(store);
  const trace::StaticTables& tables = program.tables();

  const std::size_t traced_iterations = 2;
  const std::uint64_t container_rows = 3 * traced_iterations + 2;

  for (std::size_t run = 0; run < 2; ++run) {
    ScriptedReader reader;
    reader.set_tables(tables);
    const trace::WarpHandle waiter = reader.add_warp(1, 0, 0);
    const trace::WarpHandle releaser = reader.add_warp(1, 0, 1);
    reader.launch_begin(0, 1, 64);
    std::vector<trace::LaneAddress> flag;
    flag.push_back(lane(0, 4096));
    std::uint32_t ordinal = 0;
    for (std::size_t i = 0; i < traced_iterations; ++i) {
      reader.instruction(waiter, poll_id, ordinal++, flag);
      reader.spinloop_operand(waiter, poll_id, 0);
      reader.instruction(waiter, test_id, ordinal++, std::vector<trace::LaneAddress>());
      reader.instruction(waiter, edge_id, ordinal++, std::vector<trace::LaneAddress>());
    }
    reader.instruction(waiter, after_id, ordinal++, std::vector<trace::LaneAddress>());
    reader.instruction(releaser, store_id, 0, flag);
    reader.spinloop_operand(releaser, store_id, 1);
    reader.launch_end(1);

    std::vector<std::pair<std::string, std::string> > extra;
    extra.push_back(std::make_pair(std::string("sm.spinloop.kind"), std::string("operand_driven")));
    if (run == 1) {
      // One event at a time and one row of budget. The batch size matters as
      // well as the budget: a batch the reader fills with four events would
      // carry warp 1's store into the SM as part of the batch that filled the
      // budget, and the condition would never be reached.
      extra.push_back(std::make_pair(std::string("replay.batch.events"), std::string("1")));
      extra.push_back(std::make_pair(std::string("replay.supply.rows_ahead"), std::string("1")));
    }
    support::ConfigTree config;
    const support::Status loaded =
        configure(run == 0 ? "replay_release_read.txt" : "replay_release_unread.txt",
                  with_overrides(replay_keys(), extra), &config);
    NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), loaded.detail());
    if (!loaded.is_ok()) {
      return;
    }

    engine::Engine engine;
    ScheduledEnvironment environment(engine, kMemoryLatency);
    ReplayDriver driver;
    const support::Status configured = driver.configure(config, environment, reader, 0);
    NVARCHSIM_CHECK_MSG(failures, configured.is_ok(), configured.detail());
    if (!configured.is_ok()) {
      return;
    }
    driver.start(engine);
    engine.run();

    NVARCHSIM_CHECK(failures, driver.finished());
    if (run == 0) {
      NVARCHSIM_CHECK_MSG(failures, driver.fault().is_ok(), driver.fault().detail());
      NVARCHSIM_CHECK(failures, driver.delivery_stats().rows_delivered == container_rows);
      NVARCHSIM_CHECK(failures, environment.releases() == 1);
      NVARCHSIM_CHECK(failures, driver.stats().value(SmStats::kSpinloopReleasesObserved) == 1);
      NVARCHSIM_CHECK(failures, driver.stats().value(SmStats::kSpinloopUnreleasedFailures) == 0);
      continue;
    }

    NVARCHSIM_CHECK(failures, !driver.fault().is_ok());
    NVARCHSIM_CHECK(failures, driver.fault().identifier() ==
                                  std::string(support::diagnostic_id::kTraceSupplyExhausted));
    // The budget and the warp, which is what spec-03 section 8 requires the
    // detail to carry: the bound that was reached, by the name a run states it
    // under, and the warp that cannot leave the state it is in.
    NVARCHSIM_CHECK(failures, driver.fault().detail().find("replay.supply.rows_ahead = 1") !=
                                  std::string::npos);
    NVARCHSIM_CHECK(failures, driver.fault().detail().find("warp 0 of cta (0,0,0)") !=
                                  std::string::npos);
    // The store never reached the SM, so the release was never published and
    // the run stopped short of the container.
    NVARCHSIM_CHECK(failures, driver.delivery_stats().rows_delivered < container_rows);
    NVARCHSIM_CHECK(failures, environment.releases() == 0);
    // Neither of the two conditions that could have ended this run by counting
    // instead of deciding: the spinloop's extra-iteration bound is 1024 and the
    // decision must come first, and the supply was never blocked by a delivery
    // it could not place, which is the other reason a run ends early.
    NVARCHSIM_CHECK(failures, driver.stats().value(SmStats::kSpinloopUnreleasedFailures) == 0);
    NVARCHSIM_CHECK(failures, driver.stats().value(SmStats::kSpinloopInstructionsReissued) <
                                  3 * 1024);
    NVARCHSIM_CHECK(failures, driver.supply_stats().cycles_blocked == 0);
  }
}

// One warp handle answered from a table the caller owns. model_seam.h's
// WarpKeySource is what a reader answers for the driver; here it is answered
// directly, because this row is about the seam class and not about a reader.
class FixedWarpKeys : public model::WarpKeySource {
 public:
  FixedWarpKeys() {}

  trace::WarpKey warp_key_of(trace::WarpHandle handle) const override {
    trace::WarpKey key;
    key.launch_seq = 0;
    key.cta[0] = 0;
    key.cta[1] = 0;
    key.cta[2] = 0;
    key.warp_in_cta = static_cast<std::uint16_t>(handle);
    return key;
  }
};

void the_seam_rejects_an_unregistered_trace_target(Failures& failures) {
  Program program;
  trace::StaticTables tables = program.tables();
  tables.target_id = 0;

  support::ConfigTree config;
  const support::Status loaded = configure("replay_seam_invalid_target.txt", replay_keys(), &config);
  NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), loaded.detail());
  if (!loaded.is_ok()) {
    return;
  }

  engine::Engine engine;
  ScheduledEnvironment environment(engine, kMemoryLatency);
  model::SmCore core(engine, environment, config);
  FixedWarpKeys warps;
  core.bind_trace(tables, warps);

  trace::TraceEvent event = {};
  event.kind = trace::EventKind::LaunchBegin;
  trace::EventBatch batch = {};
  batch.events = &event;
  batch.event_capacity = 1;
  batch.event_count = 1;

  NVARCHSIM_CHECK(failures, core.deliver(event, batch) == model::DeliveryResult::Dropped);
  NVARCHSIM_CHECK(failures, core.stats().value(SmStats::kSeamEventsUndeliverable) == 1);
}

// The seam class placing an event on its own, with no driver in front of it.
//
// Every other row here reaches the SM through ReplayDriver, which holds the
// reader, the tables and the batch. This one holds none of them: it binds what
// spec-00 section 5.4 says is bound once, hands deliver an event and the batch
// that event indexes, and requires the instruction to issue. It is the only
// place the declared seam member is the thing under test, so it is what fails
// if a later change moves a resolution step out of SmCore and into the driver
// -- which would leave the seam declaring a member that cannot do its own job,
// the state Stage 4 integration found it in.
void the_seam_class_places_an_event_with_its_batch(Failures& failures) {
  Program program;
  const std::uint32_t add = program.add(arithmetic(kOpcodeFfma, 1));
  const trace::StaticTables tables = program.tables();

  support::ConfigTree config;
  const support::Status loaded = configure("replay_seam.txt", replay_keys(), &config);
  NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), loaded.detail());
  if (!loaded.is_ok()) {
    return;
  }

  engine::Engine engine;
  ScheduledEnvironment environment(engine, kMemoryLatency);
  model::SmCore core(engine, environment, config);
  FixedWarpKeys warps;
  core.bind_trace(tables, warps);

  trace::TraceEvent events[3];
  events[0].kind = trace::EventKind::LaunchBegin;
  events[0].launch_begin.function_id = 0;
  events[0].launch_begin.launch_seq = 0;
  events[0].launch_begin.grid[0] = 1;
  events[0].launch_begin.grid[1] = 1;
  events[0].launch_begin.grid[2] = 1;
  events[0].launch_begin.block[0] = 32;
  events[0].launch_begin.block[1] = 1;
  events[0].launch_begin.block[2] = 1;
  events[0].launch_begin.shared_bytes = 0;
  events[0].launch_begin.stream = 0;

  events[1].kind = trace::EventKind::Instruction;
  events[1].instruction.warp = 0;
  events[1].instruction.static_id = add;
  events[1].instruction.warp_ordinal = 0;
  events[1].instruction.active_mask = 0xFFFFFFFFu;
  events[1].instruction.predicate_mask = 0xFFFFFFFFu;
  events[1].instruction.addr_first = 0;
  events[1].instruction.addr_count = 0;

  // The end of the stream is an event like the others. Without it the warp
  // stays resident, the SM keeps scheduling and the run does not end, which is
  // spec-03 section 3's termination rule and not a property of this row.
  events[2].kind = trace::EventKind::LaunchEnd;
  events[2].launch_end.launch_seq = 0;

  trace::EventBatch batch;
  batch.events = events;
  batch.event_capacity = 3;
  batch.event_count = 3;
  batch.addrs = nullptr;
  batch.addr_capacity = 0;
  batch.addr_count = 0;
  batch.operands = nullptr;
  batch.operand_capacity = 0;
  batch.operand_count = 0;

  for (std::size_t i = 0; i < batch.event_count; ++i) {
    NVARCHSIM_CHECK(failures, core.deliver(events[i], batch) == model::DeliveryResult::Accepted);
  }
  engine.run();

  NVARCHSIM_CHECK(failures, core.stats().value(SmStats::kSeamEventsUndeliverable) == 0);
  NVARCHSIM_CHECK(failures, core.stats().value(SmStats::kIssuedInstructions) == 1);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) {
    std::fprintf(stderr,
                 "usage: %s <config/sm_core.txt> <config/sm_replay.txt> "
                 "<config/tensor_pipe.txt> <scratch-dir>\n",
                 argv[0]);
    return 2;
  }
  g_sm_config = argv[1];
  g_replay_config = argv[2];
  g_tensor_config = argv[3];
  g_scratch = argv[4];

  Failures failures;
  a_scripted_launch_runs_to_the_end(failures);
  the_supply_budget_changes_no_count(failures);
  a_load_reaches_the_environment_with_its_addresses(failures);
  a_second_cta_is_counted_and_not_run(failures);
  a_refused_cta_ends_the_run(failures);
  a_budget_that_cannot_reach_the_release_names_it(failures);
  the_seam_rejects_an_unregistered_trace_target(failures);
  the_seam_class_places_an_event_with_its_batch(failures);
  return failures.report("model/replay-driver");
}
