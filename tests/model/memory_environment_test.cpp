// The environment behaviour that a fidelity swap must not change, and the two
// fidelity registries.
//
// What is checked here is what nothing else in the system reveals. An access
// that becomes N line requests completes once, carrying the token the submitter
// chose, after the last line: a model that completed at the first arrival
// produces plausible cycle counts for every coalesced access and understates
// every divergent one, which no counter and no aggregate would show. The
// pending request table's exhaustion appears through would_accept and never as
// a rejected submit, which is the protocol spec-05 section 3 fixes and which a
// caller cannot recover from if it is broken. And both registries answer with
// their whole name set, with the two names this stage declares and does not
// build refusing by identifier rather than by absence, which is the property
// that makes a Stage 6 configuration fail decidably today instead of reading as
// a typo.

#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "check.h"
#include "engine/engine_seam.h"
#include "model/memory_environment.h"
#include "support/config_tree.h"
#include "support/diagnostic.h"
#include "trace/trace_seam.h"

namespace {

using nvarchsim::engine::Cycle;
using nvarchsim::engine::StatisticsReport;
using nvarchsim::model::AddressRegisterKind;
using nvarchsim::model::CtaDescriptor;
using nvarchsim::model::CtaSlot;
using nvarchsim::model::LatencyRow;
using nvarchsim::model::LatencyTable;
using nvarchsim::model::MemoryAccess;
using nvarchsim::model::MemoryCompletion;
using nvarchsim::model::MemoryCompletionSink;
using nvarchsim::model::MemoryFidelityRegistry;
using nvarchsim::model::MemoryModel;
using nvarchsim::model::MemoryParams;
using nvarchsim::model::RequestToken;
using nvarchsim::model::SingleClientEnvironment;
using nvarchsim::model::SmEnvironment;
using nvarchsim::model::SmEnvironmentRegistry;
using nvarchsim::model::SpinloopReleaseMap;
using nvarchsim::model::TwoLevelMemory;
using nvarchsim::model::TwoLevelMemoryState;
using nvarchsim::model::kNoAsyncGroup;
using nvarchsim::model::load_memory_params;
using nvarchsim::support::ConfigTree;
using nvarchsim::support::Status;
using nvarchsim::test::Failures;

namespace trace = nvarchsim::trace;

bool identifier_is(const Status& status, const char* expected) {
  return !status.is_ok() && std::string(status.identifier()) == std::string(expected);
}

void write_file(const std::string& path, const std::string& text) {
  std::ofstream out(path.c_str());
  out << text;
}

bool write_mshr_one_structure(const std::string& source_path,
                              const std::string& destination_path) {
  std::ifstream source(source_path.c_str());
  std::ofstream destination(destination_path.c_str());
  std::string line;
  bool replaced_l1 = false;
  bool replaced_l2 = false;
  while (std::getline(source, line)) {
    if (line.find("memory.l1.mshr_entries =") == 0) {
      destination << "memory.l1.mshr_entries = 1\n";
      replaced_l1 = true;
    } else if (line.find("memory.l2.mshr_entries_per_partition =") == 0) {
      destination << "memory.l2.mshr_entries_per_partition = 1\n";
      replaced_l2 = true;
    } else {
      destination << line << "\n";
    }
  }
  destination.close();
  return !source.bad() && static_cast<bool>(destination) && replaced_l1 &&
         replaced_l2;
}

bool write_two_way_l2_structure(const std::string& source_path,
                                const std::string& destination_path) {
  std::ifstream source(source_path.c_str());
  std::ofstream destination(destination_path.c_str());
  std::string line;
  bool replaced_partitions = false;
  bool replaced_capacity = false;
  bool replaced_sets = false;
  bool replaced_ways = false;
  bool replaced_dram = false;
  while (std::getline(source, line)) {
    if (line.find("memory.l2.partitions =") == 0) {
      destination << "memory.l2.partitions = 1\n";
      replaced_partitions = true;
    } else if (line.find("memory.l2.capacity_bytes =") == 0) {
      destination << "memory.l2.capacity_bytes = 256\n";
      replaced_capacity = true;
    } else if (line.find("memory.l2.sets_per_partition =") == 0) {
      destination << "memory.l2.sets_per_partition = 1\n";
      replaced_sets = true;
    } else if (line.find("memory.l2.associativity =") == 0) {
      destination << "memory.l2.associativity = 2\n";
      replaced_ways = true;
    } else if (line.find("memory.dram.partitions =") == 0) {
      destination << "memory.dram.partitions = 1\n";
      replaced_dram = true;
    } else {
      destination << line << "\n";
    }
  }
  destination.close();
  return !source.bad() && static_cast<bool>(destination) &&
         replaced_partitions && replaced_capacity && replaced_sets &&
         replaced_ways && replaced_dram;
}

bool names_are(const std::vector<std::string>& names, const char* const* expected,
               std::size_t count) {
  if (names.size() != count) {
    return false;
  }
  for (std::size_t i = 0; i < count; ++i) {
    if (names[i] != std::string(expected[i])) {
      return false;
    }
  }
  return true;
}

struct Record {
  Cycle cycle;
  RequestToken token;
  std::uint32_t lines;
  Cycle issued;
};

class RecordingSink : public MemoryCompletionSink {
 public:
  RecordingSink() : records() {}

  void on_memory_complete(Cycle now, const MemoryCompletion& completion) override {
    Record record;
    record.cycle = now;
    record.token = completion.token;
    record.lines = completion.lines;
    record.issued = completion.issued;
    records.push_back(record);
  }

  std::vector<Record> records;
};

class RecordingFaultSink : public nvarchsim::model::EnvironmentFaultSink {
 public:
  RecordingFaultSink() : status() {}

  void on_environment_fault(const Status& value) override { status = value; }

  Status status;
};

// The shipped structure and the shipped latency table, plus the two selections
// a run makes. Neither memory.a1.hash nor memory.kind is defined by any shipped
// file, so this composition is also what proves they are still selectable:
// support::load_config refuses a key defined twice, and a default added to a
// layer file would fail here rather than silently taking effect.
struct Fixture {
  ConfigTree tree;
  MemoryParams params;
  LatencyTable table;
};

std::string g_target;

Status load_fixture(const std::string& structure, const std::string& latency,
                    const std::string& run_path, const std::string& run_text, Fixture* out) {
  write_file(run_path, run_text);

  std::vector<std::string> paths;
  if (!g_target.empty()) {
    paths.push_back(g_target);
  }
  paths.push_back(structure);
  paths.push_back(latency);
  paths.push_back(run_path);

  Status status = nvarchsim::support::load_config(paths, &out->tree);
  if (!status.is_ok()) {
    return status;
  }
  status = load_memory_params(out->tree, &out->params);
  if (!status.is_ok()) {
    return status;
  }
  return out->table.load(out->tree);
}

// One engine, one environment, one sink, torn down together. The environment is
// constructed directly rather than through the registry because these checks
// read statistics, and SmEnvironment declares no statistics member; the registry
// path is checked separately, below.
class Harness {
 public:
  Harness(const Fixture& fixture, Status* status) : engine(), sink(), environment() {
    MemoryFidelityRegistry fidelities;
    std::unique_ptr<MemoryModel> model;
    *status = fidelities.create(fixture.tree, &model);
    if (!status->is_ok()) {
      return;
    }
    environment.reset(
        new SingleClientEnvironment(engine, fixture.params, fixture.table, std::move(model)));
    environment->attach(0, &sink);
  }

  nvarchsim::engine::Engine engine;
  RecordingSink sink;
  std::unique_ptr<SingleClientEnvironment> environment;  // destroyed before the two above
};

MemoryAccess make_access(RequestToken token, trace::MemorySpace space,
                         const trace::LaneAddress* lanes, std::uint16_t lane_count,
                         std::uint8_t width_log2 = 4 /* 128 bits */) {
  MemoryAccess access;
  access.token = token;
  access.sm_id = 0;
  access.sub_core = 0;
  access.static_id = 3;
  access.space = space;
  access.kind = trace::AccessKind::Load;
  access.width_log2 = width_log2;
  access.async_group = kNoAsyncGroup;
  access.address_register = AddressRegisterKind::Regular;
  access.executing_mask = 0xFFFFFFFFu;
  access.lanes = lanes;
  access.lane_count = lane_count;
  return access;
}

// Lane i in its own line of the shipped 128-byte geometry. For shared this is
// also the worst bank case: every offset is a multiple of 128, so every lane
// falls in bank 0 with a distinct word.
void one_line_per_lane(trace::LaneAddress* lanes) {
  for (std::size_t i = 0; i < 32; ++i) {
    lanes[i].lane = static_cast<std::uint8_t>(i);
    lanes[i].allocation_id = 1;
    lanes[i].offset = static_cast<std::uint64_t>(i) * 128;
  }
}

void all_lanes_one_line(trace::LaneAddress* lanes) {
  for (std::size_t i = 0; i < 32; ++i) {
    lanes[i].lane = static_cast<std::uint8_t>(i);
    lanes[i].allocation_id = 1;
    // Eight distinct 16-byte values fit in one 128-byte line; four lanes read
    // each value. A stride of four bytes would put the last 128-bit access
    // across the line boundary.
    lanes[i].offset = static_cast<std::uint64_t>(i % 8) * 16;
  }
}

// spec-05 section 3's completion rule and section 6's access port, read as the
// difference between two accesses that differ only in how their lanes coalesce.
void check_completion_after_last_line(Failures& failures, const Fixture& fixture) {
  LatencyRow row;
  const Status found = fixture.table.lookup(trace::MemorySpace::Global, trace::AccessKind::Load, 4,
                                            AddressRegisterKind::Regular, &row);
  NVARCHSIM_CHECK_MSG(failures, found.is_ok(), found.detail());
  if (!found.is_ok()) {
    return;
  }

  trace::LaneAddress lanes[32];

  Status divergent_built;
  Harness divergent(fixture, &divergent_built);
  NVARCHSIM_CHECK_MSG(failures, divergent_built.is_ok(), divergent_built.detail());
  if (!divergent_built.is_ok()) {
    return;
  }
  one_line_per_lane(lanes);
  NVARCHSIM_CHECK(failures, divergent.environment->would_accept(0));
  const Status divergent_submit =
      divergent.environment->submit(make_access(0x1234, trace::MemorySpace::Global, lanes, 32));
  NVARCHSIM_CHECK_MSG(failures, divergent_submit.is_ok(), divergent_submit.detail());
  divergent.engine.run();

  Status coalesced_built;
  Harness coalesced(fixture, &coalesced_built);
  NVARCHSIM_CHECK_MSG(failures, coalesced_built.is_ok(), coalesced_built.detail());
  if (!coalesced_built.is_ok()) {
    return;
  }
  all_lanes_one_line(lanes);
  const Status coalesced_submit =
      coalesced.environment->submit(make_access(0x1234, trace::MemorySpace::Global, lanes, 32));
  NVARCHSIM_CHECK_MSG(failures, coalesced_submit.is_ok(), coalesced_submit.detail());
  coalesced.engine.run();

  NVARCHSIM_CHECK(failures, divergent.sink.records.size() == 1);
  NVARCHSIM_CHECK(failures, coalesced.sink.records.size() == 1);
  if (divergent.sink.records.size() != 1 || coalesced.sink.records.size() != 1) {
    return;
  }

  // One entry, N requests, one completion carrying the submitter's token.
  NVARCHSIM_CHECK(failures, divergent.sink.records[0].token == 0x1234);
  NVARCHSIM_CHECK(failures, divergent.sink.records[0].lines == 32);
  NVARCHSIM_CHECK(failures, coalesced.sink.records[0].lines == 1);
  NVARCHSIM_CHECK(failures, divergent.sink.records[0].issued == 0);
  NVARCHSIM_CHECK(failures, divergent.environment->stats().accesses.value() == 1);
  NVARCHSIM_CHECK(failures, divergent.environment->stats().line_requests.value() == 32);

  // The completion waits for the last line. The port takes one line every
  // line_bytes / l1_port_bytes_per_cycle cycles, so the thirty-second line is
  // accepted that many times thirty-one cycles after the first and the two
  // completions are exactly that far apart. Completing at the first arrival
  // would make this difference zero.
  const Cycle interval = fixture.params.line_bytes / fixture.params.l1_port_bytes_per_cycle;
  NVARCHSIM_CHECK(failures, coalesced.sink.records[0].cycle == row.raw);
  NVARCHSIM_CHECK(failures, divergent.sink.records[0].cycle == coalesced.sink.records[0].cycle +
                                                                  interval * 31);
}

// The bank conflict has to reach the completion. It is computed in the
// coalescer, which its own check covers; what is unobservable elsewhere is
// whether the environment applies it, because a dropped serialisation still
// produces a completion at a plausible cycle.
void check_shared_conflict_reaches_the_completion(Failures& failures, const Fixture& fixture) {
  LatencyRow row;
  const Status found = fixture.table.lookup(trace::MemorySpace::Shared, trace::AccessKind::Load, 4,
                                            AddressRegisterKind::Regular, &row);
  NVARCHSIM_CHECK_MSG(failures, found.is_ok(), found.detail());
  if (!found.is_ok()) {
    return;
  }

  Status built;
  Harness harness(fixture, &built);
  NVARCHSIM_CHECK_MSG(failures, built.is_ok(), built.detail());
  if (!built.is_ok()) {
    return;
  }

  trace::LaneAddress lanes[32];
  one_line_per_lane(lanes);
  const Status submitted =
      harness.environment->submit(make_access(0x77, trace::MemorySpace::Shared, lanes, 32));
  NVARCHSIM_CHECK_MSG(failures, submitted.is_ok(), submitted.detail());
  harness.engine.run();

  NVARCHSIM_CHECK(failures, harness.sink.records.size() == 1);
  if (harness.sink.records.size() != 1) {
    return;
  }

  // Thirty-two lanes in one bank is a thirty-two-phase conflict. The section 4
  // row already contains one phase and the measured shared port takes two
  // cycles per phase, so the other thirty-one add sixty-two cycles.
  NVARCHSIM_CHECK(failures, harness.sink.records[0].lines == 1);
  NVARCHSIM_CHECK(failures, harness.environment->stats().line_requests.value() == 1);
  NVARCHSIM_CHECK(failures, harness.environment->stats().shared_bank_phases.value() == 32);
  NVARCHSIM_CHECK(failures, harness.sink.records[0].cycle == row.raw + 62);
}

// The same access under two fidelities. Everything above the coalescer is one
// implementation, so the token and the line count are identical and only the
// cycle differs: that is what makes a run under null a measurement of spec-04's
// pipeline rather than a different simulator.
void check_fidelity_substitution(Failures& failures, const Fixture& fixed,
                                 const Fixture& null_fixture) {
  trace::LaneAddress lanes[32];
  one_line_per_lane(lanes);

  Status fixed_built;
  Harness fixed_harness(fixed, &fixed_built);
  NVARCHSIM_CHECK_MSG(failures, fixed_built.is_ok(), fixed_built.detail());

  Status null_built;
  Harness null_harness(null_fixture, &null_built);
  NVARCHSIM_CHECK_MSG(failures, null_built.is_ok(), null_built.detail());
  if (!fixed_built.is_ok() || !null_built.is_ok()) {
    return;
  }

  static_cast<void>(fixed_harness.environment->submit(
      make_access(0x9, trace::MemorySpace::Global, lanes, 32)));
  static_cast<void>(
      null_harness.environment->submit(make_access(0x9, trace::MemorySpace::Global, lanes, 32)));
  fixed_harness.engine.run();
  null_harness.engine.run();

  NVARCHSIM_CHECK(failures, fixed_harness.sink.records.size() == 1);
  NVARCHSIM_CHECK(failures, null_harness.sink.records.size() == 1);
  if (fixed_harness.sink.records.size() != 1 || null_harness.sink.records.size() != 1) {
    return;
  }

  NVARCHSIM_CHECK(failures,
                  fixed_harness.sink.records[0].token == null_harness.sink.records[0].token);
  NVARCHSIM_CHECK(failures,
                  fixed_harness.sink.records[0].lines == null_harness.sink.records[0].lines);
  NVARCHSIM_CHECK(failures, null_harness.sink.records[0].cycle == 0);
  NVARCHSIM_CHECK(failures, fixed_harness.sink.records[0].cycle > 0);
}

// The constant path reaches the L0 VL cache. What the caches do is checked
// where they are defined; what is checked here is that submit consults them,
// because a constant access that skipped them would still complete at a
// plausible cycle and would report no miss at all.
void check_constant_path(Failures& failures, const Fixture& fixture) {
  LatencyRow row;
  const Status found = fixture.table.lookup(trace::MemorySpace::Constant, trace::AccessKind::Load,
                                            2, AddressRegisterKind::Regular, &row);
  NVARCHSIM_CHECK_MSG(failures, found.is_ok(), found.detail());
  if (!found.is_ok()) {
    return;
  }

  Status built;
  Harness harness(fixture, &built);
  NVARCHSIM_CHECK_MSG(failures, built.is_ok(), built.detail());
  if (!built.is_ok()) {
    return;
  }

  trace::LaneAddress lane;
  lane.lane = 0;
  lane.allocation_id = 3;  // the constant bank
  lane.offset = 0;

  const Status first =
      harness.environment->submit(make_access(0x1, trace::MemorySpace::Constant, &lane, 1, 2));
  NVARCHSIM_CHECK_MSG(failures, first.is_ok(), first.detail());
  harness.engine.run();

  const Cycle warm_from = harness.engine.now();
  const Status second =
      harness.environment->submit(make_access(0x2, trace::MemorySpace::Constant, &lane, 1, 2));
  NVARCHSIM_CHECK_MSG(failures, second.is_ok(), second.detail());
  harness.engine.run();

  NVARCHSIM_CHECK(failures, harness.sink.records.size() == 2);
  if (harness.sink.records.size() != 2) {
    return;
  }

  // The first reference misses both levels and pays both penalties on top of
  // the section 4 row; the second finds the line resident and pays the row
  // alone.
  NVARCHSIM_CHECK(failures, harness.sink.records[0].cycle ==
                                row.raw + fixture.params.constant_l0_miss_penalty_cycles +
                                    fixture.params.constant_l1_miss_penalty_cycles);
  NVARCHSIM_CHECK(failures, harness.sink.records[1].cycle - warm_from == row.raw);
}

// spec-05 section 3: exhaustion is back pressure and never a rejected submit.
void check_prt_exhaustion_is_back_pressure(Failures& failures, const Fixture& fixture) {
  Status built;
  Harness harness(fixture, &built);
  NVARCHSIM_CHECK_MSG(failures, built.is_ok(), built.detail());
  if (!built.is_ok()) {
    return;
  }

  trace::LaneAddress lanes[32];
  all_lanes_one_line(lanes);

  // Every submit is legal: the table has room for each. The port is busy from
  // the second one on, which is a later arrival and not a refusal, so no submit
  // here may fail.
  for (std::uint32_t i = 0; i < fixture.params.prt_entries; ++i) {
    const Status submitted =
        harness.environment->submit(make_access(i, trace::MemorySpace::Global, lanes, 32));
    NVARCHSIM_CHECK_MSG(failures, submitted.is_ok(), submitted.detail());
  }

  // Asked three times in one cycle, which is one cycle of back pressure and not
  // three: the four sub-cores of one SM ask independently.
  NVARCHSIM_CHECK(failures, !harness.environment->would_accept(0));
  NVARCHSIM_CHECK(failures, !harness.environment->would_accept(0));
  NVARCHSIM_CHECK(failures, !harness.environment->would_accept(0));
  NVARCHSIM_CHECK(failures, harness.environment->stats().prt_wait_cycles.value() == 1);

  // A submit past the bound is the one case that is refused, because the caller
  // ignored would_accept and admitting it would make the bound unobservable.
  const Status past_bound = harness.environment->submit(
      make_access(0xFFFF, trace::MemorySpace::Global, lanes, 32));
  NVARCHSIM_CHECK_MSG(
      failures,
      identifier_is(past_bound, nvarchsim::support::diagnostic_id::kAccessMalformed),
      past_bound.detail());

  harness.engine.run();
  NVARCHSIM_CHECK(failures, harness.sink.records.size() == fixture.params.prt_entries);
  NVARCHSIM_CHECK(failures, harness.environment->would_accept(0));
}

void check_cta_slot(Failures& failures, const Fixture& fixture) {
  Status built;
  Harness harness(fixture, &built);
  NVARCHSIM_CHECK_MSG(failures, built.is_ok(), built.detail());
  if (!built.is_ok()) {
    return;
  }

  CtaDescriptor request;
  request.launch_seq = 0;
  request.cta[0] = 0;
  request.cta[1] = 0;
  request.cta[2] = 0;
  request.block[0] = 128;
  request.block[1] = 1;
  request.block[2] = 1;
  request.shared_bytes = fixture.params.shared_block_optin_max_bytes;
  request.register_count = 32;

  // At the limit and not above it: sharedMemPerBlockOptin is attainable.
  CtaSlot slot;
  NVARCHSIM_CHECK(failures, harness.environment->acquire_cta_slot(request, &slot));
  NVARCHSIM_CHECK(failures, slot.sm_id == 0 && slot.slot_index == 0);

  // One resident CTA at this stage. The second is refused, and counted apart
  // from a carveout refusal because acquire_cta_slot returns bool.
  CtaSlot second;
  NVARCHSIM_CHECK(failures, !harness.environment->acquire_cta_slot(request, &second));
  NVARCHSIM_CHECK(failures, harness.environment->stats().cta_slot_refusals.value() == 1);
  NVARCHSIM_CHECK(failures, harness.environment->stats().cta_carveout_refusals.value() == 0);

  harness.environment->release_cta_slot(slot);
  NVARCHSIM_CHECK(failures, harness.environment->acquire_cta_slot(request, &second));
  harness.environment->release_cta_slot(second);

  // One byte above the limit is refused and never clamped.
  request.shared_bytes = fixture.params.shared_block_optin_max_bytes + 1;
  CtaSlot oversized;
  NVARCHSIM_CHECK(failures, !harness.environment->acquire_cta_slot(request, &oversized));
  NVARCHSIM_CHECK(failures, harness.environment->stats().cta_carveout_refusals.value() == 1);
  NVARCHSIM_CHECK(failures, harness.environment->stats().cta_slot_refusals.value() == 1);
}

void check_release_visibility(Failures& failures, const Fixture& fixture) {
  Status built;
  Harness harness(fixture, &built);
  NVARCHSIM_CHECK_MSG(failures, built.is_ok(), built.detail());
  if (!built.is_ok()) {
    return;
  }

  harness.environment->publish_release(40, 2, 256, 7);

  // Observable at the cycle the releasing access completed and not before. A
  // wait that ended earlier would be a value read before it was written.
  std::uint64_t value = 0;
  NVARCHSIM_CHECK(failures, !harness.environment->observe_release(39, 2, 256, &value));
  NVARCHSIM_CHECK(failures, harness.environment->observe_release(40, 2, 256, &value));
  NVARCHSIM_CHECK(failures, value == 7);
  NVARCHSIM_CHECK(failures, !harness.environment->observe_release(40, 2, 264, &value));
  NVARCHSIM_CHECK(failures, harness.environment->last_error().is_ok());

  // The bound, on the map itself: the shipped bound is 65536 entries and
  // reaching it through the environment would be a check of nothing but time.
  SpinloopReleaseMap map(2);
  NVARCHSIM_CHECK(failures, map.publish(1, 0, 0, 1));
  NVARCHSIM_CHECK(failures, map.publish(1, 0, 128, 2));
  NVARCHSIM_CHECK(failures, !map.publish(1, 0, 256, 3));

  // A release site executed twice is one address released twice: it overwrites,
  // consumes no entry, and is not an eviction of anything else.
  NVARCHSIM_CHECK(failures, map.publish(2, 0, 0, 9));
  NVARCHSIM_CHECK(failures, map.size() == 2);
  std::uint64_t overwritten = 0;
  NVARCHSIM_CHECK(failures, map.observe(2, 0, 0, &overwritten));
  NVARCHSIM_CHECK(failures, overwritten == 9);
}

void check_environment_fault_callback(Failures& failures, const Fixture& fixture) {
  Status built;
  Harness harness(fixture, &built);
  NVARCHSIM_CHECK_MSG(failures, built.is_ok(), built.detail());
  if (!built.is_ok()) {
    return;
  }
  RecordingFaultSink fault_sink;
  harness.environment->bind_fault_sink(&fault_sink);
  const CtaSlot invalid = {1, 0};
  harness.environment->release_cta_slot(invalid);
  NVARCHSIM_CHECK(failures,
                  !fault_sink.status.is_ok() &&
                      std::string(fault_sink.status.identifier()) ==
                      nvarchsim::support::diagnostic_id::kIntegrity);
  NVARCHSIM_CHECK(failures,
                  !harness.environment->fault().is_ok() &&
                      std::string(harness.environment->fault().identifier()) ==
                      nvarchsim::support::diagnostic_id::kIntegrity);
}

void check_two_level_uses_arrival_order(Failures& failures,
                                        const Fixture& fixture) {
  nvarchsim::engine::Engine engine;
  std::shared_ptr<TwoLevelMemoryState> state;
  const Status created = TwoLevelMemoryState::create(engine, fixture.tree, &state);
  NVARCHSIM_CHECK_MSG(failures, created.is_ok(), created.detail());
  if (!created.is_ok()) {
    return;
  }

  RecordingSink sink0;
  RecordingSink sink1;
  std::unique_ptr<MemoryModel> model0(new TwoLevelMemory(state, 0));
  std::unique_ptr<MemoryModel> model1(new TwoLevelMemory(state, 1));
  SingleClientEnvironment environment0(engine, fixture.params, fixture.table,
                                       std::move(model0));
  SingleClientEnvironment environment1(engine, fixture.params, fixture.table,
                                       std::move(model1));
  environment0.attach(0, &sink0);
  environment1.attach(1, &sink1);

  trace::LaneAddress shared_lane = {0, 0, 0};
  for (std::uint32_t i = 0; i < 8; ++i) {
    const Status submitted = environment0.submit(
        make_access(0x100 + i, trace::MemorySpace::Shared, &shared_lane, 1));
    NVARCHSIM_CHECK_MSG(failures, submitted.is_ok(), submitted.detail());
  }

  trace::LaneAddress later_lane = {0, 1, 12u * 128u};
  MemoryAccess later =
      make_access(0xA0, trace::MemorySpace::Global, &later_lane, 1);
  const Status later_submitted = environment0.submit(later);
  NVARCHSIM_CHECK_MSG(failures, later_submitted.is_ok(), later_submitted.detail());

  trace::LaneAddress earlier_lane = {0, 1, 0};
  MemoryAccess earlier =
      make_access(0xB0, trace::MemorySpace::Global, &earlier_lane, 1);
  earlier.sm_id = 1;
  const Status earlier_submitted = environment1.submit(earlier);
  NVARCHSIM_CHECK_MSG(failures, earlier_submitted.is_ok(), earlier_submitted.detail());
  engine.run();

  Cycle later_cycle = 0;
  Cycle earlier_cycle = 0;
  for (std::size_t i = 0; i < sink0.records.size(); ++i) {
    if (sink0.records[i].token == 0xA0) {
      later_cycle = sink0.records[i].cycle;
    }
  }
  for (std::size_t i = 0; i < sink1.records.size(); ++i) {
    if (sink1.records[i].token == 0xB0) {
      earlier_cycle = sink1.records[i].cycle;
    }
  }
  NVARCHSIM_CHECK(failures, earlier_cycle != 0 && later_cycle != 0);
  NVARCHSIM_CHECK(failures, earlier_cycle < later_cycle);
}

class DelayedSubmit : public nvarchsim::engine::Component {
 public:
  DelayedSubmit(SingleClientEnvironment* environment,
                const MemoryAccess& access)
      : environment_(environment), access_(access), status_() {}

  const char* name() const override { return "delayed_submit"; }

  void on_event(nvarchsim::engine::Engine&, Cycle,
                const nvarchsim::engine::EventTag&) override {
    status_ = environment_->submit(access_);
  }

  const Status& status() const { return status_; }

 private:
  SingleClientEnvironment* environment_;
  MemoryAccess access_;
  Status status_;
};

void check_two_level_does_not_join_committed_fill(Failures& failures,
                                                   const Fixture& fixture) {
  nvarchsim::engine::Engine engine;
  std::shared_ptr<TwoLevelMemoryState> state;
  const Status created = TwoLevelMemoryState::create(engine, fixture.tree, &state);
  NVARCHSIM_CHECK_MSG(failures, created.is_ok(), created.detail());
  if (!created.is_ok()) {
    return;
  }

  state->observe_memcpy(0, true, 1, 0, fixture.params.line_bytes);
  RecordingSink sink;
  std::unique_ptr<MemoryModel> model(new TwoLevelMemory(state, 0));
  SingleClientEnvironment environment(engine, fixture.params, fixture.table,
                                      std::move(model));
  environment.attach(0, &sink);

  trace::LaneAddress first_lane = {0, 1, 0};
  const Status first = environment.submit(
      make_access(0xC0, trace::MemorySpace::Global, &first_lane, 1));
  NVARCHSIM_CHECK_MSG(failures, first.is_ok(), first.detail());

  std::uint64_t l2_hit_latency = 0;
  const Status latency =
      fixture.tree.get_u64("memory.l2.hit_latency_cycles", &l2_hit_latency);
  NVARCHSIM_CHECK_MSG(failures, latency.is_ok(), latency.detail());
  if (!latency.is_ok()) {
    return;
  }
  // The first request returns from the warmed L2 after the L1 tag plus the L2
  // hit latency. Submitting after exactly the hit latency makes this
  // different-sector request finish its L1 tag in that same cycle, after the
  // first request has committed its L1 fill.
  trace::LaneAddress second_lane = {0, 1, fixture.params.sector_bytes};
  MemoryAccess second =
      make_access(0xC1, trace::MemorySpace::Global, &second_lane, 1);
  DelayedSubmit delayed(&environment, second);
  engine.schedule(l2_hit_latency, &delayed,
                  nvarchsim::engine::EventTag{1, 0});
  engine.run();
  NVARCHSIM_CHECK_MSG(failures, delayed.status().is_ok(), delayed.status().detail());

  std::uint32_t first_count = 0;
  std::uint32_t second_count = 0;
  Record second_record = {};
  for (std::size_t i = 0; i < sink.records.size(); ++i) {
    if (sink.records[i].token == 0xC0) {
      first_count += 1;
    } else if (sink.records[i].token == 0xC1) {
      second_count += 1;
      second_record = sink.records[i];
    }
  }
  NVARCHSIM_CHECK(failures, first_count == 1);
  NVARCHSIM_CHECK(failures, second_count == 1);
  NVARCHSIM_CHECK(failures,
                  second_record.cycle >= second_record.issued + l2_hit_latency);
}

std::uint64_t counter_value(const TwoLevelMemoryState& state,
                            const char* statistic) {
  StatisticsReport report;
  state.emit(report);
  const std::vector<StatisticsReport::CounterRow>& rows = report.counter_rows();
  for (std::size_t i = 0; i < rows.size(); ++i) {
    if (rows[i].component == "memory.two_level" &&
        rows[i].statistic == statistic) {
      return rows[i].value;
    }
  }
  return 0;
}

void check_mshr_capacity_waiters_progress_once(Failures& failures,
                                               const Fixture& fixture) {
  nvarchsim::engine::Engine engine;
  std::shared_ptr<TwoLevelMemoryState> state;
  const Status created = TwoLevelMemoryState::create(engine, fixture.tree, &state);
  NVARCHSIM_CHECK_MSG(failures, created.is_ok(), created.detail());
  if (!created.is_ok()) {
    return;
  }

  RecordingSink sink;
  std::unique_ptr<MemoryModel> model(new TwoLevelMemory(state, 0));
  SingleClientEnvironment environment(engine, fixture.params, fixture.table,
                                      std::move(model));
  environment.attach(0, &sink);
  std::vector<trace::LaneAddress> lanes(4);
  for (std::size_t i = 0; i < lanes.size(); ++i) {
    lanes[i] = trace::LaneAddress{
        0, 1, static_cast<std::uint64_t>(i) * fixture.params.line_bytes};
    const Status submitted = environment.submit(make_access(
        0xD0 + static_cast<RequestToken>(i), trace::MemorySpace::Global,
        &lanes[i], 1));
    NVARCHSIM_CHECK_MSG(failures, submitted.is_ok(), submitted.detail());
  }
  engine.run();

  const std::uint64_t enqueued =
      counter_value(*state, "mshr-retry-waiters-enqueued");
  const std::uint64_t woken =
      counter_value(*state, "mshr-retry-waiters-woken");
  const std::uint64_t progressed =
      counter_value(*state, "mshr-retry-waiters-progressed");
  NVARCHSIM_CHECK(failures, sink.records.size() == lanes.size());
  NVARCHSIM_CHECK(failures, enqueued > 0);
  NVARCHSIM_CHECK(failures, woken == enqueued);
  const std::uint64_t requeued =
      counter_value(*state, "mshr-retry-waiters-requeued");
  NVARCHSIM_CHECK(failures, progressed > 0 && progressed <= woken);
  NVARCHSIM_CHECK(failures, requeued == woken - progressed);
  NVARCHSIM_CHECK(failures,
                  counter_value(*state, "mshr-retry-batches") < woken);
  NVARCHSIM_CHECK(failures,
                  counter_value(*state, "mshr-retry-max-depth") >= 3);
}

void check_two_level_memcpy_subranges(Failures& failures,
                                      const Fixture& fixture) {
  nvarchsim::engine::Engine engine;
  std::shared_ptr<TwoLevelMemoryState> state;
  const Status created = TwoLevelMemoryState::create(engine, fixture.tree, &state);
  NVARCHSIM_CHECK_MSG(failures, created.is_ok(), created.detail());
  if (!created.is_ok()) {
    return;
  }

  const std::uint64_t sector_bytes = fixture.params.sector_bytes;
  const std::uint64_t line_bytes = fixture.params.line_bytes;
  state->observe_memcpy(0, true, 1, sector_bytes - 1, 2);
  const std::uint64_t dtoh_offset = line_bytes + sector_bytes + 1;
  state->observe_memcpy(0, false, 1, dtoh_offset, 1);
  NVARCHSIM_CHECK(failures,
                  counter_value(*state, "memcpy-htod-sectors-installed") == 2);
  NVARCHSIM_CHECK(failures,
                  counter_value(*state, "memcpy-dtoh-sectors-installed") == 1);

  RecordingSink sink;
  std::unique_ptr<MemoryModel> model(new TwoLevelMemory(state, 0));
  SingleClientEnvironment environment(engine, fixture.params, fixture.table,
                                      std::move(model));
  environment.attach(0, &sink);

  trace::LaneAddress copied = {0, 1, dtoh_offset};
  Status submitted = environment.submit(
      make_access(0xC2, trace::MemorySpace::Global, &copied, 1, 0));
  NVARCHSIM_CHECK_MSG(failures, submitted.is_ok(), submitted.detail());
  engine.run();
  NVARCHSIM_CHECK(failures, counter_value(*state, "l2-sector-hits") == 1);
  NVARCHSIM_CHECK(failures, counter_value(*state, "l2-sector-misses") == 0);

  trace::LaneAddress uncopied = {0, 1, 2 * line_bytes};
  submitted = environment.submit(
      make_access(0xC3, trace::MemorySpace::Global, &uncopied, 1, 0));
  NVARCHSIM_CHECK_MSG(failures, submitted.is_ok(), submitted.detail());
  engine.run();
  NVARCHSIM_CHECK(failures, counter_value(*state, "l2-sector-hits") == 1);
  NVARCHSIM_CHECK(failures, counter_value(*state, "l2-sector-misses") == 1);
}

void check_two_level_merged_store_keeps_its_service_time(
    Failures& failures, const Fixture& fixture) {
  nvarchsim::engine::Engine engine;
  std::shared_ptr<TwoLevelMemoryState> state;
  const Status created = TwoLevelMemoryState::create(engine, fixture.tree, &state);
  NVARCHSIM_CHECK_MSG(failures, created.is_ok(), created.detail());
  if (!created.is_ok()) {
    return;
  }

  RecordingSink sink;
  std::unique_ptr<MemoryModel> model(new TwoLevelMemory(state, 0));
  SingleClientEnvironment environment(engine, fixture.params, fixture.table,
                                      std::move(model));
  environment.attach(0, &sink);

  trace::LaneAddress lane = {0, 1, 0};
  const Status load_submitted = environment.submit(
      make_access(0xC4, trace::MemorySpace::Global, &lane, 1));
  NVARCHSIM_CHECK_MSG(failures, load_submitted.is_ok(), load_submitted.detail());

  MemoryAccess store = make_access(0xC5, trace::MemorySpace::Global, &lane, 1);
  store.kind = trace::AccessKind::Store;
  std::uint64_t dram_latency = 0;
  std::uint64_t l2_hit_latency = 0;
  const Status dram = fixture.tree.get_u64("memory.dram.latency_cycles", &dram_latency);
  const Status l2 = fixture.tree.get_u64("memory.l2.hit_latency_cycles", &l2_hit_latency);
  NVARCHSIM_CHECK_MSG(failures, dram.is_ok(), dram.detail());
  NVARCHSIM_CHECK_MSG(failures, l2.is_ok(), l2.detail());
  if (!dram.is_ok() || !l2.is_ok() || dram_latency <= 32) {
    return;
  }

  // The store reaches L2 while the load is waiting on DRAM, but late enough
  // that the fill can return before the store's own L2 service floor.
  DelayedSubmit delayed(&environment, store);
  engine.schedule(dram_latency - 32, &delayed, nvarchsim::engine::EventTag{1, 0});
  engine.run();
  NVARCHSIM_CHECK_MSG(failures, delayed.status().is_ok(), delayed.status().detail());

  std::uint32_t load_count = 0;
  std::uint32_t store_count = 0;
  Record store_record = {};
  for (std::size_t i = 0; i < sink.records.size(); ++i) {
    if (sink.records[i].token == 0xC4) {
      load_count += 1;
    } else if (sink.records[i].token == 0xC5) {
      store_count += 1;
      store_record = sink.records[i];
    }
  }
  NVARCHSIM_CHECK(failures, load_count == 1);
  NVARCHSIM_CHECK(failures, store_count == 1);
  NVARCHSIM_CHECK(failures,
                  store_record.cycle >= store_record.issued + l2_hit_latency);
  NVARCHSIM_CHECK(failures, counter_value(*state, "l2-mshr-merges") == 1);
}

void check_two_level_store_allocation(Failures& failures,
                                      const Fixture& fixture) {
  nvarchsim::engine::Engine engine;
  std::shared_ptr<TwoLevelMemoryState> state;
  const Status created = TwoLevelMemoryState::create(engine, fixture.tree, &state);
  NVARCHSIM_CHECK_MSG(failures, created.is_ok(), created.detail());
  if (!created.is_ok()) {
    return;
  }

  RecordingSink sink;
  std::unique_ptr<MemoryModel> model(new TwoLevelMemory(state, 0));
  SingleClientEnvironment environment(engine, fixture.params, fixture.table,
                                      std::move(model));
  environment.attach(0, &sink);

  trace::LaneAddress lane = {0, 1, 0};
  MemoryAccess store =
      make_access(0xC8, trace::MemorySpace::Global, &lane, 1);
  store.kind = trace::AccessKind::Store;
  Status submitted = environment.submit(store);
  NVARCHSIM_CHECK_MSG(failures, submitted.is_ok(), submitted.detail());
  engine.run();

  NVARCHSIM_CHECK(failures, sink.records.size() == 1);
  NVARCHSIM_CHECK(failures, counter_value(*state, "dram-requests") == 0);
  NVARCHSIM_CHECK(failures, counter_value(*state, "l1-sector-misses") == 1);
  NVARCHSIM_CHECK(failures, counter_value(*state, "l2-sector-misses") == 1);

  submitted = environment.submit(
      make_access(0xC9, trace::MemorySpace::Global, &lane, 1));
  NVARCHSIM_CHECK_MSG(failures, submitted.is_ok(), submitted.detail());
  engine.run();
  NVARCHSIM_CHECK(failures, sink.records.size() == 2);
  NVARCHSIM_CHECK(failures, counter_value(*state, "l1-sector-hits") == 1);
  NVARCHSIM_CHECK(failures, counter_value(*state, "dram-requests") == 0);

  std::uint64_t carveout = 0;
  const Status found = fixture.tree.get_u64(
      "target.shared_carveout.0.bytes", &carveout);
  NVARCHSIM_CHECK_MSG(failures, found.is_ok(), found.detail());
  std::uint32_t capacity = 0;
  if (found.is_ok()) {
    const Status configured = state->configure_l1_carveout(
        static_cast<std::uint32_t>(carveout), &capacity);
    NVARCHSIM_CHECK_MSG(failures, configured.is_ok(), configured.detail());
  }

  submitted = environment.submit(
      make_access(0xCA, trace::MemorySpace::Global, &lane, 1));
  NVARCHSIM_CHECK_MSG(failures, submitted.is_ok(), submitted.detail());
  engine.run();
  NVARCHSIM_CHECK(failures, sink.records.size() == 3);
  NVARCHSIM_CHECK(failures, counter_value(*state, "dram-requests") == 1);
  NVARCHSIM_CHECK(failures, counter_value(*state, "l1-sector-misses") == 2);
  NVARCHSIM_CHECK(failures, counter_value(*state, "l2-sector-misses") == 2);

}

void check_two_level_l1_invalidation(Failures& failures,
                                     const Fixture& fixture) {
  nvarchsim::engine::Engine engine;
  std::shared_ptr<TwoLevelMemoryState> state;
  const Status created = TwoLevelMemoryState::create(engine, fixture.tree, &state);
  NVARCHSIM_CHECK_MSG(failures, created.is_ok(), created.detail());
  if (!created.is_ok()) return;

  RecordingSink sink;
  std::unique_ptr<MemoryModel> model(new TwoLevelMemory(state, 0));
  SingleClientEnvironment environment(engine, fixture.params, fixture.table,
                                      std::move(model));
  environment.attach(0, &sink);
  trace::LaneAddress lane = {0, 1, 0};

  Status submitted = environment.submit(
      make_access(0xCB, trace::MemorySpace::Global, &lane, 1));
  NVARCHSIM_CHECK_MSG(failures, submitted.is_ok(), submitted.detail());
  engine.run();
  submitted = environment.submit(
      make_access(0xCC, trace::MemorySpace::Global, &lane, 1));
  NVARCHSIM_CHECK_MSG(failures, submitted.is_ok(), submitted.detail());
  engine.run();

  const std::uint64_t misses_before =
      counter_value(*state, "l1-sector-misses");
  const std::uint64_t l2_hits_before =
      counter_value(*state, "l2-sector-hits");
  const std::uint64_t dram_before = counter_value(*state, "dram-requests");
  environment.invalidate_l1(engine.now(), 0);
  submitted = environment.submit(
      make_access(0xCD, trace::MemorySpace::Global, &lane, 1));
  NVARCHSIM_CHECK_MSG(failures, submitted.is_ok(), submitted.detail());
  engine.run();

  NVARCHSIM_CHECK(failures, sink.records.size() == 3);
  NVARCHSIM_CHECK(failures,
                  counter_value(*state, "l1-sector-misses") ==
                      misses_before + 1);
  NVARCHSIM_CHECK(failures,
                  counter_value(*state, "l2-sector-hits") ==
                      l2_hits_before + 1);
  NVARCHSIM_CHECK(failures,
                  counter_value(*state, "dram-requests") == dram_before);
  NVARCHSIM_CHECK(failures,
                  counter_value(*state, "l1-invalidations") == 1);
  NVARCHSIM_CHECK(failures,
                  counter_value(*state, "l1-lines-invalidated") >= 1);
}

void check_two_level_exact_lru(Failures& failures, const Fixture& fixture) {
  nvarchsim::engine::Engine engine;
  std::shared_ptr<TwoLevelMemoryState> state;
  const Status created = TwoLevelMemoryState::create(engine, fixture.tree, &state);
  NVARCHSIM_CHECK_MSG(failures, created.is_ok(), created.detail());
  if (!created.is_ok()) {
    return;
  }

  const std::uint64_t line_bytes = fixture.params.line_bytes;
  state->observe_memcpy(0, true, 1, 0, line_bytes);
  state->observe_memcpy(0, true, 1, line_bytes, line_bytes);

  RecordingSink sink;
  std::unique_ptr<MemoryModel> model(new TwoLevelMemory(state, 0));
  SingleClientEnvironment environment(engine, fixture.params, fixture.table,
                                      std::move(model));
  environment.attach(0, &sink);

  trace::LaneAddress b = {0, 1, line_bytes};
  MemoryAccess store_b =
      make_access(0xE0, trace::MemorySpace::Global, &b, 1);
  store_b.kind = trace::AccessKind::Store;
  Status submitted = environment.submit(store_b);
  NVARCHSIM_CHECK_MSG(failures, submitted.is_ok(), submitted.detail());
  engine.run();

  trace::LaneAddress a = {0, 1, 0};
  submitted = environment.submit(
      make_access(0xE1, trace::MemorySpace::Global, &a, 1));
  NVARCHSIM_CHECK_MSG(failures, submitted.is_ok(), submitted.detail());
  engine.run();

  const std::uint64_t dram_before = counter_value(*state, "dram-requests");
  state->observe_memcpy(0, true, 1, 2 * line_bytes, line_bytes);
  NVARCHSIM_CHECK(failures,
                  counter_value(*state, "dram-requests") == dram_before + 1);

  std::uint64_t carveout = 0;
  const Status found = fixture.tree.get_u64(
      "target.shared_carveout.0.bytes", &carveout);
  NVARCHSIM_CHECK_MSG(failures, found.is_ok(), found.detail());
  std::uint32_t capacity = 0;
  if (!found.is_ok()) {
    return;
  }
  const Status first_reset = state->configure_l1_carveout(
      static_cast<std::uint32_t>(carveout), &capacity);
  NVARCHSIM_CHECK_MSG(failures, first_reset.is_ok(), first_reset.detail());
  if (!first_reset.is_ok()) {
    return;
  }

  const std::uint64_t hits_before = counter_value(*state, "l2-sector-hits");
  const std::uint64_t misses_before = counter_value(*state, "l2-sector-misses");
  trace::LaneAddress c = {0, 1, 2 * line_bytes};
  submitted = environment.submit(
      make_access(0xE2, trace::MemorySpace::Global, &c, 1));
  NVARCHSIM_CHECK_MSG(failures, submitted.is_ok(), submitted.detail());
  engine.run();

  const Status reset = state->configure_l1_carveout(
      static_cast<std::uint32_t>(carveout), &capacity);
  NVARCHSIM_CHECK_MSG(failures, reset.is_ok(), reset.detail());
  submitted = environment.submit(
      make_access(0xE3, trace::MemorySpace::Global, &b, 1));
  NVARCHSIM_CHECK_MSG(failures, submitted.is_ok(), submitted.detail());
  engine.run();

  NVARCHSIM_CHECK(failures,
                  counter_value(*state, "l2-sector-hits") == hits_before + 1);
  NVARCHSIM_CHECK(failures,
                  counter_value(*state, "l2-sector-misses") == misses_before + 1);
}

// The fidelity seam registries expose only implementations they can create.
void check_registries(Failures& failures, const std::string& structure,
                      const std::string& latency, const std::string& scratch) {
  const char* const memory_names[] = {"fixed_latency", "null"};
  const char* const environment_names[] = {"single_client"};

  MemoryFidelityRegistry fidelities;
  NVARCHSIM_CHECK(failures, names_are(fidelities.names(), memory_names, 2));

  nvarchsim::engine::Engine engine;
  SmEnvironmentRegistry environments(engine);
  NVARCHSIM_CHECK(failures, names_are(environments.names(), environment_names, 1));
  NVARCHSIM_CHECK(failures, names_are(environments.memory_names(), memory_names, 2));

  // two_level is owned by the full-GPU driver, which constructs one view per
  // physical SM, so these behavior tests instantiate that implementation
  // directly rather than advertising it through the one-SM registry.
  Fixture two_level;
  const Status two_level_loaded =
      load_fixture(structure, latency, scratch + "/environment-two-level.txt",
                   "memory.a1.hash = line_aligned_allocation\n"
                   "memory.kind = two_level\n"
                   "sm_environment.kind = single_client\n",
                   &two_level);
  NVARCHSIM_CHECK_MSG(failures, two_level_loaded.is_ok(), two_level_loaded.detail());

  Fixture unknown;
  const Status unknown_loaded =
      load_fixture(structure, latency, scratch + "/environment-unknown.txt",
                   "memory.a1.hash = line_aligned_allocation\n"
                   "memory.kind = plausible\n"
                   "sm_environment.kind = single_client\n",
                   &unknown);
  NVARCHSIM_CHECK_MSG(failures, unknown_loaded.is_ok(), unknown_loaded.detail());
  if (!two_level_loaded.is_ok() || !unknown_loaded.is_ok()) {
    return;
  }

  check_two_level_uses_arrival_order(failures, two_level);
  check_two_level_does_not_join_committed_fill(failures, two_level);
  check_two_level_memcpy_subranges(failures, two_level);
  check_two_level_merged_store_keeps_its_service_time(failures, two_level);
  check_two_level_store_allocation(failures, two_level);
  check_two_level_l1_invalidation(failures, two_level);

  const std::string mshr_one_path = scratch + "/memory-structure-mshr-one.txt";
  NVARCHSIM_CHECK_MSG(failures,
                      write_mshr_one_structure(structure, mshr_one_path),
                      "cannot write " + mshr_one_path);
  Fixture mshr_one;
  const Status mshr_one_loaded = load_fixture(
      mshr_one_path, latency, scratch + "/environment-mshr-one.txt",
      "memory.a1.hash = line_aligned_allocation\n"
      "memory.kind = two_level\n"
      "sm_environment.kind = single_client\n",
      &mshr_one);
  NVARCHSIM_CHECK_MSG(failures, mshr_one_loaded.is_ok(),
                      mshr_one_loaded.detail());
  if (mshr_one_loaded.is_ok()) {
    check_mshr_capacity_waiters_progress_once(failures, mshr_one);
  }

  const std::string two_way_path = scratch + "/memory-structure-two-way-l2.txt";
  NVARCHSIM_CHECK_MSG(failures,
                      write_two_way_l2_structure(structure, two_way_path),
                      "cannot write " + two_way_path);
  Fixture two_way;
  const Status two_way_loaded = load_fixture(
      two_way_path, latency, scratch + "/environment-two-way-l2.txt",
      "memory.a1.hash = line_aligned_allocation\n"
      "memory.kind = two_level\n"
      "sm_environment.kind = single_client\n",
      &two_way);
  NVARCHSIM_CHECK_MSG(failures, two_way_loaded.is_ok(),
                      two_way_loaded.detail());
  if (two_way_loaded.is_ok()) {
    check_two_level_exact_lru(failures, two_way);
  }

  std::unique_ptr<MemoryModel> model;
  const Status unknown_model = fidelities.create(unknown.tree, &model);
  NVARCHSIM_CHECK_MSG(
      failures,
      identifier_is(unknown_model, nvarchsim::support::diagnostic_id::kFactoryNameUnknown),
      unknown_model.detail());

  std::unique_ptr<SmEnvironment> environment;
  // The one combination this registry builds, through the same call.
  Fixture single_client;
  const Status single_client_loaded =
      load_fixture(structure, latency, scratch + "/environment-single-client.txt",
                   "memory.a1.hash = line_aligned_allocation\n"
                   "memory.kind = fixed_latency\n"
                   "sm_environment.kind = single_client\n",
                   &single_client);
  NVARCHSIM_CHECK_MSG(failures, single_client_loaded.is_ok(), single_client_loaded.detail());
  if (!single_client_loaded.is_ok()) {
    return;
  }
  const Status created = environments.create(single_client.tree, &environment);
  NVARCHSIM_CHECK_MSG(failures, created.is_ok(), created.detail());
  NVARCHSIM_CHECK(failures, environment.get() != nullptr);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) {
    std::fprintf(stderr,
                 "usage: %s <config/target_rtx4090.txt> <config/memory_structure.txt> "
                 "<config/memory_latency.txt> "
                 "<scratch-directory>\n",
                 argv[0]);
    return 2;
  }

  g_target = argv[1];
  const std::string structure = argv[2];
  const std::string latency = argv[3];
  const std::string scratch = argv[4];

  Failures failures;

  Fixture fixed;
  const Status fixed_loaded = load_fixture(structure, latency, scratch + "/environment-fixed.txt",
                                           "memory.a1.hash = line_aligned_allocation\n"
                                           "memory.kind = fixed_latency\n",
                                           &fixed);
  NVARCHSIM_CHECK_MSG(failures, fixed_loaded.is_ok(), fixed_loaded.detail());

  Fixture null_fixture;
  const Status null_loaded = load_fixture(structure, latency, scratch + "/environment-null.txt",
                                          "memory.a1.hash = line_aligned_allocation\n"
                                          "memory.kind = null\n",
                                          &null_fixture);
  NVARCHSIM_CHECK_MSG(failures, null_loaded.is_ok(), null_loaded.detail());

  if (fixed_loaded.is_ok() && null_loaded.is_ok()) {
    check_completion_after_last_line(failures, fixed);
    check_shared_conflict_reaches_the_completion(failures, fixed);
    check_fidelity_substitution(failures, fixed, null_fixture);
    check_constant_path(failures, fixed);
    check_prt_exhaustion_is_back_pressure(failures, fixed);
    check_cta_slot(failures, fixed);
    check_environment_fault_callback(failures, fixed);
    check_release_visibility(failures, fixed);
  }

  check_registries(failures, structure, latency, scratch);
  return failures.report("model-memory-environment");
}
