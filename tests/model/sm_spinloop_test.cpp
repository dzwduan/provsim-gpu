#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "model/sm_core.h"
#include "model/sm_spinloop.h"
#include "model/sm_stats.h"
#include "sm_test_support.h"
#include "support/config_tree.h"
#include "support/diagnostic.h"

// spec-04 section 10.4's committed rows. A trace records how many times a spin
// loop ran on the machine that produced it, and that count measures that
// machine's memory system rather than the program: replaying it makes the
// simulated exit time equal to the traced one by construction, so every
// configuration change that would have shortened or lengthened the wait
// produces no difference at all.
//
// The rows below are the two policies over one loop. Nothing else in the
// project holds the difference between them in place, and the difference is the
// mechanism: the same program, the same trace, and an exit time that the
// operand-driven policy takes from the simulated memory hierarchy.

namespace {

using nvarchsim::engine::Cycle;
using nvarchsim::model::SmPipeline;
using nvarchsim::model::SmStats;
using nvarchsim::model::WarpInstruction;
using nvarchsim::model_test::arithmetic;
using nvarchsim::model_test::blank_row;
using nvarchsim::model_test::compose_sm_config;
using nvarchsim::model_test::dynamic_row;
using nvarchsim::model_test::FixedLatencyEnvironment;
using nvarchsim::model_test::PipelineSink;
using nvarchsim::model_test::Program;
using nvarchsim::model_test::sm_run_keys;
using nvarchsim::model_test::with_overrides;
using nvarchsim::test::Failures;

constexpr std::uint32_t kOpcodeIadd3 = 45;
constexpr std::uint32_t kPollAllocation = 0;
constexpr std::uint64_t kPollOffset = 4096;
constexpr std::uint64_t kReleaseValue = 1;
constexpr Cycle kMemoryLatency = 20;
constexpr Cycle kRunLimit = 4000;

// The two memory latencies of the substitution row. They are far enough apart
// that the fixed delay ahead of the release site is several poll iterations at
// the first and under two at the second, which is where the iteration counts
// separate.
constexpr Cycle kShortLatency = 20;
constexpr Cycle kLongLatency = 100;
constexpr int kReleaseDelayRows = 24;
// Below the anomalous 12..15 band: every row here carries the yield bit clear
// in the encoding's sense, and a stall of 12 to 15 with that bit would issue
// two cycles later rather than twelve to fifteen, which would make the delay
// ahead of the release site a twelfth of what this row needs.
constexpr std::uint8_t kReleaseDelayStall = 11;

// A publication cycle later than any decision the fixture's first few
// iterations make, and earlier than the extra-iteration bound. It is the far
// end of the search for the first decision cycle and not an assertion.
constexpr Cycle kVisibilitySearchHigh = 128;

std::string g_base_config;
std::string g_tensor_config;
std::string g_scratch;

// The three rows spec-01 section 3.3 marks in a spin loop, and the first row
// past it. The loop waits on its own load, which is what makes an iteration
// cost a memory latency rather than three issue slots.
struct Loop {
  std::uint32_t poll;
  std::uint32_t test;
  std::uint32_t edge;
  std::uint32_t after;
  std::uint16_t region;
};

Loop build_loop(Program* program, std::uint8_t operand_count) {
  Loop loop;

  nvarchsim::trace::SpinloopRegion region;
  region.function_id = 0;
  region.entry_pc = 0;
  region.exit_test_pc = 16;
  region.back_edge_pc = 32;
  region.operand_count = operand_count;
  loop.region = program->add_region(region);

  nvarchsim::trace::StaticInstruction poll = blank_row();
  poll.klass = nvarchsim::trace::InstructionClass::Memory;
  poll.space = nvarchsim::trace::MemorySpace::Global;
  poll.access = nvarchsim::trace::AccessKind::Load;
  poll.access_width_log2 = 2;
  poll.write_barrier = 0;  // the flag the exit test reads
  poll.spinloop_region = loop.region;
  poll.spinloop_role = nvarchsim::model::kSpinloopRolePollLoad;
  loop.poll = program->add(poll);

  // The exit test the operand-driven policy can read is one that writes a
  // predicate; IADD3 with a carry-out predicate is such a row and is an opcode
  // this project already names, so the fixture states the shape the policy
  // selects on without inventing an identifier for it.
  nvarchsim::trace::StaticInstruction test = arithmetic(kOpcodeIadd3, 1);
  test.wait_mask = 1u << 0;
  test.dst_count = 1;
  test.dst[0].kind = nvarchsim::trace::OperandKind::PredReg;
  test.dst[0].index = 0;
  test.dst[0].width_regs = 1;
  test.dst[0].value = 0;
  test.spinloop_region = loop.region;
  test.spinloop_role = nvarchsim::model::kSpinloopRoleExitTest;
  loop.test = program->add(test);

  nvarchsim::trace::StaticInstruction edge = blank_row();
  edge.klass = nvarchsim::trace::InstructionClass::Branch;
  edge.predicate_register = 0;
  edge.branch_target_pc = 0;
  edge.spinloop_region = loop.region;
  edge.spinloop_role = nvarchsim::model::kSpinloopRoleBackEdge;
  loop.edge = program->add(edge);

  loop.after = program->add(arithmetic(kOpcodeIadd3, 1));
  return loop;
}

// The store another warp makes to the flag. It carries no region: the warp that
// releases a spin loop is not the warp that spins, which is why the release
// reaches the waiting warp through the environment and not through its stream.
std::uint32_t add_release_site(Program* program) {
  nvarchsim::trace::StaticInstruction store = blank_row();
  store.klass = nvarchsim::trace::InstructionClass::Memory;
  store.space = nvarchsim::trace::MemorySpace::Global;
  store.access = nvarchsim::trace::AccessKind::Store;
  store.access_width_log2 = 2;
  store.spinloop_role = nvarchsim::model::kSpinloopRoleReleaseSite;
  return program->add(store);
}

std::vector<std::pair<std::string, std::string> > keys(const char* policy, const char* bound) {
  std::vector<std::pair<std::string, std::string> > extra;
  extra.push_back(std::make_pair(std::string("sm.spinloop.kind"), std::string(policy)));
  extra.push_back(
      std::make_pair(std::string("sm.spinloop.extra_iteration_bound"), std::string(bound)));
  return extra;
}

// The composition alone. A row that runs the same machine many times composes
// once: repeating the load would put the config loader inside the sweep.
bool compose_only(Failures& failures, nvarchsim::support::ConfigTree* config,
                  const std::string& name,
                  const std::vector<std::pair<std::string, std::string> >& extra) {
  const std::vector<std::pair<std::string, std::string> > stated =
      with_overrides(sm_run_keys("zero_cost"), extra);
  std::vector<std::string> bases;
  bases.push_back(g_base_config);
  bases.push_back(g_tensor_config);
  const nvarchsim::support::Status composed =
      compose_sm_config(bases, g_scratch, name, stated, config);
  NVARCHSIM_CHECK_MSG(failures, composed.is_ok(), composed.detail());
  return composed.is_ok();
}

bool configure(Failures& failures, SmPipeline* pipeline, FixedLatencyEnvironment* environment,
               nvarchsim::support::ConfigTree* config, const std::string& name,
               const std::vector<std::pair<std::string, std::string> >& extra) {
  if (!compose_only(failures, config, name, extra)) {
    return false;
  }
  const nvarchsim::support::Status status =
      pipeline->configure(*config, *environment, 0, 89);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  return status.is_ok();
}

// One memory row with all thirty-two lanes on the same word. A spin loop polls
// one flag, so this is the address shape the mechanism reads lane zero of.
void supply_flag_access(SmPipeline* pipeline, const Program& program, std::uint32_t id,
                        nvarchsim::trace::WarpHandle handle, std::uint32_t* ordinal) {
  std::vector<nvarchsim::trace::LaneAddress>* lanes = pipeline->lane_store(handle);
  WarpInstruction instruction = dynamic_row(program.row(id), id, (*ordinal)++);
  instruction.lane_first = static_cast<std::uint32_t>(lanes->size());
  instruction.lane_count = 32;
  for (std::uint8_t lane = 0; lane < 32; ++lane) {
    nvarchsim::trace::LaneAddress address;
    address.lane = lane;
    address.allocation_id = kPollAllocation;
    address.offset = kPollOffset;
    lanes->push_back(address);
  }
  pipeline->supply(handle, instruction);
}

void supply_iteration(SmPipeline* pipeline, const Program& program, const Loop& loop,
                      nvarchsim::trace::WarpHandle handle, std::uint32_t* ordinal) {
  supply_flag_access(pipeline, program, loop.poll, handle, ordinal);
  pipeline->supply(handle, dynamic_row(program.row(loop.test), loop.test, (*ordinal)++));
  pipeline->supply(handle, dynamic_row(program.row(loop.edge), loop.edge, (*ordinal)++));
}

// The traced stream of a spinning warp: the iterations the hardware ran, and
// then the row it left the loop for. The row past the loop is what tells the
// mechanism the trace stopped spinning, so a fixture cannot omit it.
void supply_spinning_warp(SmPipeline* pipeline, const Program& program, const Loop& loop,
                          nvarchsim::trace::WarpHandle handle, int iterations) {
  std::uint32_t ordinal = 0;
  for (int i = 0; i < iterations; ++i) {
    supply_iteration(pipeline, program, loop, handle, &ordinal);
  }
  pipeline->supply(handle, dynamic_row(program.row(loop.after), loop.after, ordinal));
  pipeline->end_of_stream(handle);
}

Cycle run_until_idle(Failures& failures, SmPipeline* pipeline,
                     FixedLatencyEnvironment* environment) {
  Cycle now = 0;
  bool depth_matched = true;
  Cycle first_mismatch = 0;
  for (; now < kRunLimit; ++now) {
    nvarchsim::model_test::step(pipeline, environment, now);
    // These fixtures use handle 0 and optionally handle 1; a nonresident handle
    // contributes zero through the public query.
    const std::size_t per_warp = pipeline->warp_supplied_depth(0) +
                                 pipeline->warp_supplied_depth(1);
    if (depth_matched && pipeline->supplied_depth() != per_warp) {
      depth_matched = false;
      first_mismatch = now;
    }
    if (!pipeline->busy()) {
      break;
    }
  }
  NVARCHSIM_CHECK_MSG(failures, depth_matched,
                      "aggregate supplied depth first differed at cycle " +
                          std::to_string(first_mismatch));
  return now;
}

// What one run of a spinning warp reports. Two rows below run the same fixture
// many times over one varying quantity, and each of them reads the same three
// counters, so the runs return a value rather than assert inside.
struct SpinRun {
  bool ok;
  std::uint64_t simulated;
  std::uint64_t traced;
  std::uint64_t observed;
  std::uint64_t reissued;
};

SpinRun blank_run() {
  SpinRun result;
  result.ok = false;
  result.simulated = 0;
  result.traced = 0;
  result.observed = 0;
  result.reissued = 0;
  return result;
}

SpinRun collect(const SmPipeline& pipeline) {
  SpinRun result = blank_run();
  result.ok = true;
  result.simulated = pipeline.stats().value(SmStats::kSpinloopSimulatedIterations);
  result.traced = pipeline.stats().value(SmStats::kSpinloopTracedIterations);
  result.observed = pipeline.stats().value(SmStats::kSpinloopReleasesObserved);
  result.reissued = pipeline.stats().value(SmStats::kSpinloopInstructionsReissued);
  return result;
}

// One traced iteration, with the flag published at a chosen cycle and nothing
// else varying. The publication cycle stands in for the cycle a release site's
// store completed on, which is the only thing about it the waiting warp can
// see.
SpinRun run_with_release_at(Failures& failures, const nvarchsim::support::ConfigTree& config,
                            Cycle publish_at) {
  Program program;
  const Loop loop = build_loop(&program, 1);

  SmPipeline pipeline;
  FixedLatencyEnvironment environment(kMemoryLatency, 16);
  const nvarchsim::support::Status status =
      pipeline.configure(config, environment, 0, 89);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) {
    return blank_run();
  }
  PipelineSink sink(&pipeline);
  environment.attach(0, &sink);
  pipeline.set_static_tables(&program.tables());
  NVARCHSIM_CHECK(failures, pipeline.launch_warp(0, 0));

  environment.publish_release(publish_at, kPollAllocation, kPollOffset, kReleaseValue);
  supply_spinning_warp(&pipeline, program, loop, 0, 1);

  run_until_idle(failures, &pipeline, &environment);
  NVARCHSIM_CHECK(failures, !pipeline.busy());
  NVARCHSIM_CHECK_MSG(failures, pipeline.fault().is_ok(), pipeline.fault().detail());
  if (pipeline.busy() || !pipeline.fault().is_ok()) {
    return blank_run();
  }
  return collect(pipeline);
}

// One traced iteration in one warp and a release site in another, at a chosen
// memory latency. The release site is a store, so the cycle the waiting warp
// can first observe is the cycle the memory system completed that store on.
SpinRun run_with_release_site(Failures& failures, const nvarchsim::support::ConfigTree& config,
                              Cycle latency) {
  Program program;
  const Loop loop = build_loop(&program, 1);
  const std::uint32_t delay = program.add(arithmetic(kOpcodeIadd3, kReleaseDelayStall));
  const std::uint32_t release = add_release_site(&program);

  SmPipeline pipeline;
  FixedLatencyEnvironment environment(latency, 16);
  const nvarchsim::support::Status status =
      pipeline.configure(config, environment, 0, 89);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) {
    return blank_run();
  }
  PipelineSink sink(&pipeline);
  environment.attach(0, &sink);
  pipeline.set_static_tables(&program.tables());
  NVARCHSIM_CHECK(failures, pipeline.launch_warp(0, 0));
  NVARCHSIM_CHECK(failures, pipeline.launch_warp(1, 1));
  supply_spinning_warp(&pipeline, program, loop, 0, 1);

  std::uint32_t ordinal = 0;
  for (int i = 0; i < kReleaseDelayRows; ++i) {
    pipeline.supply(1, dynamic_row(program.row(delay), delay, ordinal++));
  }
  NVARCHSIM_CHECK(failures, pipeline.supply_spinloop_operand(1, release, kReleaseValue));
  supply_flag_access(&pipeline, program, release, 1, &ordinal);
  pipeline.end_of_stream(1);

  run_until_idle(failures, &pipeline, &environment);
  NVARCHSIM_CHECK(failures, !pipeline.busy());
  NVARCHSIM_CHECK_MSG(failures, pipeline.fault().is_ok(), pipeline.fault().detail());
  if (pipeline.busy() || !pipeline.fault().is_ok()) {
    return blank_run();
  }
  return collect(pipeline);
}

void the_replay_policy_runs_the_traced_count(Failures& failures) {
  Program program;
  const Loop loop = build_loop(&program, 1);

  SmPipeline pipeline;
  FixedLatencyEnvironment environment(kMemoryLatency, 16);
  nvarchsim::support::ConfigTree config;
  if (!configure(failures, &pipeline, &environment, &config, "sm_spinloop_replay.txt",
                 keys(nvarchsim::model::kSpinloopReplayTracedCount, "64"))) {
    return;
  }
  PipelineSink sink(&pipeline);
  environment.attach(0, &sink);
  pipeline.set_static_tables(&program.tables());
  NVARCHSIM_CHECK(failures, pipeline.stats().region_count() == 1);
  NVARCHSIM_CHECK(failures, pipeline.launch_warp(0, 0));

  // The flag is already released before the first cycle. This policy does not
  // read it, so the loop still runs every iteration the trace recorded: the
  // simulated exit time is the traced one whatever the memory system does.
  environment.publish_release(0, kPollAllocation, kPollOffset, kReleaseValue);
  supply_spinning_warp(&pipeline, program, loop, 0, 4);

  run_until_idle(failures, &pipeline, &environment);
  NVARCHSIM_CHECK(failures, !pipeline.busy());
  NVARCHSIM_CHECK_MSG(failures, pipeline.fault().is_ok(), pipeline.fault().detail());

  const SmStats& stats = pipeline.stats();
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kSpinloopRegionsEntered) == 1);
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kSpinloopTracedIterations) == 4);
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kSpinloopSimulatedIterations) == 4);
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kSpinloopInstructionsDrained) == 0);
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kSpinloopInstructionsReissued) == 0);
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kSpinloopReleasesObserved) == 0);
  // Every traced row reached the front end, which is what makes the count above
  // a replay of the trace and not a stage that dropped rows.
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kDecodedInstructions) == 4 * 3 + 1);
}

void the_operand_driven_policy_leaves_a_released_loop(Failures& failures) {
  Program program;
  const Loop loop = build_loop(&program, 1);

  SmPipeline pipeline;
  FixedLatencyEnvironment environment(kMemoryLatency, 16);
  nvarchsim::support::ConfigTree config;
  if (!configure(failures, &pipeline, &environment, &config, "sm_spinloop_released.txt",
                 keys(nvarchsim::model::kSpinloopOperandDriven, "64"))) {
    return;
  }
  PipelineSink sink(&pipeline);
  environment.attach(0, &sink);
  pipeline.set_static_tables(&program.tables());
  NVARCHSIM_CHECK(failures, pipeline.launch_warp(0, 0));

  // The same trace and the same four recorded iterations as the row above. The
  // flag is released before the first cycle, so the loop leaves at its first
  // decision and the three iterations the trace still holds are drained.
  environment.publish_release(0, kPollAllocation, kPollOffset, kReleaseValue);
  supply_spinning_warp(&pipeline, program, loop, 0, 4);

  run_until_idle(failures, &pipeline, &environment);
  NVARCHSIM_CHECK(failures, !pipeline.busy());
  NVARCHSIM_CHECK_MSG(failures, pipeline.fault().is_ok(), pipeline.fault().detail());

  const SmStats& stats = pipeline.stats();
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kSpinloopRegionsEntered) == 1);
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kSpinloopReleasesObserved) == 1);
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kSpinloopSimulatedIterations) == 1);
  // The traced count is what the trace says whether or not the simulation ran
  // it. A drained iteration is still an iteration the hardware ran.
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kSpinloopTracedIterations) == 4);
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kSpinloopInstructionsDrained) == 3 * 3);
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kSpinloopInstructionsReissued) == 0);
  // A drained row costs no issue slot: the three iterations left the stream
  // without reaching the front end, which is where the shortened exit time
  // comes from.
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kDecodedInstructions) == 3 + 1);

  NVARCHSIM_CHECK(failures, stats.region_count() == 1);
  if (stats.region_count() == 1) {
    NVARCHSIM_CHECK(failures, stats.region(0).traced_iterations == 4);
    NVARCHSIM_CHECK(failures, stats.region(0).simulated_iterations == 1);
    NVARCHSIM_CHECK(failures, stats.region(0).instructions_drained == 3 * 3);
  }
}

void the_operand_driven_policy_waits_for_a_release_the_trace_did_not_wait_for(Failures& failures) {
  Program program;
  const Loop loop = build_loop(&program, 1);
  const std::uint32_t delay = program.add(arithmetic(kOpcodeIadd3, 15));
  const std::uint32_t release = add_release_site(&program);

  SmPipeline pipeline;
  FixedLatencyEnvironment environment(kMemoryLatency, 16);
  nvarchsim::support::ConfigTree config;
  if (!configure(failures, &pipeline, &environment, &config, "sm_spinloop_late.txt",
                 keys(nvarchsim::model::kSpinloopOperandDriven, "64"))) {
    return;
  }
  PipelineSink sink(&pipeline);
  environment.attach(0, &sink);
  pipeline.set_static_tables(&program.tables());

  // Two warps, in two sub-cores by the rule of spec-04 section 2. The trace
  // recorded one iteration; in the simulation the release is far later than
  // that, so the loop has to be held open past the rows the trace holds.
  NVARCHSIM_CHECK(failures, pipeline.launch_warp(0, 0));
  NVARCHSIM_CHECK(failures, pipeline.launch_warp(1, 1));
  supply_spinning_warp(&pipeline, program, loop, 0, 1);

  std::uint32_t ordinal = 0;
  for (int i = 0; i < 3; ++i) {
    pipeline.supply(1, dynamic_row(program.row(delay), delay, ordinal++));
  }
  // The value the release site stores reaches the model as a SpinloopOperand
  // event and not as a register the model tracks, so it is supplied here.
  NVARCHSIM_CHECK(failures, pipeline.supply_spinloop_operand(1, release, kReleaseValue));
  supply_flag_access(&pipeline, program, release, 1, &ordinal);
  pipeline.end_of_stream(1);

  run_until_idle(failures, &pipeline, &environment);
  NVARCHSIM_CHECK(failures, !pipeline.busy());
  NVARCHSIM_CHECK_MSG(failures, pipeline.fault().is_ok(), pipeline.fault().detail());

  const SmStats& stats = pipeline.stats();
  // Published at the cycle the store completed and observed at the cycle the
  // waiting warp decided: this is the whole path the mechanism exists for, and
  // neither end of it reads the traced iteration count.
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kSpinloopReleasesPublished) == 1);
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kSpinloopReleasesObserved) == 1);
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kSpinloopTracedIterations) == 1);
  // The exact count is the simulated memory latency divided by what an
  // iteration costs, so the row states the inequality the mechanism promises
  // rather than a number the latency table would move.
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kSpinloopSimulatedIterations) > 1);
  // Every iteration past the traced one is the recorded body run again, whole.
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kSpinloopInstructionsReissued) ==
                                (stats.value(SmStats::kSpinloopSimulatedIterations) - 1) * 3);
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kSpinloopInstructionsDrained) == 0);
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kSpinloopUnreleasedFailures) == 0);
  // A reissued iteration is a load the memory hierarchy sees. A model that
  // reissued rows without submitting them would report the loop's occupancy of
  // the memory system as the traced one.
  NVARCHSIM_CHECK(failures, environment.submitted() ==
                                stats.value(SmStats::kSpinloopSimulatedIterations) + 1);
}

void the_substitution_depends_on_simulated_timing(Failures& failures) {
  nvarchsim::support::ConfigTree operand_driven;
  nvarchsim::support::ConfigTree replay;
  if (!compose_only(failures, &operand_driven, "sm_spinloop_timing_operand.txt",
                    keys(nvarchsim::model::kSpinloopOperandDriven, "64")) ||
      !compose_only(failures, &replay, "sm_spinloop_timing_replay.txt",
                    keys(nvarchsim::model::kSpinloopReplayTracedCount, "64"))) {
    return;
  }

  // One trace, four runs: two memory latencies crossed with the two policies.
  // The test double carries a single latency, so the two configurations differ
  // in the latency of every access and not only of the release site's store;
  // what the row needs is on the other side of that, which is that a longer
  // wait ahead of the release fits fewer poll iterations into it, and that the
  // count moves at all under one policy and cannot move under the other.
  const SpinRun operand_short = run_with_release_site(failures, operand_driven, kShortLatency);
  const SpinRun operand_long = run_with_release_site(failures, operand_driven, kLongLatency);
  const SpinRun replay_short = run_with_release_site(failures, replay, kShortLatency);
  const SpinRun replay_long = run_with_release_site(failures, replay, kLongLatency);
  NVARCHSIM_CHECK(failures, operand_short.ok && operand_long.ok);
  NVARCHSIM_CHECK(failures, replay_short.ok && replay_long.ok);
  if (!operand_short.ok || !operand_long.ok || !replay_short.ok || !replay_long.ok) {
    return;
  }

  std::ostringstream detail;
  detail << "operand-driven " << operand_short.simulated << " at latency " << kShortLatency
         << " and " << operand_long.simulated << " at latency " << kLongLatency << ", replay "
         << replay_short.simulated << " and " << replay_long.simulated;
  // The trace is the same in all four runs, and it is the same trace the
  // machine that produced it ran once.
  NVARCHSIM_CHECK(failures, operand_short.traced == 1);
  NVARCHSIM_CHECK(failures, operand_long.traced == 1);
  NVARCHSIM_CHECK(failures, replay_short.traced == 1);
  NVARCHSIM_CHECK(failures, replay_long.traced == 1);
  // The shorter latency is the one that fits more iterations into the wait, so
  // the direction is asserted and not only the difference: a mechanism that
  // varied the count for any other reason would satisfy an inequality.
  NVARCHSIM_CHECK_MSG(failures, operand_short.simulated > operand_long.simulated, detail.str());
  NVARCHSIM_CHECK_MSG(failures, operand_long.simulated > 1, detail.str());
  // Replay reports the traced count whatever the memory system did. This half
  // is what makes the half above a mechanism rather than a rename.
  NVARCHSIM_CHECK_MSG(failures, replay_short.simulated == replay_long.simulated, detail.str());
  NVARCHSIM_CHECK_MSG(failures, replay_short.simulated == replay_short.traced, detail.str());
  NVARCHSIM_CHECK(failures, replay_short.observed == 0 && replay_long.observed == 0);
  NVARCHSIM_CHECK(failures, operand_short.observed == 1 && operand_long.observed == 1);
}

void release_visibility_is_a_cycle_comparison(Failures& failures) {
  nvarchsim::support::ConfigTree config;
  if (!compose_only(failures, &config, "sm_spinloop_visibility.txt",
                    keys(nvarchsim::model::kSpinloopOperandDriven, "64"))) {
    return;
  }

  // The simulated count is the number of back-edge decisions the warp made
  // before one of them saw the flag, so as a function of the publication cycle
  // it is a step function that rises by one at each decision cycle. The first
  // decision cycle is the boundary this row is about. It is found and not
  // written down: it is a consequence of the fixed-latency table, the issue
  // rules and the address path, and a literal here would be a copy of all three
  // that a change to any of them would leave stale rather than break.
  const SpinRun at_zero = run_with_release_at(failures, config, 0);
  const SpinRun far = run_with_release_at(failures, config, kVisibilitySearchHigh);
  if (!at_zero.ok || !far.ok) {
    return;
  }
  NVARCHSIM_CHECK(failures, at_zero.simulated == 1);
  NVARCHSIM_CHECK(failures, far.simulated > 1);
  if (at_zero.simulated != 1 || far.simulated <= 1) {
    return;
  }

  Cycle seen = 0;                      // the first decision observes this one
  Cycle unseen = kVisibilitySearchHigh;  // the first decision does not observe this one
  while (unseen - seen > 1) {
    const Cycle middle = seen + (unseen - seen) / 2;
    const SpinRun run = run_with_release_at(failures, config, middle);
    if (!run.ok) {
      return;
    }
    if (run.simulated == 1) {
      seen = middle;
    } else {
      unseen = middle;
    }
  }

  // The boundary itself and the cycle after it, asserted on runs made at those
  // two cycles rather than inferred from the search. A release published on the
  // decision cycle is visible to that decision and the loop leaves; one
  // published a single cycle later is not, and the warp runs the whole recorded
  // body again before the next decision sees it. The cost of being one cycle
  // early is an iteration, which is why the comparison is a cycle comparison
  // and not a check that the value arrived.
  const SpinRun boundary = run_with_release_at(failures, config, seen);
  const SpinRun after = run_with_release_at(failures, config, seen + 1);
  if (!boundary.ok || !after.ok) {
    return;
  }
  std::ostringstream detail;
  detail << "first decision at cycle " << seen << ": " << boundary.simulated
         << " iterations, and at " << (seen + 1) << ": " << after.simulated;
  NVARCHSIM_CHECK_MSG(failures, boundary.simulated == 1, detail.str());
  NVARCHSIM_CHECK_MSG(failures, boundary.observed == 1, detail.str());
  NVARCHSIM_CHECK_MSG(failures, boundary.reissued == 0, detail.str());
  NVARCHSIM_CHECK_MSG(failures, after.simulated == 2, detail.str());
  NVARCHSIM_CHECK_MSG(failures, after.observed == 1, detail.str());
  // The one extra iteration is the whole recorded body, which is what makes the
  // cycle after the boundary cost an iteration and not a cycle.
  NVARCHSIM_CHECK_MSG(failures, after.reissued == 3, detail.str());
}

void the_extra_iteration_bound_ends_an_unreleased_wait(Failures& failures) {
  Program program;
  const Loop loop = build_loop(&program, 1);

  SmPipeline pipeline;
  FixedLatencyEnvironment environment(kMemoryLatency, 16);
  nvarchsim::support::ConfigTree config;
  if (!configure(failures, &pipeline, &environment, &config, "sm_spinloop_unreleased.txt",
                 keys(nvarchsim::model::kSpinloopOperandDriven, "2"))) {
    return;
  }
  PipelineSink sink(&pipeline);
  environment.attach(0, &sink);
  pipeline.set_static_tables(&program.tables());
  NVARCHSIM_CHECK(failures, pipeline.launch_warp(0, 0));

  // Nothing ever releases the flag. Without the bound the warp would spin for
  // the length of the run and the run would report a kernel that never ended.
  supply_spinning_warp(&pipeline, program, loop, 0, 1);

  const Cycle ended = run_until_idle(failures, &pipeline, &environment);
  NVARCHSIM_CHECK(failures, ended < kRunLimit);
  NVARCHSIM_CHECK(failures, !pipeline.fault().is_ok());
  NVARCHSIM_CHECK(failures, pipeline.fault().identifier() ==
                                nvarchsim::support::diagnostic_id::kSpinloopUnreleased);

  const SmStats& stats = pipeline.stats();
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kSpinloopUnreleasedFailures) == 1);
  // Two iterations past the traced one and then the failure, which is the
  // bound and not the loop's own shape.
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kSpinloopInstructionsReissued) == 2 * 3);
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kSpinloopSimulatedIterations) == 3);
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kSpinloopTracedIterations) == 1);
  if (stats.region_count() == 1) {
    NVARCHSIM_CHECK(failures, stats.region(0).unreleased_failures == 1);
  }
}

void a_region_without_operands_falls_back_and_says_so(Failures& failures) {
  Program program;
  // The container marked the loop but recorded nothing about what it waits on,
  // which is what a trace tool that does not capture spinloop operands
  // produces. The policy cannot name the exit condition and replays the traced
  // count, and the run has to be able to tell that apart from a policy that
  // decided.
  const Loop loop = build_loop(&program, 0);

  SmPipeline pipeline;
  FixedLatencyEnvironment environment(kMemoryLatency, 16);
  nvarchsim::support::ConfigTree config;
  if (!configure(failures, &pipeline, &environment, &config, "sm_spinloop_fallback.txt",
                 keys(nvarchsim::model::kSpinloopOperandDriven, "64"))) {
    return;
  }
  PipelineSink sink(&pipeline);
  environment.attach(0, &sink);
  pipeline.set_static_tables(&program.tables());
  NVARCHSIM_CHECK(failures, pipeline.launch_warp(0, 0));

  environment.publish_release(0, kPollAllocation, kPollOffset, kReleaseValue);
  supply_spinning_warp(&pipeline, program, loop, 0, 3);

  run_until_idle(failures, &pipeline, &environment);
  NVARCHSIM_CHECK(failures, !pipeline.busy());
  NVARCHSIM_CHECK_MSG(failures, pipeline.fault().is_ok(), pipeline.fault().detail());

  const SmStats& stats = pipeline.stats();
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kSpinloopFallbackNoOperands) == 3);
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kSpinloopReleasesObserved) == 0);
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kSpinloopSimulatedIterations) == 3);
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kSpinloopTracedIterations) == 3);
  if (stats.region_count() == 1) {
    NVARCHSIM_CHECK(failures, stats.region(0).fallback_no_operands == 3);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s <sm_core.txt> <config/tensor_pipe.txt> <scratch-dir>\n",
                 argv[0]);
    return 2;
  }
  g_base_config = argv[1];
  g_tensor_config = argv[2];
  g_scratch = argv[3];

  Failures failures;
  the_replay_policy_runs_the_traced_count(failures);
  the_operand_driven_policy_leaves_a_released_loop(failures);
  the_operand_driven_policy_waits_for_a_release_the_trace_did_not_wait_for(failures);
  the_substitution_depends_on_simulated_timing(failures);
  release_visibility_is_a_cycle_comparison(failures);
  the_extra_iteration_bound_ends_an_unreleased_wait(failures);
  a_region_without_operands_falls_back_and_says_so(failures);
  return failures.report("model/sm-spinloop");
}
