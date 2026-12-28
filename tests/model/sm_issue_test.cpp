#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "model/sm_arbiter.h"
#include "model/sm_core.h"
#include "model/sm_cta_barrier.h"
#include "model/sm_parameters.h"
#include "model/sm_stats.h"
#include "sm_test_support.h"
#include "support/config_tree.h"
#include "tensor_test_support.h"

// spec-04 section 11's committed rows for the front end: the sub-core a warp
// lands in, the one instruction per sub-core per cycle that follows from four
// separate schedulers, the two halves of the CGGTY policy, the cycle Control
// puts between an increment and the issue that waits on it, and the initiation
// interval binding the issue rate.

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
using nvarchsim::model_test::Program;
using nvarchsim::model_test::sm_run_keys;
using nvarchsim::model_test::with_overrides;
using nvarchsim::test::Failures;

// Opcode identifiers of spec-01 section 6, named here because the pipe a row
// occupies is what several of these fixtures select on.
constexpr std::uint32_t kOpcodeFfma = 29;
constexpr std::uint32_t kOpcodeFmul = 32;
constexpr std::uint32_t kOpcodeIadd3 = 45;
constexpr std::uint32_t kOpcodeDadd = 16;
constexpr std::uint32_t kOpcodeBra = 7;
constexpr std::uint32_t kOpcodeUldc = 93;

std::string g_base_config;
std::string g_tensor_config;
std::string g_scratch;

// Runs the pipeline one cycle at a time and returns the cycle of every issue.
// A per-cycle walk rather than a total, because the rows below are statements
// about when an instruction issued and not about how many did.
std::vector<Cycle> issue_cycles(SmPipeline& pipeline, FixedLatencyEnvironment& environment,
                                Cycle limit) {
  std::vector<Cycle> cycles;
  std::uint64_t seen = pipeline.stats().value(SmStats::kIssuedInstructions);
  for (Cycle now = 0; now < limit; ++now) {
    nvarchsim::model_test::step(&pipeline, &environment, now);
    const std::uint64_t after = pipeline.stats().value(SmStats::kIssuedInstructions);
    for (std::uint64_t i = seen; i < after; ++i) {
      cycles.push_back(now);
    }
    seen = after;
  }
  return cycles;
}

bool configure(Failures& failures, SmPipeline* pipeline, FixedLatencyEnvironment* environment,
               const char* register_file_kind,
               const std::vector<std::pair<std::string, std::string> >& extra) {
  const std::vector<std::pair<std::string, std::string> > stated =
      with_overrides(sm_run_keys(register_file_kind), extra);
  nvarchsim::support::ConfigTree config;
  std::vector<std::string> bases;
  bases.push_back(g_base_config);
  bases.push_back(g_tensor_config);
  const nvarchsim::support::Status composed =
      compose_sm_config(bases, g_scratch, "sm_issue.txt", stated, &config);
  NVARCHSIM_CHECK_MSG(failures, composed.is_ok(), composed.detail());
  if (!composed.is_ok()) {
    return false;
  }
  const nvarchsim::support::Status status =
      pipeline->configure(config, *environment, 0, 89);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  return status.is_ok();
}

void sub_core_assignment_and_issue_rate(Failures& failures) {
  // Warps 2 and 6 both satisfy id % 4 == 2, so every one of their issues must
  // be charged to sub-core 2. A model with one four-wide scheduler, or with the
  // modulo taken over the wrong identifier, spreads them.
  Program program;
  const std::uint32_t body = program.add(arithmetic(kOpcodeFfma, 1));

  SmPipeline pipeline;
  FixedLatencyEnvironment environment(200, 64);
  if (!configure(failures, &pipeline, &environment, "zero_cost",
                 std::vector<std::pair<std::string, std::string> >())) {
    return;
  }
  pipeline.set_static_tables(&program.tables());

  const std::uint32_t within_cta[] = {2, 6};
  const std::uint32_t rows_per_warp = 12;
  for (std::uint32_t w = 0; w < 2; ++w) {
    NVARCHSIM_CHECK(failures, pipeline.launch_warp(w, within_cta[w]));
    for (std::uint32_t i = 0; i < rows_per_warp; ++i) {
      NVARCHSIM_CHECK(failures, pipeline.supply(w, dynamic_row(program.row(body), body, i)));
    }
    pipeline.end_of_stream(w);
  }

  // One issue per sub-core per cycle is the ceiling four separate schedulers
  // impose, and it is checked per cycle rather than as an average because an
  // average holds under a model that issues two in one cycle and none in the
  // next.
  std::uint64_t previous[nvarchsim::model::kSubCoreCount] = {0, 0, 0, 0};
  for (Cycle now = 0; now < 2000; ++now) {
    nvarchsim::model_test::step(&pipeline, &environment, now);
    for (std::uint32_t s = 0; s < nvarchsim::model::kSubCoreCount; ++s) {
      const SmStats::Id id = static_cast<SmStats::Id>(SmStats::kIssuedSubCore0 + s);
      const std::uint64_t value = pipeline.stats().value(id);
      NVARCHSIM_CHECK(failures, value - previous[s] <= 1);
      previous[s] = value;
    }
  }

  NVARCHSIM_CHECK(failures, pipeline.stats().value(SmStats::kIssuedSubCore2) == 2 * rows_per_warp);
  NVARCHSIM_CHECK(failures, pipeline.stats().value(SmStats::kIssuedSubCore0) == 0);
  NVARCHSIM_CHECK(failures, pipeline.stats().value(SmStats::kIssuedSubCore1) == 0);
  NVARCHSIM_CHECK(failures, pipeline.stats().value(SmStats::kIssuedSubCore3) == 0);
  NVARCHSIM_CHECK(failures, pipeline.resident_warps() == 0);
}

void trace_supply_wakes_a_waiting_sub_core(Failures& failures) {
  Program program;
  const std::uint32_t body = program.add(arithmetic(kOpcodeFfma, 1));
  SmPipeline pipeline;
  FixedLatencyEnvironment environment(200, 64);
  if (!configure(failures, &pipeline, &environment, "zero_cost", {})) return;
  pipeline.set_static_tables(&program.tables());

  // All four sub-cores have residents but no local event to wake them. Their
  // blocked cycles must still be counted when the SM receives a tick.
  for (std::uint32_t w = 0; w < 4; ++w) {
    NVARCHSIM_CHECK(failures, pipeline.launch_warp(w, w));
  }
  for (Cycle now = 0; now < 8; ++now) {
    nvarchsim::model_test::step(&pipeline, &environment, now);
  }
  pipeline.finalize_statistics();
  NVARCHSIM_CHECK(failures, pipeline.skipped_sub_core_ticks() == 4 * 7);
  NVARCHSIM_CHECK(failures, pipeline.issue_cycles() == 4 * 8);
  NVARCHSIM_CHECK(failures, pipeline.stats().value(SmStats::kBlockedBufferEmpty) == 4 * 8);
  NVARCHSIM_CHECK(failures,
                  pipeline.stats().value(SmStats::kIssueCyclesNoEligibleWarp) == 4 * 8);

  // Only new supply wakes slot 2. Do not send end_of_stream until it issues.
  NVARCHSIM_CHECK(failures, pipeline.supply(2, dynamic_row(program.row(body), body, 0)));
  Cycle now = 8;
  while (now < 2000 && pipeline.stats().value(SmStats::kIssuedInstructions) == 0) {
    nvarchsim::model_test::step(&pipeline, &environment, now++);
  }
  NVARCHSIM_CHECK(failures, pipeline.stats().value(SmStats::kIssuedSubCore2) == 1);
  NVARCHSIM_CHECK(failures, pipeline.skipped_sub_core_ticks() >= 4 * 7 + 3 * (now - 8));
  for (std::uint32_t w = 0; w < 4; ++w) pipeline.end_of_stream(w);
  while (now < 3000 && pipeline.resident_warps() != 0) {
    nvarchsim::model_test::step(&pipeline, &environment, now++);
  }
  NVARCHSIM_CHECK(failures, pipeline.resident_warps() == 0);
}

void pmu_issue_taxonomy_is_observational(Failures& failures) {
  // The PMU ledger must classify the row selected by Issue without changing
  // the ordinary issue total. This fixture covers one global load, one shared
  // store and one fixed-latency FMA, which are the three shapes compared with
  // NCU in the hardware campaign.
  SmStats stats;
  nvarchsim::trace::StaticInstruction global = blank_row();
  global.klass = nvarchsim::trace::InstructionClass::Memory;
  global.space = nvarchsim::trace::MemorySpace::Global;
  global.access = nvarchsim::trace::AccessKind::Load;
  stats.count_issue(0, global);

  nvarchsim::trace::StaticInstruction shared = blank_row();
  shared.klass = nvarchsim::trace::InstructionClass::Memory;
  shared.space = nvarchsim::trace::MemorySpace::Shared;
  shared.access = nvarchsim::trace::AccessKind::Store;
  stats.count_issue(0, shared);

  stats.count_issue(0, arithmetic(kOpcodeFfma, 1));
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kIssuedInstructions) == 3);
  NVARCHSIM_CHECK(failures,
                  stats.value(SmStats::kPmuGlobalLoadInstructions) == 1);
  NVARCHSIM_CHECK(failures,
                  stats.value(SmStats::kPmuSharedStoreInstructions) == 1);
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kPmuPipeLsuInstructions) == 2);
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kPmuPipeFmaInstructions) == 1);

  SmStats physical;
  physical.count_issue(0, arithmetic(47, 1));  // IMAD -> physical FMA
  physical.count_issue(0, arithmetic(28, 1));  // FCHK -> physical XU
  physical.count_issue(0, arithmetic(79, 1));  // S2R -> LSU + ADU
  nvarchsim::trace::StaticInstruction barrier = blank_row();
  barrier.klass = nvarchsim::trace::InstructionClass::Barrier;
  barrier.base_opcode = 5;  // BAR -> physical ADU
  physical.count_issue(0, barrier);
  NVARCHSIM_CHECK(failures,
                  physical.value(SmStats::kPmuHwPipeFmaInstructions) == 1);
  NVARCHSIM_CHECK(failures,
                  physical.value(SmStats::kPmuHwPipeXuInstructions) == 1);
  NVARCHSIM_CHECK(failures,
                  physical.value(SmStats::kPmuHwPipeLsuInstructions) == 1);
  NVARCHSIM_CHECK(failures,
                  physical.value(SmStats::kPmuHwPipeAduInstructions) == 2);
}

void two_warps_in_one_sub_core_contend(Failures& failures) {
  // The same two warps, once in one sub-core and once in two. The aggregate
  // issue width is the same either way and the contention is not, which is the
  // reason an SM is modelled as four schedulers rather than one wide one.
  const std::uint32_t rows_per_warp = 16;
  Cycle finished[2] = {0, 0};
  const std::uint32_t second_warp_id[] = {4, 1};  // same sub-core, then another

  for (std::uint32_t variant = 0; variant < 2; ++variant) {
    Program program;
    const std::uint32_t body = program.add(arithmetic(kOpcodeFfma, 1));

    SmPipeline pipeline;
    FixedLatencyEnvironment environment(200, 64);
    if (!configure(failures, &pipeline, &environment, "zero_cost",
                   std::vector<std::pair<std::string, std::string> >())) {
      return;
    }
    pipeline.set_static_tables(&program.tables());

    const std::uint32_t within_cta[] = {0, second_warp_id[variant]};
    for (std::uint32_t w = 0; w < 2; ++w) {
      NVARCHSIM_CHECK(failures, pipeline.launch_warp(w, within_cta[w]));
      for (std::uint32_t i = 0; i < rows_per_warp; ++i) {
        NVARCHSIM_CHECK(failures, pipeline.supply(w, dynamic_row(program.row(body), body, i)));
      }
      pipeline.end_of_stream(w);
    }

    for (Cycle now = 0; now < 4000; ++now) {
      nvarchsim::model_test::step(&pipeline, &environment, now);
      if (pipeline.resident_warps() == 0) {
        finished[variant] = now;
        break;
      }
    }
    NVARCHSIM_CHECK(failures, finished[variant] != 0);
  }

  // Sharing a sub-core serialises the issue slot, so the shared variant needs
  // at least one extra cycle per instruction of the second warp.
  char detail[96];
  std::snprintf(detail, sizeof(detail), "shared %llu, split %llu",
                static_cast<unsigned long long>(finished[0]),
                static_cast<unsigned long long>(finished[1]));
  NVARCHSIM_CHECK_MSG(failures, finished[0] >= finished[1] + rows_per_warp, std::string(detail));
}

void cggty_is_greedy_then_youngest(Failures& failures) {
  // The policy is stateless and takes one bit per local slot. Youngest is the
  // highest slot: the paper's figure starts at W3 of W0..W3 and works downward.
  nvarchsim::model::CggtyArbiter cggty;
  const std::uint64_t eligible = 0x7;

  NVARCHSIM_CHECK(
      failures,
      cggty.select_slot(eligible, nvarchsim::model::kNoWarpSlot) == 2);
  NVARCHSIM_CHECK(failures, cggty.select_slot(eligible, 1) == 1);
  // The warp that issued last is not in the set this cycle, so the greedy half
  // does not apply and the youngest eligible one goes.
  NVARCHSIM_CHECK(failures, cggty.select_slot(eligible, 3) == 2);

  // Loose round robin is the alternative section 11 measures CGGTY against. It
  // must differ on exactly the case the greedy half exists for, or the
  // comparison measures nothing.
  nvarchsim::model::LooseRoundRobinArbiter lrr;
  NVARCHSIM_CHECK(failures, lrr.select_slot(eligible, 1) == 2);
  NVARCHSIM_CHECK(failures, lrr.select_slot(eligible, 2) == 0);

  const std::uint64_t sparse = (std::uint64_t{1} << 63) | (std::uint64_t{1} << 5);
  NVARCHSIM_CHECK(failures, cggty.select_slot(sparse, 0) == 63);
  NVARCHSIM_CHECK(failures, cggty.select_slot(sparse, 5) == 5);
  NVARCHSIM_CHECK(failures, lrr.select_slot(sparse, 5) == 63);
  NVARCHSIM_CHECK(failures, lrr.select_slot(sparse, 63) == 5);
}

void control_puts_a_cycle_between_producer_and_consumer(Failures& failures) {
  // spec-04 section 6: the dependence counter is incremented at Control and not
  // at Issue, so an increment is one cycle behind the issue that would wait on
  // it. Two adjacent instructions therefore cannot synchronise through a
  // counter unless the first stalls for more than one cycle.
  //
  // The producer's write-back is four cycles after its issue, matching the
  // measured latency. Source-read release precedes write-back within that same
  // fourth cycle, so a consumer that did observe the counter is held that long
  // and one that did not issues at the next cycle. The two outcomes are far
  // enough apart that neither reading is ambiguous.
  const std::uint8_t producer_stall[] = {1, 2};
  const Cycle expected_gap[] = {1, 4};

  for (std::uint32_t variant = 0; variant < 2; ++variant) {
    Program program;
    nvarchsim::trace::StaticInstruction produces = arithmetic(kOpcodeFfma, producer_stall[variant]);
    produces.write_barrier = 0;
    nvarchsim::trace::StaticInstruction waits = arithmetic(kOpcodeFfma, 1);
    waits.wait_mask = 0x1;
    const std::uint32_t first = program.add(produces);
    const std::uint32_t second = program.add(waits);

    SmPipeline pipeline;
    FixedLatencyEnvironment environment(200, 64);
    if (!configure(failures, &pipeline, &environment, "banked",
                   std::vector<std::pair<std::string, std::string> >())) {
      return;
    }
    pipeline.set_static_tables(&program.tables());

    NVARCHSIM_CHECK(failures, pipeline.launch_warp(0, 0));
    NVARCHSIM_CHECK(failures, pipeline.supply(0, dynamic_row(program.row(first), first, 0)));
    NVARCHSIM_CHECK(failures, pipeline.supply(0, dynamic_row(program.row(second), second, 1)));
    pipeline.end_of_stream(0);

    const std::vector<Cycle> issued = issue_cycles(pipeline, environment, 2000);
    NVARCHSIM_CHECK(failures, issued.size() == 2);
    if (issued.size() == 2) {
      char detail[96];
      std::snprintf(detail, sizeof(detail), "stall %u: gap %llu", producer_stall[variant],
                    static_cast<unsigned long long>(issued[1] - issued[0]));
      NVARCHSIM_CHECK_MSG(failures, issued[1] - issued[0] == expected_gap[variant],
                          std::string(detail));
    }
  }
}

void short_latency_waits_for_source_read_end(Failures& failures) {
  Program program;
  nvarchsim::trace::StaticInstruction produces = arithmetic(kOpcodeUldc, 2);
  produces.write_barrier = 0;
  nvarchsim::trace::StaticInstruction waits = arithmetic(kOpcodeFfma, 1);
  waits.wait_mask = 0x1;
  const std::uint32_t first = program.add(produces);
  const std::uint32_t second = program.add(waits);

  SmPipeline pipeline;
  FixedLatencyEnvironment environment(200, 64);
  if (!configure(failures, &pipeline, &environment, "zero_cost",
                 std::vector<std::pair<std::string, std::string> >())) {
    return;
  }
  pipeline.set_static_tables(&program.tables());

  NVARCHSIM_CHECK(failures, pipeline.launch_warp(0, 0));
  NVARCHSIM_CHECK(failures, pipeline.supply(0, dynamic_row(program.row(first), first, 0)));
  NVARCHSIM_CHECK(failures, pipeline.supply(0, dynamic_row(program.row(second), second, 1)));
  pipeline.end_of_stream(0);

  const std::vector<Cycle> issued = issue_cycles(pipeline, environment, 2000);
  NVARCHSIM_CHECK(failures, issued.size() == 2);
  if (issued.size() == 2) {
    // ULDC's measured two-cycle result is still bounded by the three-cycle
    // source-read window, whose exclusive end is four cycles after issue.
    NVARCHSIM_CHECK(failures, issued[1] - issued[0] == 4);
  }
}

void a_taken_immediate_branch_floors_its_warps_next_issue(Failures& failures) {
  struct Variant {
    std::uint8_t stall;
    std::uint32_t predicate_mask;
    std::uint32_t target;
    Cycle expected_gap;
  };
  const Variant variants[] = {
      {2, 0, 16, 2},                       // not taken: the ordinary control stall
      {2, 0xFFFFFFFFu, 16, 10},             // taken: the measured redirect floor
      {11, 0xFFFFFFFFu, 16, 11},            // a floor, not ten additional cycles
      {2, 0xFFFFFFFFu, 0xFFFFFFFFu, 2},     // indirect: outside the measured path
  };

  for (std::size_t variant = 0; variant < sizeof(variants) / sizeof(variants[0]); ++variant) {
    Program program;
    nvarchsim::trace::StaticInstruction branch = blank_row();
    branch.klass = nvarchsim::trace::InstructionClass::Branch;
    branch.base_opcode = kOpcodeBra;
    branch.stall_count = variants[variant].stall;
    branch.branch_target_pc = variants[variant].target;
    const std::uint32_t branch_id = program.add(branch);
    const std::uint32_t successor = program.add(arithmetic(kOpcodeFfma, 1));

    SmPipeline pipeline;
    FixedLatencyEnvironment environment(200, 64);
    if (!configure(failures, &pipeline, &environment, "zero_cost",
                   std::vector<std::pair<std::string, std::string> >())) {
      return;
    }
    pipeline.set_static_tables(&program.tables());

    NVARCHSIM_CHECK(failures, pipeline.launch_warp(0, 0));
    WarpInstruction dynamic_branch = dynamic_row(program.row(branch_id), branch_id, 0);
    dynamic_branch.predicate_mask = variants[variant].predicate_mask;
    NVARCHSIM_CHECK(failures, pipeline.supply(0, dynamic_branch));
    NVARCHSIM_CHECK(failures,
                    pipeline.supply(0, dynamic_row(program.row(successor), successor, 1)));
    pipeline.end_of_stream(0);

    const std::vector<Cycle> issued = issue_cycles(pipeline, environment, 2000);
    NVARCHSIM_CHECK(failures, issued.size() == 2);
    if (issued.size() == 2) {
      NVARCHSIM_CHECK(failures, issued[1] - issued[0] == variants[variant].expected_gap);
    }
  }
}

void the_initiation_interval_binds_the_issue_rate(Failures& failures) {
  // The integer unit is half a warp wide, so it accepts one instruction every
  // two cycles however small the stall counter is. A model that read only the
  // stall counter would issue every cycle here, which is the case section 4
  // names for the tensor pipe and which shows up on the integer pipe first.
  Program program;
  const std::uint32_t body = program.add(arithmetic(kOpcodeIadd3, 1));

  SmPipeline pipeline;
  FixedLatencyEnvironment environment(200, 64);
  if (!configure(failures, &pipeline, &environment, "zero_cost",
                 std::vector<std::pair<std::string, std::string> >())) {
    return;
  }
  pipeline.set_static_tables(&program.tables());

  NVARCHSIM_CHECK(failures, pipeline.launch_warp(0, 0));
  const std::uint32_t rows = 8;
  for (std::uint32_t i = 0; i < rows; ++i) {
    NVARCHSIM_CHECK(failures, pipeline.supply(0, dynamic_row(program.row(body), body, i)));
  }
  pipeline.end_of_stream(0);

  const std::vector<Cycle> issued = issue_cycles(pipeline, environment, 2000);
  NVARCHSIM_CHECK(failures, issued.size() == rows);
  for (std::size_t i = 1; i < issued.size(); ++i) {
    NVARCHSIM_CHECK(failures, issued[i] - issued[i - 1] == 2);
  }
  pipeline.finalize_statistics();
  NVARCHSIM_CHECK(failures, pipeline.stats().value(SmStats::kBlockedPipeBusy) > 0);
}

void specialized_opcodes_select_their_latency_and_pipe(Failures& failures) {
  std::vector<std::pair<std::string, std::string> > extra;
  extra.push_back(std::make_pair(std::string("sm.pipe.special_function.latency"),
                                 std::string("7")));
  extra.push_back(
      std::make_pair(std::string("sm.latency.opcode_106.cycles"), std::string("19")));
  extra.push_back(
      std::make_pair(std::string("sm.latency.opcode_107.cycles"), std::string("31")));
  extra.push_back(
      std::make_pair(std::string("sm.latency.opcode_108.cycles"), std::string("41")));
  extra.push_back(
      std::make_pair(std::string("sm.latency.opcode_109.cycles"), std::string("43")));
  const std::vector<std::pair<std::string, std::string> > stated =
      with_overrides(sm_run_keys("zero_cost"), extra);

  nvarchsim::support::ConfigTree config;
  const nvarchsim::support::Status composed =
      compose_sm_config(g_base_config, g_scratch, "sm_issue_mufu.txt", stated, &config);
  NVARCHSIM_CHECK_MSG(failures, composed.is_ok(), composed.detail());
  if (!composed.is_ok()) {
    return;
  }

  nvarchsim::model::SmParameters parameters;
  const nvarchsim::support::Status loaded =
      nvarchsim::model::load_sm_parameters(config, &parameters);
  NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), loaded.detail());
  if (!loaded.is_ok()) {
    return;
  }

  nvarchsim::trace::StaticInstruction row = blank_row();
  row.klass = nvarchsim::trace::InstructionClass::SpecialFunction;
  row.base_opcode = 65;
  NVARCHSIM_CHECK(failures, parameters.latency_of(row) == 7);
  row.base_opcode = 106;
  NVARCHSIM_CHECK(failures, parameters.latency_of(row) == 19);
  row.base_opcode = 107;
  NVARCHSIM_CHECK(failures, parameters.latency_of(row) == 31);
  row.klass = nvarchsim::trace::InstructionClass::FixedLatency;
  row.base_opcode = 108;
  NVARCHSIM_CHECK(failures, parameters.latency_of(row) == 41);
  NVARCHSIM_CHECK(failures,
                  nvarchsim::model::pipe_of(row) == nvarchsim::model::ExecPipe::DoublePrecision);
  row.base_opcode = 109;
  NVARCHSIM_CHECK(failures, parameters.latency_of(row) == 43);
  NVARCHSIM_CHECK(failures,
                  nvarchsim::model::pipe_of(row) == nvarchsim::model::ExecPipe::DoublePrecision);
  row.base_opcode = nvarchsim::trace::kBaseOpcodeHmnmx2;
  NVARCHSIM_CHECK(failures,
                  nvarchsim::model::pipe_of(row) == nvarchsim::model::ExecPipe::Alu);
  NVARCHSIM_CHECK(
      failures,
      parameters.latency_of(row) ==
          parameters.pipe_latency[static_cast<std::uint8_t>(
              nvarchsim::model::ExecPipe::Alu)]);
  row.base_opcode = nvarchsim::trace::kBaseOpcodeMovm;
  NVARCHSIM_CHECK(failures,
                  nvarchsim::model::pipe_of(row) ==
                      nvarchsim::model::ExecPipe::Mio);
  NVARCHSIM_CHECK(failures, parameters.latency_of(row) == 4);
  NVARCHSIM_CHECK(failures,
                  parameters.interval_of(nvarchsim::model::ExecPipe::Mio) == 1);
  row.base_opcode = nvarchsim::trace::kBaseOpcodeUp2ur;
  NVARCHSIM_CHECK(failures,
                  nvarchsim::model::pipe_of(row) ==
                      nvarchsim::model::ExecPipe::Uniform);
  NVARCHSIM_CHECK(
      failures,
      parameters.latency_of(row) ==
          parameters.pipe_latency[static_cast<std::uint8_t>(
              nvarchsim::model::ExecPipe::Uniform)]);
  row.base_opcode = nvarchsim::trace::kBaseOpcodeFset;
  NVARCHSIM_CHECK(failures,
                  nvarchsim::model::pipe_of(row) ==
                      nvarchsim::model::ExecPipe::Alu);
  NVARCHSIM_CHECK(
      failures,
      parameters.latency_of(row) ==
          parameters.pipe_latency[static_cast<std::uint8_t>(
              nvarchsim::model::ExecPipe::Alu)]);
  row.base_opcode = nvarchsim::trace::kBaseOpcodeCctlIvall;
  NVARCHSIM_CHECK(failures,
                  nvarchsim::model::pipe_of(row) ==
                      nvarchsim::model::ExecPipe::Mio);
  NVARCHSIM_CHECK(failures, parameters.latency_of(row) == 4);
  row.base_opcode = nvarchsim::trace::kBaseOpcodeUvimnmx;
  NVARCHSIM_CHECK(failures,
                  nvarchsim::model::pipe_of(row) ==
                      nvarchsim::model::ExecPipe::Uniform);
  NVARCHSIM_CHECK(
      failures,
      parameters.latency_of(row) ==
          parameters.pipe_latency[static_cast<std::uint8_t>(
              nvarchsim::model::ExecPipe::Uniform)]);
}

void cctl_ivall_invalidates_only_when_executed(Failures& failures) {
  Program program;
  nvarchsim::trace::StaticInstruction row = blank_row();
  row.klass = nvarchsim::trace::InstructionClass::FixedLatency;
  row.base_opcode = nvarchsim::trace::kBaseOpcodeCctlIvall;
  row.stall_count = 5;
  const std::uint32_t static_id = program.add(row);

  SmPipeline pipeline;
  FixedLatencyEnvironment environment(200, 64);
  if (!configure(failures, &pipeline, &environment, "zero_cost",
                 std::vector<std::pair<std::string, std::string> >())) {
    return;
  }
  pipeline.set_static_tables(&program.tables());
  NVARCHSIM_CHECK(failures, pipeline.launch_warp(0, 0));
  WarpInstruction skipped = dynamic_row(program.row(static_id), static_id, 0);
  skipped.predicate_mask = 0;
  NVARCHSIM_CHECK(failures, pipeline.supply(0, skipped));
  NVARCHSIM_CHECK(
      failures,
      pipeline.supply(0, dynamic_row(program.row(static_id), static_id, 1)));
  pipeline.end_of_stream(0);
  issue_cycles(pipeline, environment, 2000);

  NVARCHSIM_CHECK(failures, environment.invalidations() == 1);
  NVARCHSIM_CHECK(failures, pipeline.resident_warps() == 0);
}

void the_instruction_buffer_depth_is_load_bearing(Failures& failures) {
  // Three entries per warp is the smallest depth at which a warp with a fetch
  // outstanding still holds a decoded row for the scheduler to pick. At one
  // entry the same warp pays the whole fetch latency between instructions, so a
  // model that ignored the depth would report the shallow configuration's
  // throughput for every configuration.
  const std::uint32_t depth[] = {1, 3};
  Cycle finished[2] = {0, 0};

  for (std::uint32_t variant = 0; variant < 2; ++variant) {
    Program program;
    std::vector<std::uint32_t> ids;
    for (std::uint32_t i = 0; i < 24; ++i) {
      ids.push_back(program.add(arithmetic(kOpcodeFfma, 1)));
    }

    std::vector<std::pair<std::string, std::string> > extra;
    char value[16];
    std::snprintf(value, sizeof(value), "%u", depth[variant]);
    extra.push_back(std::make_pair(std::string("sm.ib_entries_per_warp"), std::string(value)));

    SmPipeline pipeline;
    FixedLatencyEnvironment environment(200, 64);
    if (!configure(failures, &pipeline, &environment, "zero_cost", extra)) {
      return;
    }
    pipeline.set_static_tables(&program.tables());

    NVARCHSIM_CHECK(failures, pipeline.launch_warp(0, 0));
    for (std::size_t i = 0; i < ids.size(); ++i) {
      NVARCHSIM_CHECK(failures, pipeline.supply(0, dynamic_row(program.row(ids[i]), ids[i],
                                                               static_cast<std::uint32_t>(i))));
    }
    pipeline.end_of_stream(0);

    for (Cycle now = 0; now < 8000; ++now) {
      nvarchsim::model_test::step(&pipeline, &environment, now);
      if (pipeline.resident_warps() == 0) {
        finished[variant] = now;
        break;
      }
    }
    NVARCHSIM_CHECK(failures, finished[variant] != 0);
  }

  NVARCHSIM_CHECK(failures, finished[1] < finished[0]);
}

void aggregate_supplied_depth_tracks_warp_rows(Failures& failures) {
  Program program;
  const std::uint32_t body = program.add(arithmetic(kOpcodeFfma, 1));

  SmPipeline pipeline;
  FixedLatencyEnvironment environment(200, 64);
  if (!configure(failures, &pipeline, &environment, "zero_cost",
                 std::vector<std::pair<std::string, std::string> >())) {
    return;
  }
  pipeline.set_static_tables(&program.tables());

  const std::uint32_t rows[] = {3, 5};
  for (std::uint32_t warp = 0; warp < 2; ++warp) {
    NVARCHSIM_CHECK(failures, pipeline.launch_warp(warp, warp));
    for (std::uint32_t i = 0; i < rows[warp]; ++i) {
      NVARCHSIM_CHECK(failures,
                      pipeline.supply(warp, dynamic_row(program.row(body), body, i)));
    }
    pipeline.end_of_stream(warp);
  }

  NVARCHSIM_CHECK(failures, pipeline.supplied_depth() == rows[0] + rows[1]);
  bool depth_matched = true;
  Cycle first_mismatch = 0;
  for (Cycle now = 0; now < 2000 && pipeline.busy(); ++now) {
    nvarchsim::model_test::step(&pipeline, &environment, now);
    const std::size_t per_warp = pipeline.warp_supplied_depth(0) +
                                 pipeline.warp_supplied_depth(1);
    if (depth_matched && pipeline.supplied_depth() != per_warp) {
      depth_matched = false;
      first_mismatch = now;
    }
  }
  NVARCHSIM_CHECK_MSG(failures, depth_matched,
                      "aggregate supplied depth first differed at cycle " +
                          std::to_string(first_mismatch));
  NVARCHSIM_CHECK(failures, !pipeline.busy());
  NVARCHSIM_CHECK(failures, pipeline.supplied_depth() == 0);
}

void the_register_file_cache_is_reached_through_issue(Failures& failures) {
  // The reuse flags and the warp identifier reach the file through the issue
  // path, and the measured compiler stream does not request a cached value
  // across its yield boundary.
  Program program;
  nvarchsim::trace::StaticInstruction producer = arithmetic(kOpcodeFmul, 1);
  producer.src_count = 2;
  producer.src[0] = nvarchsim::model_test::reg_operand(2, 1);
  producer.src[1] = nvarchsim::model_test::reg_operand(4, 1);
  producer.reuse_mask = 0x1;
  nvarchsim::trace::StaticInstruction consumer = producer;
  consumer.reuse_mask = 0x0;
  nvarchsim::trace::StaticInstruction yielding = arithmetic(kOpcodeFmul, 1);
  yielding.yield_encoded = 0;

  const std::uint32_t first = program.add(producer);
  const std::uint32_t second = program.add(consumer);
  const std::uint32_t third = program.add(yielding);

  SmPipeline pipeline;
  FixedLatencyEnvironment environment(200, 64);
  if (!configure(failures, &pipeline, &environment, "banked",
                 std::vector<std::pair<std::string, std::string> >())) {
    return;
  }
  pipeline.set_static_tables(&program.tables());

  NVARCHSIM_CHECK(failures, pipeline.launch_warp(0, 0));
  NVARCHSIM_CHECK(failures, pipeline.supply(0, dynamic_row(program.row(first), first, 0)));
  NVARCHSIM_CHECK(failures, pipeline.supply(0, dynamic_row(program.row(second), second, 1)));
  NVARCHSIM_CHECK(failures, pipeline.supply(0, dynamic_row(program.row(third), third, 2)));
  pipeline.end_of_stream(0);

  const std::vector<Cycle> issued = issue_cycles(pipeline, environment, 2000);
  NVARCHSIM_CHECK(failures, issued.size() == 3);
  NVARCHSIM_CHECK(failures, pipeline.stats().value(SmStats::kRegisterFileCacheHits) == 1);
  NVARCHSIM_CHECK(failures, pipeline.stats().value(SmStats::kRegisterFileCacheHitsAcrossYield) == 0);
  NVARCHSIM_CHECK(failures, pipeline.stats().value(SmStats::kYieldBitSet) == 1);
}

void divergence_is_counted_and_costs_no_cycle(Failures& failures) {
  // spec-04 section 7 and spec-00 section 6 together. The traced accounting and
  // its replacement differ in exactly one thing, the lane counts, and a run
  // whose issue cycles moved between the two would mean the active mask had
  // reached a timing decision it must not reach: on a warp-wide unit one lane
  // costs what thirty-two cost, and the divergence shows up in the addresses
  // the memory hierarchy sees rather than in the pipeline.
  // The YIELD sits at index 4 so that it has both a predecessor and a
  // successor: the gap before it is the control for the gap after it.
  const std::uint32_t masks[] = {0xFFFFFFFFu, 0x0000FFFFu, 0x00000001u, 0xFFFFFFFFu, 0xFFFFFFFFu};
  const std::uint32_t predicates[] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0x0F0F0F0Fu,
                                      0xFFFFFFFFu};
  const std::size_t body_rows = sizeof(masks) / sizeof(masks[0]);
  const std::size_t yield_at = 4;
  const std::uint64_t traced_lanes = 32 + 16 + 1 + 16 + 32;
  const char* kinds[] = {"traced", "converged"};
  std::vector<Cycle> issued[2];

  for (std::uint32_t variant = 0; variant < 2; ++variant) {
    Program program;
    const std::uint32_t body = program.add(arithmetic(kOpcodeFfma, 1));
    // YIELD carries no lane-mask question and is here for the other half of
    // section 7: the instruction is counted apart from the control bit, and
    // every other row in this fixture leaves bit 109 saying not to yield.
    const std::uint32_t yield = program.add(nvarchsim::model_test::yield_instruction(1));

    std::vector<std::pair<std::string, std::string> > extra;
    extra.push_back(std::make_pair(std::string("sm.divergence.kind"), std::string(kinds[variant])));

    SmPipeline pipeline;
    FixedLatencyEnvironment environment(200, 64);
    if (!configure(failures, &pipeline, &environment, "zero_cost", extra)) {
      return;
    }
    pipeline.set_static_tables(&program.tables());

    NVARCHSIM_CHECK(failures, pipeline.launch_warp(0, 0));
    std::uint32_t ordinal = 0;
    for (std::size_t i = 0; i < body_rows; ++i) {
      if (i == yield_at) {
        NVARCHSIM_CHECK(failures,
                        pipeline.supply(0, dynamic_row(program.row(yield), yield, ordinal)));
        ordinal += 1;
      }
      WarpInstruction instruction = dynamic_row(program.row(body), body, ordinal);
      instruction.active_mask = masks[i];
      instruction.predicate_mask = predicates[i];
      NVARCHSIM_CHECK(failures, pipeline.supply(0, instruction));
      ordinal += 1;
    }
    pipeline.end_of_stream(0);

    issued[variant] = issue_cycles(pipeline, environment, 2000);
    NVARCHSIM_CHECK(failures, issued[variant].size() == body_rows + 1);
    NVARCHSIM_CHECK(failures, pipeline.stats().value(SmStats::kYieldInstructions) == 1);
    NVARCHSIM_CHECK(failures, pipeline.stats().value(SmStats::kYieldBitSet) == 0);

    if (variant == 0) {
      NVARCHSIM_CHECK(failures, pipeline.stats().value(SmStats::kActiveLanes) == traced_lanes + 32);
      NVARCHSIM_CHECK(failures, pipeline.stats().value(SmStats::kDivergentInstructions) == 3);
    } else {
      NVARCHSIM_CHECK(failures,
                      pipeline.stats().value(SmStats::kActiveLanes) == 32 * (body_rows + 1));
      NVARCHSIM_CHECK(failures, pipeline.stats().value(SmStats::kDivergentInstructions) == 0);
    }
  }

  NVARCHSIM_CHECK(failures, issued[0] == issued[1]);

  // The YIELD instruction's own consequence, at the pipeline rather than at the
  // slot: the row after it does not issue in the following cycle even though
  // the stall counter and bit 109 both allow it, while the row before it does.
  if (issued[0].size() == body_rows + 1) {
    NVARCHSIM_CHECK(failures, issued[0][yield_at] - issued[0][yield_at - 1] == 1);
    NVARCHSIM_CHECK(failures, issued[0][yield_at + 1] - issued[0][yield_at] == 2);
  }
}

void cta_barrier_releases_only_the_remaining_warps(Failures& failures) {
  nvarchsim::model::SmStats stats;
  nvarchsim::model::CtaBarrierUnit barriers;
  barriers.bind_stats(&stats);

  nvarchsim::model::WarpSlot first;
  nvarchsim::model::WarpSlot second;
  nvarchsim::model::WarpSlot exits_early;
  first.handle = 10;
  second.handle = 11;
  exits_early.handle = 12;
  std::vector<nvarchsim::trace::WarpHandle> handles;
  handles.push_back(first.handle);
  handles.push_back(second.handle);
  handles.push_back(exits_early.handle);
  barriers.register_cta(3, handles);

  NVARCHSIM_CHECK(failures, barriers.arrive(20, &first, 0));
  NVARCHSIM_CHECK(failures, first.barrier_waiting);
  NVARCHSIM_CHECK(failures, barriers.retire_warp(21, exits_early.handle));
  NVARCHSIM_CHECK(failures, first.barrier_waiting);

  NVARCHSIM_CHECK(failures, barriers.arrive(22, &second, 0));
  NVARCHSIM_CHECK(failures, !first.barrier_waiting && !second.barrier_waiting);
  NVARCHSIM_CHECK(failures, first.barrier_release_at == 23 && second.barrier_release_at == 23);
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kCtaBarrierArrivals) == 2);
  NVARCHSIM_CHECK(failures, stats.value(SmStats::kCtaBarrierReleases) == 1);
}

void shared_and_partitioned_pipes_use_the_real_pipeline(Failures& failures) {
  struct Case {
    nvarchsim::trace::StaticInstruction row;
    nvarchsim::model::ExecPipe pipe;
    bool shared;
  };

  nvarchsim::trace::StaticInstruction tensor = nvarchsim::model_test::mma_row(
      nvarchsim::model::TensorOpcode::HmmaM16N8K16Fp32,
      nvarchsim::model_test::kProbeBaseOpcodeHmma, 8, 40, 44, 8);
  tensor.stall_count = 1;
  const Case cases[] = {
      {tensor, nvarchsim::model::ExecPipe::Tensor, false},
      {arithmetic(kOpcodeDadd, 1), nvarchsim::model::ExecPipe::DoublePrecision, true},
  };

  for (std::size_t variant = 0; variant < 2; ++variant) {
    Program program;
    const std::uint32_t body = program.add(cases[variant].row);
    SmPipeline pipeline;
    FixedLatencyEnvironment environment(200, 64);
    if (!configure(failures, &pipeline, &environment, "zero_cost",
                   std::vector<std::pair<std::string, std::string> >())) {
      return;
    }
    pipeline.set_static_tables(&program.tables());

    for (std::uint32_t warp = 0; warp < 2; ++warp) {
      NVARCHSIM_CHECK(failures, pipeline.launch_warp(warp, warp));
      NVARCHSIM_CHECK(failures,
                      pipeline.supply(warp, dynamic_row(program.row(body), body, 0)));
      pipeline.end_of_stream(warp);
    }

    Cycle first_issue[2] = {0, 0};
    for (Cycle now = 0; now < 2000 && pipeline.resident_warps() != 0; ++now) {
      nvarchsim::model_test::step(&pipeline, &environment, now);
      for (std::uint32_t sub_core = 0; sub_core < 2; ++sub_core) {
        const SmStats::Id id =
            static_cast<SmStats::Id>(SmStats::kIssuedSubCore0 + sub_core);
        if (first_issue[sub_core] == 0 && pipeline.stats().value(id) != 0) {
          first_issue[sub_core] = now;
        }
      }
    }

    NVARCHSIM_CHECK(failures, first_issue[0] != 0 && first_issue[1] != 0);
    const Cycle gap = first_issue[0] > first_issue[1] ? first_issue[0] - first_issue[1]
                                                       : first_issue[1] - first_issue[0];
    const Cycle interval = cases[variant].shared
                               ? pipeline.parameters().interval_of(cases[variant].pipe)
                               : 0;
    const std::string detail = std::string(cases[variant].shared ? "shared" : "partitioned") +
                               ": issue cycles " + std::to_string(first_issue[0]) + "," +
                               std::to_string(first_issue[1]) + ", interval " +
                               std::to_string(interval);
    if (cases[variant].shared) {
      NVARCHSIM_CHECK_MSG(failures, gap == interval, detail);
    } else {
      NVARCHSIM_CHECK_MSG(failures, gap == 0, detail);
      NVARCHSIM_CHECK(failures,
                      pipeline.tensor_stats() != nullptr &&
                          pipeline.tensor_stats()->mma_issued.value() == 2);
    }
    NVARCHSIM_CHECK(failures, pipeline.resident_warps() == 0);
  }
}

void deferred_barrier_releases_before_blocking_consumer(Failures& failures) {
  Program program;
  nvarchsim::trace::StaticInstruction deferred = blank_row();
  deferred.base_opcode = nvarchsim::trace::kBaseOpcodeDeferredBarrier;
  deferred.klass = nvarchsim::trace::InstructionClass::Barrier;
  deferred.src_count = 1;
  deferred.src[0].kind = nvarchsim::trace::OperandKind::Immediate;
  deferred.src[0].value = 0;
  const std::uint32_t arrive = program.add(deferred);
  const std::uint32_t coupled = program.add(arithmetic(kOpcodeIadd3, 1));
  const std::uint32_t consume = program.add(arithmetic(4, 1));  // B2R.RESULT
  const std::uint32_t delay = program.add(arithmetic(kOpcodeIadd3, 200));

  SmPipeline pipeline;
  pipeline.enable_cta_barriers();
  FixedLatencyEnvironment environment(200, 64);
  if (!configure(failures, &pipeline, &environment, "zero_cost",
                 std::vector<std::pair<std::string, std::string> >())) {
    return;
  }
  pipeline.set_static_tables(&program.tables());
  std::vector<nvarchsim::trace::WarpHandle> warps;
  for (std::uint32_t warp = 0; warp < 2; ++warp) {
    warps.push_back(warp);
    NVARCHSIM_CHECK(failures, pipeline.launch_warp(warp, warp));
    if (warp == 1) {
      NVARCHSIM_CHECK(
          failures,
          pipeline.supply(warp, dynamic_row(program.row(delay), delay, 0)));
    }
    NVARCHSIM_CHECK(
        failures,
        pipeline.supply(warp, dynamic_row(program.row(arrive), arrive, 0)));
    NVARCHSIM_CHECK(
        failures,
        pipeline.supply(warp, dynamic_row(program.row(coupled), coupled, 1)));
    NVARCHSIM_CHECK(
        failures,
        pipeline.supply(warp, dynamic_row(program.row(consume), consume, 2)));
    pipeline.end_of_stream(warp);
  }
  pipeline.register_cta(0, warps);
  bool observed_incomplete_barrier = false;
  std::uint64_t maximum_issued_before_release = 0;
  for (Cycle now = 0;
       now < 5000 && pipeline.fault().is_ok() && pipeline.resident_warps() != 0;
       ++now) {
    nvarchsim::model_test::step(&pipeline, &environment, now);
    if (pipeline.stats().value(SmStats::kCtaBarrierArrivals) != 0 &&
        pipeline.stats().value(SmStats::kCtaBarrierReleases) == 0) {
      observed_incomplete_barrier = true;
      maximum_issued_before_release = std::max(
          maximum_issued_before_release,
          pipeline.stats().value(SmStats::kIssuedInstructions));
    }
  }
  pipeline.finalize_statistics();
  const nvarchsim::support::Status& fault = pipeline.fault();
  NVARCHSIM_CHECK_MSG(failures, fault.is_ok(), fault.detail());
  NVARCHSIM_CHECK(failures, pipeline.resident_warps() == 0);
  NVARCHSIM_CHECK(
      failures, pipeline.stats().value(SmStats::kIssuedInstructions) == 7);
  NVARCHSIM_CHECK(
      failures, pipeline.stats().value(SmStats::kCtaBarrierArrivals) == 2);
  NVARCHSIM_CHECK(
      failures, pipeline.stats().value(SmStats::kCtaBarrierReleases) == 1);
  NVARCHSIM_CHECK(failures, observed_incomplete_barrier);
  NVARCHSIM_CHECK(failures, maximum_issued_before_release == 3);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s <config/sm_core.txt> <config/tensor_pipe.txt> <scratch-dir>\n",
                 argv[0]);
    return 2;
  }
  g_base_config = argv[1];
  g_tensor_config = argv[2];
  g_scratch = argv[3];

  Failures failures;
  sub_core_assignment_and_issue_rate(failures);
  trace_supply_wakes_a_waiting_sub_core(failures);
  pmu_issue_taxonomy_is_observational(failures);
  two_warps_in_one_sub_core_contend(failures);
  cggty_is_greedy_then_youngest(failures);
  control_puts_a_cycle_between_producer_and_consumer(failures);
  short_latency_waits_for_source_read_end(failures);
  a_taken_immediate_branch_floors_its_warps_next_issue(failures);
  the_initiation_interval_binds_the_issue_rate(failures);
  specialized_opcodes_select_their_latency_and_pipe(failures);
  cctl_ivall_invalidates_only_when_executed(failures);
  the_instruction_buffer_depth_is_load_bearing(failures);
  aggregate_supplied_depth_tracks_warp_rows(failures);
  the_register_file_cache_is_reached_through_issue(failures);
  divergence_is_counted_and_costs_no_cycle(failures);
  cta_barrier_releases_only_the_remaining_warps(failures);
  shared_and_partitioned_pipes_use_the_real_pipeline(failures);
  deferred_barrier_releases_before_blocking_consumer(failures);
  return failures.report("model/sm-issue");
}
