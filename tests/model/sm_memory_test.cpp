#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "model/sm_core.h"
#include "model/sm_stats.h"
#include "sm_test_support.h"
#include "support/config_tree.h"

// spec-04 section 9's committed rows: the sub-core memory queue is what bounds
// a warp's variable-latency throughput, and the two barriers a memory row holds
// are released at two different stages.
//
// A memory instruction takes no execution pipe, so nothing in sections 4 to 8
// bounds how fast one warp can present addresses. Without this stage a kernel
// that is memory bound issues at the front end's rate and waits only on the
// memory hierarchy's own latency, which is the shape of every simulator that
// treats a load as a latency and not as a resource.

namespace {

using nvarchsim::engine::Cycle;
using nvarchsim::model::MemoryQueueEntry;
using nvarchsim::model::SmPipeline;
using nvarchsim::model::SmStats;
using nvarchsim::model::SubCoreMemoryQueue;
using nvarchsim::model_test::arithmetic;
using nvarchsim::model_test::blank_row;
using nvarchsim::model_test::compose_sm_config;
using nvarchsim::model_test::dynamic_row;
using nvarchsim::model_test::FixedLatencyEnvironment;
using nvarchsim::model_test::PipelineSink;
using nvarchsim::model_test::Program;
using nvarchsim::model_test::sm_run_keys;
using nvarchsim::model_test::with_overrides;
using nvarchsim::model_test::yield_instruction;
using nvarchsim::test::Failures;

constexpr std::uint32_t kOpcodeFfma = 29;
constexpr std::uint32_t kOpcodeDadd = 16;

std::string g_base_config;
std::string g_tensor_config;
std::string g_scratch;

// A global load. The two barriers are separate arguments because the point of
// two of the rows below is that they are released at different stages.
nvarchsim::trace::StaticInstruction load(std::uint8_t write_barrier, std::uint8_t read_barrier,
                                        std::uint8_t stall) {
  nvarchsim::trace::StaticInstruction row = blank_row();
  row.klass = nvarchsim::trace::InstructionClass::Memory;
  row.space = nvarchsim::trace::MemorySpace::Global;
  row.access = nvarchsim::trace::AccessKind::Load;
  row.access_width_log2 = 2;
  row.stall_count = stall;
  row.write_barrier = write_barrier;
  row.read_barrier = read_barrier;
  return row;
}

nvarchsim::trace::StaticInstruction waiting_on(std::uint8_t counter) {
  nvarchsim::trace::StaticInstruction row = arithmetic(kOpcodeFfma, 1);
  row.wait_mask = static_cast<std::uint8_t>(1u << counter);
  return row;
}

bool configure(Failures& failures, SmPipeline* pipeline, FixedLatencyEnvironment* environment,
               nvarchsim::support::ConfigTree* config,
               const std::vector<std::pair<std::string, std::string> >& extra) {
  const std::vector<std::pair<std::string, std::string> > stated =
      with_overrides(sm_run_keys("zero_cost"), extra);
  std::vector<std::string> bases;
  bases.push_back(g_base_config);
  bases.push_back(g_tensor_config);
  const nvarchsim::support::Status composed =
      compose_sm_config(bases, g_scratch, "sm_memory.txt", stated, config);
  NVARCHSIM_CHECK_MSG(failures, composed.is_ok(), composed.detail());
  if (!composed.is_ok()) {
    return false;
  }
  const nvarchsim::support::Status status =
      pipeline->configure(*config, *environment, 0, 89);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  return status.is_ok();
}

// The cycle at which each submission reached the environment.
std::vector<Cycle> submission_cycles(SmPipeline& pipeline, FixedLatencyEnvironment& environment,
                                     Cycle limit) {
  std::vector<Cycle> cycles;
  std::uint64_t seen = environment.submitted();
  for (Cycle now = 0; now < limit; ++now) {
    nvarchsim::model_test::step(&pipeline, &environment, now);
    const std::uint64_t after = environment.submitted();
    for (std::uint64_t i = seen; i < after; ++i) {
      cycles.push_back(now);
    }
    seen = after;
  }
  return cycles;
}

void the_address_calculation_rate_bounds_submission(Failures& failures) {
  // One address calculation every sm.memory_queue.address_calculation_period
  // cycles, whatever the front end and the memory hierarchy can do. A model
  // that submitted at the issue rate would put eight addresses on the
  // hierarchy in eight cycles.
  Program program;
  const std::uint32_t body = program.add(load(7, 7, 1));

  SmPipeline pipeline;
  FixedLatencyEnvironment environment(50, 64);
  nvarchsim::support::ConfigTree config;
  if (!configure(failures, &pipeline, &environment, &config,
                 std::vector<std::pair<std::string, std::string> >())) {
    return;
  }
  PipelineSink sink(&pipeline);
  environment.attach(0, &sink);
  pipeline.set_static_tables(&program.tables());

  const std::uint32_t count = 8;
  NVARCHSIM_CHECK(failures, pipeline.launch_warp(0, 0));
  std::vector<nvarchsim::trace::LaneAddress>* lanes = pipeline.lane_store(0);
  NVARCHSIM_CHECK(failures, lanes != nullptr);
  if (lanes == nullptr) {
    return;
  }
  for (std::uint32_t i = 0; i < count; ++i) {
    nvarchsim::model::WarpInstruction instruction = dynamic_row(program.row(body), body, i);
    // Real lane addresses, so the borrowed pointer the seam describes is the
    // one this fixture hands over and not a null.
    instruction.lane_first = static_cast<std::uint32_t>(lanes->size());
    instruction.lane_count = 32;
    for (std::uint8_t lane = 0; lane < 32; ++lane) {
      nvarchsim::trace::LaneAddress address;
      address.lane = lane;
      address.allocation_id = 0;
      address.offset = static_cast<std::uint64_t>(i) * 128 + lane * 4;
      lanes->push_back(address);
    }
    NVARCHSIM_CHECK(failures, pipeline.supply(0, instruction));
  }
  pipeline.end_of_stream(0);

  const std::vector<Cycle> submitted = submission_cycles(pipeline, environment, 400);
  NVARCHSIM_CHECK(failures, submitted.size() == count);
  if (submitted.size() != count) {
    return;
  }
  std::uint64_t period = 0;
  NVARCHSIM_CHECK(failures,
                  config.get_u64("sm.memory_queue.address_calculation_period", &period).is_ok());
  NVARCHSIM_CHECK(failures, period == 4);
  for (std::size_t i = 1; i < submitted.size(); ++i) {
    NVARCHSIM_CHECK(failures, submitted[i] - submitted[i - 1] == period);
  }
  NVARCHSIM_CHECK(failures,
                  pipeline.stats().value(SmStats::kMemorySubmitted) == count);
  NVARCHSIM_CHECK(failures,
                  pipeline.stats().value(SmStats::kMemoryCompletions) == count);
}

void the_queue_depth_bounds_what_may_issue(Failures& failures) {
  // An environment that accepts nothing. The warp issues until the measured LG
  // admission capacity is occupied and then stops at the issue eligibility
  // condition rather than inside the memory path.
  Program program;
  const std::uint32_t body = program.add(load(7, 7, 1));

  SmPipeline pipeline;
  FixedLatencyEnvironment environment(50, 0);
  nvarchsim::support::ConfigTree config;
  if (!configure(failures, &pipeline, &environment, &config,
                 std::vector<std::pair<std::string, std::string> >())) {
    return;
  }
  PipelineSink sink(&pipeline);
  environment.attach(0, &sink);
  pipeline.set_static_tables(&program.tables());

  NVARCHSIM_CHECK(failures, pipeline.launch_warp(0, 0));
  for (std::uint32_t i = 0; i < 16; ++i) {
    NVARCHSIM_CHECK(failures, pipeline.supply(0, dynamic_row(program.row(body), body, i)));
  }
  pipeline.end_of_stream(0);

  for (Cycle now = 0; now < 400; ++now) {
    nvarchsim::model_test::step(&pipeline, &environment, now);
  }
  pipeline.finalize_statistics();

  std::uint64_t capacity = 0;
  std::uint64_t mio_capacity = 0;
  NVARCHSIM_CHECK(failures,
                  config.get_u64("sm.memory_queue.lg_capacity", &capacity).is_ok());
  NVARCHSIM_CHECK(failures,
                  config.get_u64("sm.memory_queue.mio_capacity", &mio_capacity).is_ok());
  NVARCHSIM_CHECK(failures, capacity == 5);
  NVARCHSIM_CHECK(failures, mio_capacity == 7);
  NVARCHSIM_CHECK(failures,
                  pipeline.stats().value(SmStats::kIssuedInstructions) == capacity);
  NVARCHSIM_CHECK(failures, environment.submitted() == 0);
  NVARCHSIM_CHECK(failures, pipeline.stats().value(SmStats::kBlockedMemoryQueueFull) > 0);
  // The hierarchy will not take the request, so the address calculation never
  // starts and the entry is never freed. One sub-core is running, so nothing
  // contends with it for the shared port and the wait is attributed to the
  // hierarchy alone.
  NVARCHSIM_CHECK(failures,
                  pipeline.stats().value(SmStats::kMemoryEnvironmentStructuralStalls) > 0);
  NVARCHSIM_CHECK(failures,
                  pipeline.stats().value(SmStats::kMemoryQueueStructuralStalls) == 0);
}

void lg_and_mio_admission_are_independent(Failures& failures) {
  nvarchsim::trace::StaticInstruction lg = load(7, 7, 1);
  nvarchsim::trace::StaticInstruction mio = lg;
  mio.space = nvarchsim::trace::MemorySpace::Shared;

  SubCoreMemoryQueue queue;
  queue.configure(5, 7, 4, 9);
  MemoryQueueEntry entry;
  entry.warp_local = 0;
  entry.async_group = nvarchsim::model::kNoAsyncGroup;

  entry.instruction.row = &lg;
  for (std::uint32_t i = 0; i < 5; ++i) {
    NVARCHSIM_CHECK(failures, queue.accepts(lg));
    queue.push(entry);
  }
  NVARCHSIM_CHECK(failures, !queue.accepts(lg));
  NVARCHSIM_CHECK(failures, queue.accepts(mio));

  entry.instruction.row = &mio;
  for (std::uint32_t i = 0; i < 7; ++i) {
    NVARCHSIM_CHECK(failures, queue.accepts(mio));
    queue.push(entry);
  }
  NVARCHSIM_CHECK(failures, !queue.accepts(mio));

  SubCoreMemoryQueue service;
  service.configure(5, 7, 4, 9);
  for (std::uint32_t i = 0; i < 5; ++i) {
    entry.instruction.row = &lg;
    service.push(entry);
    entry.instruction.row = &mio;
    service.push(entry);
  }
  entry.instruction.row = &mio;
  service.push(entry);
  service.push(entry);

  std::vector<Cycle> starts;
  for (Cycle now = 0; now < 64; ++now) {
    while (service.take_released(now) != nullptr) {
    }
    if (service.ready(now)) {
      service.begin_calculation(now);
      starts.push_back(now);
    }
  }
  NVARCHSIM_CHECK(failures, starts.size() == 12);
  for (std::size_t i = 1; i < starts.size(); ++i) {
    NVARCHSIM_CHECK(failures, starts[i] - starts[i - 1] == 4);
  }
  NVARCHSIM_CHECK(failures, service.empty());
}

void the_two_barriers_of_a_load_are_released_at_two_stages(Failures& failures) {
  // spec-04 sections 5 and 9. The read barrier is released when the address
  // calculation has read the sources and the write barrier when the data comes
  // back, so a WAR consumer runs while the load is outstanding and a RAW
  // consumer does not. A model that released both at completion would serialise
  // every register reuse behind a load's full latency.
  const Cycle latency = 200;
  for (int war = 0; war < 2; ++war) {
    Program program;
    // Stall 2 and not 1. The increment Control makes is applied at the end of
    // its cycle, so a consumer that issues the cycle after the load would pass
    // a counter its producer had not yet raised -- which is section 6's rule
    // and not this row's subject.
    const std::uint32_t body =
        program.add(war != 0 ? load(7, 1, 2) : load(0, 7, 2));
    const std::uint32_t consumer = program.add(waiting_on(war != 0 ? 1 : 0));

    SmPipeline pipeline;
    FixedLatencyEnvironment environment(latency, 64);
    nvarchsim::support::ConfigTree config;
    if (!configure(failures, &pipeline, &environment, &config,
                   std::vector<std::pair<std::string, std::string> >())) {
      return;
    }
    PipelineSink sink(&pipeline);
    environment.attach(0, &sink);
    pipeline.set_static_tables(&program.tables());

    NVARCHSIM_CHECK(failures, pipeline.launch_warp(0, 0));
    NVARCHSIM_CHECK(failures, pipeline.supply(0, dynamic_row(program.row(body), body, 0)));
    NVARCHSIM_CHECK(failures, pipeline.supply(0, dynamic_row(program.row(consumer), consumer, 1)));
    pipeline.end_of_stream(0);

    std::vector<Cycle> issued;
    std::uint64_t seen = 0;
    for (Cycle now = 0; now < 600; ++now) {
      nvarchsim::model_test::step(&pipeline, &environment, now);
      const std::uint64_t after = pipeline.stats().value(SmStats::kIssuedInstructions);
      for (std::uint64_t i = seen; i < after; ++i) {
        issued.push_back(now);
      }
      seen = after;
    }
    NVARCHSIM_CHECK(failures, issued.size() == 2);
    if (issued.size() != 2) {
      return;
    }

    // The load is submitted two cycles after it issues: Control the cycle
    // after, and the address calculation the cycle after that.
    const Cycle submitted_at = issued[0] + 2;
    if (war != 0) {
      // Released when the address calculation is finished with the sources and
      // not when it started on them, so the interval from issue is the two
      // cycles above plus the unit's latency. spec-05 section 4 gives eleven
      // for this access, which is what those three numbers come to.
      std::uint64_t address_latency = 0;
      NVARCHSIM_CHECK(failures,
                      config.get_u64("sm.memory_queue.address_calculation_latency",
                                     &address_latency)
                          .is_ok());
      NVARCHSIM_CHECK(failures, issued[1] == submitted_at + address_latency);
      NVARCHSIM_CHECK(failures, issued[1] - issued[0] == 11);
    } else {
      // Released by the completion, plus the one write-back cycle a
      // variable-latency result takes over a fixed-latency one.
      NVARCHSIM_CHECK(failures, issued[1] == submitted_at + latency + 1);
    }
  }
}

void fixed_writeback_wins_a_collision_with_memory(Failures& failures) {
  Program program;
  nvarchsim::trace::StaticInstruction fixed = arithmetic(kOpcodeDadd, 2);
  fixed.write_barrier = 0;
  nvarchsim::trace::StaticInstruction variable = load(1, 7, 2);
  nvarchsim::trace::StaticInstruction fixed_consumer = yield_instruction(1);
  fixed_consumer.wait_mask = 0x1;
  nvarchsim::trace::StaticInstruction variable_consumer = arithmetic(kOpcodeFfma, 1);
  variable_consumer.wait_mask = 0x2;

  const std::uint32_t fixed_id = program.add(fixed);
  const std::uint32_t variable_id = program.add(variable);
  const std::uint32_t fixed_consumer_id = program.add(fixed_consumer);
  const std::uint32_t variable_consumer_id = program.add(variable_consumer);

  SmPipeline pipeline;
  const Cycle memory_latency = 43;
  FixedLatencyEnvironment environment(memory_latency, 64);
  nvarchsim::support::ConfigTree config;
  if (!configure(failures, &pipeline, &environment, &config,
                 std::vector<std::pair<std::string, std::string> >())) {
    return;
  }
  PipelineSink sink(&pipeline);
  environment.attach(0, &sink);
  pipeline.set_static_tables(&program.tables());

  // Launch the memory warp first so the fixed warp gets the younger hardware
  // slot and issues first. Once it blocks on its consumer, memory issues second
  // and is the greedy warp if both barriers were released together.
  NVARCHSIM_CHECK(failures, pipeline.launch_warp(0, 0));
  NVARCHSIM_CHECK(failures, pipeline.launch_warp(1, 4));
  NVARCHSIM_CHECK(failures,
                  pipeline.supply(0, dynamic_row(program.row(variable_id), variable_id, 0)));
  NVARCHSIM_CHECK(
      failures, pipeline.supply(0, dynamic_row(program.row(variable_consumer_id),
                                               variable_consumer_id, 1)));
  NVARCHSIM_CHECK(failures,
                  pipeline.supply(1, dynamic_row(program.row(fixed_id), fixed_id, 0)));
  NVARCHSIM_CHECK(
      failures, pipeline.supply(1, dynamic_row(program.row(fixed_consumer_id),
                                               fixed_consumer_id, 1)));
  pipeline.end_of_stream(0);
  pipeline.end_of_stream(1);

  std::vector<Cycle> issued;
  std::uint64_t seen = 0;
  Cycle collision = 0;
  for (Cycle now = 0; now < 1000 && pipeline.resident_warps() != 0; ++now) {
    nvarchsim::model_test::step(&pipeline, &environment, now);
    const std::uint64_t after = pipeline.stats().value(SmStats::kIssuedInstructions);
    for (std::uint64_t i = seen; i < after; ++i) {
      issued.push_back(now);
    }
    seen = after;
    if (issued.size() == 1 && collision == 0) {
      collision = issued[0] + pipeline.parameters().latency_of(*program.row(fixed_id));
    }
    if (collision != 0 && now == collision) {
      NVARCHSIM_CHECK(failures, pipeline.stats().value(SmStats::kYieldInstructions) == 1);
    }
  }

  NVARCHSIM_CHECK(failures, issued.size() == 4);
  if (issued.size() == 4) {
    const std::string detail = "issue cycles " + std::to_string(issued[0]) + "," +
                               std::to_string(issued[1]) + "," +
                               std::to_string(issued[2]) + "," + std::to_string(issued[3]);
    const Cycle fixed_ready = issued[0] + pipeline.parameters().latency_of(*program.row(fixed_id));
    const Cycle variable_ready = issued[1] + 2 + memory_latency +
                                 pipeline.parameters().variable_latency_writeback_extra;
    NVARCHSIM_CHECK_MSG(failures, fixed_ready == variable_ready, detail);
    NVARCHSIM_CHECK(failures, issued[2] == fixed_ready);
    NVARCHSIM_CHECK(failures, issued[3] == fixed_ready + 1);
  }
  NVARCHSIM_CHECK(failures, pipeline.resident_warps() == 0);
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
  the_address_calculation_rate_bounds_submission(failures);
  the_queue_depth_bounds_what_may_issue(failures);
  lg_and_mio_admission_are_independent(failures);
  the_two_barriers_of_a_load_are_released_at_two_stages(failures);
  fixed_writeback_wins_a_collision_with_memory(failures);
  return failures.report("model/sm-memory");
}
