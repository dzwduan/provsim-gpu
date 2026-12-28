// Minimal end-to-end coverage for the full-GPU owner. The fixture is the same
// block-indexed v2 sample used by the access-mode tests; this test exercises
// launch/CTA dispatch, per-SM pipelines, shared memory state, and termination.

#include <cstdio>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "check.h"
#include "engine/engine_seam.h"
#include "model/gpu_replay_driver.h"
#include "support/config_tree.h"
#include "support/diagnostic.h"
#include "support/status.h"
#include "trace/v2_reader.h"
#include "trace/v2_layout.h"
#include "trace/v2_writer.h"
#include "replay_run.h"
#include "v2_sample.h"

namespace {

using nvarchsim::engine::Engine;
using nvarchsim::engine::StatisticsReport;
using nvarchsim::model::GpuReplayDriver;
using nvarchsim::model::SmStats;
using nvarchsim::support::ConfigTree;
using nvarchsim::support::Status;
using nvarchsim::test::Failures;

std::string g_config_dir;
std::string g_scratch;

std::uint64_t counter_value(const StatisticsReport& report,
                            const char* component,
                            const char* statistic) {
  for (const StatisticsReport::CounterRow& row : report.counter_rows()) {
    if (row.component == component && row.statistic == statistic) {
      return row.value;
    }
  }
  return 0;
}

class RecordingReader : public nvarchsim::trace::TraceReader {
 public:
  explicit RecordingReader(nvarchsim::trace::TraceReader& inner,
                           bool corrupt_first_instruction = false)
      : inner_(&inner), sought_(),
        corrupt_first_instruction_(corrupt_first_instruction), corrupted_(false) {}

  Status open(const std::string& path) override { return inner_->open(path); }
  const nvarchsim::trace::StaticTables& statics() const override {
    return inner_->statics();
  }
  std::size_t warp_count() const override { return inner_->warp_count(); }
  nvarchsim::trace::WarpKey warp_key(nvarchsim::trace::WarpHandle handle) const override {
    return inner_->warp_key(handle);
  }
  Status next(nvarchsim::trace::EventBatch* batch) override {
    return inner_->next(batch);
  }
  bool supports_warp_access() const override {
    return inner_->supports_warp_access();
  }
  Status seek_warp(nvarchsim::trace::WarpHandle handle,
                   nvarchsim::trace::WarpCursor* out) override {
    const Status seek_status = inner_->seek_warp(handle, out);
    if (seek_status.is_ok()) {
      sought_.push_back(inner_->warp_key(handle));
    }
    return seek_status;
  }
  Status next_in_warp(nvarchsim::trace::WarpCursor* cursor,
                      nvarchsim::trace::EventBatch* batch) override {
    const Status status = inner_->next_in_warp(cursor, batch);
    if (!status.is_ok() || !corrupt_first_instruction_ || corrupted_) {
      return status;
    }
    for (std::size_t i = 0; i < batch->event_count; ++i) {
      if (batch->events[i].kind == nvarchsim::trace::EventKind::Instruction) {
        batch->events[i].instruction.active_mask = 0;
        batch->events[i].instruction.predicate_mask = 1;
        corrupted_ = true;
        break;
      }
    }
    return status;
  }
  bool supports_global_event_access() const override {
    return inner_->supports_global_event_access();
  }
  nvarchsim::trace::GlobalEventRange global_events() const override {
    return inner_->global_events();
  }
  nvarchsim::trace::TraceReaderStats performance_stats() const override {
    return inner_->performance_stats();
  }
  Status status() const override { return inner_->status(); }

  const std::vector<nvarchsim::trace::WarpKey>& sought() const { return sought_; }

 private:
  nvarchsim::trace::TraceReader* inner_;
  std::vector<nvarchsim::trace::WarpKey> sought_;
  bool corrupt_first_instruction_;
  bool corrupted_;
};

Status load_full_gpu_config(ConfigTree* out,
                            const std::string& memory_structure = std::string()) {
  std::vector<std::string> paths;
  paths.push_back(g_config_dir + "/target_rtx4090.txt");
  paths.push_back(memory_structure.empty()
                      ? g_config_dir + "/memory_structure.txt"
                      : memory_structure);
  paths.push_back(g_config_dir + "/memory_latency.txt");
  paths.push_back(g_config_dir + "/sm_core.txt");
  paths.push_back(g_config_dir + "/sm_replay.txt");
  paths.push_back(g_config_dir + "/tensor_pipe.txt");
  paths.push_back(g_config_dir + "/run_sm89_full_gpu.txt");
  return nvarchsim::support::load_config(paths, out);
}

Status load_sm80_full_gpu_config(ConfigTree* out) {
  const std::vector<std::string> paths = {
      g_config_dir + "/target_a800.txt",
      g_config_dir + "/memory_structure.txt",
      g_config_dir + "/memory_latency.txt",
      g_config_dir + "/sm_core_sm80.txt",
      g_config_dir + "/sm_replay.txt",
      g_config_dir + "/tensor_pipe.txt",
      g_config_dir + "/run_sm80_smoke.txt",
  };
  return nvarchsim::support::load_config(paths, out);
}

Status load_sm80_translation_config(ConfigTree* out) {
  const std::vector<std::string> paths = {
      g_config_dir + "/target_a800.txt",
      g_config_dir + "/memory_structure.txt",
      g_config_dir + "/memory_latency.txt",
      g_config_dir + "/sm_core_sm80.txt",
      g_config_dir + "/sm_replay.txt",
      g_config_dir + "/tensor_pipe.txt",
      g_config_dir + "/run_sm80_translation.txt",
  };
  return nvarchsim::support::load_config(paths, out);
}

bool write_prt_one_config(const std::string& path) {
  std::ifstream source((g_config_dir + "/memory_structure.txt").c_str());
  std::ofstream destination(path.c_str());
  std::string line;
  bool replaced = false;
  while (std::getline(source, line)) {
    if (line.find("memory.prt.entries =") == 0) {
      destination << "memory.prt.entries = 1\n";
      replaced = true;
    } else {
      destination << line << "\n";
    }
  }
  const bool read_ok = !source.bad();
  destination.close();
  return read_ok && static_cast<bool>(destination) && replaced;
}

std::uint32_t function_id(const nvarchsim::trace::StaticTables& tables, const char* name) {
  for (std::size_t i = 0; i < tables.function_count; ++i) {
    if (tables.functions[i].name == name) {
      return static_cast<std::uint32_t>(i);
    }
  }
  return 0xFFFFFFFFu;
}

void append_instruction(std::vector<nvarchsim::trace::V1Event>* events,
                        nvarchsim::trace::WarpHandle warp, std::uint32_t static_id,
                        std::uint32_t ordinal) {
  nvarchsim::trace::V1Event event;
  event.event.kind = nvarchsim::trace::EventKind::Instruction;
  event.event.instruction.warp = warp;
  event.event.instruction.static_id = static_id;
  event.event.instruction.warp_ordinal = ordinal;
  event.event.instruction.active_mask = 0xFFFFFFFFu;
  event.event.instruction.predicate_mask = 0xFFFFFFFFu;
  event.event.instruction.addr_first = 0;
  event.event.instruction.addr_count = 0;
  events->push_back(event);
}

void append_wide_global_load(
    std::vector<nvarchsim::trace::V1Event>* events,
    nvarchsim::trace::WarpHandle warp, std::uint32_t static_id,
    std::uint32_t allocation_id) {
  nvarchsim::trace::V1Event event;
  event.event.kind = nvarchsim::trace::EventKind::Instruction;
  event.event.instruction.warp = warp;
  event.event.instruction.static_id = static_id;
  event.event.instruction.warp_ordinal = 0;
  event.event.instruction.active_mask = 0xFFFFFFFFu;
  event.event.instruction.predicate_mask = 0xFFFFFFFFu;
  event.event.instruction.addr_first = 0;
  event.event.instruction.addr_count = 32;
  for (std::uint8_t lane = 0; lane < 32; ++lane) {
    nvarchsim::trace::LaneAddress address;
    address.lane = lane;
    address.allocation_id = static_cast<std::uint16_t>(allocation_id);
    address.offset = static_cast<std::uint64_t>(lane) * 128u;
    event.addrs.push_back(address);
  }
  events->push_back(event);
}

void reports_indexed_instruction_semantic_failure(Failures& failures) {
  nvarchsim::trace::StaticTableStorage statics;
  nvarchsim::trace::V2WriteRequest request;
  Status status = nvarchsim::test::build_v2_sample_request(
      0, false, nvarchsim::trace::v2::kBlockIndexSorted, &statics, &request,
      true);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;

  const std::uint32_t function = function_id(statics.tables(), "vector_add");
  const std::uint32_t row =
      nvarchsim::test::sample_static_id(statics.tables(), "vector_add", 0x00);
  request.warp_keys.clear();
  request.events.clear();
  nvarchsim::trace::WarpKey key;
  key.launch_seq = 1;
  key.cta[0] = 0;
  key.cta[1] = 0;
  key.cta[2] = 0;
  key.warp_in_cta = 0;
  request.warp_keys.push_back(key);
  nvarchsim::trace::V1Event begin;
  begin.event.kind = nvarchsim::trace::EventKind::LaunchBegin;
  begin.event.launch_begin.function_id = function;
  begin.event.launch_begin.launch_seq = 1;
  begin.event.launch_begin.grid[0] = 1;
  begin.event.launch_begin.grid[1] = 1;
  begin.event.launch_begin.grid[2] = 1;
  begin.event.launch_begin.block[0] = 32;
  begin.event.launch_begin.block[1] = 1;
  begin.event.launch_begin.block[2] = 1;
  begin.event.launch_begin.shared_bytes = 0;
  begin.event.launch_begin.stream = 0;
  request.events.push_back(begin);
  append_instruction(&request.events, 0, row, 0);
  nvarchsim::trace::V1Event end;
  end.event.kind = nvarchsim::trace::EventKind::LaunchEnd;
  end.event.launch_end.launch_seq = 1;
  request.events.push_back(end);

  std::vector<std::uint8_t> bytes;
  status = nvarchsim::trace::write_v2_container(request, &bytes);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;

  ConfigTree reader_config;
  status = nvarchsim::support::load_config(
      {g_config_dir + "/trace_reader.txt"}, &reader_config);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;
  nvarchsim::trace::V2Reader reader(reader_config);
  status = reader.open_bytes(bytes, "full-GPU semantic failure");
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;

  ConfigTree config;
  status = load_full_gpu_config(&config);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;

  RecordingReader corrupted(reader, true);
  Engine engine;
  GpuReplayDriver driver(engine);
  status = driver.configure(config, corrupted);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;
  driver.start();
  engine.run();
  const Status fault = driver.fault();
  NVARCHSIM_CHECK_MSG(
      failures,
      !fault.is_ok() &&
          std::string(fault.identifier()) ==
              nvarchsim::support::diagnostic_id::kIntegrity &&
          fault.detail().find(
              "indexed instruction of launch 1 has predicate lanes outside its active mask") !=
              std::string::npos,
      fault.detail());
}

void port_ready_cycle_wakes_sm(Failures& failures) {
  nvarchsim::trace::StaticTableStorage statics;
  nvarchsim::trace::V2WriteRequest request;
  Status status = nvarchsim::test::build_v2_sample_request(
      0, false, nvarchsim::trace::v2::kBlockIndexSorted, &statics,
      &request, true);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;

  const std::uint32_t function = function_id(statics.tables(), "vector_add");
  const std::uint32_t load =
      nvarchsim::test::sample_static_id(statics.tables(), "vector_add", 0x10);
  std::uint32_t allocation = 0xFFFFFFFFu;
  for (std::size_t i = 0; i < statics.tables().allocation_count; ++i) {
    if (statics.tables().allocations[i].space ==
            nvarchsim::trace::MemorySpace::Global &&
        statics.tables().allocations[i].length >= 4096) {
      allocation = static_cast<std::uint32_t>(i);
      break;
    }
  }
  NVARCHSIM_CHECK(failures, allocation != 0xFFFFFFFFu);
  if (allocation == 0xFFFFFFFFu) return;

  request.warp_keys.clear();
  request.events.clear();
  for (std::uint16_t warp = 0; warp < 2; ++warp) {
    nvarchsim::trace::WarpKey key;
    key.launch_seq = 1;
    key.cta[0] = 0;
    key.cta[1] = 0;
    key.cta[2] = 0;
    key.warp_in_cta = warp;
    request.warp_keys.push_back(key);
  }
  nvarchsim::trace::V1Event begin;
  begin.event.kind = nvarchsim::trace::EventKind::LaunchBegin;
  begin.event.launch_begin.function_id = function;
  begin.event.launch_begin.launch_seq = 1;
  begin.event.launch_begin.grid[0] = 1;
  begin.event.launch_begin.grid[1] = 1;
  begin.event.launch_begin.grid[2] = 1;
  begin.event.launch_begin.block[0] = 64;
  begin.event.launch_begin.block[1] = 1;
  begin.event.launch_begin.block[2] = 1;
  begin.event.launch_begin.shared_bytes = 0;
  begin.event.launch_begin.stream = 0;
  request.events.push_back(begin);
  append_wide_global_load(&request.events, 0, load, allocation);
  append_wide_global_load(&request.events, 1, load, allocation);
  nvarchsim::trace::V1Event end;
  end.event.kind = nvarchsim::trace::EventKind::LaunchEnd;
  end.event.launch_end.launch_seq = 1;
  request.events.push_back(end);

  ConfigTree writer_config;
  status = nvarchsim::support::load_config(
      {g_config_dir + "/trace_v2_writer.txt"}, &writer_config);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;
  status = nvarchsim::trace::load_v2_write_options(
      writer_config, &request.stages, &request.warps_per_block);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;
  std::vector<std::uint8_t> bytes;
  status = nvarchsim::trace::write_v2_container(request, &bytes);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;

  ConfigTree reader_config;
  status = nvarchsim::support::load_config(
      {g_config_dir + "/trace_reader.txt"}, &reader_config);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;
  nvarchsim::trace::V2Reader reader(reader_config);
  status = reader.open_bytes(bytes, "port-ready-cycle");
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;
  ConfigTree config;
  status = load_full_gpu_config(&config);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;

  Engine engine;
  GpuReplayDriver driver(engine);
  status = driver.configure(config, reader);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;
  driver.start();
  engine.run();
  NVARCHSIM_CHECK_MSG(failures, driver.finished(),
                      "port-ready replay returned unfinished");
  NVARCHSIM_CHECK_MSG(failures, driver.fault().is_ok(),
                      driver.fault().detail());
  const std::uint64_t skipped = driver.stats().sm_port_wait_cycles_skipped;
  NVARCHSIM_CHECK_MSG(failures, skipped > 0,
                      "busy request port produced no local-wake skip");
  NVARCHSIM_CHECK(failures, driver.stats().sm_prt_wait_cycles_skipped == 0);
  NVARCHSIM_CHECK(
      failures,
      driver.sm_stat_total(SmStats::kMemoryEnvironmentStructuralStalls) >=
          skipped);
  nvarchsim::engine::StatisticsReport memory_report;
  driver.emit_memory_statistics(memory_report);
  std::uint64_t port_wait_cycles = 0;
  for (const nvarchsim::engine::StatisticsReport::CounterRow& row :
       memory_report.counter_rows()) {
    if (row.statistic == "l1-port-wait-cycles") {
      port_wait_cycles += row.value;
    }
  }
  NVARCHSIM_CHECK(failures, port_wait_cycles >= skipped);
}

void warp_timer_wakes_sm(Failures& failures) {
  nvarchsim::test::SampleProgram program = nvarchsim::test::sample_program();
  bool changed = false;
  for (nvarchsim::test::SampleInstruction& instruction :
       program.instructions) {
    if (instruction.function == 0 && instruction.row.pc_offset == 0x00) {
      instruction.row.base_opcode = 16;  // measured DADD latency = 48 cycles
      instruction.row.klass = nvarchsim::trace::InstructionClass::FixedLatency;
      instruction.row.stall_count = 8;
      changed = true;
      break;
    }
  }
  NVARCHSIM_CHECK(failures, changed);
  if (!changed) return;

  nvarchsim::trace::StaticTableStorage statics;
  Status status = nvarchsim::test::build_statics(program, 0, &statics);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;
  const std::uint32_t function = function_id(statics.tables(), "vector_add");
  const std::uint32_t row =
      nvarchsim::test::sample_static_id(statics.tables(), "vector_add", 0x00);

  nvarchsim::trace::V2WriteRequest request;
  request.statics = &statics;
  request.producer_id = 0x74696D657277616Bull;  // "timerwak"
  request.producer_version = 1;
  nvarchsim::trace::WarpKey key;
  key.launch_seq = 1;
  key.cta[0] = 0;
  key.cta[1] = 0;
  key.cta[2] = 0;
  key.warp_in_cta = 0;
  request.warp_keys.push_back(key);

  nvarchsim::trace::V1Event begin;
  begin.event.kind = nvarchsim::trace::EventKind::LaunchBegin;
  begin.event.launch_begin.function_id = function;
  begin.event.launch_begin.launch_seq = 1;
  begin.event.launch_begin.grid[0] = 1;
  begin.event.launch_begin.grid[1] = 1;
  begin.event.launch_begin.grid[2] = 1;
  begin.event.launch_begin.block[0] = 32;
  begin.event.launch_begin.block[1] = 1;
  begin.event.launch_begin.block[2] = 1;
  begin.event.launch_begin.shared_bytes = 0;
  begin.event.launch_begin.stream = 0;
  request.events.push_back(begin);
  append_instruction(&request.events, 0, row, 0);
  nvarchsim::trace::V1Event end;
  end.event.kind = nvarchsim::trace::EventKind::LaunchEnd;
  end.event.launch_end.launch_seq = 1;
  request.events.push_back(end);

  ConfigTree writer_config;
  status = nvarchsim::support::load_config(
      {g_config_dir + "/trace_v2_writer.txt"}, &writer_config);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;
  status = nvarchsim::trace::load_v2_write_options(
      writer_config, &request.stages, &request.warps_per_block);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;
  std::vector<std::uint8_t> bytes;
  status = nvarchsim::trace::write_v2_container(request, &bytes);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;

  ConfigTree reader_config;
  status = nvarchsim::support::load_config(
      {g_config_dir + "/trace_reader.txt"}, &reader_config);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;
  nvarchsim::trace::V2Reader reader(reader_config);
  status = reader.open_bytes(bytes, "warp-timer-wake");
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;
  ConfigTree config;
  status = load_full_gpu_config(&config);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;

  Engine engine;
  GpuReplayDriver driver(engine);
  status = driver.configure(config, reader);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;
  driver.start();
  engine.run();
  NVARCHSIM_CHECK_MSG(failures, driver.finished(),
                      "warp-timer replay returned unfinished");
  NVARCHSIM_CHECK_MSG(failures, driver.fault().is_ok(),
                      driver.fault().detail());
  const std::string timer_stats =
      "timer=" +
      std::to_string(driver.stats().sm_warp_timer_wait_cycles_skipped) +
      " execution=" +
      std::to_string(driver.stats().sm_execution_wait_cycles_skipped) +
      " total=" + std::to_string(driver.stats().sm_wait_cycles_skipped) +
      " ticks=" + std::to_string(driver.stats().sm_tick_events);
  NVARCHSIM_CHECK_MSG(
      failures, driver.stats().sm_warp_timer_wait_cycles_skipped > 0,
      timer_stats);
  NVARCHSIM_CHECK_MSG(
      failures, driver.stats().sm_execution_wait_cycles_skipped > 0,
      timer_stats);
  NVARCHSIM_CHECK(failures,
                  driver.stats().sm_address_wait_cycles_skipped == 0);
  NVARCHSIM_CHECK(failures,
                  driver.stats().sm_port_wait_cycles_skipped == 0);
  NVARCHSIM_CHECK(failures,
                  driver.stats().sm_prt_wait_cycles_skipped == 0);
  NVARCHSIM_CHECK(failures,
                  driver.sm_stat_total(SmStats::kIssuedInstructions) == 1);
}

void runs_a_small_indexed_container_to_completion(Failures& failures) {
  const std::uint32_t first_launch_grid_x = 65;
  const std::uint32_t first_launch_grid_y = 2;
  const std::uint32_t first_launch_ctas = first_launch_grid_x * first_launch_grid_y;
  const std::uint32_t first_launch_warps_per_cta = 32;
  const std::uint32_t second_launch_ctas = 1;
  const std::uint32_t total_ctas = first_launch_ctas + second_launch_ctas;
  const std::uint32_t first_launch_warps =
      first_launch_ctas * first_launch_warps_per_cta;
  const std::uint32_t total_warps = first_launch_warps + 1;
  nvarchsim::trace::StaticTableStorage statics;
  nvarchsim::trace::V2WriteRequest request;
  Status status = nvarchsim::test::build_v2_sample_request(
      0, false, 0, &statics, &request, true);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) {
    return;
  }

  const std::uint32_t reduce_function = function_id(statics.tables(), "reduce_sum");
  const std::uint32_t reduce_load =
      nvarchsim::test::sample_static_id(statics.tables(), "reduce_sum", 0x00);
  const std::uint32_t reduce_exit =
      nvarchsim::test::sample_static_id(statics.tables(), "reduce_sum", 0x30);
  request.warp_keys.clear();
  request.events.clear();
  for (std::uint32_t cta = 0; cta < first_launch_ctas; ++cta) {
    for (std::uint32_t warp = 0; warp < first_launch_warps_per_cta; ++warp) {
      nvarchsim::trace::WarpKey key;
      key.launch_seq = 1;
      key.cta[0] = cta % first_launch_grid_x;
      key.cta[1] = cta / first_launch_grid_x;
      key.cta[2] = 0;
      key.warp_in_cta = static_cast<std::uint16_t>(warp);
      request.warp_keys.push_back(key);
    }
  }
  nvarchsim::trace::WarpKey second_key;
  second_key.launch_seq = 2;
  second_key.cta[0] = 0;
  second_key.cta[1] = 0;
  second_key.cta[2] = 0;
  second_key.warp_in_cta = 0;
  request.warp_keys.push_back(second_key);
  nvarchsim::trace::V1Event begin;
  begin.event.kind = nvarchsim::trace::EventKind::LaunchBegin;
  begin.event.launch_begin.function_id = reduce_function;
  begin.event.launch_begin.launch_seq = 1;
  begin.event.launch_begin.grid[0] = first_launch_grid_x;
  begin.event.launch_begin.grid[1] = first_launch_grid_y;
  begin.event.launch_begin.grid[2] = 1;
  begin.event.launch_begin.block[0] = 1024;
  begin.event.launch_begin.block[1] = 1;
  begin.event.launch_begin.block[2] = 1;
  begin.event.launch_begin.shared_bytes = 0;
  begin.event.launch_begin.stream = 0;
  request.events.push_back(begin);
  for (std::uint32_t warp = 0; warp < first_launch_warps; ++warp) {
    append_instruction(&request.events, warp, reduce_load, 0);
    append_instruction(&request.events, warp, reduce_exit, 1);
  }
  nvarchsim::trace::V1Event end;
  end.event.kind = nvarchsim::trace::EventKind::LaunchEnd;
  end.event.launch_end.launch_seq = 1;
  request.events.push_back(end);
  nvarchsim::trace::V1Event second_begin = begin;
  second_begin.event.launch_begin.launch_seq = 2;
  second_begin.event.launch_begin.grid[0] = second_launch_ctas;
  second_begin.event.launch_begin.grid[1] = 1;
  second_begin.event.launch_begin.block[0] = 32;
  request.events.push_back(second_begin);
  append_instruction(&request.events, first_launch_warps, reduce_load, 0);
  append_instruction(&request.events, first_launch_warps, reduce_exit, 1);
  nvarchsim::trace::V1Event second_end = end;
  second_end.event.launch_end.launch_seq = 2;
  request.events.push_back(second_end);

  ConfigTree writer_config;
  status = nvarchsim::support::load_config({g_config_dir + "/trace_v2_writer.txt"},
                                           &writer_config);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) {
    return;
  }
  status = nvarchsim::trace::load_v2_write_options(
      writer_config, &request.stages, &request.warps_per_block);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) {
    return;
  }

  std::vector<std::uint8_t> bytes;
  status = nvarchsim::trace::write_v2_container(request, &bytes);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) {
    return;
  }

  ConfigTree reader_config;
  status = nvarchsim::support::load_config({g_config_dir + "/trace_reader.txt"}, &reader_config);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) {
    return;
  }
  nvarchsim::trace::V2Reader reader(reader_config);
  status = reader.open_bytes(bytes, "full-gpu-smoke");
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) {
    return;
  }

  ConfigTree config;
  status = load_full_gpu_config(&config);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) {
    return;
  }

  Engine engine;
  GpuReplayDriver driver(engine);
  RecordingReader recording_reader(reader);
  const Status premature_start = driver.start();
  NVARCHSIM_CHECK(failures,
                  !premature_start.is_ok() &&
                      std::string(premature_start.identifier()) ==
                          nvarchsim::support::diagnostic_id::kLifecycle);
  status = driver.configure(config, recording_reader);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) {
    return;
  }
  const Status duplicate_configure = driver.configure(config, recording_reader);
  NVARCHSIM_CHECK(failures,
                  !duplicate_configure.is_ok() &&
                      std::string(duplicate_configure.identifier()) ==
                          nvarchsim::support::diagnostic_id::kLifecycle);
  NVARCHSIM_CHECK(failures,
                  driver.state() == GpuReplayDriver::LifecycleState::Configured);
  NVARCHSIM_CHECK(failures, reader.performance_stats().frames_decoded == 0);
  NVARCHSIM_CHECK(failures,
                  reader.performance_stats().compact_decoded_bytes == 0);
  NVARCHSIM_CHECK(failures, driver.stats().live_warp_cursors == 0);
  const Status started = driver.start();
  NVARCHSIM_CHECK_MSG(failures, started.is_ok(), started.detail());
  NVARCHSIM_CHECK(failures,
                  driver.state() == GpuReplayDriver::LifecycleState::Running);
  const Status duplicate_start = driver.start();
  NVARCHSIM_CHECK(failures,
                  !duplicate_start.is_ok() &&
                      std::string(duplicate_start.identifier()) ==
                          nvarchsim::support::diagnostic_id::kLifecycle);
  engine.run();

  NVARCHSIM_CHECK_MSG(failures, driver.finished(), "full-GPU driver returned unfinished");
  NVARCHSIM_CHECK(failures,
                  driver.state() == GpuReplayDriver::LifecycleState::Finished);
  NVARCHSIM_CHECK_MSG(failures, driver.fault().is_ok(), driver.fault().detail());
  const Status configure_after_finish = driver.configure(config, recording_reader);
  NVARCHSIM_CHECK(failures,
                  !configure_after_finish.is_ok() &&
                      std::string(configure_after_finish.identifier()) ==
                          nvarchsim::support::diagnostic_id::kLifecycle);
  NVARCHSIM_CHECK(failures, recording_reader.sought().size() == total_warps);
  if (recording_reader.sought().size() == total_warps) {
    for (std::uint32_t cta = 0; cta < first_launch_ctas; ++cta) {
      for (std::uint32_t warp = 0; warp < first_launch_warps_per_cta; ++warp) {
        const nvarchsim::trace::WarpKey& key = recording_reader.sought()[
            static_cast<std::size_t>(cta) * first_launch_warps_per_cta + warp];
        NVARCHSIM_CHECK(failures, key.launch_seq == 1);
        NVARCHSIM_CHECK(failures, key.cta[0] == cta % first_launch_grid_x);
        NVARCHSIM_CHECK(failures, key.cta[1] == cta / first_launch_grid_x);
        NVARCHSIM_CHECK(failures, key.cta[2] == 0);
        NVARCHSIM_CHECK(failures, key.warp_in_cta == warp);
      }
    }
    const nvarchsim::trace::WarpKey& final_key = recording_reader.sought().back();
    NVARCHSIM_CHECK(failures, final_key.launch_seq == 2);
  }
  NVARCHSIM_CHECK(failures,
                  std::string(driver.placement_kind()) == "cwd_feedback");
  NVARCHSIM_CHECK(failures, driver.placement_raster_bundle_max() == 3);
  NVARCHSIM_CHECK(failures, driver.stats().launches.size() == 2);
  NVARCHSIM_CHECK(failures, driver.stats().ctas == total_ctas);
  NVARCHSIM_CHECK(failures, driver.stats().warps == total_warps);
  NVARCHSIM_CHECK(failures, driver.stats().live_warp_cursors == 0);
  NVARCHSIM_CHECK(failures, driver.stats().peak_live_warp_cursors > 0);
  NVARCHSIM_CHECK(failures, driver.stats().topology_bytes > 0);
  NVARCHSIM_CHECK(failures, reader.performance_stats().frames_decoded > 0);
  NVARCHSIM_CHECK(failures, reader.performance_stats().peak_decoded_frames > 0);
  NVARCHSIM_CHECK(failures, driver.resident_warp_visits() > 0);
  NVARCHSIM_CHECK(failures, driver.inflight_records_visited() > 0);
  NVARCHSIM_CHECK(failures, driver.completion_records_visited() > 0);
  NVARCHSIM_CHECK(failures, driver.inflight_max_size() > 0);
  NVARCHSIM_CHECK(failures, driver.completion_max_size() > 0);
  NVARCHSIM_CHECK(failures, driver.stats().dispatch_cycles_blocked > 0);
  NVARCHSIM_CHECK(failures, driver.stats().rows_loaded > 0);
  NVARCHSIM_CHECK(failures, driver.stats().tick_events > 0);
  NVARCHSIM_CHECK(
      failures,
      driver.stats().tick_events + driver.stats().stale_wake_events <=
          driver.stats().wake_events);
  NVARCHSIM_CHECK(failures, driver.stats().idle_cycles_skipped > 0);
  NVARCHSIM_CHECK(failures, driver.stats().sm_tick_events > 0);
  NVARCHSIM_CHECK(failures, driver.stats().sm_wait_cycles_skipped > 14);
  NVARCHSIM_CHECK(failures,
                  driver.stats().sm_address_wait_cycles_skipped > 0);
  NVARCHSIM_CHECK(failures,
                  driver.stats().sm_execution_wait_cycles_skipped > 0);
  // These golden totals include the interval-accounted memory-wait cycles.
  NVARCHSIM_CHECK(failures,
                  driver.sm_stat_total(SmStats::kIssueCyclesNoEligibleWarp) == 139876);
  NVARCHSIM_CHECK(failures,
                  driver.sm_stat_total(SmStats::kBlockedBufferEmpty) == 1060052);
  NVARCHSIM_CHECK(failures,
                  driver.cycles() == driver.stats().tick_events +
                                         driver.stats().idle_cycles_skipped);
  NVARCHSIM_CHECK(failures, driver.sm_stat_total(SmStats::kIssuedInstructions) > 0);
  NVARCHSIM_CHECK(failures, driver.cycles() > 0);
  for (std::size_t i = 0; i < driver.stats().launches.size(); ++i) {
    const nvarchsim::model::GpuLaunchStats& launch = driver.stats().launches[i];
    NVARCHSIM_CHECK(failures, launch.ctas == launch.ctas_admitted);
    NVARCHSIM_CHECK(failures, launch.ctas == launch.ctas_completed);
    NVARCHSIM_CHECK(failures,
                    launch.placement_initial_wave_ctas <= launch.ctas);
    NVARCHSIM_CHECK(failures,
                    launch.placement_initial_wave_admitted ==
                        launch.placement_initial_wave_ctas);
    NVARCHSIM_CHECK(failures,
                    launch.placement_initial_wave_admitted +
                            launch.placement_feedback_admitted ==
                        launch.ctas);
    NVARCHSIM_CHECK(failures, launch.completed_at >= launch.first_dispatch);
  }
  if (driver.stats().launches.size() == 2) {
    const nvarchsim::model::GpuLaunchStats& first = driver.stats().launches[0];
    const nvarchsim::model::GpuLaunchStats& second = driver.stats().launches[1];
    NVARCHSIM_CHECK(failures, first.placement_initial_wave_ctas == 128);
    NVARCHSIM_CHECK(failures, first.placement_feedback_admitted == 2);
    NVARCHSIM_CHECK(failures, second.placement_initial_wave_ctas == 1);
    NVARCHSIM_CHECK(failures, second.placement_feedback_admitted == 0);
    NVARCHSIM_CHECK(failures, second.ready_at == first.completed_at);
    NVARCHSIM_CHECK(failures,
                    second.first_dispatch == second.ready_at + second.activation_cycles);
  }

  const std::string path = g_scratch + "/full-gpu-pages.nvtrc";
  std::ofstream file(path.c_str(), std::ios::binary);
  file.write(reinterpret_cast<const char*>(bytes.data()),
             static_cast<std::streamsize>(bytes.size()));
  file.close();
  NVARCHSIM_CHECK_MSG(failures, static_cast<bool>(file), "cannot write " + path);
  nvarchsim::tools::ReplayOptions options;
  options.container = path;
  options.reader_kind = "v2";
  options.full_gpu = true;
  options.config_paths.push_back(g_config_dir + "/trace_reader.txt");
  options.config_paths.push_back(g_config_dir + "/target_rtx4090.txt");
  options.config_paths.push_back(g_config_dir + "/memory_structure.txt");
  options.config_paths.push_back(g_config_dir + "/memory_latency.txt");
  options.config_paths.push_back(g_config_dir + "/sm_core.txt");
  options.config_paths.push_back(g_config_dir + "/sm_replay.txt");
  options.config_paths.push_back(g_config_dir + "/tensor_pipe.txt");
  options.config_paths.push_back(g_config_dir + "/run_sm89_full_gpu.txt");
  std::ostringstream report;
  std::ostringstream errors;
  const int exit = nvarchsim::tools::replay_container(options, report, errors);
  NVARCHSIM_CHECK_MSG(failures, exit == nvarchsim::tools::kSimExitOk,
                      errors.str() + report.str());
  NVARCHSIM_CHECK(failures,
                  report.str().find("gpu.translation.timing = ideal\n") != std::string::npos);
  NVARCHSIM_CHECK(failures,
                  report.str().find("gpu.translation.utlb = ideal\n") !=
                      std::string::npos);
  NVARCHSIM_CHECK(failures,
                  report.str().find("gpu.translation.mapping_kind.device = 1\n") !=
                      std::string::npos);
  NVARCHSIM_CHECK(failures,
                  report.str().find("gpu.translation.page_class.2mib = 1\n") !=
                      std::string::npos);
  NVARCHSIM_CHECK(failures,
                  report.str().find("trace.frames_decoded = ") != std::string::npos);
  NVARCHSIM_CHECK(failures,
                  report.str().find("gpu.runtime.dependency_records = 0\n") !=
                      std::string::npos);
  NVARCHSIM_CHECK(failures,
                  report.str().find("trace.peak_live_warp_cursors = ") !=
                      std::string::npos);
  NVARCHSIM_CHECK(failures,
                  report.str().find("trace.topology_bytes = ") != std::string::npos);
  NVARCHSIM_CHECK(failures,
                  report.str().find("gpu.sm.resident_warp_visits = ") !=
                      std::string::npos);
  NVARCHSIM_CHECK(failures,
                  report.str().find("gpu.sm.inflight_records_visited = ") !=
                      std::string::npos);

  // Phase 3A: one PRT entry lets the first warp submit while ready requests
  // from the other resident warps wait solely for that entry's completion.
  // The SM may sleep over that interval, but the counters produced by the old
  // per-cycle queries must still include every omitted cycle.
  const std::string prt_one_path = g_scratch + "/memory-prt-one.txt";
  NVARCHSIM_CHECK_MSG(failures, write_prt_one_config(prt_one_path),
                      "cannot write " + prt_one_path);
  ConfigTree prt_one_config;
  status = load_full_gpu_config(&prt_one_config, prt_one_path);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;
  nvarchsim::trace::V2Reader prt_reader(reader_config);
  status = prt_reader.open_bytes(bytes, "full-gpu-prt-one");
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;
  Engine prt_engine;
  GpuReplayDriver prt_driver(prt_engine);
  status = prt_driver.configure(prt_one_config, prt_reader);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;
  prt_driver.start();
  prt_engine.run();
  NVARCHSIM_CHECK_MSG(failures, prt_driver.finished(),
                      "PRT-one replay returned unfinished");
  NVARCHSIM_CHECK_MSG(failures, prt_driver.fault().is_ok(),
                      prt_driver.fault().detail());
  const std::uint64_t prt_skipped =
      prt_driver.stats().sm_wait_cycles_skipped;
  const std::uint64_t prt_admission_skipped =
      prt_driver.stats().sm_prt_wait_cycles_skipped;
  NVARCHSIM_CHECK_MSG(failures, prt_skipped > 14,
                      "PRT-full waits skipped no additional SM cycles");
  NVARCHSIM_CHECK_MSG(failures, prt_admission_skipped > 0,
                      "PRT-full admission wait never slept");
  NVARCHSIM_CHECK(
      failures,
      prt_driver.sm_stat_total(SmStats::kMemoryEnvironmentStructuralStalls) >=
          prt_admission_skipped);
  NVARCHSIM_CHECK(
      failures,
      prt_driver.sm_stat_total(SmStats::kBlockedBufferEmpty) >= prt_skipped);
  nvarchsim::engine::StatisticsReport memory_report;
  prt_driver.emit_memory_statistics(memory_report);
  std::uint64_t prt_wait_cycles = 0;
  for (const nvarchsim::engine::StatisticsReport::CounterRow& row :
       memory_report.counter_rows()) {
    if (row.statistic == "prt-exhaustion-wait-cycles") {
      prt_wait_cycles += row.value;
    }
  }
  NVARCHSIM_CHECK(failures, prt_wait_cycles >= prt_admission_skipped);
}

void runs_sm80_indexed_container_to_completion(Failures& failures) {
  nvarchsim::trace::StaticTableStorage statics;
  nvarchsim::trace::V2WriteRequest request;
  Status status = nvarchsim::test::build_v2_sample_request(
      0, false, nvarchsim::trace::v2::kBlockIndexSorted, &statics,
      &request, true, nvarchsim::trace::kTargetSm80);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) {
    return;
  }

  // The shared trace fixture tests stream semantics with deliberately partial
  // launch topology. Retain its first launch and reassign those three warps to
  // one complete CTA; the second launch is the fixture's spinloop lane and is
  // outside this fixed-latency SM80 smoke composition.
  request.warp_keys[2].cta[0] = 0;
  request.warp_keys[2].warp_in_cta = 2;
  request.warp_keys.resize(3);
  std::vector<nvarchsim::trace::V1Event> retained;
  for (nvarchsim::trace::V1Event& held : request.events) {
    const bool second_launch =
        (held.event.kind == nvarchsim::trace::EventKind::LaunchBegin &&
         held.event.launch_begin.launch_seq == 2) ||
        (held.event.kind == nvarchsim::trace::EventKind::LaunchEnd &&
         held.event.launch_end.launch_seq == 2) ||
        (held.event.kind == nvarchsim::trace::EventKind::Instruction &&
         held.event.instruction.warp >= 3) ||
        (held.event.kind == nvarchsim::trace::EventKind::SpinloopOperand &&
         held.event.spinloop_operand.warp >= 3);
    if (second_launch) {
      continue;
    }
    if (held.event.kind != nvarchsim::trace::EventKind::LaunchBegin) {
      retained.push_back(held);
      continue;
    }
    held.event.launch_begin.grid[0] = 1;
    held.event.launch_begin.block[0] = 96;
    retained.push_back(held);
  }
  request.events.swap(retained);

  std::vector<std::uint8_t> bytes;
  status = nvarchsim::trace::write_v2_container(request, &bytes);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) {
    return;
  }

  ConfigTree reader_config;
  status = nvarchsim::support::load_config(
      {g_config_dir + "/trace_reader_sm80.txt"}, &reader_config);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) {
    return;
  }
  nvarchsim::trace::V2Reader reader(reader_config);
  status = reader.open_bytes(bytes, "sm80 full-GPU smoke");
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) {
    return;
  }

  ConfigTree config;
  status = load_sm80_full_gpu_config(&config);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) {
    return;
  }

  Engine engine;
  GpuReplayDriver driver(engine);
  status = driver.configure(config, reader);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) {
    return;
  }
  driver.start();
  engine.run();
  NVARCHSIM_CHECK_MSG(failures, driver.finished(),
                      "SM80 full-GPU driver returned unfinished");
  NVARCHSIM_CHECK_MSG(failures, driver.fault().is_ok(),
                      driver.fault().detail());
  NVARCHSIM_CHECK(failures,
                  reader.statics().target_id == nvarchsim::trace::kTargetSm80);
  NVARCHSIM_CHECK(failures,
                  driver.sm_stat_total(SmStats::kIssuedInstructions) > 0);
}

void runs_sm80_translation_container(Failures& failures) {
  nvarchsim::test::SampleProgram program = nvarchsim::test::sample_program();
  program.allocations[0].logical_base = 0;
  program.allocations[0].length = 2ull * 1024ull * 1024ull;
  program.allocations[0].mapping_kind =
      nvarchsim::trace::AllocationMappingKind::Device;
  program.allocations[0].page_class =
      nvarchsim::trace::AllocationPageClass::Page2MiB;

  nvarchsim::trace::StaticTableStorage statics;
  Status status = nvarchsim::test::build_statics(
      program, 0, &statics, nvarchsim::trace::kTargetSm80);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;

  std::uint32_t allocation_id = 0xFFFFFFFFu;
  for (std::size_t i = 0; i < statics.tables().allocation_count; ++i) {
    if (statics.tables().allocations[i].page_class ==
        nvarchsim::trace::AllocationPageClass::Page2MiB) {
      allocation_id = static_cast<std::uint32_t>(i);
    }
  }
  NVARCHSIM_CHECK_MSG(failures, allocation_id != 0xFFFFFFFFu,
                      "SM80 translation fixture has no 2 MiB allocation");
  if (allocation_id == 0xFFFFFFFFu) return;

  nvarchsim::trace::V2WriteRequest request;
  request.statics = &statics;
  request.producer_id = 0x7472616e736c6174ull;
  request.producer_version = 5;
  request.stages.substream_decomposition = nvarchsim::trace::v2::kStageNull;
  request.stages.substream_transformation = nvarchsim::trace::v2::kStageNull;
  request.stages.generic_compressor = nvarchsim::trace::v2::kStageNull;
  request.stages.block_index = nvarchsim::trace::v2::kBlockIndexSorted;
  request.warps_per_block = 1;
  nvarchsim::trace::WarpKey key = {};
  key.launch_seq = 1;
  request.warp_keys.push_back(key);

  nvarchsim::trace::V1Event begin;
  begin.event.kind = nvarchsim::trace::EventKind::LaunchBegin;
  begin.event.launch_begin.function_id =
      function_id(statics.tables(), "vector_add");
  begin.event.launch_begin.launch_seq = 1;
  begin.event.launch_begin.grid[0] = 1;
  begin.event.launch_begin.grid[1] = 1;
  begin.event.launch_begin.grid[2] = 1;
  begin.event.launch_begin.block[0] = 32;
  begin.event.launch_begin.block[1] = 1;
  begin.event.launch_begin.block[2] = 1;
  begin.event.launch_begin.shared_bytes = 0;
  begin.event.launch_begin.stream = 0;
  request.events.push_back(begin);

  nvarchsim::trace::V1Event load;
  load.event.kind = nvarchsim::trace::EventKind::Instruction;
  load.event.instruction.warp = 0;
  load.event.instruction.static_id = nvarchsim::test::sample_static_id(
      statics.tables(), "vector_add", 0x10);
  load.event.instruction.warp_ordinal = 0;
  load.event.instruction.active_mask = 1;
  load.event.instruction.predicate_mask = 1;
  load.event.instruction.addr_first = 0;
  load.event.instruction.addr_count = 1;
  load.addrs.push_back(nvarchsim::trace::LaneAddress{
      0, static_cast<std::uint16_t>(allocation_id), 0});
  request.events.push_back(load);

  nvarchsim::trace::V1Event end;
  end.event.kind = nvarchsim::trace::EventKind::LaunchEnd;
  end.event.launch_end.launch_seq = 1;
  request.events.push_back(end);

  std::vector<std::uint8_t> bytes;
  status = nvarchsim::trace::write_v2_container(request, &bytes);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;

  ConfigTree reader_config;
  status = nvarchsim::support::load_config(
      {g_config_dir + "/trace_reader_sm80.txt"}, &reader_config);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;

  ConfigTree translation_config;
  status = load_sm80_translation_config(&translation_config);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;
  nvarchsim::trace::V2Reader translation_reader(reader_config);
  status = translation_reader.open_bytes(bytes, "SM80 translation fixture");
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;
  Engine translation_engine;
  GpuReplayDriver translation_driver(translation_engine);
  status = translation_driver.configure(translation_config,
                                        translation_reader, 1);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;
  translation_driver.start();
  translation_engine.run();
  NVARCHSIM_CHECK_MSG(failures, translation_driver.finished(),
                      "SM80 translation replay did not finish");
  NVARCHSIM_CHECK(failures,
                  std::string(translation_driver.translation_kind()) ==
                      "utlb_2mib");
  StatisticsReport translation_stats;
  translation_driver.emit_memory_statistics(translation_stats);
  NVARCHSIM_CHECK(failures,
                  counter_value(translation_stats,
                                "memory.translation",
                                "translation-utlb-lookups") == 1);
  NVARCHSIM_CHECK(failures,
                  counter_value(translation_stats,
                                "memory.translation",
                                "translation-utlb-misses") == 1);
  NVARCHSIM_CHECK(failures,
                  counter_value(translation_stats,
                                "memory.translation",
                                "translation-utlb-fills") == 1);

  ConfigTree smoke_config;
  status = load_sm80_full_gpu_config(&smoke_config);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;
  nvarchsim::trace::V2Reader smoke_reader(reader_config);
  status = smoke_reader.open_bytes(bytes, "SM80 ideal translation fixture");
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;
  Engine smoke_engine;
  GpuReplayDriver smoke_driver(smoke_engine);
  status = smoke_driver.configure(smoke_config, smoke_reader, 1);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;
  smoke_driver.start();
  smoke_engine.run();
  NVARCHSIM_CHECK(failures,
                  std::string(smoke_driver.translation_kind()) == "ideal");
  NVARCHSIM_CHECK(failures,
                  smoke_driver.cycles() == translation_driver.cycles());

  const std::string path = g_scratch + "/sm80-translation.nvtrc";
  std::ofstream container(path.c_str(), std::ios::binary);
  container.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
  container.close();
  NVARCHSIM_CHECK_MSG(failures, static_cast<bool>(container),
                      "cannot write " + path);
  if (!container) return;

  nvarchsim::tools::ReplayOptions options;
  options.container = path;
  options.reader_kind = "v2";
  options.full_gpu = true;
  options.modeled_sm_count = 1;
  options.config_paths = {
      g_config_dir + "/trace_reader_sm80.txt",
      g_config_dir + "/target_a800.txt",
      g_config_dir + "/memory_structure.txt",
      g_config_dir + "/memory_latency.txt",
      g_config_dir + "/sm_core_sm80.txt",
      g_config_dir + "/sm_replay.txt",
      g_config_dir + "/tensor_pipe.txt",
      g_config_dir + "/run_sm80_translation.txt",
  };
  std::ostringstream report;
  std::ostringstream errors;
  const int exit = nvarchsim::tools::replay_container(
      options, report, errors);
  NVARCHSIM_CHECK_MSG(failures, exit == nvarchsim::tools::kSimExitOk,
                      errors.str() + report.str());
  NVARCHSIM_CHECK(failures,
                  report.str().find("gpu.translation.utlb = utlb_2mib\n") !=
                      std::string::npos);
  NVARCHSIM_CHECK(
      failures,
      report.str().find(
          "memory.translation.translation-utlb-lookups = 1\n") !=
          std::string::npos);
  NVARCHSIM_CHECK(
      failures,
      report.str().find(
          "memory.translation.translation-utlb-misses = 1\n") !=
          std::string::npos);
  NVARCHSIM_CHECK(
      failures,
      report.str().find(
          "memory.translation.translation-utlb-fills = 1\n") !=
          std::string::npos);

  options.full_gpu = false;
  options.modeled_sm_count = 0;
  report.str(std::string());
  report.clear();
  errors.str(std::string());
  errors.clear();
  const int single_exit = nvarchsim::tools::replay_container(
      options, report, errors);
  NVARCHSIM_CHECK_MSG(failures, single_exit == nvarchsim::tools::kSimExitOk,
                      errors.str() + report.str());
  NVARCHSIM_CHECK(
      failures,
      report.str().find("gpu.translation.utlb = utlb_2mib\n") !=
          std::string::npos);
  NVARCHSIM_CHECK(
      failures,
      report.str().find(
          "memory.translation.translation-utlb-lookups = 1\n") !=
          std::string::npos);
}

void rejects_unrecorded_multi_stream(Failures& failures) {
  nvarchsim::trace::StaticTableStorage statics;
  nvarchsim::trace::V2WriteRequest request;
  Status status = nvarchsim::test::build_v2_sample_request(
      0, false, nvarchsim::trace::v2::kBlockIndexSorted, &statics, &request,
      false, nvarchsim::trace::kTargetSm80);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;
  for (nvarchsim::trace::V1Event& event : request.events) {
    if (event.event.kind == nvarchsim::trace::EventKind::LaunchBegin &&
        event.event.launch_begin.launch_seq == 2) {
      event.event.launch_begin.stream = 17;
    }
  }
  std::vector<std::uint8_t> bytes;
  status = nvarchsim::trace::write_v2_container(request, &bytes);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;
  ConfigTree reader_config;
  status = nvarchsim::support::load_config(
      {g_config_dir + "/trace_reader_sm80.txt"}, &reader_config);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;
  nvarchsim::trace::V2Reader reader(reader_config);
  status = reader.open_bytes(bytes, "unrecorded multi-stream fixture");
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;
  ConfigTree config;
  status = load_sm80_full_gpu_config(&config);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;
  Engine engine;
  GpuReplayDriver driver(engine);
  status = driver.configure(config, reader, 1);
  NVARCHSIM_CHECK(failures, !status.is_ok());
  NVARCHSIM_CHECK(failures,
                  std::string(status.identifier()) ==
                      nvarchsim::support::diagnostic_id::kFidelityUnavailable);
  NVARCHSIM_CHECK(failures,
                  driver.state() == GpuReplayDriver::LifecycleState::Constructed);
  const Status retried = driver.configure(config, reader, 1);
  NVARCHSIM_CHECK(failures,
                  !retried.is_ok() &&
                      std::string(retried.identifier()) ==
                          nvarchsim::support::diagnostic_id::kFidelityUnavailable);
}

void rejects_sm120_without_a_matching_model(Failures& failures) {
  nvarchsim::trace::StaticTableStorage statics;
  nvarchsim::trace::V2WriteRequest request;
  Status status = nvarchsim::test::build_v2_sample_request(
      0, false, nvarchsim::trace::v2::kBlockIndexSorted, &statics, &request,
      false, nvarchsim::trace::kTargetSm120);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;

  ConfigTree writer_config;
  status = nvarchsim::support::load_config(
      {g_config_dir + "/trace_v2_writer.txt"}, &writer_config);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;
  status = nvarchsim::trace::load_v2_write_options(
      writer_config, &request.stages, &request.warps_per_block);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;

  std::vector<std::uint8_t> bytes;
  status = nvarchsim::trace::write_v2_container(request, &bytes);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;

  ConfigTree targetless_config;
  status = nvarchsim::support::load_config(
      {g_config_dir + "/trace_reader_sm120.txt"}, &targetless_config);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;
  nvarchsim::trace::V2Reader direct_reader(targetless_config);
  status = direct_reader.open_bytes(bytes, "direct-sm120-target");
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;
  Engine direct_engine;
  GpuReplayDriver direct_driver(direct_engine);
  status = direct_driver.configure(targetless_config, direct_reader);
  NVARCHSIM_CHECK_MSG(
      failures,
      !status.is_ok() &&
          status.detail().find("requires target.compute_capability") !=
              std::string::npos,
      status.detail());

  const std::string path = g_scratch + "/sm120-target.nvtrc";
  std::ofstream file(path.c_str(), std::ios::binary);
  file.write(reinterpret_cast<const char*>(bytes.data()),
             static_cast<std::streamsize>(bytes.size()));
  file.close();
  NVARCHSIM_CHECK_MSG(failures, static_cast<bool>(file), "cannot write " + path);
  if (!file) return;

  nvarchsim::tools::ReplayOptions options;
  options.container = path;
  options.reader_kind = "v2";
  options.config_paths.push_back(g_config_dir + "/trace_reader_sm120.txt");
  std::ostringstream report;
  std::ostringstream errors;
  int exit = nvarchsim::tools::replay_container(options, report, errors);
  NVARCHSIM_CHECK_MSG(failures,
                      exit == nvarchsim::tools::kSimExitNotRunnable,
                      errors.str() + report.str());
  NVARCHSIM_CHECK_MSG(
      failures,
      errors.str().find("requires target.compute_capability") != std::string::npos,
      errors.str());

  options.config_paths.push_back(g_config_dir + "/target_rtx4090.txt");
  report.str(std::string());
  report.clear();
  errors.str(std::string());
  errors.clear();
  exit = nvarchsim::tools::replay_container(options, report, errors);
  NVARCHSIM_CHECK_MSG(failures,
                      exit == nvarchsim::tools::kSimExitNotRunnable,
                      errors.str() + report.str());
  NVARCHSIM_CHECK_MSG(
      failures,
      errors.str().find("sm_120 cannot be replayed by modeled target sm_89") !=
          std::string::npos,
      errors.str());
}

void runs_complete_workload_on_one_modeled_sm(Failures& failures) {
  nvarchsim::trace::StaticTableStorage statics;
  nvarchsim::trace::V2WriteRequest request;
  Status status = nvarchsim::test::build_v2_sample_request(
      0, false, nvarchsim::trace::v2::kBlockIndexSorted, &statics, &request,
      true);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) {
    return;
  }

  // The shared sample intentionally contains an incomplete CTA for the
  // rejection test. Replace its dynamic side with seven complete 256-thread
  // CTAs: six fill one SM and the seventh exercises release-driven dispatch.
  const std::uint32_t cta_count = 7;
  const std::uint32_t warps_per_cta = 8;
  const std::uint32_t function = function_id(statics.tables(), "reduce_sum");
  const std::uint32_t instruction =
      nvarchsim::test::sample_static_id(statics.tables(), "reduce_sum", 0x30);
  request.warp_keys.clear();
  for (std::uint32_t cta = 0; cta < cta_count; ++cta) {
    for (std::uint16_t warp = 0; warp < warps_per_cta; ++warp) {
      nvarchsim::trace::WarpKey key;
      key.launch_seq = 1;
      key.cta[0] = cta;
      key.cta[1] = 0;
      key.cta[2] = 0;
      key.warp_in_cta = warp;
      request.warp_keys.push_back(key);
    }
  }
  request.events.clear();
  nvarchsim::trace::V1Event begin;
  begin.event.kind = nvarchsim::trace::EventKind::LaunchBegin;
  begin.event.launch_begin.function_id = function;
  begin.event.launch_begin.launch_seq = 1;
  begin.event.launch_begin.grid[0] = cta_count;
  begin.event.launch_begin.grid[1] = 1;
  begin.event.launch_begin.grid[2] = 1;
  begin.event.launch_begin.block[0] = warps_per_cta * 32;
  begin.event.launch_begin.block[1] = 1;
  begin.event.launch_begin.block[2] = 1;
  begin.event.launch_begin.shared_bytes = 0;
  begin.event.launch_begin.stream = 0;
  request.events.push_back(begin);
  for (std::size_t warp = 0; warp < request.warp_keys.size(); ++warp) {
    append_instruction(
        &request.events,
        static_cast<nvarchsim::trace::WarpHandle>(warp), instruction, 0);
  }
  nvarchsim::trace::V1Event end;
  end.event.kind = nvarchsim::trace::EventKind::LaunchEnd;
  end.event.launch_end.launch_seq = 1;
  request.events.push_back(end);

  std::vector<std::uint8_t> bytes;
  status = nvarchsim::trace::write_v2_container(request, &bytes);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) {
    return;
  }

  const std::string container_path = g_scratch + "/modeled-sm.nvtrc";
  std::ofstream container(container_path.c_str(), std::ios::binary);
  container.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
  container.close();
  NVARCHSIM_CHECK_MSG(failures, static_cast<bool>(container),
                      "cannot write " + container_path);
  if (!container) {
    return;
  }

  nvarchsim::tools::ReplayOptions options;
  options.container = container_path;
  options.reader_kind = "v2";
  options.full_gpu = true;
  options.modeled_sm_count = 1;
  options.config_paths.push_back(g_config_dir + "/trace_reader.txt");
  options.config_paths.push_back(g_config_dir + "/target_rtx4090.txt");
  options.config_paths.push_back(g_config_dir + "/memory_structure.txt");
  options.config_paths.push_back(g_config_dir + "/memory_latency.txt");
  options.config_paths.push_back(g_config_dir + "/sm_core.txt");
  options.config_paths.push_back(g_config_dir + "/sm_replay.txt");
  options.config_paths.push_back(g_config_dir + "/tensor_pipe.txt");
  options.config_paths.push_back(g_config_dir + "/run_sm89_full_gpu.txt");

  std::ostringstream report;
  std::ostringstream errors;
  const int exit = nvarchsim::tools::replay_container(options, report, errors);
  NVARCHSIM_CHECK_MSG(failures, exit == nvarchsim::tools::kSimExitOk,
                      errors.str() + report.str());
  NVARCHSIM_CHECK(failures,
                  report.str().find("sim.target.sm_count = 128\n") !=
                      std::string::npos);
  NVARCHSIM_CHECK(failures,
                  report.str().find("sim.modeled_sm_count = 1\n") !=
                      std::string::npos);
  NVARCHSIM_CHECK(failures,
                  report.str().find("sim.finished = 1\n") != std::string::npos);
  NVARCHSIM_CHECK(failures,
                  report.str().find("gpu.ctas = 7\n") != std::string::npos);
  NVARCHSIM_CHECK(failures,
                  report.str().find("gpu.launch_0.ctas_completed = 7\n") !=
                      std::string::npos);
  NVARCHSIM_CHECK(failures,
                  report.str().find("gpu.placement.feedback_admissions = 1\n") !=
                      std::string::npos);

  options.full_gpu = false;
  report.str(std::string());
  report.clear();
  errors.str(std::string());
  errors.clear();
  const int rejected =
      nvarchsim::tools::replay_container(options, report, errors);
  NVARCHSIM_CHECK(failures,
                  rejected == nvarchsim::tools::kSimExitNotRunnable);
  NVARCHSIM_CHECK(failures,
                  errors.str().find("--modeled-sm-count requires --full-gpu") !=
                      std::string::npos);
}

void rejects_an_incomplete_launch_topology(Failures& failures) {
  nvarchsim::trace::StaticTableStorage statics;
  nvarchsim::trace::V2WriteRequest request;
  Status status = nvarchsim::test::build_v2_sample_request(
      0, false, 0, &statics, &request, true);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) {
    return;
  }

  ConfigTree writer_config;
  status = nvarchsim::support::load_config({g_config_dir + "/trace_v2_writer.txt"},
                                           &writer_config);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) {
    return;
  }
  status = nvarchsim::trace::load_v2_write_options(
      writer_config, &request.stages, &request.warps_per_block);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) {
    return;
  }

  std::vector<std::uint8_t> bytes;
  status = nvarchsim::trace::write_v2_container(request, &bytes);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) {
    return;
  }

  ConfigTree reader_config;
  status = nvarchsim::support::load_config(
      {g_config_dir + "/trace_reader.txt"}, &reader_config);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) {
    return;
  }
  nvarchsim::trace::V2Reader reader(reader_config);
  status = reader.open_bytes(bytes, "incomplete full-GPU trace");
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) {
    return;
  }

  ConfigTree config;
  status = load_full_gpu_config(&config);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status.detail());
  if (!status.is_ok()) {
    return;
  }
  Engine engine;
  GpuReplayDriver driver(engine);
  const Status configured = driver.configure(config, reader);
  NVARCHSIM_CHECK_MSG(
      failures,
      !configured.is_ok() &&
          std::string(configured.identifier()) ==
              nvarchsim::support::diagnostic_id::kIntegrity &&
          configured.detail().find("contiguous warps") != std::string::npos,
      configured.detail());
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s <config-dir> <scratch-dir>\n", argv[0]);
    return 2;
  }
  g_config_dir = argv[1];
  g_scratch = argv[2];

  Failures failures;
  runs_a_small_indexed_container_to_completion(failures);
  runs_sm80_indexed_container_to_completion(failures);
  runs_sm80_translation_container(failures);
  rejects_unrecorded_multi_stream(failures);
  reports_indexed_instruction_semantic_failure(failures);
  runs_complete_workload_on_one_modeled_sm(failures);
  rejects_an_incomplete_launch_topology(failures);
  port_ready_cycle_wakes_sm(failures);
  warp_timer_wakes_sm(failures);
  rejects_sm120_without_a_matching_model(failures);
  return failures.report("model/gpu-replay-driver");
}
