#include "replay_run.h"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <ostream>
#include <sstream>

#include "engine/engine_seam.h"
#include "engine/statistics.h"
#include "model/gpu_replay_driver.h"
#include "model/memory_environment.h"
#include "model/replay_driver.h"
#include "model/target_identity.h"
#include "region_reader.h"
#include "support/config_tree.h"
#include "support/diagnostic.h"
#include "support/parameter_provenance.h"
#include "trace/trace_seam.h"
#include "trace/static_tables.h"

namespace nvarchsim {
namespace tools {

namespace {

// The report is a config file, so a counter is a key and a value is a number.
// Nothing here names a statistic: the strings come from engine::Counter, which
// the model constructed.
class ReportSink : public engine::StatisticsSink {
 public:
  explicit ReportSink(std::ostream& out) : out_(out) {}

  void emit_counter(const char* component, const engine::Counter& counter) override {
    out_ << component << "." << counter.name() << " = " << counter.value() << "\n";
  }

  void emit_histogram(const char* component, const engine::Histogram& histogram) override {
    for (std::size_t bucket = 0; bucket < histogram.bucket_count(); ++bucket) {
      out_ << component << "." << histogram.name() << ".le_" << histogram.upper_bound(bucket)
           << " = " << histogram.count(bucket) << "\n";
    }
  }

 private:
  std::ostream& out_;
};

// The clock the simulation rate of spec-07 section 6 is taken against. A rate
// is warp-instructions per second of somebody's waiting, so it is wall clock;
// steady_clock so an adjustment of the machine's date mid-run cannot change the
// interval.
using Clock = std::chrono::steady_clock;

double seconds_since(const Clock::time_point& start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

void write_translation_trace(std::ostream& report,
                             const trace::StaticTables& tables,
                             const char* utlb_kind) {
  const trace::AllocationStatistics stats = trace::scan_allocation_statistics(tables);
  report << "gpu.translation.timing = ideal\n";
  report << "gpu.translation.utlb = " << utlb_kind << "\n";
  report << "gpu.translation.mapping_rows = " << stats.rows << "\n";
  report << "gpu.translation.mapping_kind.unknown = " << stats.mapping_unknown << "\n";
  report << "gpu.translation.mapping_kind.device = " << stats.mapping_device << "\n";
  report << "gpu.translation.mapping_kind.managed = " << stats.mapping_managed << "\n";
  report << "gpu.translation.mapping_kind.module_global = " << stats.mapping_module_global
         << "\n";
  report << "gpu.translation.page_class.unknown = " << stats.page_unknown << "\n";
  report << "gpu.translation.page_class.4kib = " << stats.page_4kib << "\n";
  report << "gpu.translation.page_class.64kib = " << stats.page_64kib << "\n";
  report << "gpu.translation.page_class.2mib = " << stats.page_2mib << "\n";
  report << "gpu.translation.page_class.512mib = " << stats.page_512mib << "\n";
}

support::Status load_translation_for_single_sm(const support::ConfigTree& config,
                                               model::TranslationParams* out) {
  // Legacy single-SM compositions predate the translation selection. They
  // retain ideal translation explicitly in the report; a composition that
  // names target.translation.* is always parsed and cannot be silently ignored.
  if (config.keys_under("target.translation").empty()) {
    *out = model::TranslationParams{model::TranslationKind::Ideal, 0, 0};
    return support::Status::ok();
  }
  return model::load_translation_params(config, out);
}

void write_status(std::ostream& out, const char* prefix, const support::Status& status) {
  out << prefix << ".identifier = " << (status.is_ok() ? "none" : status.identifier()) << "\n";
  // The detail is free text and a report is a config file, so it is written on
  // one line with nothing that would end a value early. A detail is a sentence
  // and this project writes no diagnostic containing a newline or a '#'.
  std::string detail = status.detail();
  for (std::size_t i = 0; i < detail.size(); ++i) {
    if (detail[i] == '\n' || detail[i] == '\r' || detail[i] == '#') {
      detail[i] = ' ';
    }
  }
  out << prefix << ".detail = " << (detail.empty() ? std::string("none") : detail) << "\n";
}

struct TargetDescription {
  TargetDescription()
      : configured(false),
        sku(),
        compute_capability(0),
        compute_capability_provenance(),
        sm_count(0),
        sm_count_provenance(),
        trace_arch(),
        device_sku(),
        timing_model(),
        fidelity_tier() {}

  bool configured;
  std::string sku;
  std::uint64_t compute_capability;
  std::string compute_capability_provenance;
  std::uint64_t sm_count;
  std::string sm_count_provenance;
  std::string trace_arch;
  std::string device_sku;
  std::string timing_model;
  std::string fidelity_tier;
};

// A target layer is optional so historical sm_89 reports that predate target
// files remain reproducible. check_trace_target keeps that exception confined
// to sm_89; every newer trace target must name the model it is replayed with.
support::Status read_target(const support::ConfigTree& config, TargetDescription* out) {
  TargetDescription target;
  if (config.keys_under("target").empty()) {
    *out = target;
    return support::Status::ok();
  }

  support::Status read = config.get_str("target.sku", &target.sku);
  if (!read.is_ok()) {
    return read;
  }
  read = config.get_u64("target.compute_capability", &target.compute_capability);
  if (!read.is_ok()) {
    return read;
  }
  read = config.get_str("target.compute_capability.provenance",
                        &target.compute_capability_provenance);
  if (!read.is_ok()) {
    return read;
  }
  read = config.get_u64("target.sm_count", &target.sm_count);
  if (!read.is_ok()) {
    return read;
  }
  read = config.get_str("target.sm_count.provenance", &target.sm_count_provenance);
  if (!read.is_ok()) {
    return read;
  }

  target.configured = true;
  *out = target;
  return support::Status::ok();
}

// The census of the composed configuration, as report lines. Every tag of the
// closed set is stated, zero included, in the strength order the set defines,
// so two reports put the two counts in the same order without consulting the
// code that wrote them.
void write_provenance_census(std::ostream& report,
                             const support::ProvenanceCensus& census) {
  const std::vector<support::ProvenanceTag> tags = support::provenance_tags();
  for (std::size_t i = 0; i < tags.size(); ++i) {
    report << "provenance.census." << support::provenance_tag_name(tags[i]) << " = "
           << census.count(tags[i]) << "\n";
  }
  report << "provenance.census.mechanism_selectors = " << census.mechanism_selectors << "\n";
  report << "provenance.census.exempt = " << census.exempt << "\n";
}

// The same census as one line per hardware parameter, for a caller auditing
// what a run quoted. An untagged row carries "none" in the tag column, so the
// list is also the diagnosis of a composition the run below refused.
support::Status write_provenance_list(const std::string& path,
                                      const support::ProvenanceCensus& census) {
  std::ofstream list(path.c_str());
  if (!list) {
    return support::Status::error(support::diagnostic_id::kFileUnwritable,
                                 "cannot open " + path + " for writing");
  }
  for (std::size_t i = 0; i < census.hardware.size(); ++i) {
    const support::ProvenanceCensusRow& row = census.hardware[i];
    list << row.key << "\t" << row.value << "\t"
         << (row.has_tag ? support::provenance_tag_name(row.tag) : "none") << "\t" << row.path
         << ":" << row.line << "\n";
  }
  return support::Status::ok();
}

// One Status for a check that can find many violations, in the shape
// check_parameter_provenance uses: the detail lists every untagged key with
// the file it was set in, so a composition is fixed in one pass.
support::Status check_census(const support::ProvenanceCensus& census) {
  std::vector<const support::ProvenanceCensusRow*> untagged;
  for (std::size_t i = 0; i < census.hardware.size(); ++i) {
    if (!census.hardware[i].has_tag) {
      untagged.push_back(&census.hardware[i]);
    }
  }
  if (untagged.empty()) {
    return support::Status::ok();
  }
  std::ostringstream detail;
  detail << untagged.size() << " hardware parameter(s) of the composed configuration have no "
          << "provenance tag";
  for (std::size_t i = 0; i < untagged.size(); ++i) {
    detail << "\n  no tag: " << untagged[i]->key << " = " << untagged[i]->value << ", set at "
           << untagged[i]->path << ":" << untagged[i]->line;
  }
  return support::Status::error(support::diagnostic_id::kProvenanceUntaggedParameter,
                                detail.str());
}

void write_target(std::ostream& report, const TargetDescription& target) {
  report << "sim.target.configured = " << (target.configured ? 1 : 0) << "\n";
  if (!target.configured) {
    return;
  }
  report << "sim.target.sku = " << target.sku << "\n";
  report << "sim.target.compute_capability = " << target.compute_capability << "\n";
  report << "sim.target.compute_capability.provenance = "
         << target.compute_capability_provenance << "\n";
  report << "sim.target.sm_count = " << target.sm_count << "\n";
  report << "sim.target.sm_count.provenance = " << target.sm_count_provenance << "\n";
  report << "sim.target.trace_arch = " << target.trace_arch << "\n";
  report << "sim.target.device_sku = " << target.device_sku << "\n";
  report << "sim.target.timing_model = " << target.timing_model << "\n";
  report << "sim.target.fidelity_tier = " << target.fidelity_tier << "\n";
}

void write_trace_target(std::ostream& report,
                        const trace::StaticTables& statics) {
  report << "sim.trace.target_id = " << statics.target_id << "\n";
  const trace::TraceTargetDescriptor* target =
      trace::trace_target_by_id(statics.target_id);
  if (target != nullptr) {
    report << "sim.trace.target = " << target->name << "\n";
  }
  std::map<std::uint32_t, std::uint64_t> function_targets;
  for (std::size_t i = 0; i < statics.function_count; ++i) {
    ++function_targets[statics.functions[i].target_id];
  }
  report << "sim.trace.function_target_count = " << function_targets.size() << "\n";
  for (const std::pair<const std::uint32_t, std::uint64_t>& row : function_targets) {
    report << "sim.trace.function_target_" << row.first << "_rows = "
           << row.second << "\n";
  }
}

struct PmuReportField {
  const char* name;
  model::SmStats::Id id;
};

constexpr PmuReportField kPmuReportFields[] = {
    {"global_load_instructions", model::SmStats::kPmuGlobalLoadInstructions},
    {"global_store_instructions", model::SmStats::kPmuGlobalStoreInstructions},
    {"global_atomic_instructions", model::SmStats::kPmuGlobalAtomicInstructions},
    {"global_reduction_instructions", model::SmStats::kPmuGlobalReductionInstructions},
    {"global_async_copy_instructions", model::SmStats::kPmuGlobalAsyncCopyInstructions},
    {"shared_load_instructions", model::SmStats::kPmuSharedLoadInstructions},
    {"shared_store_instructions", model::SmStats::kPmuSharedStoreInstructions},
    {"shared_atomic_instructions", model::SmStats::kPmuSharedAtomicInstructions},
    {"shared_reduction_instructions", model::SmStats::kPmuSharedReductionInstructions},
    {"shared_async_copy_instructions", model::SmStats::kPmuSharedAsyncCopyInstructions},
    {"other_memory_instructions", model::SmStats::kPmuOtherMemoryInstructions},
    {"pipe_lsu_instructions", model::SmStats::kPmuPipeLsuInstructions},
    {"pipe_alu_instructions", model::SmStats::kPmuPipeAluInstructions},
    {"pipe_fma_instructions", model::SmStats::kPmuPipeFmaInstructions},
    {"pipe_fp64_instructions", model::SmStats::kPmuPipeFp64Instructions},
    {"pipe_tensor_instructions", model::SmStats::kPmuPipeTensorInstructions},
    {"pipe_cbu_instructions", model::SmStats::kPmuPipeCbuInstructions},
    {"pipe_uniform_instructions", model::SmStats::kPmuPipeUniformInstructions},
    {"pipe_mio_instructions", model::SmStats::kPmuPipeMioInstructions},
    {"pipe_special_function_instructions",
     model::SmStats::kPmuPipeSpecialFunctionInstructions},
    {"hw_pipe_lsu_instructions", model::SmStats::kPmuHwPipeLsuInstructions},
    {"hw_pipe_adu_instructions", model::SmStats::kPmuHwPipeAduInstructions},
    {"hw_pipe_alu_instructions", model::SmStats::kPmuHwPipeAluInstructions},
    {"hw_pipe_fma_instructions", model::SmStats::kPmuHwPipeFmaInstructions},
    {"hw_pipe_fp64_instructions", model::SmStats::kPmuHwPipeFp64Instructions},
    {"hw_pipe_tensor_instructions", model::SmStats::kPmuHwPipeTensorInstructions},
    {"hw_pipe_cbu_instructions", model::SmStats::kPmuHwPipeCbuInstructions},
    {"hw_pipe_uniform_instructions", model::SmStats::kPmuHwPipeUniformInstructions},
    {"hw_pipe_xu_instructions", model::SmStats::kPmuHwPipeXuInstructions},
};

void write_pmu_counters(std::ostream& report,
                        const model::GpuReplayDriver& driver) {
  report << "gpu.sm.pmu.warp_instructions = "
         << driver.sm_stat_total(model::SmStats::kIssuedInstructions) << "\n";
  for (std::size_t i = 0;
       i < sizeof(kPmuReportFields) / sizeof(kPmuReportFields[0]); ++i) {
    report << "gpu.sm.pmu." << kPmuReportFields[i].name << " = "
           << driver.sm_stat_total(kPmuReportFields[i].id) << "\n";
  }
}

// The region declaration that travels with a container. It is a configuration
// file of its own rather than three more command-line arguments, because the
// producer of the container is what knows the answer and a caller retyping it
// is a caller who can get it wrong.
support::Status read_region(const std::string& path, RegionBounds* out) {
  support::ConfigTree tree;
  std::vector<std::string> paths;
  paths.push_back(path);
  support::Status read = support::load_config(paths, &tree);
  if (!read.is_ok()) {
    return read;
  }
  read = tree.get_str("region.function", &out->function);
  if (!read.is_ok()) {
    return read;
  }
  std::uint64_t open = 0;
  read = tree.get_u64("region.open_pc", &open);
  if (!read.is_ok()) {
    return read;
  }
  std::uint64_t close = 0;
  read = tree.get_u64("region.close_pc", &close);
  if (!read.is_ok()) {
    return read;
  }
  out->open_pc = static_cast<std::uint32_t>(open);
  out->close_pc = static_cast<std::uint32_t>(close);
  return support::Status::ok();
}

}  // namespace

ReplayOptions::ReplayOptions()
    : config_paths(),
      container(),
      reader_kind("v1"),
      sm_id(0),
      full_gpu(false),
      modeled_sm_count(0),
      region_path(),
      provenance_list_path() {}

int replay_container(const ReplayOptions& options, std::ostream& report, std::ostream& errors) {
  if (options.modeled_sm_count != 0 && !options.full_gpu) {
    errors << "nvas-sim: --modeled-sm-count requires --full-gpu so every CTA is retained\n";
    return kSimExitNotRunnable;
  }
  support::ConfigTree config;
  const support::Status loaded = support::load_config(options.config_paths, &config);
  if (!loaded.is_ok()) {
    errors << "nvas-sim: " << loaded.identifier() << ": " << loaded.detail() << "\n";
    return kSimExitNotRunnable;
  }

  // The census runs before anything is read out of the tree, so a composition
  // with an untagged hardware parameter fails as not runnable rather than as a
  // run that stopped partway: the parameter set is stated by the files, and a
  // run that could not say where every number came from is not a run whose
  // cycle count can be attributed to them.
  const support::ProvenanceCensus census = support::census_parameter_provenance(config);
  if (!options.provenance_list_path.empty()) {
    const support::Status listed = write_provenance_list(options.provenance_list_path, census);
    if (!listed.is_ok()) {
      errors << "nvas-sim: " << listed.identifier() << ": " << listed.detail() << "\n";
      return kSimExitNotRunnable;
    }
  }
  const support::Status censused = check_census(census);
  if (!censused.is_ok()) {
    errors << "nvas-sim: " << censused.identifier() << ": " << censused.detail() << "\n";
    return kSimExitNotRunnable;
  }

  TargetDescription target;
  const support::Status target_loaded = read_target(config, &target);
  if (!target_loaded.is_ok()) {
    errors << "nvas-sim: " << target_loaded.identifier() << ": " << target_loaded.detail()
           << "\n";
    return kSimExitNotRunnable;
  }

  std::unique_ptr<trace::TraceReader> reader;
  if (options.reader_kind == "v1") {
    reader = trace::make_v1_reader(config);
  } else if (options.reader_kind == "v2") {
    reader = trace::make_v2_reader(config);
  } else {
    errors << "nvas-sim: --reader is \"" << options.reader_kind
           << "\"; this project has two container encodings, v1 and v2\n";
    return kSimExitNotRunnable;
  }

  const Clock::time_point open_began = Clock::now();
  const support::Status opened = reader->open(options.container);
  const double open_seconds = seconds_since(open_began);
  if (!opened.is_ok()) {
    errors << "nvas-sim: " << opened.identifier() << ": " << opened.detail() << "\n";
    return kSimExitRunFailed;
  }

  std::unique_ptr<RegionReader> filter;
  trace::TraceReader* source = reader.get();
  RegionBounds bounds;
  bounds.open_pc = 0;
  bounds.close_pc = 0;
  if (!options.region_path.empty()) {
    const support::Status declared = read_region(options.region_path, &bounds);
    if (!declared.is_ok()) {
      errors << "nvas-sim: " << declared.identifier() << ": " << declared.detail() << "\n";
      return kSimExitNotRunnable;
    }
    filter.reset(new RegionReader(reader.get(), bounds));
    if (!filter->fault().is_ok()) {
      errors << "nvas-sim: " << filter->fault().identifier() << ": " << filter->fault().detail()
             << "\n";
      return kSimExitRunFailed;
    }
    source = filter.get();
  }

  model::ReplayTargetIdentity replay_target = {};
  const support::Status target_matches = model::resolve_replay_target(
      config, source->statics(), !options.full_gpu, &replay_target);
  if (!target_matches.is_ok()) {
    errors << "nvas-sim: " << target_matches.identifier() << ": "
           << target_matches.detail() << "\n";
    return kSimExitNotRunnable;
  }
  if (target.configured) {
    target.trace_arch = replay_target.fidelity.trace_arch;
    target.device_sku = replay_target.fidelity.device_sku;
    target.timing_model = replay_target.fidelity.timing_model;
    target.fidelity_tier = replay_target.fidelity.fidelity_tier;
  }

  if (options.full_gpu) {
    if (filter) {
      errors << "nvas-sim: --full-gpu replays complete kernel launches and cannot be combined "
                "with --region\n";
      return kSimExitNotRunnable;
    }
    engine::Engine engine;
    model::GpuReplayDriver driver(engine);
    const support::Status configured =
        driver.configure(config, *source, options.modeled_sm_count);
    if (!configured.is_ok()) {
      errors << "nvas-sim: " << configured.identifier() << ": " << configured.detail() << "\n";
      return kSimExitNotRunnable;
    }
    const Clock::time_point run_began = Clock::now();
    const support::Status started = driver.start();
    if (!started.is_ok()) {
      errors << "nvas-sim: " << started.identifier() << ": " << started.detail() << "\n";
      return kSimExitRunFailed;
    }
    engine.run();
    driver.finalize_statistics();
    const double run_seconds = seconds_since(run_began);

    report << "# nvas-sim full-GPU replay report.\n";
    report << "sim.container = " << options.container << "\n";
    write_target(report, target);
    write_provenance_census(report, census);
    write_trace_target(report, source->statics());
    report << "sim.reader = " << options.reader_kind << "\n";
    report << "sim.mode = full_gpu\n";
    report << "sim.modeled_sm_count = " << driver.modeled_sm_count() << "\n";
    report << "sim.slice = whole_container\n";
    report << "sim.cycles = " << driver.cycles() << "\n";
    report << "sim.finished = " << (driver.finished() ? 1 : 0) << "\n";
    report << std::fixed << std::setprecision(6);
    report << "sim.elapsed.open_seconds = " << open_seconds << "\n";
    report << "sim.elapsed.run_seconds = " << run_seconds << "\n";
    report.unsetf(std::ios::floatfield);
    const support::Status run_status = driver.stall_status();
    write_status(report, "sim.fault", run_status);

    const model::GpuReplayStats& stats = driver.stats();
    write_translation_trace(report, source->statics(), driver.translation_kind());
    report << "gpu.rows_loaded = " << stats.rows_loaded << "\n";
    if (run_seconds > 0.0) {
      report << std::fixed << std::setprecision(1);
      report << "sim.rate.warp_instructions_per_second = "
             << static_cast<double>(stats.rows_loaded) / run_seconds << "\n";
      report.unsetf(std::ios::floatfield);
    }
    report << "gpu.lane_addresses_loaded = " << stats.lane_addresses_loaded << "\n";
    report << "gpu.operand_values_loaded = " << stats.operand_values_loaded << "\n";
    report << "gpu.warps = " << stats.warps << "\n";
    report << "gpu.ctas = " << stats.ctas << "\n";
    const trace::TraceReaderStats reader_stats = source->performance_stats();
    report << "trace.stored_bytes = " << reader_stats.stored_bytes << "\n";
    report << "trace.canonical_bytes_materialized = "
           << reader_stats.canonical_bytes_materialized << "\n";
    report << "trace.peak_canonical_bytes_materialized = "
           << reader_stats.peak_canonical_bytes_materialized << "\n";
    report << "trace.compact_decoded_bytes = "
           << reader_stats.compact_decoded_bytes << "\n";
    report << "trace.peak_compact_decoded_bytes = "
           << reader_stats.peak_compact_decoded_bytes << "\n";
    report << "trace.frames_decoded = " << reader_stats.frames_decoded << "\n";
    report << "trace.frame_cache_hits = " << reader_stats.frame_cache_hits << "\n";
    report << "trace.peak_decoded_frames = "
           << reader_stats.peak_decoded_frames << "\n";
    report << "trace.live_warp_cursors = " << stats.live_warp_cursors << "\n";
    report << "trace.peak_live_warp_cursors = "
           << stats.peak_live_warp_cursors << "\n";
    report << "trace.topology_bytes = " << stats.topology_bytes << "\n";
    report << "gpu.runtime.stream_count = " << stats.runtime_stream_count << "\n";
    report << "gpu.runtime.cross_stream_edges = "
           << stats.runtime_cross_stream_edges << "\n";
    report << "gpu.runtime.dependency_records = "
           << (stats.runtime_dependency_records ? 1 : 0) << "\n";
    const trace::StaticTables& static_tables = source->statics();
    const std::uint64_t static_payload_bytes =
        static_tables.function_count * sizeof(trace::FunctionRow) +
        static_tables.allocation_count * sizeof(trace::AllocationRow) +
        static_tables.instruction_count * sizeof(trace::StaticInstruction) +
        static_tables.spinloop_region_count * sizeof(trace::SpinloopRegion);
    report << "sim.memory.trace_static_payload_bytes = " << static_payload_bytes << "\n";
    report << "sim.memory.trace_stored_bytes = " << reader_stats.stored_bytes << "\n";
    report << "sim.memory.trace_decode_peak_bytes = "
           << std::max(reader_stats.peak_canonical_bytes_materialized,
                       reader_stats.peak_compact_decoded_bytes) << "\n";
    report << "sim.memory.cursor_peak_bytes = "
           << stats.peak_live_warp_cursors * sizeof(trace::WarpCursor) << "\n";
    report << "sim.memory.replay_topology_bytes = " << stats.topology_bytes << "\n";
    report << "sim.memory.events_peak_count = " << engine.peak_pending_event_count() << "\n";
    report << "sim.memory.events_peak_payload_bytes = "
           << engine.peak_pending_event_count() * sizeof(engine::EventTag) << "\n";
    report << "sim.memory.attribution_scope = simulator_owned_payload_lower_bound\n";
    report << "gpu.placement.kind = " << driver.placement_kind() << "\n";
    report << "gpu.placement.raster_bundle_max = "
           << driver.placement_raster_bundle_max() << "\n";
    report << "gpu.placement.initial_wave_admissions = "
           << stats.placement_initial_wave_admissions << "\n";
    report << "gpu.placement.feedback_admissions = "
           << stats.placement_feedback_admissions << "\n";
    report << "gpu.dispatch_cycles_blocked = " << stats.dispatch_cycles_blocked << "\n";
    report << "gpu.scheduler.tick_events = " << stats.tick_events << "\n";
    report << "gpu.scheduler.wake_events = " << stats.wake_events << "\n";
    report << "gpu.scheduler.stale_wake_events = "
           << stats.stale_wake_events << "\n";
    report << "gpu.scheduler.idle_cycles_skipped = "
           << stats.idle_cycles_skipped << "\n";
    report << "gpu.scheduler.sm_tick_events = " << stats.sm_tick_events << "\n";
    report << "gpu.scheduler.sm_wait_cycles_skipped = "
           << stats.sm_wait_cycles_skipped << "\n";
    report << "gpu.scheduler.sm_prt_wait_cycles_skipped = "
           << stats.sm_prt_wait_cycles_skipped << "\n";
    report << "gpu.scheduler.sm_port_wait_cycles_skipped = "
           << stats.sm_port_wait_cycles_skipped << "\n";
    report << "gpu.scheduler.sm_address_wait_cycles_skipped = "
           << stats.sm_address_wait_cycles_skipped << "\n";
    report << "gpu.scheduler.sm_execution_wait_cycles_skipped = "
           << stats.sm_execution_wait_cycles_skipped << "\n";
    report << "gpu.scheduler.sm_warp_timer_wait_cycles_skipped = "
           << stats.sm_warp_timer_wait_cycles_skipped << "\n";
    report << "gpu.scheduler.sm_supplied_row_wait_cycles_skipped = "
           << stats.sm_supplied_row_wait_cycles_skipped << "\n";
    report << "gpu.scheduler.sm_issue_wait_cycles_skipped = "
           << stats.sm_issue_wait_cycles_skipped << "\n";
    report << "gpu.scheduler.sm_decode_wait_cycles_skipped = "
           << stats.sm_decode_wait_cycles_skipped << "\n";
    report << "gpu.sm.instructions_issued = "
           << driver.sm_stat_total(model::SmStats::kIssuedInstructions) << "\n";
    report << "gpu.sm.issue_cycles_no_eligible_warp = "
           << driver.sm_stat_total(model::SmStats::kIssueCyclesNoEligibleWarp) << "\n";
    report << "gpu.sm.issue_row_cache_hits = "
           << driver.issue_row_cache_hits() << "\n";
    report << "gpu.sm.issue_row_cache_misses = "
           << driver.issue_row_cache_misses() << "\n";
    report << "gpu.sm.issue_cycles = " << driver.issue_cycles() << "\n";
    report << "gpu.sm.issue_slot_reclassifications = "
           << driver.issue_slot_reclassifications() << "\n";
    report << "gpu.sm.issue_candidate_materializations = "
           << driver.issue_candidate_materializations() << "\n";
    report << "gpu.sm.fetch_candidate_materializations = "
           << driver.fetch_candidate_materializations() << "\n";
    report << "gpu.sm.decode_candidate_materializations = "
           << driver.decode_candidate_materializations() << "\n";
    report << "gpu.sm.resident_warp_visits = "
           << driver.resident_warp_visits() << "\n";
    report << "gpu.sm.inflight_records_visited = "
           << driver.inflight_records_visited() << "\n";
    report << "gpu.sm.completion_records_visited = "
           << driver.completion_records_visited() << "\n";
    report << "gpu.sm.inflight_max_size = " << driver.inflight_max_size()
           << "\n";
    report << "gpu.sm.completion_max_size = " << driver.completion_max_size()
           << "\n";
    report << "gpu.sm.issue_constant_miss_stall_cycles = "
           << driver.sm_stat_total(model::SmStats::kBlockedConstantMiss) << "\n";
    report << "gpu.sm.blocked_buffer_empty_warp_cycles = "
           << driver.sm_stat_total(model::SmStats::kBlockedBufferEmpty) << "\n";
    report << "gpu.sm.blocked_stall_counter_warp_cycles = "
           << driver.sm_stat_total(model::SmStats::kBlockedStallCounter) << "\n";
    report << "gpu.sm.blocked_yield_rule_warp_cycles = "
           << driver.sm_stat_total(model::SmStats::kBlockedYieldRule) << "\n";
    report << "gpu.sm.blocked_wait_mask_warp_cycles = "
           << driver.sm_stat_total(model::SmStats::kBlockedWaitMask) << "\n";
    report << "gpu.sm.blocked_pipe_busy_warp_cycles = "
           << driver.sm_stat_total(model::SmStats::kBlockedPipeBusy) << "\n";
    report << "gpu.sm.blocked_memory_queue_full_warp_cycles = "
           << driver.sm_stat_total(model::SmStats::kBlockedMemoryQueueFull) << "\n";
    report << "gpu.sm.blocked_async_copy_wait_warp_cycles = "
           << driver.sm_stat_total(model::SmStats::kAsyncCopyWaitCycles) << "\n";
    report << "gpu.sm.cta_barrier_arrivals = "
           << driver.sm_stat_total(model::SmStats::kCtaBarrierArrivals) << "\n";
    report << "gpu.sm.cta_barrier_releases = "
           << driver.sm_stat_total(model::SmStats::kCtaBarrierReleases) << "\n";
    report << "gpu.sm.cta_barrier_blocked_warp_cycles = "
           << driver.sm_stat_total(model::SmStats::kBlockedCtaBarrier) << "\n";
    report << "gpu.sm.allocate_stall_cycles = "
           << driver.sm_stat_total(model::SmStats::kAllocateStallCycles) << "\n";
    report << "gpu.sm.memory_port_contention_stalls = "
           << driver.sm_stat_total(model::SmStats::kMemoryQueueStructuralStalls) << "\n";
    report << "gpu.sm.memory_environment_structural_stalls = "
           << driver.sm_stat_total(model::SmStats::kMemoryEnvironmentStructuralStalls) << "\n";
    report << "gpu.sm.memory_address_calculation_stalls = "
           << driver.sm_stat_total(model::SmStats::kAddressCalculationStalls) << "\n";
    report << "gpu.sm.tensor_rows_unsupported = "
           << driver.sm_stat_total(model::SmStats::kTensorRowsUnsupported) << "\n";
    report << "gpu.sm.tensor_pipe_blocked_warp_cycles = "
           << driver.sm_stat_total(model::SmStats::kTensorPipeBlockedCycles) << "\n";
    write_pmu_counters(report, driver);
    report << "gpu.launches = " << stats.launches.size() << "\n";
    for (std::size_t i = 0; i < stats.launches.size(); ++i) {
      const model::GpuLaunchStats& launch = stats.launches[i];
      report << "gpu.launch_" << i << ".seq = " << launch.launch_seq << "\n";
      report << "gpu.launch_" << i << ".ctas = " << launch.ctas << "\n";
      report << "gpu.launch_" << i << ".instructions = " << launch.instructions << "\n";
      report << "gpu.launch_" << i << ".ctas_admitted = " << launch.ctas_admitted << "\n";
      report << "gpu.launch_" << i << ".ctas_completed = " << launch.ctas_completed << "\n";
      report << "gpu.launch_" << i << ".placement_initial_wave_ctas = "
             << launch.placement_initial_wave_ctas << "\n";
      report << "gpu.launch_" << i << ".placement_initial_wave_admitted = "
             << launch.placement_initial_wave_admitted << "\n";
      report << "gpu.launch_" << i << ".placement_feedback_admitted = "
             << launch.placement_feedback_admitted << "\n";
      report << "gpu.launch_" << i << ".placement_empty_sm_capacity = "
             << launch.placement_empty_sm_capacity << "\n";
      report << "gpu.launch_" << i << ".placement_raster_bundle = "
             << launch.placement_raster_bundle << "\n";
      report << "gpu.launch_" << i << ".ready_at = " << launch.ready_at << "\n";
      report << "gpu.launch_" << i << ".first_dispatch = " << launch.first_dispatch << "\n";
      report << "gpu.launch_" << i << ".completed_at = " << launch.completed_at << "\n";
      report << "gpu.launch_" << i << ".activation_cycles = " << launch.activation_cycles << "\n";
      report << "gpu.launch_" << i << ".shared_carveout_bytes = "
             << launch.shared_carveout_bytes << "\n";
      report << "gpu.launch_" << i << ".l1_capacity_bytes = "
             << launch.l1_capacity_bytes << "\n";
      report << "gpu.launch_" << i << ".memcpy_htod_bytes_before = "
             << launch.memcpy_htod_bytes_before << "\n";
      report << "gpu.launch_" << i << ".memcpy_dtoh_bytes_before = "
             << launch.memcpy_dtoh_bytes_before << "\n";
      report << "gpu.launch_" << i << ".cycles = "
             << (launch.completed_at >= launch.ready_at
                     ? launch.completed_at - launch.ready_at
                     : 0)
             << "\n";
      report << "gpu.launch_" << i << ".execution_cycles = "
             << (launch.completed_at >= launch.first_dispatch
                     ? launch.completed_at - launch.first_dispatch
                     : 0)
             << "\n";
    }
    ReportSink memory_sink(report);
    driver.emit_memory_statistics(memory_sink);
    return run_status.is_ok() ? kSimExitOk : kSimExitRunFailed;
  }

  engine::Engine engine;
  model::SmEnvironmentRegistry environments(engine);
  std::unique_ptr<model::SmEnvironment> environment;
  const support::Status selected = environments.create(config, &environment);
  if (!selected.is_ok()) {
    errors << "nvas-sim: " << selected.identifier() << ": " << selected.detail() << "\n";
    return kSimExitNotRunnable;
  }

  // The two members SmEnvironment does not declare: the constant caches the
  // Issue stage consults and the status a void-returning call has nowhere to
  // put. Both are SingleClientEnvironment's, so an environment that is not one
  // is reported rather than replayed with a port left unbound.
  model::SingleClientEnvironment* single =
      dynamic_cast<model::SingleClientEnvironment*>(environment.get());
  if (single == nullptr) {
    errors << "nvas-sim: the selected sm_environment.kind is not single_client, and this driver "
              "binds two members that only that environment has: the constant caches of spec-05 "
              "section 7 and the status that publish_release has no return value for\n";
    return kSimExitNotRunnable;
  }

  model::TranslationParams translation_params = {};
  const support::Status translation_loaded =
      load_translation_for_single_sm(config, &translation_params);
  if (!translation_loaded.is_ok()) {
    errors << "nvas-sim: " << translation_loaded.identifier() << ": "
           << translation_loaded.detail() << "\n";
    return kSimExitNotRunnable;
  }
  if (options.sm_id == std::numeric_limits<std::uint32_t>::max()) {
    errors << "nvas-sim: sm-id is too large for a translation state\n";
    return kSimExitNotRunnable;
  }
  std::unique_ptr<model::TranslationState> translation(new model::TranslationState(
      translation_params, options.sm_id + 1u));
  const support::Status translation_bound =
      translation->configure_allocations(source->statics());
  if (!translation_bound.is_ok()) {
    errors << "nvas-sim: " << translation_bound.identifier() << ": "
           << translation_bound.detail() << "\n";
    return kSimExitNotRunnable;
  }
  single->bind_translation_state(translation.get());

  model::ReplayDriver driver;
  const support::Status configured = driver.configure(config, *environment, *source, options.sm_id);
  if (!configured.is_ok()) {
    errors << "nvas-sim: " << configured.identifier() << ": " << configured.detail() << "\n";
    return kSimExitNotRunnable;
  }
  driver.bind_constant_caches(&single->constant_caches());
  driver.bind_environment_fault(&single->last_error());

  const Clock::time_point run_began = Clock::now();
  const support::Status started = driver.start(engine);
  if (!started.is_ok()) {
    errors << "nvas-sim: " << started.identifier() << ": " << started.detail() << "\n";
    return kSimExitRunFailed;
  }
  engine.run();
  driver.finalize_statistics();
  const double run_seconds = seconds_since(run_began);

  report << "# nvas-sim replay report. Every line is a support::ConfigTree key, so the\n";
  report << "# consumer reads it with support::load_config and holds no parser and no\n";
  report << "# second copy of the statistic names.\n";
  report << "sim.container = " << options.container << "\n";
  write_target(report, target);
  write_provenance_census(report, census);
  write_trace_target(report, source->statics());
  write_translation_trace(report, source->statics(), translation->kind_name());
  report << "sim.reader = " << options.reader_kind << "\n";
  report << "sim.slice = " << (filter ? "region" : "whole_container") << "\n";
  if (filter) {
    report << "sim.region.function = " << bounds.function << "\n";
    report << "sim.region.open_pc = " << bounds.open_pc << "\n";
    report << "sim.region.close_pc = " << bounds.close_pc << "\n";
  }
  report << "sim.sm_id = " << options.sm_id << "\n";
  report << "sim.cycles = " << driver.cycles() << "\n";
  report << "sim.finished = " << (driver.finished() ? 1 : 0) << "\n";

  // The two intervals spec-07 section 6 asks a rate to be separable into. The
  // container is pulled by the supply path during the run rather than read into
  // memory beforehand, so the decode is inside run_seconds and cannot be
  // subtracted from it here. What a drain of the same container costs with no
  // model attached is what nvas-size reports, and the comparison puts the two
  // side by side rather than deducting one from the other in this file.
  report << std::fixed << std::setprecision(6);
  report << "sim.elapsed.open_seconds = " << open_seconds << "\n";
  report << "sim.elapsed.run_seconds = " << run_seconds << "\n";
  report.unsetf(std::ios::floatfield);
  write_status(report, "sim.fault", driver.fault());
  write_status(report, "sim.environment_fault", single->last_error());

  if (filter) {
    const RegionFilterStats& sliced = filter->stats();
    report << "sim.region.warps_seen = " << sliced.warps_seen << "\n";
    report << "sim.region.warps_with_region = " << sliced.warps_with_region << "\n";
    report << "sim.region.warps_unclosed = " << sliced.warps_unclosed << "\n";
    report << "sim.region.rows_inside = " << sliced.rows_in_region << "\n";
    report << "sim.region.rows_outside = " << sliced.rows_outside_region << "\n";
    report << "sim.region.operands_inside = " << sliced.operands_in_region << "\n";
    report << "sim.region.operands_dropped = " << sliced.operands_dropped << "\n";
    write_status(report, "sim.region.fault", filter->fault());
  }

  // The delivery and supply counters are plain members rather than named
  // engine::Counters, so these keys are this tool's names for them. It is the
  // one place a name is restated and it is stated here rather than hidden.
  const model::ReplayDeliveryStats& delivery = driver.delivery_stats();
  report << "delivery.launches = " << delivery.launches << "\n";
  report << "delivery.warps_launched = " << delivery.warps_launched << "\n";
  report << "delivery.rows_delivered = " << delivery.rows_delivered << "\n";
  report << "delivery.lane_addresses_delivered = " << delivery.lane_addresses_delivered << "\n";
  report << "delivery.operands_delivered = " << delivery.operands_delivered << "\n";
  report << "delivery.warps_outside_resident_cta = " << delivery.warps_outside_resident_cta << "\n";
  report << "delivery.rows_outside_resident_cta = " << delivery.rows_outside_resident_cta << "\n";
  report << "delivery.launches_without_end = " << delivery.launches_without_end << "\n";
  report << "delivery.rows_before_launch = " << delivery.rows_before_launch << "\n";
  report << "delivery.rows_unknown_static_id = " << delivery.rows_unknown_static_id << "\n";
  report << "delivery.operands_for_absent_warp = " << delivery.operands_for_absent_warp << "\n";
  report << "delivery.memcpy_events = " << delivery.memcpy_events << "\n";
  report << "delivery.events_without_side_arrays = " << delivery.events_without_side_arrays << "\n";

  // The rate itself, in the unit spec-07 section 6 fixes: warp-instructions per
  // second. The numerator is rows_delivered and not the container's record
  // count, because a container may hold warps this run did not admit and a rate
  // over instructions the model never saw is not a rate of this model.
  if (run_seconds > 0.0) {
    report << std::fixed << std::setprecision(1);
    report << "sim.rate.warp_instructions_per_second = "
           << static_cast<double>(delivery.rows_delivered) / run_seconds << "\n";
    report.unsetf(std::ios::floatfield);
  }

  const model::ReplaySupplyStats& supply = driver.supply_stats();
  report << "supply.batches = " << supply.batches << "\n";
  report << "supply.events_routed = " << supply.events_routed << "\n";
  report << "supply.cycles_blocked = " << supply.cycles_blocked << "\n";
  report << "supply.cycles_at_budget = " << supply.cycles_at_budget << "\n";
  report << "supply.warps_sought = " << supply.warps_sought << "\n";

  ReportSink sink(report);
  driver.stats().emit("sm", sink);
  single->emit_statistics(sink);
  translation->emit(sink);

  // spec-04 section 10.4's per-region spinloop rows. They are per region and
  // not summed because a container on which traced and simulated agree
  // everywhere is evidence the mechanism is not reaching the workload, and the
  // sum hides exactly that.
  const model::SmStats& stats = driver.stats();
  report << "sm.spinloop.region_count = " << stats.region_count() << "\n";
  for (std::size_t i = 0; i < stats.region_count(); ++i) {
    const model::SmStats::SpinloopRegionStats& region = stats.region(i);
    report << "sm.spinloop.region_" << i << ".traced_iterations = " << region.traced_iterations
           << "\n";
    report << "sm.spinloop.region_" << i
           << ".simulated_iterations = " << region.simulated_iterations << "\n";
    report << "sm.spinloop.region_" << i
           << ".instructions_drained = " << region.instructions_drained << "\n";
    report << "sm.spinloop.region_" << i
           << ".instructions_reissued = " << region.instructions_reissued << "\n";
    report << "sm.spinloop.region_" << i
           << ".unreleased_failures = " << region.unreleased_failures << "\n";
  }

  // A non-zero exit says the run failed and the report says why, but a caller
  // that only kept the exit status would have to open the report to learn the
  // reason. It is written to the error stream as well, so a campaign log holds
  // the reason of every point it could not replay.
  if (filter && !filter->fault().is_ok()) {
    errors << "nvas-sim: " << filter->fault().identifier() << ": " << filter->fault().detail()
           << "\n";
  }
  if (!driver.fault().is_ok()) {
    errors << "nvas-sim: " << driver.fault().identifier() << ": " << driver.fault().detail() << "\n";
  }
  if (!driver.fault().is_ok() || (filter && !filter->fault().is_ok())) {
    return kSimExitRunFailed;
  }
  return kSimExitOk;
}

}  // namespace tools
}  // namespace nvarchsim
