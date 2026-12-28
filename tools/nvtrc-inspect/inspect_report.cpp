#include "inspect_report.h"

#include <iomanip>
#include <map>
#include <ostream>
#include <sstream>

#include "support/status.h"
#include "trace/sm89_control.h"
#include "trace/target.h"
#include "trace/v1_layout.h"
#include "trace/v1_reader.h"
#include "trace/v2_layout.h"
#include "trace/v2_reader.h"

namespace nvarchsim {
namespace tools {

namespace {

const char* stage_name(trace::V1OpenStage stage) {
  switch (stage) {
    case trace::V1OpenStage::kNothing:
      return "nothing";
    case trace::V1OpenStage::kIdentity:
      return "identity";
    case trace::V1OpenStage::kGeometry:
      return "geometry";
    case trace::V1OpenStage::kHeader:
      return "header";
    case trace::V1OpenStage::kStatics:
      return "static-tables";
    case trace::V1OpenStage::kDynamic:
      return "dynamic-section";
  }
  return "unknown";
}

bool reached(const trace::V1ContainerFacts& facts, trace::V1OpenStage stage) {
  return static_cast<unsigned>(facts.reached) >= static_cast<unsigned>(stage);
}

// The size figure of spec-01 s.7.1, whose denominator is the thing the one byte
// per instruction target is stated over: dynamic warp-level instructions, not
// records and not static rows. The denominator is printed with the figure
// because a bytes-per-instruction number whose divisor is unstated is the same
// number for three different quantities, and s.7.1's forty is only meaningful
// against this one.
void write_size_figure(std::ostream& out, std::uint64_t file_bytes, std::uint64_t instructions) {
  out << "bytes_per_dynamic_warp_instruction: ";
  if (instructions == 0) {
    out << "undefined";
  } else {
    std::ostringstream figure;
    figure << std::fixed << std::setprecision(2)
           << static_cast<double>(file_bytes) / static_cast<double>(instructions);
    out << figure.str();
  }
  out << " (" << file_bytes << " file bytes over " << instructions
      << " dynamic warp-level instruction records)\n";
}

void write_allocation_statistics(std::ostream& out, const trace::StaticTables& tables) {
  const trace::AllocationStatistics stats = trace::scan_allocation_statistics(tables);
  out << "allocation_mapping_unknown_rows: " << stats.mapping_unknown << "\n";
  out << "allocation_mapping_device_rows: " << stats.mapping_device << "\n";
  out << "allocation_mapping_managed_rows: " << stats.mapping_managed << "\n";
  out << "allocation_mapping_module_global_rows: " << stats.mapping_module_global << "\n";
  out << "allocation_page_unknown_rows: " << stats.page_unknown << "\n";
  out << "allocation_page_4kib_rows: " << stats.page_4kib << "\n";
  out << "allocation_page_64kib_rows: " << stats.page_64kib << "\n";
  out << "allocation_page_2mib_rows: " << stats.page_2mib << "\n";
  out << "allocation_page_512mib_rows: " << stats.page_512mib << "\n";
}

void write_target(std::ostream& out, const char* key, std::uint32_t target_id) {
  out << key << ": " << target_id;
  const trace::TraceTargetDescriptor* target =
      trace::trace_target_by_id(target_id);
  if (target != nullptr) out << " (" << target->name << ")";
  out << "\n";
}

void write_function_target_statistics(std::ostream& out,
                                      const trace::StaticTables& tables) {
  std::map<std::uint32_t, std::size_t> counts;
  for (std::size_t i = 0; i < tables.function_count; ++i) {
    counts[tables.functions[i].target_id] += 1;
  }
  for (const auto& entry : counts) {
    out << "function_target_" << entry.first;
    const trace::TraceTargetDescriptor* target =
        trace::trace_target_by_id(entry.first);
    if (target != nullptr) out << "_" << target->name;
    out << "_rows: " << entry.second << "\n";
  }
}

int inspect_v2_container(const support::ConfigTree& config, const std::string& path,
                         std::ostream& out) {
  trace::V2Reader reader(config);
  const support::Status status = reader.open(path);
  out << "container: " << path << "\n";
  out << "reader: v2\n";
  if (status.is_ok()) {
    out << "schema_version: " << reader.schema_version() << "\n";
    write_target(out, "target_id", reader.statics().target_id);
    out << "function_rows: " << reader.statics().function_count << "\n";
    write_function_target_statistics(out, reader.statics());
    out << "allocation_rows: " << reader.statics().allocation_count << "\n";
    write_allocation_statistics(out, reader.statics());
    out << "warps: " << reader.warp_count() << "\n";
    out << "diagnostic: none\n";
    return kExitAccepted;
  }
  out << "diagnostic: " << status.identifier() << "\n";
  out << "detail: " << status.detail() << "\n";
  return kExitRejected;
}

}  // namespace

int inspect_v1_container(const support::ConfigTree& config, const std::string& path,
                         std::ostream& out) {
  trace::V1Reader reader(config);
  const support::Status status = reader.open(path);
  const trace::V1ContainerFacts& facts = reader.facts();

  out << "container: " << path << "\n";
  out << "reader: v1\n";
  out << "reached: " << stage_name(facts.reached) << "\n";

  if (reached(facts, trace::V1OpenStage::kIdentity)) {
    out << "schema_version: " << facts.schema_version << "\n";
    out << "target_id: " << facts.target_id;
    const trace::TraceTargetDescriptor* target =
        trace::trace_target_by_id(facts.target_id);
    if (target != nullptr) {
      out << " (" << target->name << ")";
    }
    out << "\n";
    out << "producer_id: " << facts.producer_id << "\n";
    out << "producer_version: " << facts.producer_version << "\n";
  }

  if (reached(facts, trace::V1OpenStage::kGeometry)) {
    out << "file_bytes: " << facts.file_bytes << "\n";
    out << "static_offset: " << facts.static_offset << "\n";
    out << "static_length: " << facts.static_length << "\n";
    out << "dynamic_offset: " << facts.dynamic_offset << "\n";
    out << "dynamic_length: " << facts.dynamic_length << "\n";
  }

  if (reached(facts, trace::V1OpenStage::kHeader)) {
    out << "completion_state: " << facts.completion_state;
    if (facts.completion_state == trace::v1::kCompletionComplete) {
      out << " (complete)";
    }
    out << "\n";
    // The header's own counts, reported whether or not the static section
    // parsed. They are what the container claims; the reader checks them
    // against what it read, and on a container it rejected the claim is the
    // evidence that remains.
    out << "function_rows: " << facts.function_count << "\n";
    out << "allocation_rows: " << facts.allocation_count << "\n";
    out << "instruction_rows: " << facts.instruction_count << "\n";
    out << "spinloop_region_rows: " << facts.spinloop_region_count << "\n";
    out << "name_blob_bytes: " << facts.name_blob_length << "\n";
    out << "records: " << facts.record_count << "\n";
    out << "instruction_records: " << facts.instruction_record_count << "\n";
    write_size_figure(out, facts.file_bytes, facts.instruction_record_count);
  }

  if (reached(facts, trace::V1OpenStage::kStatics)) {
    // spec-01 s.6.2 requires these to be reported and not rejected. Each counts
    // rows the compiler that produced the container emitted and the compiler
    // every figure in that section was measured against did not, so a non-zero
    // count says the producer differs rather than that the file is wrong.
    const trace::ControlStatistics control = trace::scan_control_statistics(reader.statics());
    out << "control_rows: " << control.rows << "\n";
    out << "stall_zero_yield_set: " << control.stall_zero_yield_set << "\n";
    out << "stall_high_yield_set: " << control.stall_high_yield_set << "\n";
    out << "reuse_on_yielding: " << control.reuse_on_yielding << "\n";
    write_allocation_statistics(out, reader.statics());
  }

  if (reached(facts, trace::V1OpenStage::kDynamic)) {
    out << "warps: " << reader.warp_count() << "\n";
  }

  if (status.is_ok()) {
    out << "diagnostic: none\n";
    return kExitAccepted;
  }
  out << "diagnostic: " << status.identifier() << "\n";
  out << "detail: " << status.detail() << "\n";
  return kExitRejected;
}

int inspect_container(const support::ConfigTree& config, const std::string& reader_kind,
                      const std::string& path, std::ostream& out) {
  if (reader_kind == "v1") {
    return inspect_v1_container(config, path, out);
  }
  if (reader_kind == "v2") {
    return inspect_v2_container(config, path, out);
  }
  out << "nvtrc-inspect: --reader is \"" << reader_kind
      << "\"; this project has v1 and v2 container readers\n";
  return kExitNotRunnable;
}

}  // namespace tools
}  // namespace nvarchsim
