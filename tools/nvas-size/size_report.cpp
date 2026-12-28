#include "size_report.h"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <memory>
#include <ostream>
#include <set>
#include <sstream>

#include <vector>

#include "support/diagnostic.h"
#include "trace/trace_seam.h"
#include "trace/v2/stage.h"
#include "trace/v2_layout.h"
#include "trace/v2_writer.h"

namespace nvarchsim {
namespace tools {

namespace {

// The batch the drain fills. Each capacity is the smallest the format admits
// and no smaller, which is the same reasoning nvarchsim::test::drain states: a
// capacity below the widest record a container may carry ends the drain at
// NVTRC-E-LIMIT-EXCEEDED and counts part of a container, and a capacity far
// above it never crosses a batch boundary and leaves the resume path unread.
// 32 is a warp's lanes and what trace.reader.max_addresses_per_record ships as;
// 192 is v2::kOperandLanes times the six that validate_static_tables holds a
// region's operand_count at.
struct DrainBuffers {
  trace::TraceEvent events[3];
  trace::LaneAddress addrs[32];
  trace::LaneOperand operands[192];
};

void clear(SizeCounts* counts) {
  counts->file_bytes = 0;
  counts->dynamic_warp_instructions = 0;
  counts->lane_addresses = 0;
  counts->allocation_addressed_lane_executions = 0;
  counts->missing_allocation_lane_addresses = 0;
  counts->missing_global_lane_addresses = 0;
  counts->missing_generic_lane_addresses = 0;
  counts->launch_events = 0;
  counts->launches = 0;
  counts->stream_zero_launches = 0;
  counts->distinct_streams = 0;
  counts->memcpy_events = 0;
  counts->spinloop_operand_events = 0;
  counts->warps = 0;
  counts->allocations = trace::AllocationStatistics();
  counts->open_seconds = 0.0;
  counts->drain_seconds = 0.0;
  counts->stride = StridePrediction::NotMeasured;
  counts->stride_records = 0;
  counts->stride_hits = 0;
}

// A wall clock, because what is being reported is how long a person waits for a
// container to be read. steady_clock rather than system_clock so that an
// adjustment of the machine's date during a long drain cannot shorten or
// lengthen the interval.
using Clock = std::chrono::steady_clock;

double seconds_since(const Clock::time_point& start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

std::uint32_t lane_count(std::uint32_t mask) {
  std::uint32_t count = 0;
  while (mask != 0) {
    mask &= mask - 1;
    ++count;
  }
  return count;
}

// The numerator. The whole container as it sits on disk, header and footer
// included, taken from the filesystem rather than from any field the file
// carries about itself.
support::Status file_length(const std::string& path, std::uint64_t* out) {
  std::ifstream file(path.c_str(), std::ios::binary | std::ios::ate);
  if (!file) {
    std::ostringstream detail;
    detail << "the container at " << path << " could not be opened to measure its length";
    return support::Status::error(support::diagnostic_id::kFileUnreadable, detail.str());
  }
  const std::streampos end = file.tellg();
  if (end < 0) {
    std::ostringstream detail;
    detail << "the length of " << path << " could not be established";
    return support::Status::error(support::diagnostic_id::kFileUnreadable, detail.str());
  }
  *out = static_cast<std::uint64_t>(end);
  return support::Status::ok();
}

// The stored bytes, read a second time. The reader holds its own copy of them
// and hands out events rather than bytes, which is the seam working as spec-01
// s.3 states it: what a container is stays behind the reader. The measurement
// below is defined over the bytes, so it reads them.
support::Status read_container(const std::string& path, std::vector<std::uint8_t>* out) {
  std::ifstream file(path.c_str(), std::ios::binary | std::ios::ate);
  if (!file) {
    std::ostringstream detail;
    detail << "the container at " << path << " could not be opened to measure its encoding";
    return support::Status::error(support::diagnostic_id::kFileUnreadable, detail.str());
  }
  const std::streampos end = file.tellg();
  file.seekg(0, std::ios::beg);
  out->resize(static_cast<std::size_t>(end));
  if (!out->empty()) {
    file.read(reinterpret_cast<char*>(&(*out)[0]), static_cast<std::streamsize>(out->size()));
  }
  if (!file) {
    std::ostringstream detail;
    detail << "the container at " << path << " could not be read to the end";
    return support::Status::error(support::diagnostic_id::kFileUnreadable, detail.str());
  }
  return support::Status::ok();
}

// The S3 stride hit rate of plan-l1-v2-stages AC-6, over the container the
// drain just read. The path is the one src/trace/v2/stage.h prescribes for a
// measurement: the stored image inverted to the canonical one and then one
// stage_forward over it under the selection the file carries. Nothing here
// re-runs the writer, so the selection cannot drift from the container's.
support::Status measure_stride(const std::string& path, SizeCounts* counts) {
  namespace v2 = nvarchsim::trace::v2;
  std::vector<std::uint8_t> stored;
  const support::Status read = read_container(path, &stored);
  if (!read.is_ok()) {
    return read;
  }
  if (stored.size() < v2::kHeaderStageFirst + v2::kStageCount) {
    return support::Status::ok();  // not a v2 header; the reader has said so already
  }

  trace::V2StageSelection selection;
  selection.substream_decomposition = stored[v2::kHeaderStageFirst + 0];
  selection.substream_transformation = stored[v2::kHeaderStageFirst + 1];
  selection.generic_compressor = stored[v2::kHeaderStageFirst + 2];
  selection.block_index = stored[v2::kHeaderStageFirst + 3];
  const bool predicts = selection.substream_decomposition != v2::kStageNull &&
                        (selection.substream_transformation & v2::kTransformAddresses) != 0;
  if (!predicts) {
    counts->stride = StridePrediction::NotSelected;
    return support::Status::ok();
  }
  if (selection.block_index == v2::kStageNull) {
    counts->stride = StridePrediction::FramesUnknown;
    return support::Status::ok();
  }

  std::vector<std::uint8_t> canonical;
  const support::Status inverted = v2::stage_inverse(stored, &canonical);
  if (!inverted.is_ok()) {
    return inverted;
  }
  // warps_per_block zero: an indexed canonical image is cut into frames at its
  // own block headers, and the argument is read only when there are none.
  std::vector<std::uint8_t> again;
  v2::StageStats stats;
  const support::Status forward = v2::stage_forward(canonical, selection, 0, &again, &stats);
  if (!forward.is_ok()) {
    return forward;
  }
  counts->stride = StridePrediction::Measured;
  counts->stride_records = stats.address_records;
  counts->stride_hits = stats.address_hits;
  return support::Status::ok();
}

std::string quotient(std::uint64_t numerator, std::uint64_t denominator) {
  if (denominator == 0) {
    return "undefined";
  }
  std::ostringstream figure;
  figure << std::fixed << std::setprecision(2)
         << static_cast<double>(numerator) / static_cast<double>(denominator);
  return figure.str();
}

// A rate lies in [0, 1] and two decimals would report 0.995 and 1.0 as the same
// figure, so it is quoted to four. The byte figure keeps two, because a
// hundredth of a byte per record is already below what the sweep of section 3.3
// of the Stage 5 report can separate.
std::string rate(std::uint64_t numerator, std::uint64_t denominator) {
  if (denominator == 0) {
    return "undefined";
  }
  std::ostringstream figure;
  figure << std::fixed << std::setprecision(4)
         << static_cast<double>(numerator) / static_cast<double>(denominator);
  return figure.str();
}

}  // namespace

support::Status count_container(const support::ConfigTree& config, const std::string& reader_kind,
                                const std::string& path, SizeCounts* counts) {
  clear(counts);

  std::unique_ptr<trace::TraceReader> reader;
  if (reader_kind == "v1") {
    reader = trace::make_v1_reader(config);
  } else {
    reader = trace::make_v2_reader(config);
  }

  const support::Status measured = file_length(path, &counts->file_bytes);
  if (!measured.is_ok()) {
    return measured;
  }

  const Clock::time_point open_began = Clock::now();
  const support::Status opened = reader->open(path);
  counts->open_seconds = seconds_since(open_began);
  if (!opened.is_ok()) {
    return opened;
  }
  counts->warps = reader->warp_count();
  counts->allocations = trace::scan_allocation_statistics(reader->statics());

  const Clock::time_point drain_began = Clock::now();
  DrainBuffers buffers;
  std::set<std::uint64_t> streams;
  for (;;) {
    trace::EventBatch batch;
    batch.events = buffers.events;
    batch.event_capacity = sizeof(buffers.events) / sizeof(buffers.events[0]);
    batch.event_count = 0;
    batch.addrs = buffers.addrs;
    batch.addr_capacity = sizeof(buffers.addrs) / sizeof(buffers.addrs[0]);
    batch.addr_count = 0;
    batch.operands = buffers.operands;
    batch.operand_capacity = sizeof(buffers.operands) / sizeof(buffers.operands[0]);
    batch.operand_count = 0;

    const support::Status stepped = reader->next(&batch);
    if (!stepped.is_ok()) {
      counts->drain_seconds = seconds_since(drain_began);
      return stepped;
    }
    if (batch.event_count == 0) {
      break;
    }
    for (std::size_t i = 0; i < batch.event_count; ++i) {
      switch (batch.events[i].kind) {
        case trace::EventKind::Instruction:
          ++counts->dynamic_warp_instructions;
          counts->lane_addresses += batch.events[i].instruction.addr_count;
          {
            const trace::StaticInstruction& row =
                reader->statics().instructions[
                    batch.events[i].instruction.static_id];
            if (row.space == trace::MemorySpace::Global ||
                row.space == trace::MemorySpace::Generic) {
              const std::uint64_t expected =
                  lane_count(batch.events[i].instruction.predicate_mask);
              const std::uint64_t actual =
                  batch.events[i].instruction.addr_count;
              counts->allocation_addressed_lane_executions += expected;
              if (actual < expected) {
                const std::uint64_t missing = expected - actual;
                counts->missing_allocation_lane_addresses += missing;
                if (row.space == trace::MemorySpace::Global) {
                  counts->missing_global_lane_addresses += missing;
                } else {
                  counts->missing_generic_lane_addresses += missing;
                }
              }
            }
          }
          break;
        case trace::EventKind::SpinloopOperand:
          ++counts->spinloop_operand_events;
          break;
        case trace::EventKind::LaunchBegin:
          ++counts->launch_events;
          ++counts->launches;
          if (batch.events[i].launch_begin.stream == 0) {
            ++counts->stream_zero_launches;
          }
          streams.insert(batch.events[i].launch_begin.stream);
          counts->distinct_streams = streams.size();
          break;
        case trace::EventKind::LaunchEnd:
          ++counts->launch_events;
          break;
        case trace::EventKind::MemcpyHtoD:
        case trace::EventKind::MemcpyDtoH:
          ++counts->memcpy_events;
          break;
      }
    }
  }
  counts->drain_seconds = seconds_since(drain_began);
  if (reader_kind == "v1") {
    return support::Status::ok();  // one encoding has stages and it is not this one
  }
  return measure_stride(path, counts);
}

int report_size(const support::ConfigTree& config, const std::string& reader_kind,
                const std::string& path, std::ostream& out) {
  if (reader_kind != "v1" && reader_kind != "v2") {
    out << "nvas-size: --reader is \"" << reader_kind
        << "\"; this project has two container encodings, v1 and v2\n";
    return kSizeExitNotRunnable;
  }

  SizeCounts counts;
  const support::Status status = count_container(config, reader_kind, path, &counts);

  out << "container: " << path << "\n";
  out << "reader: " << reader_kind << "\n";
  out << "file_bytes: " << counts.file_bytes << "\n";
  out << "dynamic_warp_instructions: " << counts.dynamic_warp_instructions << "\n";
  out << "lane_addresses: " << counts.lane_addresses << "\n";
  out << "allocation_addressed_lane_executions: "
      << counts.allocation_addressed_lane_executions << "\n";
  out << "missing_allocation_lane_addresses: "
      << counts.missing_allocation_lane_addresses << "\n";
  out << "missing_global_lane_addresses: "
      << counts.missing_global_lane_addresses << "\n";
  out << "missing_generic_lane_addresses: "
      << counts.missing_generic_lane_addresses << "\n";
  out << "spinloop_operand_events: " << counts.spinloop_operand_events << "\n";
  out << "launch_events: " << counts.launch_events << "\n";
  out << "launches: " << counts.launches << "\n";
  out << "stream_zero_launches: " << counts.stream_zero_launches << "\n";
  out << "distinct_streams: " << counts.distinct_streams << "\n";
  out << "memcpy_events: " << counts.memcpy_events << "\n";
  out << "warps: " << counts.warps << "\n";
  out << "allocation_rows: " << counts.allocations.rows << "\n";
  out << "allocation_mapping_unknown_rows: " << counts.allocations.mapping_unknown << "\n";
  out << "allocation_mapping_device_rows: " << counts.allocations.mapping_device << "\n";
  out << "allocation_mapping_managed_rows: " << counts.allocations.mapping_managed << "\n";
  out << "allocation_mapping_module_global_rows: "
      << counts.allocations.mapping_module_global << "\n";
  out << "allocation_page_unknown_rows: " << counts.allocations.page_unknown << "\n";
  out << "allocation_page_4kib_rows: " << counts.allocations.page_4kib << "\n";
  out << "allocation_page_64kib_rows: " << counts.allocations.page_64kib << "\n";
  out << "allocation_page_2mib_rows: " << counts.allocations.page_2mib << "\n";
  out << "allocation_page_512mib_rows: " << counts.allocations.page_512mib << "\n";

  // The figure, with both of its terms beside it. Never the quotient alone:
  // spec-07 section 7 requires the numerator and the denominator to be stated
  // with every figure, and this tool exists to be one of the two counters that
  // states them.
  out << "bytes_per_dynamic_warp_instruction: "
      << quotient(counts.file_bytes, counts.dynamic_warp_instructions) << " (" << counts.file_bytes
      << " file bytes over " << counts.dynamic_warp_instructions
      << " dynamic warp-level instruction records)\n";

  // The second figure of plan-l1-v2-stages AC-6, beside the first and never
  // instead of it: what the S3 substream's stride predictor got right, with its
  // numerator and its denominator, over the same container the bytes above were
  // counted over. A selection that does not run the predictor and a container
  // whose frame boundary the file does not carry are said, not reported as
  // zero.
  out << "stride_hit_rate: ";
  switch (counts.stride) {
    case StridePrediction::Measured:
      out << rate(counts.stride_hits, counts.stride_records) << " (" << counts.stride_hits
          << " hits over " << counts.stride_records
          << " instruction records carrying lane addresses)\n";
      break;
    case StridePrediction::NotSelected:
      out << "not-predicted (this container's stage selection leaves the S3 substream "
             "transformation null)\n";
      break;
    case StridePrediction::FramesUnknown:
      out << "not-measurable (S3 is selected and this container carries no block index, so the "
             "frame boundary the predictor restarts at is not in the file)\n";
      break;
    case StridePrediction::NotMeasured:
      out << "not-measured (a v1 container, or a v2 container the drain did not reach the end "
             "of)\n";
      break;
  }

  // The two costs of reading it, on separate lines because they answer separate
  // questions of spec-07. What each interval contains is stated on its own line
  // rather than left to the caller, because the instant section 7 ends its
  // throughput measurement at lies inside the first one and is not the whole of
  // it.
  out << std::fixed << std::setprecision(6);
  out << "open_seconds: " << counts.open_seconds
      << " (file read, stage inverse, static tables, index)\n";
  out << "drain_seconds: " << counts.drain_seconds
      << " (delivery of every event from the image the open produced)\n";
  out.unsetf(std::ios::floatfield);

  if (status.is_ok()) {
    out << "diagnostic: none\n";
    return kSizeExitReported;
  }
  out << "diagnostic: " << status.identifier() << "\n";
  out << "detail: " << status.detail() << "\n";
  // A container the reader rejected and a container that could not be opened at
  // all are separated for the reason nvtrc-inspect separates them: a mistyped
  // path would otherwise read as a rejected container.
  if (status.identifier() == support::diagnostic_id::kFileUnreadable) {
    return kSizeExitNotRunnable;
  }
  return kSizeExitRejected;
}

}  // namespace tools
}  // namespace nvarchsim
