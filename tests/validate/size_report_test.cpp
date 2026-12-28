// The trace-size denominator row of spec-07 section 11.
//
// That row commits one thing: "the figure recomputed by an independent counter
// over the same container agrees. Two counters of one quantity is the point;
// sharing one would make the check vacuous." The two counters are the writer's
// and the reader's, and this is where they are made to meet.
//
//   what was asked for                      what came back
//   -------------------                     --------------------------------
//   Instruction events in the write         Instruction events the reader
//   request, counted here                   delivered, counted by nvas-size
//   the length write_v2_container           the length of the file on disk,
//   produced                                taken by nvas-size from the
//                                           filesystem
//
// Neither side reads the container's own header. The header carries a record
// count and a file length the writer stamped, and a check that compared those
// against the writer would be comparing a claim with its author.
//
// It runs under both stage selections the project ships. The three
// byte-changing stages of spec-01 s.7.2 change the numerator and must not
// change the denominator, which is the property that would break first if a
// stage dropped or duplicated a record: the ratio would move and nothing else
// in the project would notice, because the size figure is the only consumer of
// that ratio.

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "check.h"
#include "sample_program.h"
#include "size_report.h"
#include "support/config_tree.h"
#include "support/status.h"
#include "trace/static_tables.h"
#include "trace/trace_seam.h"
#include "trace/v2_writer.h"
#include "v2_sample.h"

namespace {

using nvarchsim::support::ConfigTree;
using nvarchsim::support::Status;
using nvarchsim::test::Failures;
using nvarchsim::tools::SizeCounts;
using nvarchsim::trace::EventKind;
using nvarchsim::trace::StaticTableStorage;
using nvarchsim::trace::V1Event;
using nvarchsim::trace::V2WriteRequest;

std::string describe(const Status& status) {
  if (status.is_ok()) {
    return "ok";
  }
  return std::string(status.identifier()) + ": " + status.detail();
}

// The first counter. It counts the request, which is what the container was
// asked to hold, and it shares no line with the drain that counts what came
// back.
std::uint64_t requested_instructions(const V2WriteRequest& request) {
  std::uint64_t instructions = 0;
  for (std::size_t i = 0; i < request.events.size(); ++i) {
    if (request.events[i].event.kind == EventKind::Instruction) {
      ++instructions;
    }
  }
  return instructions;
}

bool write_file(const std::string& path, const std::vector<std::uint8_t>& bytes) {
  std::FILE* file = std::fopen(path.c_str(), "wb");
  if (file == nullptr) {
    return false;
  }
  const std::size_t put = std::fwrite(bytes.data(), 1, bytes.size(), file);
  return std::fclose(file) == 0 && put == bytes.size();
}

// One selection, end to end: build the sample, write it under that selection,
// count it back, and compare both terms of the figure.
void check_selection(Failures& failures, const ConfigTree& reader_config,
                     const std::string& writer_config_path, const std::string& scratch,
                     const std::string& name) {
  Status status;
  std::vector<std::string> paths;
  paths.push_back(writer_config_path);
  ConfigTree writer_config;
  status = nvarchsim::support::load_config(paths, &writer_config);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), describe(status));
  if (!status.is_ok()) {
    return;
  }

  StaticTableStorage statics;
  V2WriteRequest request;
  status = nvarchsim::test::build_v2_sample_request(7, true, 1, &statics, &request, true);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), describe(status));
  if (!status.is_ok()) {
    return;
  }
  status = nvarchsim::trace::load_v2_write_options(writer_config, &request.stages,
                                                   &request.warps_per_block);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), describe(status));
  if (!status.is_ok()) {
    return;
  }

  nvarchsim::trace::MemorySpace missing_space =
      nvarchsim::trace::MemorySpace::None;
  for (V1Event& event : request.events) {
    if (event.event.kind != EventKind::Instruction || event.addrs.empty()) {
      continue;
    }
    const nvarchsim::trace::StaticInstruction& row =
        statics.tables().instructions[event.event.instruction.static_id];
    if (row.space != nvarchsim::trace::MemorySpace::Global &&
        row.space != nvarchsim::trace::MemorySpace::Generic) {
      continue;
    }
    missing_space = row.space;
    event.addrs.pop_back();
    break;
  }
  NVARCHSIM_CHECK_MSG(failures,
                      missing_space != nvarchsim::trace::MemorySpace::None,
                      name + ": sample has no captured address to remove");
  if (missing_space == nvarchsim::trace::MemorySpace::None) return;

  std::vector<std::uint8_t> bytes;
  status = nvarchsim::trace::write_v2_container(request, &bytes);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), describe(status));
  if (!status.is_ok()) {
    return;
  }

  const std::string path = scratch + "/size-" + name + ".nvtrc";
  NVARCHSIM_CHECK_MSG(failures, write_file(path, bytes), "could not write " + path);

  SizeCounts counts;
  status = nvarchsim::tools::count_container(reader_config, "v2", path, &counts);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), describe(status));
  if (!status.is_ok()) {
    return;
  }

  const std::uint64_t asked = requested_instructions(request);
  NVARCHSIM_CHECK_MSG(failures, asked != 0,
                      "the sample carries no instruction record, so the denominator this row "
                      "compares would be zero on both sides and agree vacuously");
  NVARCHSIM_CHECK_MSG(failures, counts.dynamic_warp_instructions == asked,
                      name + ": the drain counted " +
                          std::to_string(counts.dynamic_warp_instructions) +
                          " dynamic warp-level instructions and the write request held " +
                          std::to_string(asked));
  NVARCHSIM_CHECK_MSG(failures, counts.file_bytes == bytes.size(),
                      name + ": the file holds " + std::to_string(counts.file_bytes) +
                          " bytes and the writer produced " + std::to_string(bytes.size()));
  NVARCHSIM_CHECK_MSG(
      failures,
      counts.missing_allocation_lane_addresses == 1,
      name + ": one omitted captured address was not reported");
  NVARCHSIM_CHECK(
      failures,
      counts.missing_global_lane_addresses ==
          (missing_space == nvarchsim::trace::MemorySpace::Global ? 1u : 0u));
  NVARCHSIM_CHECK(
      failures,
      counts.missing_generic_lane_addresses ==
          (missing_space == nvarchsim::trace::MemorySpace::Generic ? 1u : 0u));
  NVARCHSIM_CHECK_MSG(
      failures,
      counts.launches == 2 && counts.stream_zero_launches == 0 && counts.distinct_streams == 1,
      name + ": the sample's two launches on stream 3 were not counted as one non-default stream");
  NVARCHSIM_CHECK_MSG(
      failures,
      counts.allocations.rows == 3 && counts.allocations.mapping_device == 1 &&
          counts.allocations.mapping_module_global == 1 && counts.allocations.mapping_unknown == 1 &&
          counts.allocations.page_2mib == 1 && counts.allocations.page_64kib == 1 &&
          counts.allocations.page_unknown == 1,
      name + ": allocation mapping/page metadata was not counted from the v2 static table");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) {
    std::fprintf(stderr,
                 "usage: %s <config/trace_reader.txt> <config/trace_v2_writer.txt> "
                 "<config/trace_v2_stage5.txt> <scratch>\n",
                 argv[0]);
    return 2;
  }
  const std::string scratch = argv[4];

  Status status;
  std::vector<std::string> reader_paths;
  reader_paths.push_back(argv[1]);
  ConfigTree reader_config;
  status = nvarchsim::support::load_config(reader_paths, &reader_config);
  if (!status.is_ok()) {
    std::fprintf(stderr, "%s\n", describe(status).c_str());
    return 2;
  }

  Failures failures;
  // The null selection first, because it is the artefact every other selection
  // is defined against, and then the one with the three byte-changing stages
  // on, which is what a Stage 5 measurement writes.
  check_selection(failures, reader_config, argv[2], scratch, "null-stages");
  check_selection(failures, reader_config, argv[3], scratch, "all-stages");
  return failures.report("validate-size-report");
}
