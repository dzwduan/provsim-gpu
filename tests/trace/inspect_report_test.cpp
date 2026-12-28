// What nvtrc-inspect reports, over containers the reader accepts and containers
// it stops on at four different points.
//
// The subject is the report and not the executable. main() parses a command
// line and returns what the report returns, so a test that ran the binary would
// cover those two lines and a shell redirection; what varies here is which
// facts a container has established by the time the reader stopped, and that is
// entirely inside the report.

#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "check.h"
#include "inspect_report.h"
#include "sample_program.h"
#include "support/config_tree.h"
#include "support/status.h"
#include "trace/static_tables.h"
#include "trace/target.h"
#include "trace/v1_layout.h"
#include "trace/v1_writer.h"
#include "trace/v2_layout.h"
#include "trace/v2_writer.h"
#include "v2_sample.h"

namespace {

namespace v1 = nvarchsim::trace::v1;
using nvarchsim::support::ConfigTree;
using nvarchsim::support::Status;
using nvarchsim::test::Failures;
using nvarchsim::trace::StaticTableStorage;
using nvarchsim::trace::V1WriteRequest;

bool contains(const std::string& text, const std::string& part) {
  return text.find(part) != std::string::npos;
}

// The whole line, so that a check for "records: 41" is not satisfied by
// "instruction_records: 41" and a check for a count of zero is not satisfied by
// a longer number ending in zero.
bool has_line(const std::string& text, const std::string& line) {
  return contains("\n" + text, "\n" + line + "\n");
}

std::string write_container(const std::string& directory, const std::string& name,
                            const std::vector<std::uint8_t>& bytes, Failures* failures) {
  const std::string path = directory + "/" + name;
  std::ofstream file(path.c_str(), std::ios::binary);
  file.write(reinterpret_cast<const char*>(bytes.data()),
             static_cast<std::streamsize>(bytes.size()));
  file.close();
  NVARCHSIM_CHECK_MSG(*failures, static_cast<bool>(file), "cannot write " + path);
  return path;
}

std::string inspect(const ConfigTree& config, const std::string& path, int* exit_code,
                    const std::string& reader_kind = "v1") {
  std::ostringstream out;
  *exit_code = nvarchsim::tools::inspect_container(config, reader_kind, path, out);
  return out.str();
}

void check_v2_allocation_report(const ConfigTree& config, const std::string& scratch,
                                Failures* failures) {
  StaticTableStorage statics;
  nvarchsim::trace::V2WriteRequest request;
  Status status = nvarchsim::test::build_v2_sample_request(
      0, false, nvarchsim::trace::v2::kBlockIndexSorted, &statics, &request, true);
  NVARCHSIM_CHECK_MSG(*failures, status.is_ok(), status.detail());
  std::vector<std::uint8_t> bytes;
  status = nvarchsim::trace::write_v2_container(request, &bytes);
  NVARCHSIM_CHECK_MSG(*failures, status.is_ok(), status.detail());
  if (!status.is_ok()) {
    return;
  }
  const std::string path = write_container(scratch, "inspect-v2-pages.nvtrc", bytes, failures);
  int code = -1;
  const std::string report = inspect(config, path, &code, "v2");
  NVARCHSIM_CHECK_MSG(*failures, code == nvarchsim::tools::kExitAccepted, report);
  NVARCHSIM_CHECK_MSG(*failures, has_line(report, "schema_version: 2"), report);
  NVARCHSIM_CHECK_MSG(*failures, has_line(report, "allocation_mapping_device_rows: 1"), report);
  NVARCHSIM_CHECK_MSG(*failures,
                      has_line(report, "allocation_mapping_module_global_rows: 1"), report);
  NVARCHSIM_CHECK_MSG(*failures, has_line(report, "allocation_page_64kib_rows: 1"), report);
  NVARCHSIM_CHECK_MSG(*failures, has_line(report, "allocation_page_2mib_rows: 1"), report);
  NVARCHSIM_CHECK_MSG(*failures, has_line(report, "allocation_page_unknown_rows: 1"), report);
}

void check_v2_mixed_target_report(const ConfigTree& config,
                                  const std::string& scratch,
                                  Failures* failures) {
  nvarchsim::test::SampleProgram program = nvarchsim::test::sample_program();
  NVARCHSIM_CHECK(*failures, program.functions.size() > 1);
  if (program.functions.size() <= 1) return;
  program.functions[0].target_id = nvarchsim::trace::kTargetSm80;

  StaticTableStorage statics;
  Status status = nvarchsim::test::build_statics(
      program, 0, &statics, nvarchsim::trace::kTargetSm89);
  NVARCHSIM_CHECK_MSG(*failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;

  nvarchsim::trace::V2WriteRequest request;
  request.statics = &statics;
  request.producer_id = 0x696E73706D697865ull;  // "inspmixe"
  request.producer_version = 1;
  request.events = nvarchsim::test::sample_events(
      statics.tables(), &request.warp_keys);
  request.stages = {};
  request.stages.block_index = nvarchsim::trace::v2::kBlockIndexSorted;
  request.warps_per_block = 2;

  std::vector<std::uint8_t> bytes;
  status = nvarchsim::trace::write_v2_container(request, &bytes);
  NVARCHSIM_CHECK_MSG(*failures, status.is_ok(), status.detail());
  if (!status.is_ok()) return;

  const std::string path =
      write_container(scratch, "inspect-v2-mixed-target.nvtrc", bytes,
                      failures);
  int code = -1;
  const std::string report = inspect(config, path, &code, "v2");
  NVARCHSIM_CHECK_MSG(*failures,
                      code == nvarchsim::tools::kExitAccepted, report);
  NVARCHSIM_CHECK_MSG(*failures, has_line(report, "schema_version: 4"), report);
  NVARCHSIM_CHECK_MSG(*failures,
                      has_line(report, "target_id: 1 (sm_89)"), report);
  NVARCHSIM_CHECK_MSG(
      *failures,
      has_line(report, "function_rows: " +
                           std::to_string(statics.tables().function_count)),
      report);
  NVARCHSIM_CHECK_MSG(*failures,
                      has_line(report, "function_target_3_sm_80_rows: 1"),
                      report);
  NVARCHSIM_CHECK_MSG(
      *failures,
      has_line(report, "function_target_1_sm_89_rows: " +
                           std::to_string(statics.tables().function_count - 1)),
      report);
}

// A container of the sample program, and the same program with two rows changed
// to carry the combinations spec-01 s.6.2 says no compiler emits.
Status build_container(bool never_emitted, std::vector<std::uint8_t>* out) {
  nvarchsim::test::SampleProgram program = nvarchsim::test::sample_program();
  if (never_emitted) {
    // Only the fields are set; the sample composes each row's raw word from the
    // row, so the word follows and the round trip of s.6.3 still holds. A
    // container carrying these is unusual and not malformed, which is the whole
    // point of counting them instead of rejecting them.
    program.instructions[0].row.stall_count = 0;
    program.instructions[0].row.yield_encoded = 1;
    program.instructions[1].row.stall_count = 13;
    program.instructions[1].row.yield_encoded = 1;
  }
  StaticTableStorage statics;
  const Status built = nvarchsim::test::build_statics(program, 0, &statics);
  if (!built.is_ok()) {
    return built;
  }
  V1WriteRequest request;
  request.statics = &statics;
  request.producer_id = 0x6E76747263736D70ull;  // "nvtrcsmp"
  request.producer_version = 1;
  request.events = nvarchsim::test::sample_events(statics.tables(), &request.warp_keys);
  return write_v1_container(request, out);
}

void check_accepted(const ConfigTree& config, const std::string& scratch, Failures* failures) {
  std::vector<std::uint8_t> bytes;
  const Status built = build_container(false, &bytes);
  NVARCHSIM_CHECK_MSG(*failures, built.is_ok(), built.detail());
  const std::string path = write_container(scratch, "inspect-valid.nvtrc", bytes, failures);

  int code = -1;
  const std::string report = inspect(config, path, &code);
  NVARCHSIM_CHECK_MSG(*failures, code == nvarchsim::tools::kExitAccepted, report);
  NVARCHSIM_CHECK_MSG(*failures, has_line(report, "reached: dynamic-section"), report);
  NVARCHSIM_CHECK_MSG(*failures, has_line(report, "diagnostic: none"), report);
  NVARCHSIM_CHECK_MSG(*failures, has_line(report, "schema_version: 1"), report);
  NVARCHSIM_CHECK_MSG(*failures, has_line(report, "target_id: 1 (sm_89)"), report);
  NVARCHSIM_CHECK_MSG(*failures, has_line(report, "completion_state: 1 (complete)"), report);

  // The counts, against the tables rather than against literals, so that a
  // change to the sample program moves both sides together and a report that
  // stopped deriving a count from the container fails.
  StaticTableStorage statics;
  const Status rebuilt = nvarchsim::test::build_sample_statics(0, &statics);
  NVARCHSIM_CHECK_MSG(*failures, rebuilt.is_ok(), rebuilt.detail());
  const nvarchsim::trace::StaticTables tables = statics.tables();
  NVARCHSIM_CHECK_MSG(
      *failures, has_line(report, "function_rows: " + std::to_string(tables.function_count)),
      report);
  NVARCHSIM_CHECK_MSG(
      *failures, has_line(report, "instruction_rows: " + std::to_string(tables.instruction_count)),
      report);
  NVARCHSIM_CHECK_MSG(*failures, has_line(report, "warps: 4"), report);

  // The size figure states its denominator, which spec-01 s.7.1 measures the
  // one byte per instruction target against: dynamic warp-level instructions,
  // not records and not static rows. The three differ in this container, so a
  // report that divided by the wrong one is visible here.
  const std::uint64_t footer_at = bytes.size() - v1::kFooterSize;
  const std::uint64_t instruction_records =
      v1::load_u64(bytes.data() + footer_at + v1::kFooterInstructionRecordCount);
  const std::uint64_t records = v1::load_u64(bytes.data() + footer_at + v1::kFooterRecordCount);
  NVARCHSIM_CHECK(*failures, instruction_records != records &&
                                 instruction_records != tables.instruction_count);
  NVARCHSIM_CHECK_MSG(*failures,
                      contains(report, "(" + std::to_string(bytes.size()) + " file bytes over " +
                                           std::to_string(instruction_records) +
                                           " dynamic warp-level instruction records)"),
                      report);
}

// spec-01 s.6.2 requires the two combinations to be counted and not rejected.
// The container here carries one of each, so the report's counters are read off
// its rows rather than printed as the zero every other container produces.
void check_never_emitted_counts(const ConfigTree& config, const std::string& scratch,
                                Failures* failures) {
  std::vector<std::uint8_t> bytes;
  const Status built = build_container(true, &bytes);
  NVARCHSIM_CHECK_MSG(*failures, built.is_ok(), built.detail());
  const std::string path = write_container(scratch, "inspect-unusual.nvtrc", bytes, failures);

  int code = -1;
  const std::string report = inspect(config, path, &code);
  NVARCHSIM_CHECK_MSG(*failures, code == nvarchsim::tools::kExitAccepted, report);
  NVARCHSIM_CHECK_MSG(*failures, has_line(report, "stall_zero_yield_set: 1"), report);
  NVARCHSIM_CHECK_MSG(*failures, has_line(report, "stall_high_yield_set: 1"), report);

  int plain_code = -1;
  const std::string plain =
      inspect(config, scratch + "/inspect-valid.nvtrc", &plain_code);
  NVARCHSIM_CHECK_MSG(*failures, has_line(plain, "stall_zero_yield_set: 0"), plain);
  NVARCHSIM_CHECK_MSG(*failures, has_line(plain, "stall_high_yield_set: 0"), plain);
}

// Three containers the reader stops on at three points, and what each still
// states about itself. The point is not the rejection, which the fixtures cover
// row by row, but that the report ends where the evidence ends: a field the
// reader never reached is absent rather than printed as a zero the file does
// not contain.
void check_partial_evidence(const ConfigTree& config, const std::string& scratch,
                            Failures* failures) {
  std::vector<std::uint8_t> valid;
  const Status built = build_container(false, &valid);
  NVARCHSIM_CHECK_MSG(*failures, built.is_ok(), built.detail());

  // Truncated. The footer is gone, so the geometry the header states does not
  // reach it and nothing past the identity fields is established.
  {
    std::vector<std::uint8_t> bytes(valid.begin(), valid.end() - 64);
    const std::string path = write_container(scratch, "inspect-truncated.nvtrc", bytes, failures);
    int code = -1;
    const std::string report = inspect(config, path, &code);
    NVARCHSIM_CHECK_MSG(*failures, code == nvarchsim::tools::kExitRejected, report);
    NVARCHSIM_CHECK_MSG(*failures, has_line(report, "reached: identity"), report);
    NVARCHSIM_CHECK_MSG(*failures, has_line(report, "schema_version: 1"), report);
    NVARCHSIM_CHECK_MSG(*failures, has_line(report, "target_id: 1 (sm_89)"), report);
    NVARCHSIM_CHECK_MSG(*failures, has_line(report, "diagnostic: NVTRC-E-INTEGRITY"), report);
    NVARCHSIM_CHECK_MSG(*failures, contains(report, "the footer begins at"), report);
    NVARCHSIM_CHECK_MSG(*failures, !contains(report, "static_length:"), report);
    NVARCHSIM_CHECK_MSG(*failures, !contains(report, "records:"), report);
  }

  // Marked incomplete by its producer. The geometry is whole, so the offsets
  // are reported and the counts behind the completion check are not.
  {
    std::vector<std::uint8_t> bytes = valid;
    const std::size_t footer_at = bytes.size() - v1::kFooterSize;
    v1::store_u32(&bytes[footer_at + v1::kFooterCompletionState], 0);
    const std::string path = write_container(scratch, "inspect-incomplete.nvtrc", bytes, failures);
    int code = -1;
    const std::string report = inspect(config, path, &code);
    NVARCHSIM_CHECK_MSG(*failures, code == nvarchsim::tools::kExitRejected, report);
    NVARCHSIM_CHECK_MSG(*failures, has_line(report, "reached: geometry"), report);
    NVARCHSIM_CHECK_MSG(*failures, contains(report, "static_length: "), report);
    NVARCHSIM_CHECK_MSG(*failures, contains(report, "dynamic_length: "), report);
    NVARCHSIM_CHECK_MSG(*failures, !contains(report, "completion_state:"), report);
    NVARCHSIM_CHECK_MSG(*failures, contains(report, "states an incomplete artefact"), report);
  }

  // Not a container at all. Nothing is established, and the report is the one
  // line naming the file plus the diagnostic, never silence.
  {
    std::vector<std::uint8_t> bytes(600, 0x41);
    const std::string path = write_container(scratch, "inspect-foreign.bin", bytes, failures);
    int code = -1;
    const std::string report = inspect(config, path, &code);
    NVARCHSIM_CHECK_MSG(*failures, code == nvarchsim::tools::kExitRejected, report);
    NVARCHSIM_CHECK_MSG(*failures, has_line(report, "reached: nothing"), report);
    NVARCHSIM_CHECK_MSG(*failures, has_line(report, "diagnostic: NVTRC-E-BAD-MAGIC"), report);
    NVARCHSIM_CHECK_MSG(*failures, contains(report, path), report);
  }
}

}  // namespace

int main(int argc, char** argv) {
  Failures failures;
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <config path> <scratch directory>\n", argv[0]);
    return 2;
  }
  const std::string config_path(argv[1]);
  const std::string scratch(argv[2]);

  ConfigTree config;
  const Status loaded =
      nvarchsim::support::load_config(std::vector<std::string>(1, config_path), &config);
  NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), loaded.detail());
  if (!loaded.is_ok()) {
    return failures.report("trace-inspect-report");
  }

  check_accepted(config, scratch, &failures);
  check_v2_allocation_report(config, scratch, &failures);
  check_v2_mixed_target_report(config, scratch, &failures);
  check_never_emitted_counts(config, scratch, &failures);
  check_partial_evidence(config, scratch, &failures);
  return failures.report("trace-inspect-report");
}
