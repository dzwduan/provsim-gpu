// The basic-block active-mask invariant, plan-t-tracer AC-3.
//
// AC-3 asks for the invariant to be checked rather than assumed, and for a
// failure to name the instruction. A run on a GPU can only ever establish the
// first half: every partition NVBit produces ends a block at a control
// transfer, so a kernel that makes the check fail is not something this project
// can write. Without the negative case, a checker that returned ok
// unconditionally would pass every run on every corpus, and AC-3 would be met
// by a function that does nothing.
//
// So the subject here is a spool rather than a kernel, and the three cases are
// the three outcomes the header promises: the invariant holds, the invariant
// does not hold and the failure names the instruction that broke it, and the
// record stream is not the shape this mode produces at all -- which is a
// different failure and must not be reported as the invariant, because that
// would name a consequence.
//
// Committed because a plausible future change breaks it. The partition rule,
// the record kinds and the order the verification mode pushes them in are all
// things Stage 4 and Stage 5 have reason to revisit, and each of them would
// turn this from a check that can fail into one that cannot.

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "check.h"
#include "support/diagnostic.h"
#include "tracer/host/block_check.h"
#include "tracer/host/spool_file.h"
#include "tracer/host/spool_record.h"

namespace {

using nvarchsim::support::Status;
using nvarchsim::test::Failures;
using nvarchsim::tracer::BlockCheckReport;
using nvarchsim::tracer::CaptureProgram;

constexpr std::uint32_t kAllLanes = 0xFFFFFFFFu;
constexpr std::uint32_t kEvenLanes = 0x55555555u;

std::string describe(const Status& status) {
  if (status.is_ok()) {
    return "ok";
  }
  return std::string(status.identifier()) + ": " + status.detail();
}

bool is_error(const Status& status, const char* identifier) {
  return !status.is_ok() && std::string(status.identifier()) == std::string(identifier);
}

// One function, one block, three instructions at program counters 0, 16 and 32.
// The middle one is the subject of the negative case.
CaptureProgram fixture_program() {
  CaptureProgram program;

  nvarchsim::tracer::CaptureFunction function;
  function.name = "_Z9divergentPKiPii";
  function.register_count = 16;
  function.shared_bytes = 0;
  program.functions.push_back(function);

  nvarchsim::tracer::CaptureBlock block;
  block.function = 0;
  for (std::uint32_t i = 0; i < 3; ++i) {
    nvarchsim::tracer::CaptureInstruction instruction;
    instruction.function = 0;
    std::memset(&instruction.row, 0, sizeof(instruction.row));
    instruction.row.pc_offset = i * 16;
    instruction.row.depbar_barrier = 7;
    instruction.row.predicate_register = 8;
    instruction.row.subcore_rule = 1;
    std::memset(&instruction.raw, 0, sizeof(instruction.raw));
    instruction.captures_addresses = false;
    instruction.captures_predicate = false;
    program.instructions.push_back(instruction);
    block.instructions.push_back(i);
  }
  program.blocks.push_back(block);

  nvarchsim::tracer::CaptureLaunch launch;
  launch.function = 0;
  launch.grid[0] = 1;
  launch.grid[1] = 1;
  launch.grid[2] = 1;
  launch.block[0] = 64;
  launch.block[1] = 1;
  launch.block[2] = 1;
  launch.shared_bytes = 0;
  launch.stream = 0;
  launch.warps_per_cta = 2;
  program.launches.push_back(launch);

  return program;
}

struct RecordPlan {
  std::uint32_t warp_slot;
  std::uint8_t kind;
  std::uint32_t subject;
  std::uint32_t mask;
};

Status write_spool(const std::string& path, const std::vector<RecordPlan>& stream) {
  nvarchsim::tracer::SpoolWriter writer;
  Status status = writer.open(path);
  if (!status.is_ok()) {
    return status;
  }
  for (std::size_t i = 0; i < stream.size(); ++i) {
    nvarchsim::tracer::SpoolRecord head;
    head.kind = stream[i].kind;
    head.addr_count = 0;
    head.reserved = 0;
    head.launch_seq = 0;
    head.warp_slot = stream[i].warp_slot;
    head.subject = stream[i].subject;
    head.mask = stream[i].mask;
    status = writer.append(&head, sizeof(head));
    if (!status.is_ok()) {
      return status;
    }
  }
  return writer.close();
}

// What the verification mode pushes for one warp: the block entry, then the
// active mask of each of the block's instructions in program order.
std::vector<RecordPlan> warp_stream(std::uint32_t warp_slot, std::uint32_t entry_mask,
                                    std::uint32_t middle_mask) {
  std::vector<RecordPlan> stream;
  RecordPlan enter;
  enter.warp_slot = warp_slot;
  enter.kind = nvarchsim::tracer::kSpoolBlockEntry;
  enter.subject = 0;
  enter.mask = entry_mask;
  stream.push_back(enter);
  for (std::uint32_t i = 0; i < 3; ++i) {
    RecordPlan observed;
    observed.warp_slot = warp_slot;
    observed.kind = nvarchsim::tracer::kSpoolActiveMask;
    observed.subject = i;
    observed.mask = i == 1 ? middle_mask : entry_mask;
    stream.push_back(observed);
  }
  return stream;
}

void check_invariant_holds(Failures& failures, const std::string& scratch) {
  const CaptureProgram program = fixture_program();
  std::vector<RecordPlan> stream = warp_stream(0, kAllLanes, kAllLanes);
  const std::vector<RecordPlan> second = warp_stream(1, kEvenLanes, kEvenLanes);
  stream.insert(stream.end(), second.begin(), second.end());

  const std::string path = scratch + "/holds.spool";
  NVARCHSIM_CHECK(failures, write_spool(path, stream).is_ok());

  BlockCheckReport report;
  const Status checked = nvarchsim::tracer::check_block_invariant(program, path, &report);
  NVARCHSIM_CHECK_MSG(failures, checked.is_ok(), describe(checked));
  NVARCHSIM_CHECK(failures, report.warps == 2);
  NVARCHSIM_CHECK(failures, report.blocks_entered == 2);
  NVARCHSIM_CHECK(failures, report.instructions_checked == 6);

  // A warp whose whole block runs under a partial mask is not a violation. The
  // invariant is that the mask does not change inside a block, not that it is
  // full, and a check that confused the two would reject every kernel that
  // diverges at all.
  NVARCHSIM_CHECK(failures, kEvenLanes != kAllLanes);
}

void check_invariant_fails(Failures& failures, const std::string& scratch) {
  const CaptureProgram program = fixture_program();
  const std::vector<RecordPlan> stream = warp_stream(3, kAllLanes, kEvenLanes);

  const std::string path = scratch + "/fails.spool";
  NVARCHSIM_CHECK(failures, write_spool(path, stream).is_ok());

  const Status checked = nvarchsim::tracer::check_block_invariant(program, path, nullptr);
  NVARCHSIM_CHECK_MSG(failures,
                      is_error(checked, nvarchsim::support::diagnostic_id::kBlockInvariant),
                      describe(checked));

  // The instruction is named, which is what makes the failure actionable: the
  // program counter is the one to move to a block boundary.
  const std::string detail = checked.is_ok() ? std::string() : checked.detail();
  NVARCHSIM_CHECK_MSG(failures, detail.find("_Z9divergentPKiPii") != std::string::npos, detail);
  NVARCHSIM_CHECK_MSG(failures, detail.find("program counter 16") != std::string::npos, detail);
  NVARCHSIM_CHECK_MSG(failures, detail.find("0x55555555") != std::string::npos, detail);
  NVARCHSIM_CHECK_MSG(failures, detail.find("0xffffffff") != std::string::npos, detail);
  NVARCHSIM_CHECK_MSG(failures, detail.find("warp slot 3") != std::string::npos, detail);
}

void check_stream_shape_is_a_different_failure(Failures& failures, const std::string& scratch) {
  const CaptureProgram program = fixture_program();

  // The block's third instruction never reported. The masks that did report all
  // agree with the entry, so an implementation that only compared masks would
  // accept this and produce a container missing an instruction.
  std::vector<RecordPlan> stream = warp_stream(0, kAllLanes, kAllLanes);
  stream.pop_back();

  const std::string path = scratch + "/short.spool";
  NVARCHSIM_CHECK(failures, write_spool(path, stream).is_ok());

  const Status checked = nvarchsim::tracer::check_block_invariant(program, path, nullptr);
  NVARCHSIM_CHECK_MSG(failures,
                      is_error(checked, nvarchsim::support::diagnostic_id::kIntegrity),
                      describe(checked));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s <scratch-directory>\n", argv[0]);
    return 2;
  }
  const std::string scratch = argv[1];

  Failures failures;
  check_invariant_holds(failures, scratch);
  check_invariant_fails(failures, scratch);
  check_stream_shape_is_a_different_failure(failures, scratch);
  return failures.report("tracer/block_check");
}
