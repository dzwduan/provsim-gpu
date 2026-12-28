// Spinloop declaration, spec-02 section 7, over a program built here and a
// spool written here.
//
// Committed because the rule is stated in two halves that run in different
// stages and neither half is observable from the other. The producer decides
// what has to be captured from the shape of a loop; the encode stage decides
// what is declared from the addresses the run produced. What joins them is a
// per-instruction operand-slot count both stages have to agree on exactly --
// the encode stage consumes a row's operand records positionally, so one slot
// too many or too few desynchronises every record after it -- and this is the
// only place that agreement is exercised on a host with no GPU.
//
// The three ways the rule declines are separate subjects here for the reason
// spec-02 section 7 keeps them separate: a mechanism that declines invisibly
// cannot be told from one that ran, and each of the three is a count nothing
// else in the tree would notice going to zero.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "support/config_tree.h"
#include "trace/trace_seam.h"
#include "trace/v1_writer.h"
#include "trace/v2_writer.h"
#include "tracer/host/encoder.h"
#include "tracer/host/spinloop.h"
#include "tracer/host/spool_file.h"
#include "tracer/host/spool_record.h"

namespace {

using nvarchsim::support::ConfigTree;
using nvarchsim::support::Status;
using nvarchsim::test::Failures;
using nvarchsim::trace::AccessKind;
using nvarchsim::trace::InstructionClass;
using nvarchsim::trace::MemorySpace;
using nvarchsim::trace::Operand;
using nvarchsim::trace::OperandKind;
using nvarchsim::trace::StaticInstruction;
using nvarchsim::tracer::CaptureInstruction;
using nvarchsim::tracer::CaptureProgram;
using nvarchsim::tracer::EncodeOptions;
using nvarchsim::tracer::EncodeReport;
using nvarchsim::tracer::SpinloopStaticReport;
using nvarchsim::tracer::SpoolRecord;

std::string describe(const Status& status) {
  if (status.is_ok()) {
    return "ok";
  }
  return std::string(status.identifier()) + ": " + status.detail();
}

// The instructions of the fixture, by index. The program counter of each is
// sixteen times its index, so a program-counter range and an index range agree
// here; the encode stage does not assume that and neither does the producer.
enum : std::uint32_t {
  kDefineFlagBase = 0,   // MOV R2, c[0x0][0x160]
  kDefineStoreBase = 1,  // MOV R8, c[0x0][0x160]
  kDefineOtherBase = 2,  // MOV R10, c[0x0][0x170]
  kPollLoad = 3,         // LDG.E.STRONG.SYS R4, [R2]
  kBodyFiller = 4,       // IADD3 R9, R9, 1, RZ
  kExitTest = 5,         // ISETP.NE.AND P0, PT, R4, RZ
  kBackEdge = 6,         // @!P0 BRA kPollLoad
  // An atomic, so that the release site the region keeps carries both operands
  // spec-02 section 7 gives one: the value written before it and the value
  // returned after it. A store carries only the first, and kReleaseMiss below
  // is one.
  kReleaseHit = 7,       // ATOMG.E.EXCH PT, R12, [R8], R6 -- writes a polled address
  kReleaseMiss = 8,      // STG.E [R8], R7   -- writes one it did not
  kUnrelatedStore = 9,   // STG.E [R10], R7  -- based on an offset nobody polls
  kExitInstruction = 10,
  kInstructionCount = 11,
};

constexpr std::uint32_t kTwoLanes = 0x3u;
constexpr std::uint64_t kBase = 0x10000;
constexpr std::uint64_t kLength = 4096;
constexpr std::uint64_t kFlag = kBase;         // the polled address
constexpr std::uint64_t kOther = kBase + 256;  // an address the loop never reads

std::uint32_t pc_of(std::uint32_t index) { return index * 16; }

// A row that passes validate_static_tables with a zero raw word: every control
// field zero, no DEPBAR, no predicate, no branch target, subcore rule 1.
StaticInstruction plain_row(std::uint32_t index, std::uint32_t base_opcode,
                            InstructionClass klass) {
  StaticInstruction row;
  std::memset(&row, 0, sizeof(row));
  row.function_id = 0;
  row.pc_offset = pc_of(index);
  row.base_opcode = base_opcode;
  row.klass = klass;
  row.depbar_barrier = 7;
  row.space = MemorySpace::None;
  row.access = AccessKind::None;
  row.predicate_register = 8;
  row.branch_target_pc = nvarchsim::trace::kNoBranchTarget;
  row.spinloop_region = nvarchsim::trace::kNoSpinloopRegion;
  row.subcore_rule = 1;
  return row;
}

Operand reg(std::uint8_t index, std::uint8_t width) {
  Operand operand;
  operand.kind = OperandKind::Reg;
  operand.index = index;
  operand.width_regs = width;
  operand.value = 0;
  return operand;
}

Operand predicate_reg(std::uint8_t index) {
  Operand operand;
  operand.kind = OperandKind::PredReg;
  operand.index = index;
  operand.width_regs = 1;
  operand.value = 0;
  return operand;
}

Operand const_bank(std::uint8_t bank, std::int64_t offset) {
  Operand operand;
  operand.kind = OperandKind::ConstBank;
  operand.index = bank;
  operand.width_regs = 1;
  operand.value = offset;
  return operand;
}

Operand immediate(std::int64_t value) {
  Operand operand;
  operand.kind = OperandKind::Immediate;
  operand.index = 0;
  operand.width_regs = 1;
  operand.value = value;
  return operand;
}

CaptureInstruction plain_instruction(std::uint32_t index, std::uint32_t base_opcode,
                                     InstructionClass klass) {
  CaptureInstruction instruction;
  instruction.function = 0;
  instruction.row = plain_row(index, base_opcode, klass);
  instruction.captures_addresses = false;
  instruction.captures_predicate = false;
  std::memset(&instruction.raw, 0, sizeof(instruction.raw));
  return instruction;
}

// A parameter materialisation: dst is defined from a constant-bank offset. On
// sm_89 this is a MOV or an IMAD carrying a c[0][off] operand and not an LDC,
// which is why the reaching-definition walk looks for a constant-bank source
// rather than for a load.
CaptureInstruction define_from_param(std::uint32_t index, std::uint8_t dst, std::int64_t offset) {
  CaptureInstruction instruction = plain_instruction(index, index + 1, InstructionClass::FixedLatency);
  instruction.row.dst_count = 1;
  instruction.row.dst[0] = reg(dst, 2);
  instruction.row.src_count = 1;
  instruction.row.src[0] = const_bank(0, offset);
  return instruction;
}

// A global store whose address is in a register and whose value is src[1].
CaptureInstruction global_store(std::uint32_t index, std::uint8_t base, std::uint8_t value) {
  CaptureInstruction instruction = plain_instruction(index, index + 1, InstructionClass::Memory);
  instruction.row.space = MemorySpace::Global;
  instruction.row.access = AccessKind::Store;
  instruction.row.access_width_log2 = 2;
  instruction.row.src_count = 2;
  instruction.row.src[0] = reg(base, 2);
  instruction.row.src[1] = reg(value, 1);
  instruction.captures_addresses = true;
  instruction.address_base_file = nvarchsim::tracer::kBaseVectorRegister;
  instruction.address_base_index = base;
  instruction.data_src_slot = 1;
  return instruction;
}

// A global atomic in the form sm_89 decodes to: a predicate destination, then
// the register the value read is returned in, then the memory reference and the
// value written. The returned value is named by a slot for the same reason the
// written one is -- it is not the first destination -- and a release site that
// assumed either would read a predicate here.
CaptureInstruction global_atomic(std::uint32_t index, std::uint8_t base, std::uint8_t value,
                                 std::uint8_t returned) {
  CaptureInstruction instruction = global_store(index, base, value);
  instruction.row.access = AccessKind::Atomic;
  instruction.row.dst_count = 2;
  instruction.row.dst[0] = predicate_reg(7);  // PT
  instruction.row.dst[1] = reg(returned, 1);
  instruction.data_dst_slot = 1;
  return instruction;
}

// One waiting loop, three release candidates, and exactly one of the three
// writing an address the loop polls. The other two are what the narrowing has
// to remove: one is a store to the same kernel parameter at a different offset,
// which the syntactic clause cannot tell from the release, and one is based on
// a parameter no loop polls at all, which it can.
CaptureProgram fixture_program() {
  CaptureProgram program;

  nvarchsim::tracer::CaptureFunction function;
  function.name = "_Z8spinloopPViPii";
  function.register_count = 24;
  function.shared_bytes = 0;
  program.functions.push_back(function);

  program.instructions.push_back(define_from_param(kDefineFlagBase, 2, 0x160));
  program.instructions.push_back(define_from_param(kDefineStoreBase, 8, 0x160));
  program.instructions.push_back(define_from_param(kDefineOtherBase, 10, 0x170));

  CaptureInstruction poll = plain_instruction(kPollLoad, kPollLoad + 1, InstructionClass::Memory);
  poll.row.space = MemorySpace::Global;
  poll.row.access = AccessKind::Load;
  poll.row.access_width_log2 = 2;
  poll.row.dst_count = 1;
  poll.row.dst[0] = reg(4, 1);
  poll.row.src_count = 1;
  poll.row.src[0] = reg(2, 2);
  poll.captures_addresses = true;
  poll.address_base_file = nvarchsim::tracer::kBaseVectorRegister;
  poll.address_base_index = 2;
  poll.strong_ordering = true;  // volatile compiles to LDG.E.STRONG.SYS
  program.instructions.push_back(poll);

  CaptureInstruction filler =
      plain_instruction(kBodyFiller, kBodyFiller + 1, InstructionClass::FixedLatency);
  filler.row.dst_count = 1;
  filler.row.dst[0] = reg(9, 1);
  filler.row.src_count = 2;
  filler.row.src[0] = reg(9, 1);
  filler.row.src[1] = immediate(1);
  program.instructions.push_back(filler);

  CaptureInstruction test =
      plain_instruction(kExitTest, kExitTest + 1, InstructionClass::FixedLatency);
  test.row.dst_count = 1;
  test.row.dst[0] = predicate_reg(0);
  test.row.src_count = 2;
  test.row.src[0] = reg(4, 1);
  test.row.src[1] = reg(255, 1);  // RZ, which is a constant and costs no slot
  program.instructions.push_back(test);

  CaptureInstruction edge = plain_instruction(kBackEdge, kBackEdge + 1, InstructionClass::Branch);
  edge.row.predicate_register = 0;
  edge.row.predicate_negate = 1;
  edge.row.branch_target_pc = pc_of(kPollLoad);
  edge.captures_predicate = true;
  program.instructions.push_back(edge);

  program.instructions.push_back(global_atomic(kReleaseHit, 8, 6, 12));
  program.instructions.push_back(global_store(kReleaseMiss, 8, 7));
  program.instructions.push_back(global_store(kUnrelatedStore, 10, 7));
  program.instructions.push_back(
      plain_instruction(kExitInstruction, kExitInstruction + 1, InstructionClass::Branch));

  nvarchsim::tracer::CaptureBlock setup;
  setup.function = 0;
  setup.instructions.push_back(kDefineFlagBase);
  setup.instructions.push_back(kDefineStoreBase);
  setup.instructions.push_back(kDefineOtherBase);
  program.blocks.push_back(setup);

  nvarchsim::tracer::CaptureBlock body;
  body.function = 0;
  body.instructions.push_back(kPollLoad);
  body.instructions.push_back(kBodyFiller);
  body.instructions.push_back(kExitTest);
  body.instructions.push_back(kBackEdge);
  program.blocks.push_back(body);

  nvarchsim::tracer::CaptureBlock after;
  after.function = 0;
  after.instructions.push_back(kReleaseHit);
  after.instructions.push_back(kReleaseMiss);
  after.instructions.push_back(kUnrelatedStore);
  after.instructions.push_back(kExitInstruction);
  program.blocks.push_back(after);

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

  nvarchsim::tracer::CaptureAllocation allocation;
  allocation.space = MemorySpace::Global;
  allocation.device_base = kBase;
  allocation.length = kLength;
  allocation.live_from = 0;
  allocation.live_to = nvarchsim::tracer::kAlwaysLive;
  program.allocations.push_back(allocation);

  return program;
}

struct RecordPlan {
  std::uint8_t kind;
  std::uint32_t subject;
  std::uint16_t slot;  // kSpoolOperand only
  std::uint32_t mask;
  std::vector<std::uint64_t> words;
};

RecordPlan block_entry(std::uint32_t block) {
  RecordPlan plan;
  plan.kind = nvarchsim::tracer::kSpoolBlockEntry;
  plan.subject = block;
  plan.slot = 0;
  plan.mask = kTwoLanes;
  return plan;
}

RecordPlan memory(std::uint32_t instruction, std::uint64_t lane0, std::uint64_t lane1) {
  RecordPlan plan;
  plan.kind = nvarchsim::tracer::kSpoolMemory;
  plan.subject = instruction;
  plan.slot = 0;
  plan.mask = kTwoLanes;
  plan.words.push_back(lane0);
  plan.words.push_back(lane1);
  return plan;
}

RecordPlan predicate(std::uint32_t instruction) {
  RecordPlan plan;
  plan.kind = nvarchsim::tracer::kSpoolPredicate;
  plan.subject = instruction;
  plan.slot = 0;
  plan.mask = kTwoLanes;
  return plan;
}

RecordPlan operand(std::uint32_t instruction, std::uint16_t slot, std::uint64_t lane0,
                   std::uint64_t lane1) {
  RecordPlan plan;
  plan.kind = nvarchsim::tracer::kSpoolOperand;
  plan.subject = instruction;
  plan.slot = slot;
  plan.mask = kTwoLanes;
  plan.words.push_back(lane0);
  plan.words.push_back(lane1);
  return plan;
}

Status write_spool(const std::string& path, const std::vector<RecordPlan>& stream) {
  nvarchsim::tracer::SpoolWriter writer;
  Status status = writer.open(path);
  if (!status.is_ok()) {
    return status;
  }
  for (std::size_t i = 0; i < stream.size(); ++i) {
    SpoolRecord head;
    head.kind = stream[i].kind;
    head.addr_count = static_cast<std::uint8_t>(stream[i].words.size());
    head.reserved = stream[i].slot;
    head.launch_seq = 0;
    head.warp_slot = 0;
    head.subject = stream[i].subject;
    head.mask = stream[i].mask;
    status = writer.append(&head, sizeof(head));
    if (!status.is_ok()) {
      return status;
    }
    if (!stream[i].words.empty()) {
      status = writer.append(stream[i].words.data(),
                             stream[i].words.size() * sizeof(std::uint64_t));
      if (!status.is_ok()) {
        return status;
      }
    }
  }
  return writer.close();
}

// One warp: the setup block, two trips of the loop, then the block holding the
// three stores. polled_first and polled_second are the addresses the poll load
// read on each trip and released is the address kReleaseHit wrote, which is
// what the three subjects below vary.
std::vector<RecordPlan> warp_stream(std::uint64_t polled_first, std::uint64_t polled_second,
                                    std::uint64_t released) {
  std::vector<RecordPlan> stream;
  stream.push_back(block_entry(0));

  const std::uint64_t seen[2] = {polled_first, polled_second};
  for (std::size_t trip = 0; trip < 2; ++trip) {
    stream.push_back(block_entry(1));
    stream.push_back(memory(kPollLoad, seen[trip], seen[trip]));
    // The exit test's two slots, in the order the calls were inserted: the
    // comparison's register source before the instruction, the predicate the
    // branch consumes after it. Distinct per lane and per slot, so a swap of
    // either is visible in the emitted order.
    stream.push_back(operand(kExitTest, 0, trip == 0 ? 0x00 : 0x07, trip == 0 ? 0x10 : 0x17));
    stream.push_back(operand(kExitTest, 1, trip == 0 ? 0 : 1, trip == 0 ? 0 : 1));
    stream.push_back(predicate(kBackEdge));
  }

  stream.push_back(block_entry(2));
  stream.push_back(memory(kReleaseHit, released, released + 4));
  // The atomic's two slots, in the order the calls were inserted: the value
  // written before the instruction, the value returned after it.
  stream.push_back(operand(kReleaseHit, 0, 0x07, 0x17));
  stream.push_back(operand(kReleaseHit, 1, 0x31, 0x32));
  stream.push_back(memory(kReleaseMiss, kOther, kOther + 4));
  stream.push_back(operand(kReleaseMiss, 0, 0x21, 0x22));
  stream.push_back(memory(kUnrelatedStore, kOther + 64, kOther + 68));
  return stream;
}

EncodeOptions options_for(const std::string& spool) {
  EncodeOptions options;
  options.spool_path = spool;
  options.sm_version = 89;
  options.producer_id = 0x4E56545241434552ull;  // "NVTRACER"
  options.producer_version = 1;
  options.outputs.push_back(nvarchsim::tracer::EncodeOutput());
  return options;
}

bool write_file(const std::string& path, const std::vector<std::uint8_t>& bytes) {
  std::FILE* file = std::fopen(path.c_str(), "wb");
  if (file == nullptr) {
    return false;
  }
  const std::size_t written = std::fwrite(bytes.data(), 1, bytes.size(), file);
  std::fclose(file);
  return written == bytes.size();
}

// The row of the read-back static table at one program counter of function 0.
// The table is in canonical order and this fixture's index order is not it, so
// nothing here may assume a static identifier.
const StaticInstruction* row_at(const nvarchsim::trace::StaticTables& tables, std::uint32_t index) {
  for (std::size_t i = 0; i < tables.instruction_count; ++i) {
    if (tables.instructions[i].function_id == 0 &&
        tables.instructions[i].pc_offset == pc_of(index)) {
      return &tables.instructions[i];
    }
  }
  return nullptr;
}

std::uint32_t static_id_at(const nvarchsim::trace::StaticTables& tables, std::uint32_t index) {
  for (std::size_t i = 0; i < tables.instruction_count; ++i) {
    if (tables.instructions[i].function_id == 0 &&
        tables.instructions[i].pc_offset == pc_of(index)) {
      return static_cast<std::uint32_t>(i);
    }
  }
  return 0xFFFFFFFFu;
}

// The static clause: what the shape of the program alone decides, before any
// address has been observed.
void check_static_clause(Failures& failures) {
  CaptureProgram program = fixture_program();
  SpinloopStaticReport report;
  nvarchsim::tracer::analyze_spinloops(&program, &report);

  NVARCHSIM_CHECK_MSG(failures, report.loops == 1, std::to_string(report.loops));
  NVARCHSIM_CHECK_MSG(failures, report.candidates == 1, std::to_string(report.candidates));
  NVARCHSIM_CHECK_MSG(failures, report.unmatched == 0, std::to_string(report.unmatched));
  // Two of the three stores. The third is based on a constant-bank offset no
  // poll load reads, which is the one narrowing the static clause can do.
  NVARCHSIM_CHECK_MSG(failures, report.release_candidates == 2,
                      std::to_string(report.release_candidates));
  if (program.spinloop_candidates.size() != 1) {
    return;
  }
  const nvarchsim::tracer::CaptureSpinloopCandidate& candidate = program.spinloop_candidates[0];
  NVARCHSIM_CHECK(failures, candidate.entry == kPollLoad);
  NVARCHSIM_CHECK(failures, candidate.exit_test == kExitTest);
  NVARCHSIM_CHECK(failures, candidate.back_edge == kBackEdge);
  NVARCHSIM_CHECK(failures, candidate.poll_loads.size() == 1 &&
                                candidate.poll_loads[0] == kPollLoad);
  // The comparison's one state-holding source and the predicate the branch
  // consumes. RZ is a constant the static row already carries and costs no slot.
  NVARCHSIM_CHECK_MSG(failures, candidate.operand_count == 2,
                      std::to_string(candidate.operand_count));

  NVARCHSIM_CHECK(failures, program.instructions[kExitTest].operand_slots == 2);
  // Two: the value the atomic writes and the value it returns. A store beside
  // it takes one, and reading the returned value out of the first destination
  // rather than out of the slot would find the predicate and take one here too.
  NVARCHSIM_CHECK_MSG(failures, program.instructions[kReleaseHit].operand_slots == 2,
                      std::to_string(program.instructions[kReleaseHit].operand_slots));
  NVARCHSIM_CHECK(failures, program.instructions[kReleaseMiss].operand_slots == 1);
  NVARCHSIM_CHECK(failures, program.instructions[kUnrelatedStore].operand_slots == 0);
  NVARCHSIM_CHECK(failures, program.instructions[kPollLoad].operand_slots == 0);
}

// Two clauses of the syntactic rule, each on a program the rest of the rule
// matches. A loop that fails one of them is counted as unmatched and is not a
// candidate, which is what stops a mechanism that declined from being read as
// one that ran.
void check_unmatched_loops(Failures& failures) {
  {
    // A body that writes global memory is not waiting on anything: the loop
    // makes progress the model would have to simulate.
    CaptureProgram program = fixture_program();
    program.instructions[kBodyFiller] = global_store(kBodyFiller, 8, 6);
    SpinloopStaticReport report;
    nvarchsim::tracer::analyze_spinloops(&program, &report);
    NVARCHSIM_CHECK_MSG(failures, report.loops == 1, std::to_string(report.loops));
    NVARCHSIM_CHECK_MSG(failures, report.unmatched == 1, std::to_string(report.unmatched));
    NVARCHSIM_CHECK(failures, report.candidates == 0);
    // No loop polls anything, so no store is a release candidate either and
    // nothing is instrumented for a region that will not exist.
    NVARCHSIM_CHECK_MSG(failures, report.release_candidates == 0,
                        std::to_string(report.release_candidates));
  }
  {
    // A loop whose exit test does not read the load is a loop containing a
    // load rather than a loop waiting on one.
    CaptureProgram program = fixture_program();
    program.instructions[kExitTest].row.src[0] = reg(9, 1);
    SpinloopStaticReport report;
    nvarchsim::tracer::analyze_spinloops(&program, &report);
    NVARCHSIM_CHECK_MSG(failures, report.unmatched == 1, std::to_string(report.unmatched));
    NVARCHSIM_CHECK(failures, report.candidates == 0);
    NVARCHSIM_CHECK(failures, report.release_candidates == 0);
  }
}

// Encodes the fixture against one spool and reads the container back through
// the reader for the encoding the options asked for. Returns false when either
// failed, having recorded the reason.
bool encode_and_open(Failures& failures, const ConfigTree& config, const std::string& scratch,
                     const std::string& name, const std::vector<RecordPlan>& stream,
                     const EncodeOptions& options_in, EncodeReport* report,
                     std::vector<nvarchsim::trace::V1Event>* operands,
                     std::unique_ptr<nvarchsim::trace::TraceReader>* reader) {
  CaptureProgram program = fixture_program();
  SpinloopStaticReport static_report;
  nvarchsim::tracer::analyze_spinloops(&program, &static_report);

  const std::string spool = scratch + "/" + name + ".spool";
  const Status spooled = write_spool(spool, stream);
  NVARCHSIM_CHECK_MSG(failures, spooled.is_ok(), describe(spooled));
  if (!spooled.is_ok()) {
    return false;
  }

  EncodeOptions options = options_in;
  options.spool_path = spool;
  std::vector<std::vector<std::uint8_t> > containers;
  const Status encoded =
      nvarchsim::tracer::encode_containers(program, options, &containers, report, operands);
  NVARCHSIM_CHECK_MSG(failures, encoded.is_ok(), name + ": " + describe(encoded));
  if (!encoded.is_ok()) {
    return false;
  }

  const std::string path = scratch + "/" + name + ".nvtrc";
  if (!write_file(path, containers[0])) {
    NVARCHSIM_CHECK_MSG(failures, false, "could not write " + path);
    return false;
  }
  *reader = options.outputs[0].container_version == 2 ? nvarchsim::trace::make_v2_reader(config)
                                                      : nvarchsim::trace::make_v1_reader(config);
  const Status opened = (*reader)->open(path);
  NVARCHSIM_CHECK_MSG(failures, opened.is_ok(), name + ": " + describe(opened));
  return opened.is_ok();
}

// The positive case: one region declared, carrying exactly the release site the
// run produced, and no operand record surviving for the candidate that was
// discarded.
void check_declared_region(Failures& failures, const ConfigTree& config,
                           const std::string& scratch) {
  EncodeReport report;
  std::vector<nvarchsim::trace::V1Event> operands;
  std::unique_ptr<nvarchsim::trace::TraceReader> reader;
  if (!encode_and_open(failures, config, scratch, "declared",
                       warp_stream(kFlag, kFlag, kFlag), options_for(std::string()), &report,
                       &operands, &reader)) {
    return;
  }

  NVARCHSIM_CHECK_MSG(failures, report.declared_regions == 1,
                      std::to_string(report.declared_regions));
  NVARCHSIM_CHECK(failures, report.declined_empty_release_set == 0);
  NVARCHSIM_CHECK(failures, report.declined_address_overflow == 0);

  // Seven operand records read: two slots of the exit test on each of two
  // trips, two for the atomic release site and one for the store beside it. The
  // one belonging to the candidate the narrowing discarded is read and dropped,
  // because the capture stage pushed it before anything had been narrowed.
  NVARCHSIM_CHECK_MSG(failures, report.operand_records == 7,
                      std::to_string(report.operand_records));
  NVARCHSIM_CHECK_MSG(failures, report.operand_events == 3,
                      std::to_string(report.operand_events));
  NVARCHSIM_CHECK_MSG(failures, report.discarded_operand_records == 1,
                      std::to_string(report.discarded_operand_records));

  // The numerator of the declared spinloop fraction. Four instructions of the
  // body on each of two trips; the release site is at role 5 and outside the
  // loop it releases, so it is not one of them.
  NVARCHSIM_CHECK_MSG(failures, report.instruction_events == 15,
                      std::to_string(report.instruction_events));
  NVARCHSIM_CHECK_MSG(failures, report.region_events == 8, std::to_string(report.region_events));

  const nvarchsim::trace::StaticTables& tables = reader->statics();
  NVARCHSIM_CHECK_MSG(failures, tables.spinloop_region_count == 1,
                      std::to_string(tables.spinloop_region_count));
  if (tables.spinloop_region_count != 1) {
    return;
  }
  const nvarchsim::trace::SpinloopRegion& region = tables.spinloop_regions[0];
  NVARCHSIM_CHECK(failures, region.function_id == 0);
  NVARCHSIM_CHECK(failures, region.entry_pc == pc_of(kPollLoad));
  NVARCHSIM_CHECK(failures, region.exit_test_pc == pc_of(kExitTest));
  NVARCHSIM_CHECK(failures, region.back_edge_pc == pc_of(kBackEdge));
  NVARCHSIM_CHECK(failures, region.operand_count == 2);

  // spec-01 s.3.5's roles. The release site names no region: it binds to one
  // through the address it writes and validate_static_tables refuses a role-5
  // row that names one.
  const std::uint8_t expected_role[kInstructionCount] = {0, 0, 0, 4, 1, 2, 3, 5, 0, 0, 0};
  for (std::uint32_t i = 0; i < kInstructionCount; ++i) {
    const StaticInstruction* row = row_at(tables, i);
    NVARCHSIM_CHECK_MSG(failures, row != nullptr, "no row at pc " + std::to_string(pc_of(i)));
    if (row == nullptr) {
      continue;
    }
    NVARCHSIM_CHECK_MSG(failures, row->spinloop_role == expected_role[i],
                        "instruction " + std::to_string(i) + " has role " +
                            std::to_string(row->spinloop_role) + " rather than " +
                            std::to_string(expected_role[i]));
    const bool names_region = row->spinloop_region != nvarchsim::trace::kNoSpinloopRegion;
    NVARCHSIM_CHECK_MSG(failures,
                        names_region == (expected_role[i] >= 1 && expected_role[i] <= 4),
                        "instruction " + std::to_string(i) + " names region " +
                            std::to_string(row->spinloop_region));
  }

  // The operand events, which travel beside the container rather than in it:
  // DR-0016 makes a SpinloopOperand record invalid in a v1 container.
  NVARCHSIM_CHECK_MSG(failures, operands.size() == 3, std::to_string(operands.size()));
  if (operands.size() != 3) {
    return;
  }
  const std::uint32_t test_id = static_id_at(tables, kExitTest);
  const std::uint32_t release_id = static_id_at(tables, kReleaseHit);
  const std::uint32_t discarded_id = static_id_at(tables, kReleaseMiss);
  for (std::size_t i = 0; i < operands.size(); ++i) {
    NVARCHSIM_CHECK(failures, operands[i].event.kind ==
                                  nvarchsim::trace::EventKind::SpinloopOperand);
    NVARCHSIM_CHECK_MSG(failures, operands[i].event.spinloop_operand.static_id != discarded_id,
                        "an operand record survived for the discarded candidate");
    NVARCHSIM_CHECK(failures, operands[i].event.spinloop_operand.operand_count ==
                                  operands[i].operands.size());
  }
  NVARCHSIM_CHECK(failures, operands[0].event.spinloop_operand.static_id == test_id);
  NVARCHSIM_CHECK(failures, operands[1].event.spinloop_operand.static_id == test_id);
  NVARCHSIM_CHECK(failures, operands[2].event.spinloop_operand.static_id == release_id);

  // Ascending by lane and then by slot, which is the order spec-01 s.4.4 stores
  // the elements in. The records arrive one slot at a time, so this is the one
  // place the lane-major re-ordering is checked.
  const nvarchsim::trace::LaneOperand expected[4] = {
      {0, 0, 0x07}, {0, 1, 1}, {1, 0, 0x17}, {1, 1, 1}};
  NVARCHSIM_CHECK_MSG(failures, operands[1].operands.size() == 4,
                      std::to_string(operands[1].operands.size()));
  if (operands[1].operands.size() == 4) {
    for (std::size_t i = 0; i < 4; ++i) {
      const nvarchsim::trace::LaneOperand& got = operands[1].operands[i];
      NVARCHSIM_CHECK_MSG(failures,
                          got.lane == expected[i].lane && got.slot == expected[i].slot &&
                              got.value == expected[i].value,
                          "element " + std::to_string(i) + " is lane " + std::to_string(got.lane) +
                              " slot " + std::to_string(got.slot) + " value " +
                              std::to_string(got.value));
    }
  }
  // The release site is an atomic, so it carries two slots per lane in the same
  // lane-major order: the value written and then the value returned.
  const nvarchsim::trace::LaneOperand released[4] = {
      {0, 0, 0x07}, {0, 1, 0x31}, {1, 0, 0x17}, {1, 1, 0x32}};
  NVARCHSIM_CHECK_MSG(failures, operands[2].operands.size() == 4,
                      std::to_string(operands[2].operands.size()));
  if (operands[2].operands.size() == 4) {
    for (std::size_t i = 0; i < 4; ++i) {
      const nvarchsim::trace::LaneOperand& got = operands[2].operands[i];
      NVARCHSIM_CHECK_MSG(failures,
                          got.lane == released[i].lane && got.slot == released[i].slot &&
                              got.value == released[i].value,
                          "release element " + std::to_string(i) + " is lane " +
                              std::to_string(got.lane) + " slot " + std::to_string(got.slot) +
                              " value " + std::to_string(got.value));
    }
  }
}

// Every instruction row is at role 0 and no region reached the container. The
// two negative subjects below share this, because the property spec-02 section
// 7 states about both is that a region that is not declared leaves no trace of
// itself in the tables.
void check_nothing_declared(Failures& failures, const nvarchsim::trace::StaticTables& tables,
                            const std::string& name) {
  NVARCHSIM_CHECK_MSG(failures, tables.spinloop_region_count == 0,
                      name + " wrote " + std::to_string(tables.spinloop_region_count) +
                          " region rows");
  for (std::size_t i = 0; i < tables.instruction_count; ++i) {
    NVARCHSIM_CHECK_MSG(failures, tables.instructions[i].spinloop_role == 0,
                        name + ": row " + std::to_string(i) + " is at role " +
                            std::to_string(tables.instructions[i].spinloop_role));
    NVARCHSIM_CHECK(failures, tables.instructions[i].spinloop_region ==
                                  nvarchsim::trace::kNoSpinloopRegion);
  }
}

// No release candidate wrote an address the loop polled. The region is
// undeclared under its own cause and the encode still succeeds, because the
// operand records were pushed before the narrowing existed and are consumed
// whether or not they are kept.
void check_empty_release_set(Failures& failures, const ConfigTree& config,
                             const std::string& scratch) {
  EncodeReport report;
  std::unique_ptr<nvarchsim::trace::TraceReader> reader;
  std::vector<nvarchsim::trace::V1Event> operands;
  if (!encode_and_open(failures, config, scratch, "empty",
                       warp_stream(kFlag, kFlag, kOther), options_for(std::string()), &report,
                       &operands, &reader)) {
    return;
  }

  NVARCHSIM_CHECK(failures, report.declared_regions == 0);
  NVARCHSIM_CHECK_MSG(failures, report.declined_empty_release_set == 1,
                      std::to_string(report.declined_empty_release_set));
  NVARCHSIM_CHECK_MSG(failures, report.declined_address_overflow == 0,
                      std::to_string(report.declined_address_overflow));
  NVARCHSIM_CHECK(failures, report.region_events == 0);
  NVARCHSIM_CHECK_MSG(failures, report.operand_records == 7,
                      std::to_string(report.operand_records));
  NVARCHSIM_CHECK_MSG(failures, report.discarded_operand_records == 7,
                      std::to_string(report.discarded_operand_records));
  NVARCHSIM_CHECK(failures, report.operand_events == 0);
  NVARCHSIM_CHECK(failures, operands.empty());
  check_nothing_declared(failures, reader->statics(), "the empty release set");
}

// The poll set outgrew its bound. The set is released rather than kept, so the
// release candidate that did write one of the addresses already in it is not a
// release site: spec-02 section 7 requires that a partial release set is never
// written, and this is the case that would write one.
void check_address_overflow(Failures& failures, const ConfigTree& config,
                            const std::string& scratch) {
  EncodeOptions options = options_for(std::string());
  options.spinloop.max_polled_addresses = 1;

  EncodeReport report;
  std::unique_ptr<nvarchsim::trace::TraceReader> reader;
  std::vector<nvarchsim::trace::V1Event> operands;
  if (!encode_and_open(failures, config, scratch, "overflow",
                       warp_stream(kFlag, kFlag + 8, kFlag), options, &report, &operands,
                       &reader)) {
    return;
  }

  NVARCHSIM_CHECK(failures, report.declared_regions == 0);
  NVARCHSIM_CHECK_MSG(failures, report.declined_address_overflow == 1,
                      std::to_string(report.declined_address_overflow));
  // Not added to the other cause. The set overflowed; whether its release set
  // would have been empty was never decided and is not asserted here.
  NVARCHSIM_CHECK_MSG(failures, report.declined_empty_release_set == 0,
                      std::to_string(report.declined_empty_release_set));
  NVARCHSIM_CHECK(failures, report.region_events == 0);
  NVARCHSIM_CHECK_MSG(failures, report.discarded_operand_records == 7,
                      std::to_string(report.discarded_operand_records));
  NVARCHSIM_CHECK(failures, operands.empty());
  check_nothing_declared(failures, reader->statics(), "the overflowed poll set");
}

ConfigTree load_one(const std::string& path, Status* status) {
  std::vector<std::string> paths;
  paths.push_back(path);
  ConfigTree tree;
  *status = nvarchsim::support::load_config(paths, &tree);
  return tree;
}

// The whole event stream a reader delivers, in the order it delivered it, with
// each event's operand payload copied out of the batch's side array.
bool drain(nvarchsim::trace::TraceReader* reader, std::vector<nvarchsim::trace::V1Event>* out,
           std::string* failure) {
  nvarchsim::trace::TraceEvent events[8];
  nvarchsim::trace::LaneAddress addrs[64];
  nvarchsim::trace::LaneOperand operands[64];
  for (;;) {
    nvarchsim::trace::EventBatch batch;
    batch.events = events;
    batch.event_capacity = 8;
    batch.event_count = 0;
    batch.addrs = addrs;
    batch.addr_capacity = 64;
    batch.addr_count = 0;
    batch.operands = operands;
    batch.operand_capacity = 64;
    batch.operand_count = 0;

    const Status status = reader->next(&batch);
    if (!status.is_ok()) {
      *failure = describe(status);
      return false;
    }
    if (batch.event_count == 0) {
      return true;
    }
    for (std::size_t i = 0; i < batch.event_count; ++i) {
      nvarchsim::trace::V1Event held;
      held.event = events[i];
      if (events[i].kind == nvarchsim::trace::EventKind::SpinloopOperand) {
        for (std::size_t o = 0; o < events[i].spinloop_operand.operand_count; ++o) {
          held.operands.push_back(operands[events[i].spinloop_operand.operand_first + o]);
        }
      }
      out->push_back(held);
    }
  }
}

bool same_operands(const std::vector<nvarchsim::trace::LaneOperand>& left,
                   const std::vector<nvarchsim::trace::LaneOperand>& right) {
  if (left.size() != right.size()) {
    return false;
  }
  for (std::size_t i = 0; i < left.size(); ++i) {
    if (left[i].lane != right[i].lane || left[i].slot != right[i].slot ||
        left[i].value != right[i].value) {
      return false;
    }
  }
  return true;
}

// The tracer's v2 binding: the same fixture encoded at container version 2 and
// read back through the v2 reader.
//
// One property is checked and it is the one nothing else in the tree checks.
// The operand event exists only in a v2 container -- DR-0016 makes it invalid
// in a v1 one -- so where in the stream the encode stage places it is a
// decision of this stage and of no other, and it is not a decision a container
// can be invalid for: an operand event that drifted away from the instruction
// it belongs to would frame, seal and read back exactly as well. What it would
// break is step 6 of the spec-01 s.7.5 conformance procedure, which compares
// each warp's own subsequence in order. The stage selection reaches the encode
// stage the way it reaches the tool, through load_v2_write_options over a file
// in config/, so a key that stopped arriving is visible here too.
//
// The conformance procedure itself is not repeated here. tests/trace/v2 already
// runs it over every stage selection against containers from the same writer,
// and what this adds is the one input that writer never sees there: an event
// stream this encode stage produced.
void check_v2_binding(Failures& failures, const ConfigTree& reader_config,
                      const std::string& writer_config_path, const std::string& scratch) {
  Status loaded;
  const ConfigTree writer_config = load_one(writer_config_path, &loaded);
  NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), describe(loaded));
  if (!loaded.is_ok()) {
    return;
  }
  EncodeOptions options = options_for(std::string());
  options.outputs[0].container_version = 2;
  const Status selected = nvarchsim::trace::load_v2_write_options(
      writer_config, &options.outputs[0].stages, &options.outputs[0].warps_per_block);
  NVARCHSIM_CHECK_MSG(failures, selected.is_ok(), describe(selected));
  if (!selected.is_ok()) {
    return;
  }

  EncodeReport report;
  std::vector<nvarchsim::trace::V1Event> handback;
  std::unique_ptr<nvarchsim::trace::TraceReader> reader;
  if (!encode_and_open(failures, reader_config, scratch, "v2",
                       warp_stream(kFlag, kFlag, kFlag), options, &report, &handback, &reader)) {
    return;
  }

  // The same counts check_declared_region reads off the v1 encode. The encoding
  // decides where an event is written and not which events the run produced, so
  // a selection that changed one of these changed something it does not own.
  NVARCHSIM_CHECK_MSG(failures, report.declared_regions == 1,
                      std::to_string(report.declared_regions));
  NVARCHSIM_CHECK_MSG(failures, report.operand_events == 3,
                      std::to_string(report.operand_events));
  NVARCHSIM_CHECK_MSG(failures, report.instruction_events == 15,
                      std::to_string(report.instruction_events));
  NVARCHSIM_CHECK_MSG(failures, handback.size() == 3, std::to_string(handback.size()));

  std::vector<nvarchsim::trace::V1Event> stream;
  std::string failure;
  if (!drain(reader.get(), &stream, &failure)) {
    NVARCHSIM_CHECK_MSG(failures, false, "v2: " + failure);
    return;
  }

  // Each operand event directly after the instruction event it belongs to, in
  // the same warp and naming the same row, carrying the elements the encode
  // stage handed back. The three arrive in the order they were produced.
  std::size_t seen = 0;
  for (std::size_t i = 0; i < stream.size(); ++i) {
    if (stream[i].event.kind != nvarchsim::trace::EventKind::SpinloopOperand) {
      continue;
    }
    const nvarchsim::trace::TraceEvent::SpinloopOperand& operand = stream[i].event.spinloop_operand;
    if (i == 0 || stream[i - 1].event.kind != nvarchsim::trace::EventKind::Instruction) {
      NVARCHSIM_CHECK_MSG(failures, false,
                          "the operand event at position " + std::to_string(i) +
                              " does not follow an instruction event");
      return;
    }
    const nvarchsim::trace::TraceEvent::Instruction& before = stream[i - 1].event.instruction;
    NVARCHSIM_CHECK_MSG(failures, before.static_id == operand.static_id && before.warp == operand.warp,
                        "the operand event at position " + std::to_string(i) + " names row " +
                            std::to_string(operand.static_id) + " of warp " +
                            std::to_string(operand.warp) + " and follows row " +
                            std::to_string(before.static_id) + " of warp " +
                            std::to_string(before.warp));
    if (seen < handback.size()) {
      NVARCHSIM_CHECK(failures, operand.static_id ==
                                    handback[seen].event.spinloop_operand.static_id);
      NVARCHSIM_CHECK_MSG(failures, same_operands(stream[i].operands, handback[seen].operands),
                          "operand event " + std::to_string(seen) +
                              " read back different elements than were handed back");
    }
    ++seen;
  }
  NVARCHSIM_CHECK_MSG(failures, seen == 3, std::to_string(seen));
}

// Two encodings of one run, which is what the conformance procedure of spec-01
// s.7.5 compares. The encode stage builds the event stream once and writes every
// output from it, so the containers it produces for a run asking for two must be
// the containers it produces for two runs asking for one each -- byte for byte,
// or the second output is not the first one's encoding.
//
// Committed because nothing else in a build can decide it. What rests on it is
// the whole conformance corpus of plan-l1-v2-stages AC-5, and that campaign runs
// only on a GPU host, over containers no build tree holds. The property is not
// self-evident from the code either: the stream is copied for every output but
// the last, which consumes it, and the v1 output is the stream with its
// SpinloopOperand events removed for DR-0016. Both of those are order-sensitive,
// so the pair is written in both orders and the fixture is the one with operand
// events -- a removal performed on the shared stream instead of on one output's
// copy would leave the v2 container of [v1, v2] short of exactly those three
// events and everything else in this file would still pass.
void check_single_run_dual_encoding(Failures& failures, const std::string& writer_config_path,
                                    const std::string& scratch) {
  Status loaded;
  const ConfigTree writer_config = load_one(writer_config_path, &loaded);
  NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), describe(loaded));
  if (!loaded.is_ok()) {
    return;
  }

  CaptureProgram program = fixture_program();
  SpinloopStaticReport static_report;
  nvarchsim::tracer::analyze_spinloops(&program, &static_report);

  const std::string spool = scratch + "/dual.spool";
  const Status spooled = write_spool(spool, warp_stream(kFlag, kFlag, kFlag));
  NVARCHSIM_CHECK_MSG(failures, spooled.is_ok(), describe(spooled));
  if (!spooled.is_ok()) {
    return;
  }

  nvarchsim::tracer::EncodeOutput v1;
  nvarchsim::tracer::EncodeOutput v2;
  v2.container_version = 2;
  const Status selected =
      nvarchsim::trace::load_v2_write_options(writer_config, &v2.stages, &v2.warps_per_block);
  NVARCHSIM_CHECK_MSG(failures, selected.is_ok(), describe(selected));
  if (!selected.is_ok()) {
    return;
  }

  // The four runs: each encoding alone, then both together in each order.
  const nvarchsim::tracer::EncodeOutput requests[4][2] = {{v1, v1}, {v2, v2}, {v1, v2}, {v2, v1}};
  const std::size_t counts[4] = {1, 1, 2, 2};
  std::vector<std::vector<std::uint8_t> > produced[4];
  for (std::size_t run = 0; run < 4; ++run) {
    EncodeOptions options = options_for(spool);
    options.outputs.clear();
    for (std::size_t o = 0; o < counts[run]; ++o) {
      options.outputs.push_back(requests[run][o]);
    }
    const Status encoded =
        nvarchsim::tracer::encode_containers(program, options, &produced[run], nullptr, nullptr);
    NVARCHSIM_CHECK_MSG(failures, encoded.is_ok(), describe(encoded));
    if (!encoded.is_ok()) {
      return;
    }
    NVARCHSIM_CHECK_MSG(failures, produced[run].size() == counts[run],
                        "run " + std::to_string(run) + " asked for " +
                            std::to_string(counts[run]) + " containers and received " +
                            std::to_string(produced[run].size()));
    if (produced[run].size() != counts[run]) {
      return;
    }
  }

  const std::vector<std::uint8_t>& alone_v1 = produced[0][0];
  const std::vector<std::uint8_t>& alone_v2 = produced[1][0];
  // A v1 container of this run is shorter than its v2 sibling and not equal to
  // it, which is DR-0016 and not an artefact of writing them together. Asserted
  // so that a comparison of two things that had become the same encoding cannot
  // pass the four below.
  NVARCHSIM_CHECK_MSG(failures, alone_v1 != alone_v2,
                      "the v1 and v2 encodings of one run produced the same bytes");

  const char* where[4] = {"[v1, v2] output 1", "[v1, v2] output 2", "[v2, v1] output 1",
                          "[v2, v1] output 2"};
  const std::vector<std::uint8_t>* together[4] = {&produced[2][0], &produced[2][1],
                                                 &produced[3][0], &produced[3][1]};
  const std::vector<std::uint8_t>* expected[4] = {&alone_v1, &alone_v2, &alone_v2, &alone_v1};
  for (std::size_t i = 0; i < 4; ++i) {
    NVARCHSIM_CHECK_MSG(failures, *together[i] == *expected[i],
                        std::string(where[i]) + " holds " +
                            std::to_string(together[i]->size()) +
                            " bytes and the same encoding written alone holds " +
                            std::to_string(expected[i]->size()));
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) {
    std::fprintf(stderr,
                 "usage: %s <config/trace_reader.txt> <config/trace_v2_stage5.txt> "
                 "<scratch-directory>\n",
                 argv[0]);
    return 2;
  }
  const std::string shipped_config = argv[1];
  const std::string writer_config = argv[2];
  const std::string scratch = argv[3];

  Failures failures;
  check_static_clause(failures);
  check_unmatched_loops(failures);

  Status loaded;
  const ConfigTree config = load_one(shipped_config, &loaded);
  NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), describe(loaded));
  if (loaded.is_ok()) {
    check_declared_region(failures, config, scratch);
    check_empty_release_set(failures, config, scratch);
    check_address_overflow(failures, config, scratch);
    check_v2_binding(failures, config, writer_config, scratch);
  }
  check_single_run_dual_encoding(failures, writer_config, scratch);
  return failures.report("tracer-spinloop");
}
