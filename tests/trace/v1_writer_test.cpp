// Subject: the v1 writer emits the byte geometry of spec-01 section 4.
//
// The first check compares the writer's output against a container written out
// here as literal bytes. The literal is the point: it is not produced by any
// helper the writer also calls, so an offset the writer and a shared layout
// helper agreed on wrongly still fails here. Every offset in it was read off
// spec-01 s.4.2 through s.4.5 and is annotated with the field it holds.
//
// The second check reads the static section of the larger sample container back
// at its stated offsets, because the tiny container has no spinloop region and
// the 20-byte region row would otherwise be unasserted.
//
// The third check is AC-2 at the container level: two observation orders of the
// same program produce the same bytes, not merely the same tables.

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "check.h"
#include "sample_program.h"
#include "support/status.h"
#include "trace/static_tables.h"
#include "trace/v1_layout.h"
#include "trace/v1_writer.h"

using nvarchsim::support::Status;
using nvarchsim::test::Failures;
using nvarchsim::trace::StaticTables;
using nvarchsim::trace::StaticTableStorage;
using nvarchsim::trace::V1Event;
using nvarchsim::trace::V1WriteRequest;

namespace v1 = nvarchsim::trace::v1;

namespace {

std::string status_text(const Status& status) {
  if (status.is_ok()) {
    return "ok";
  }
  return std::string(status.identifier()) + ": " + status.detail();
}

std::string byte_text(std::uint8_t value) {
  const char* digits = "0123456789ABCDEF";
  std::string text = "0x";
  text += digits[(value >> 4) & 0x0Fu];
  text += digits[value & 0x0Fu];
  return text;
}

// One container of one function, one allocation, one instruction and no
// spinloop region, so that the whole file is short enough to state literally.
// The instruction is a global load: it is the row shape that exercises the most
// of s.4.3 at once, carrying a memory space, an access kind, a width, two
// operand slots of different widths, and a control region whose six fields are
// six different values.
const std::uint8_t kTiny[] = {
    // Header, spec-01 s.4.2.
    0x4E, 0x56, 0x54, 0x52, 0x43, 0x00, 0x00, 0x00,  // 0   magic "NVTRC\0\0\0"
    0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,  // 8   schema 1, target sm_89
    0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01,  // 16  producer_id 0x0102030405060708
    0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 24  producer_version 2
    0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 32  static_offset 128
    0xD9, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 40  static_length 217
    0x59, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 48  dynamic_offset 345
    0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 56  dynamic_length 128
    0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,  // 64  function_count 1, allocation_count 1
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 72  instruction_count 1, region_count 0
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 80  name_blob_length 1, reserved
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 88  reserved
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 96  reserved
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 104 reserved
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 112 reserved
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 120 reserved through 127

    // Function table, one 32-byte row. spec-01 s.4.3.
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 128 function_id 0, name_offset 0
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 136 name_length 1, instruction_first 0
    0x01, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00,  // 144 instruction_count 1, register_count 8
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 152 shared_bytes 0, reserved

    // Allocation table, one 32-byte row.
    0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,  // 160 allocation_id 0, space Global
    0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 168 logical_base 0x100
    0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 176 length 68
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 184 reserved

    // Instruction table, one 152-byte row.
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 192 function_id 0, pc_offset 0
    0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17,  // 200 raw_word bits 63-0
    0x18, 0x19, 0x1A, 0x1B, 0x1C, 0x22, 0x0E, 0x00,  // 208 raw_word bits 127-64; region 0x711
    0x78, 0x56, 0x34, 0x12, 0x01, 0x01, 0x01, 0x02,  // 216 base_opcode, class, space, access, width
    0x08, 0x00, 0x01, 0x01, 0x00, 0x07, 0x00, 0x01,  // 224 pred reg 8, flags 0, dst 1, src 1,
                                                     //     async 0, depbar 7/0, subcore rule 1
    0x00, 0x00, 0x01, 0x00, 0x07, 0x01, 0xFF, 0xFF,  // 232 reuse 0, wait 0, stall 1, write 0,
                                                     //     read 7, yield 1, region 0xFFFF
    0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF,  // 240 role 0, reserved, no branch target
    0x01, 0x05, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 248 dst[0] R5 x1
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 260 dst[1] unused
    0x01, 0x06, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 272 src[0] R6 x2
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 284 src[1] unused
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 296 src[2] unused
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 308 src[3] unused
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 320 src[4] unused
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 332 src[5] unused

    // Name blob, one byte. The static section ends at 345.
    0x6B,  // 344 'k'

    // Dynamic section, spec-01 s.4.4. LaunchBegin, type 1 class 5.
    0x01, 0x05,                                      // 345 type, length class
    0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,  // 347 function_id 0, launch_seq 1
    0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,  // 355 grid.x 1, grid.y 1
    0x01, 0x00, 0x00, 0x00, 0x20, 0x00, 0x00, 0x00,  // 363 grid.z 1, block.x 32
    0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,  // 371 block.y 1, block.z 1
    0x00, 0x00, 0x00, 0x00, 0x07, 0x00, 0x00, 0x00,  // 379 shared_bytes 0, stream 7 low half
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 387 stream high half, reserved

    // ContextSelect, type 3 class 4. Its fields are 20 bytes and the class
    // payload is 28, so the eight trailing bytes are the reserved padding
    // spec-01 s.4.4 states; the record cannot be narrowed to class 3 because
    // its four fields are exactly WarpKey of s.3.7.
    0x03, 0x04,                                      // 395 type, length class
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 397 launch_seq 1, cta.x 0
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 405 cta.y 0, cta.z 0
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 413 warp_in_cta 0, reserved
    0x00, 0x00, 0x00, 0x00,                          // 421 reserved through 424

    // Instruction, type 4 class 6: 28 fixed bytes and one 12-byte address.
    0x04, 0x06,                                      // 425 type, length class
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 427 static_id 0, warp_ordinal 0
    0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00,  // 435 active_mask 0xFFFFFFFF
    0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 443 predicate_mask 0x0000FFFF
    0x01, 0x00, 0x00, 0x00,                          // 451 addr_count 1, reserved
    0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00,  // 455 lane 0, allocation 0, offset 0x40
    0x00, 0x00, 0x00, 0x00,                          // 463 rest of offset

    // LaunchEnd, type 2 class 1.
    0x02, 0x01,                                      // 467 type, length class
    0x01, 0x00, 0x00, 0x00,                          // 469 launch_seq 1

    // Footer, spec-01 s.4.5. It begins at 473.
    0x4E, 0x56, 0x54, 0x52, 0x43, 0x45, 0x4E, 0x44,  // 473 magic "NVTRCEND"
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 481 completion_state 1, reserved
    0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 489 record_count 4
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 497 instruction_record_count 1

    // Reserved footer tail, offsets 32..127.
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 505
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 537
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,  // 569
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
};

const std::uint8_t kTinyRawWord[16] = {0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17,
                                       0x18, 0x19, 0x1A, 0x1B, 0x1C, 0x22, 0x0E, 0x00};

// The same program the literal above describes, in schema form.
Status build_tiny_request(StaticTableStorage* statics, V1WriteRequest* request) {
  nvarchsim::trace::StaticTableBuilder builder;

  nvarchsim::trace::FunctionInput function;
  function.name = "k";
  function.register_count = 8;
  function.shared_bytes = 0;
  const nvarchsim::trace::FunctionHandle handle = builder.add_function(function);

  nvarchsim::trace::AllocationInput allocation;
  allocation.space = nvarchsim::trace::MemorySpace::Global;
  allocation.logical_base = 0x100;
  allocation.length = 68;
  builder.add_allocation(allocation);

  nvarchsim::trace::InstructionInput instruction;
  instruction.function = handle;
  instruction.region = nvarchsim::trace::kNoRegionHandle;
  instruction.row = nvarchsim::trace::StaticInstruction();
  instruction.row.pc_offset = 0;
  instruction.row.base_opcode = 0x12345678u;
  instruction.row.klass = nvarchsim::trace::InstructionClass::Memory;
  instruction.row.stall_count = 1;
  instruction.row.yield_encoded = 1;
  instruction.row.write_barrier = 0;
  instruction.row.read_barrier = 7;
  instruction.row.wait_mask = 0;
  instruction.row.reuse_mask = 0;
  instruction.row.depbar_barrier = 7;
  instruction.row.depbar_threshold = 0;
  instruction.row.space = nvarchsim::trace::MemorySpace::Global;
  instruction.row.access = nvarchsim::trace::AccessKind::Load;
  instruction.row.access_width_log2 = 2;
  instruction.row.async_group_op = 0;
  instruction.row.predicate_register = 8;
  instruction.row.predicate_negate = 0;
  instruction.row.predicate_uniform = 0;
  instruction.row.dst_count = 1;
  instruction.row.src_count = 1;
  instruction.row.dst[0] = nvarchsim::trace::Operand{nvarchsim::trace::OperandKind::Reg, 5, 1, 0};
  instruction.row.src[0] = nvarchsim::trace::Operand{nvarchsim::trace::OperandKind::Reg, 6, 2, 0};
  instruction.row.branch_target_pc = nvarchsim::trace::kNoBranchTarget;
  instruction.row.spinloop_region = nvarchsim::trace::kNoSpinloopRegion;
  instruction.row.spinloop_role = 0;
  instruction.row.subcore_rule = 1;
  for (std::size_t i = 0; i < sizeof(kTinyRawWord); ++i) {
    instruction.raw.byte[i] = kTinyRawWord[i];
  }
  builder.add_instruction(instruction);

  const Status built =
      builder.build(statics, nvarchsim::trace::kTargetSm89);
  if (!built.is_ok()) {
    return built;
  }

  request->statics = statics;
  request->producer_id = 0x0102030405060708ull;
  request->producer_version = 2;
  request->warp_keys.clear();
  nvarchsim::trace::WarpKey key;
  key.launch_seq = 1;
  key.cta[0] = 0;
  key.cta[1] = 0;
  key.cta[2] = 0;
  key.warp_in_cta = 0;
  request->warp_keys.push_back(key);

  request->events.clear();
  V1Event launch;
  launch.event.kind = nvarchsim::trace::EventKind::LaunchBegin;
  launch.event.launch_begin.function_id = 0;
  launch.event.launch_begin.launch_seq = 1;
  launch.event.launch_begin.grid[0] = 1;
  launch.event.launch_begin.grid[1] = 1;
  launch.event.launch_begin.grid[2] = 1;
  launch.event.launch_begin.block[0] = 32;
  launch.event.launch_begin.block[1] = 1;
  launch.event.launch_begin.block[2] = 1;
  launch.event.launch_begin.shared_bytes = 0;
  launch.event.launch_begin.stream = 7;
  request->events.push_back(launch);

  V1Event issued;
  issued.event.kind = nvarchsim::trace::EventKind::Instruction;
  issued.event.instruction.warp = 0;
  issued.event.instruction.static_id = 0;
  issued.event.instruction.warp_ordinal = 0;
  issued.event.instruction.active_mask = 0xFFFFFFFFu;
  issued.event.instruction.predicate_mask = 0x0000FFFFu;
  issued.event.instruction.addr_first = 0;
  issued.event.instruction.addr_count = 1;
  nvarchsim::trace::LaneAddress address;
  address.lane = 0;
  address.allocation_id = 0;
  address.offset = 0x40;
  issued.addrs.push_back(address);
  request->events.push_back(issued);

  V1Event ended;
  ended.event.kind = nvarchsim::trace::EventKind::LaunchEnd;
  ended.event.launch_end.launch_seq = 1;
  request->events.push_back(ended);
  return Status::ok();
}

void compare_against_literal(Failures& failures, const std::vector<std::uint8_t>& produced) {
  NVARCHSIM_CHECK_MSG(failures, produced.size() == sizeof(kTiny),
                      "produced " + std::to_string(produced.size()) + " bytes, the literal is " +
                          std::to_string(sizeof(kTiny)));
  const std::size_t shared = produced.size() < sizeof(kTiny) ? produced.size() : sizeof(kTiny);
  int reported = 0;
  for (std::size_t i = 0; i < shared; ++i) {
    if (produced[i] == kTiny[i]) {
      continue;
    }
    // Eight is enough to name the field that moved; a whole-container dump on a
    // one-byte disagreement buries it.
    if (reported == 8) {
      break;
    }
    ++reported;
    NVARCHSIM_CHECK_MSG(failures, produced[i] == kTiny[i],
                        "offset " + std::to_string(i) + ": wrote " + byte_text(produced[i]) +
                            ", the literal states " + byte_text(kTiny[i]));
  }
}

// The tiny container, byte for byte against the literal.
void check_wire_vector(Failures& failures) {
  StaticTableStorage statics;
  V1WriteRequest request;
  const Status built = build_tiny_request(&statics, &request);
  NVARCHSIM_CHECK_MSG(failures, built.is_ok(), status_text(built));
  if (!built.is_ok()) {
    return;
  }
  std::vector<std::uint8_t> produced;
  const Status wrote = nvarchsim::trace::write_v1_container(request, &produced);
  NVARCHSIM_CHECK_MSG(failures, wrote.is_ok(), status_text(wrote));
  if (!wrote.is_ok()) {
    return;
  }
  compare_against_literal(failures, produced);
}

// Every static row of the sample container read back at the offset s.4.3 states
// for it, which is what asserts the row sizes: a row that were 24 bytes rather
// than 32 would put every later row's fields somewhere else.
void check_row_geometry(Failures& failures) {
  StaticTableStorage statics;
  V1WriteRequest request;
  const Status built = nvarchsim::test::build_sample_request(0, &statics, &request);
  NVARCHSIM_CHECK_MSG(failures, built.is_ok(), status_text(built));
  if (!built.is_ok()) {
    return;
  }
  std::vector<std::uint8_t> produced;
  const Status wrote = nvarchsim::trace::write_v1_container(request, &produced);
  NVARCHSIM_CHECK_MSG(failures, wrote.is_ok(), status_text(wrote));
  if (!wrote.is_ok()) {
    return;
  }

  const StaticTables& tables = statics.tables();
  const std::uint8_t* base = produced.data();
  const std::uint64_t static_offset = v1::load_u64(base + v1::kHeaderStaticOffset);
  const std::uint64_t static_length = v1::load_u64(base + v1::kHeaderStaticLength);
  const std::uint64_t dynamic_offset = v1::load_u64(base + v1::kHeaderDynamicOffset);
  const std::uint64_t dynamic_length = v1::load_u64(base + v1::kHeaderDynamicLength);

  const std::uint64_t expected_static =
      static_cast<std::uint64_t>(tables.function_count) * v1::kFunctionRowSize +
      static_cast<std::uint64_t>(tables.allocation_count) * v1::kAllocationRowSize +
      static_cast<std::uint64_t>(tables.instruction_count) * v1::kInstructionRowSize +
      static_cast<std::uint64_t>(tables.spinloop_region_count) * v1::kSpinloopRegionRowSize +
      statics.name_blob().size();
  NVARCHSIM_CHECK(failures, static_offset == v1::kHeaderSize);
  NVARCHSIM_CHECK_MSG(failures, static_length == expected_static,
                      "static section is " + std::to_string(static_length) + " bytes, the row " +
                          "sizes of s.4.3 sum to " + std::to_string(expected_static));
  NVARCHSIM_CHECK(failures, dynamic_offset == static_offset + static_length);
  NVARCHSIM_CHECK(failures,
                  produced.size() == dynamic_offset + dynamic_length + v1::kFooterSize);
  NVARCHSIM_CHECK(failures, tables.spinloop_region_count != 0);

  std::size_t at = static_cast<std::size_t>(static_offset);
  for (std::size_t i = 0; i < tables.function_count; ++i) {
    const std::uint8_t* row = base + at + i * v1::kFunctionRowSize;
    const nvarchsim::trace::FunctionRow& expected = tables.functions[i];
    NVARCHSIM_CHECK(failures, v1::load_u32(row + v1::kFunctionId) == expected.function_id);
    NVARCHSIM_CHECK(failures, v1::load_u32(row + v1::kFunctionNameOffset) == statics.name_offset(i));
    NVARCHSIM_CHECK(failures, v1::load_u32(row + v1::kFunctionNameLength) == statics.name_length(i));
    NVARCHSIM_CHECK(failures,
                    v1::load_u32(row + v1::kFunctionInstructionFirst) == expected.instruction_first);
    NVARCHSIM_CHECK(failures,
                    v1::load_u32(row + v1::kFunctionInstructionCount) == expected.instruction_count);
    NVARCHSIM_CHECK(failures,
                    v1::load_u32(row + v1::kFunctionRegisterCount) == expected.register_count);
    NVARCHSIM_CHECK(failures, v1::load_u32(row + v1::kFunctionSharedBytes) == expected.shared_bytes);
  }

  at += tables.function_count * v1::kFunctionRowSize;
  for (std::size_t i = 0; i < tables.allocation_count; ++i) {
    const std::uint8_t* row = base + at + i * v1::kAllocationRowSize;
    const nvarchsim::trace::AllocationRow& expected = tables.allocations[i];
    NVARCHSIM_CHECK(failures, v1::load_u32(row + v1::kAllocationId) == expected.allocation_id);
    NVARCHSIM_CHECK(failures, v1::load_u32(row + v1::kAllocationSpace) ==
                                  static_cast<std::uint32_t>(expected.space));
    NVARCHSIM_CHECK(failures, v1::load_u64(row + v1::kAllocationLogicalBase) ==
                                  expected.logical_base);
    NVARCHSIM_CHECK(failures, v1::load_u64(row + v1::kAllocationLength) == expected.length);
  }

  at += tables.allocation_count * v1::kAllocationRowSize;
  for (std::size_t i = 0; i < tables.instruction_count; ++i) {
    const std::uint8_t* row = base + at + i * v1::kInstructionRowSize;
    const nvarchsim::trace::StaticInstruction& expected = tables.instructions[i];
    NVARCHSIM_CHECK(failures, v1::load_u32(row + v1::kInstructionFunctionId) == expected.function_id);
    NVARCHSIM_CHECK(failures, v1::load_u32(row + v1::kInstructionPcOffset) == expected.pc_offset);
    NVARCHSIM_CHECK(failures, v1::load_u32(row + v1::kInstructionBaseOpcode) == expected.base_opcode);
    NVARCHSIM_CHECK(failures, row[v1::kInstructionStallCount] == expected.stall_count);
    NVARCHSIM_CHECK(failures, row[v1::kInstructionYieldEncoded] == expected.yield_encoded);
    NVARCHSIM_CHECK(failures, v1::load_u16(row + v1::kInstructionSpinloopRegion) ==
                                  expected.spinloop_region);
    NVARCHSIM_CHECK(failures, row[v1::kInstructionSpinloopRole] == expected.spinloop_role);
    NVARCHSIM_CHECK(failures, std::memcmp(row + v1::kInstructionRawWord, statics.raw_words()[i].byte,
                                          v1::kInstructionRawWordBytes) == 0);
    // The eight operand slots at twelve bytes each. Reading the last one is what
    // fixes the slot size: a slot of any other width puts src[5] elsewhere and
    // runs the row past its 152 bytes.
    for (std::size_t s = 0; s < v1::kOperandSlotCount; ++s) {
      const std::uint8_t* slot = row + v1::kInstructionOperands + s * v1::kOperandSlotSize;
      const nvarchsim::trace::Operand& operand =
          s < 2 ? expected.dst[s] : expected.src[s - 2];
      NVARCHSIM_CHECK(failures, slot[v1::kOperandKind] == static_cast<std::uint8_t>(operand.kind));
      NVARCHSIM_CHECK(failures, slot[v1::kOperandIndex] == operand.index);
      NVARCHSIM_CHECK(failures, slot[v1::kOperandWidthRegs] == operand.width_regs);
      NVARCHSIM_CHECK(failures, v1::load_u64(slot + v1::kOperandValue) ==
                                    static_cast<std::uint64_t>(operand.value));
    }
  }

  at += tables.instruction_count * v1::kInstructionRowSize;
  for (std::size_t i = 0; i < tables.spinloop_region_count; ++i) {
    const std::uint8_t* row = base + at + i * v1::kSpinloopRegionRowSize;
    const nvarchsim::trace::SpinloopRegion& expected = tables.spinloop_regions[i];
    NVARCHSIM_CHECK(failures, v1::load_u32(row + v1::kRegionFunctionId) == expected.function_id);
    NVARCHSIM_CHECK(failures, v1::load_u32(row + v1::kRegionEntryPc) == expected.entry_pc);
    NVARCHSIM_CHECK(failures, v1::load_u32(row + v1::kRegionExitTestPc) == expected.exit_test_pc);
    NVARCHSIM_CHECK(failures, v1::load_u32(row + v1::kRegionBackEdgePc) == expected.back_edge_pc);
    NVARCHSIM_CHECK(failures, row[v1::kRegionOperandCount] == expected.operand_count);
  }

  at += tables.spinloop_region_count * v1::kSpinloopRegionRowSize;
  NVARCHSIM_CHECK(failures, std::string(reinterpret_cast<const char*>(base + at),
                                        statics.name_blob().size()) == statics.name_blob());
  NVARCHSIM_CHECK(failures, at + statics.name_blob().size() == static_offset + static_length);

  // Footer identity and unused tail. Current writers emit the unused bytes as
  // zero even though readers also accept containers produced before their use
  // was retired.
  const std::size_t footer_at = produced.size() - v1::kFooterSize;
  const std::uint8_t* footer = base + footer_at;
  NVARCHSIM_CHECK(failures, std::memcmp(footer + v1::kFooterMagicOffset, v1::kFooterMagic,
                                        sizeof(v1::kFooterMagic)) == 0);
  for (std::size_t i = 0; i < v1::kFooterUnusedBytes; ++i) {
    NVARCHSIM_CHECK(failures, footer[v1::kFooterUnused + i] == 0);
  }
}

// AC-2 at the container level. Two orders of observation, one file.
void check_order_independence(Failures& failures) {
  const unsigned seeds[2] = {0, 4099};
  std::vector<std::uint8_t> produced[2];
  StaticTableStorage statics[2];
  for (std::size_t i = 0; i < 2; ++i) {
    V1WriteRequest request;
    const Status built = nvarchsim::test::build_sample_request(seeds[i], &statics[i], &request);
    NVARCHSIM_CHECK_MSG(failures, built.is_ok(), status_text(built));
    if (!built.is_ok()) {
      return;
    }
    const Status wrote = nvarchsim::trace::write_v1_container(request, &produced[i]);
    NVARCHSIM_CHECK_MSG(failures, wrote.is_ok(), status_text(wrote));
    if (!wrote.is_ok()) {
      return;
    }
  }
  NVARCHSIM_CHECK_MSG(failures, produced[0].size() == produced[1].size(),
                      "seed 0 wrote " + std::to_string(produced[0].size()) + " bytes, seed 4099 " +
                          std::to_string(produced[1].size()));
  if (produced[0].size() != produced[1].size()) {
    return;
  }
  for (std::size_t i = 0; i < produced[0].size(); ++i) {
    if (produced[0][i] == produced[1][i]) {
      continue;
    }
    NVARCHSIM_CHECK_MSG(failures, produced[0][i] == produced[1][i],
                        "offset " + std::to_string(i) + " differs between two observation orders");
    return;
  }
}

}  // namespace

int main() {
  Failures failures;
  check_wire_vector(failures);
  check_row_geometry(failures);
  check_order_independence(failures);
  return failures.report("trace-v1-writer");
}
