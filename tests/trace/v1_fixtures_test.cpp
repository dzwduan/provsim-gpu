// The twelve diagnostics of spec-01 section 5, one fixture per check.
//
// Every fixture is a valid container with one respect changed, and the change
// is made in the bytes and not by asking the writer for invalid input. The
// writer validates what it is given, so it cannot produce most of these at all,
// and for the ones it could it would be supplying a second opinion about
// validity for the reader's fixtures to test instead of the reader.
//
// The three identifiers that carry more than one check -- 4, 7 and 11 -- get a
// fixture per check rather than per identifier, which is what spec-01 section 5
// says its second table is for. The last check in this file reads the closed
// set out of the diagnostic registry and requires that the fixtures below
// reached all twelve, so an identifier added without a fixture fails here.

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "check.h"
#include "sample_program.h"
#include "support/config_tree.h"
#include "support/diagnostic.h"
#include "support/status.h"
#include "trace/static_tables.h"
#include "trace/v1_layout.h"
#include "trace/v1_reader.h"
#include "trace/v1_writer.h"

namespace {

namespace ids = nvarchsim::support::diagnostic_id;
namespace v1 = nvarchsim::trace::v1;
using nvarchsim::support::ConfigTree;
using nvarchsim::support::Status;
using nvarchsim::test::Failures;
using nvarchsim::trace::StaticTableStorage;
using nvarchsim::trace::V1Reader;
using nvarchsim::trace::V1WriteRequest;

std::string describe(const Status& status) {
  if (status.is_ok()) {
    return "ok";
  }
  return std::string(status.identifier()) + ": " + status.detail();
}

// A container with its sections located, so a fixture can name a field rather
// than a file offset. Every offset here is derived from the header the way the
// reader derives it, which is what keeps the fixtures pointing at the right
// bytes when a row grows.
struct Container {
  std::vector<std::uint8_t> bytes;
  std::size_t functions_at;
  std::size_t allocations_at;
  std::size_t instructions_at;
  std::size_t regions_at;
  std::size_t blob_at;
  std::size_t dynamic_at;
  std::size_t dynamic_end;
  std::uint32_t function_count;
  std::uint32_t allocation_count;
  std::uint32_t instruction_count;
  std::uint32_t region_count;
  std::uint32_t blob_length;

  std::uint8_t* at(std::size_t offset) { return bytes.data() + offset; }
  std::uint8_t* function_row(std::size_t i) {
    return at(functions_at + i * v1::kFunctionRowSize);
  }
  std::uint8_t* allocation_row(std::size_t i) {
    return at(allocations_at + i * v1::kAllocationRowSize);
  }
  std::uint8_t* instruction_row(std::size_t i) {
    return at(instructions_at + i * v1::kInstructionRowSize);
  }
  std::uint8_t* region_row(std::size_t i) { return at(regions_at + i * v1::kSpinloopRegionRowSize); }
  std::uint8_t* footer() { return at(bytes.size() - v1::kFooterSize); }
};

Container locate(const std::vector<std::uint8_t>& bytes) {
  Container out;
  out.bytes = bytes;
  const std::uint8_t* base = out.bytes.data();
  out.function_count = v1::load_u32(base + v1::kHeaderFunctionCount);
  out.allocation_count = v1::load_u32(base + v1::kHeaderAllocationCount);
  out.instruction_count = v1::load_u32(base + v1::kHeaderInstructionCount);
  out.region_count = v1::load_u32(base + v1::kHeaderSpinloopRegionCount);
  out.blob_length = v1::load_u32(base + v1::kHeaderNameBlobLength);
  out.functions_at = static_cast<std::size_t>(v1::load_u64(base + v1::kHeaderStaticOffset));
  out.allocations_at = out.functions_at + out.function_count * v1::kFunctionRowSize;
  out.instructions_at = out.allocations_at + out.allocation_count * v1::kAllocationRowSize;
  out.regions_at = out.instructions_at + out.instruction_count * v1::kInstructionRowSize;
  out.blob_at = out.regions_at + out.region_count * v1::kSpinloopRegionRowSize;
  out.dynamic_at = static_cast<std::size_t>(v1::load_u64(base + v1::kHeaderDynamicOffset));
  out.dynamic_end =
      out.dynamic_at + static_cast<std::size_t>(v1::load_u64(base + v1::kHeaderDynamicLength));
  return out;
}

std::size_t payload_length_at(const Container& container, std::size_t at) {
  const std::uint8_t type = container.bytes[at + v1::kRecordType];
  const std::uint8_t length_class = container.bytes[at + v1::kRecordLengthClass];
  std::size_t length = 0;
  if (length_class == v1::kClassVariable) {
    std::size_t fixed = 0;
    std::size_t element = 0;
    v1::variable_shape_of_type(type, &fixed, &element);
    const std::size_t count_at = type == v1::kTypeInstruction ? v1::kInstructionRecordAddrCount
                                                              : v1::kSpinloopRecordOperandCount;
    length = fixed + v1::load_u16(container.bytes.data() + at + v1::kRecordPayload + count_at) *
                         element;
  } else {
    v1::fixed_payload_length(length_class, &length);
  }
  return length;
}

// The nth record of a type, as a file offset. Records are self-framed, so this
// is a walk and not a lookup, which is the same walk the reader makes.
std::size_t record_of_type(const Container& container, std::uint8_t type, std::size_t ordinal) {
  std::size_t seen = 0;
  std::size_t at = container.dynamic_at;
  while (at < container.dynamic_end) {
    const std::size_t length = v1::kRecordHeaderSize + payload_length_at(container, at);
    if (container.bytes[at + v1::kRecordType] == type) {
      if (seen == ordinal) {
        return at;
      }
      ++seen;
    }
    at += length;
  }
  return 0;
}

// The first instruction record carrying at least two addresses, for the two
// lane-ordering fixtures.
std::size_t record_with_addresses(const Container& container, std::size_t least) {
  std::size_t at = container.dynamic_at;
  while (at < container.dynamic_end) {
    const std::size_t length = v1::kRecordHeaderSize + payload_length_at(container, at);
    if (container.bytes[at + v1::kRecordType] == v1::kTypeInstruction) {
      const std::size_t count = v1::load_u16(container.bytes.data() + at + v1::kRecordPayload +
                                             v1::kInstructionRecordAddrCount);
      if (count >= least) {
        return at;
      }
    }
    at += length;
  }
  return 0;
}

// A static row satisfying a predicate. Several fixtures need a row with a
// particular shape -- an unused operand slot, no dependence barrier -- and
// picking row 0 and hoping would make the fixture depend on the sample's
// current order rather than on the field it is about.
std::size_t row_matching(const Container& container, bool (*predicate)(const std::uint8_t*)) {
  for (std::size_t i = 0; i < container.instruction_count; ++i) {
    const std::uint8_t* row =
        container.bytes.data() + container.instructions_at + i * v1::kInstructionRowSize;
    if (predicate(row)) {
      return i;
    }
  }
  return 0;
}

std::uint8_t* operand_slot(Container* container, std::size_t row, std::size_t slot) {
  return container->instruction_row(row) + v1::kInstructionOperands + slot * v1::kOperandSlotSize;
}

struct Fixture {
  const char* respect;      // the one thing that differs from a valid container
  const char* identifier;   // the diagnostic spec-01 section 5 assigns it
  const char* detail;       // a phrase the detail must contain
  std::function<void(Container*)> mutate;
};

// Runs one fixture and returns the identifier it produced, or an empty string
// when it was accepted. Reported by the caller so that one run names every
// fixture that disagreed rather than the first.
std::string run_fixture(Failures& failures, const ConfigTree& config,
                        const std::vector<std::uint8_t>& valid, const Fixture& fixture) {
  Container container = locate(valid);
  fixture.mutate(&container);
  NVARCHSIM_CHECK_MSG(failures, container.bytes != valid,
                      std::string(fixture.respect) + ": the mutation changed nothing");
  V1Reader reader(config);
  const Status opened = reader.open_bytes(container.bytes, fixture.respect);
  const bool right_identifier =
      !opened.is_ok() && std::string(opened.identifier()) == std::string(fixture.identifier);
  NVARCHSIM_CHECK_MSG(failures, right_identifier,
                      std::string(fixture.respect) + ": expected " + fixture.identifier +
                          ", got " + describe(opened));
  if (!right_identifier) {
    return std::string();
  }
  NVARCHSIM_CHECK_MSG(failures, opened.detail().find(fixture.detail) != std::string::npos,
                      std::string(fixture.respect) + ": detail does not name \"" + fixture.detail +
                          "\": " + opened.detail());
  // The reader keeps the rejection, so a caller that ignored the return value
  // still cannot mistake a refused container for an empty one.
  NVARCHSIM_CHECK(failures, !reader.status().is_ok());
  return std::string(opened.identifier());
}

std::vector<Fixture> fixtures() {
  std::vector<Fixture> all;

  // 1. BAD-MAGIC, twice: an unknown file, and the one file most likely to be
  // handed to this reader by mistake.
  all.push_back({"header magic", ids::kBadMagic, "does not begin",
                 [](Container* c) { *c->at(v1::kHeaderMagic + 3) = 'X'; }});
  all.push_back({"an accel-sim trace", ids::kBadMagic, "accel-sim", [](Container* c) {
                   const char* prefix = "-kernel name = ";
                   for (std::size_t i = 0; i < 15; ++i) {
                     *c->at(i) = static_cast<std::uint8_t>(prefix[i]);
                   }
                 }});

  // 2. UNSUPPORTED-VERSION.
  all.push_back({"schema_version", ids::kUnsupportedVersion, "schema_version is 2",
                 [](Container* c) { v1::store_u32(c->at(v1::kHeaderSchemaVersion), 2); }});

  // 3. TARGET-MISMATCH. The configuration accepts sm_89 and the file claims
  // something else, which is the direction DR-0022 makes normative.
  all.push_back({"target_id", ids::kTargetMismatch, "the configured reader accepts 1",
                 [](Container* c) { v1::store_u32(c->at(v1::kHeaderTargetId), 9); }});

  // 4. INTEGRITY, one fixture per check the identifier carries.
  all.push_back({"section geometry", ids::kIntegrity, "dynamic_offset is",
                 [](Container* c) {
                   const std::uint64_t length = v1::load_u64(c->at(v1::kHeaderStaticLength));
                   v1::store_u64(c->at(v1::kHeaderStaticLength), length - 8);
                 }});
  all.push_back({"the terminal footer", ids::kIntegrity, "no terminal footer",
                 [](Container* c) { c->footer()[v1::kFooterMagicOffset + 5] = 'X'; }});
  all.push_back({"completion_state", ids::kIntegrity, "incomplete artefact", [](Container* c) {
                   v1::store_u32(c->footer() + v1::kFooterCompletionState, 0);
                 }});
  all.push_back({"the footer's record count", ids::kIntegrity, "the footer states",
                 [](Container* c) {
                   const std::uint64_t count = v1::load_u64(c->footer() + v1::kFooterRecordCount);
                   v1::store_u64(c->footer() + v1::kFooterRecordCount, count + 1);
                 }});
  all.push_back({"the footer's instruction record count", ids::kIntegrity,
                 "instruction records and the dynamic section holds", [](Container* c) {
                   const std::uint64_t count =
                       v1::load_u64(c->footer() + v1::kFooterInstructionRecordCount);
                   v1::store_u64(c->footer() + v1::kFooterInstructionRecordCount, count - 1);
                 }});
  all.push_back({"a record framed past its section end", ids::kIntegrity, "past the end",
                 [](Container* c) {
                   // The last instruction record grows, so the framing runs off
                   // the end of the section rather than into the next record.
                   std::size_t last = 0;
                   for (std::size_t ordinal = 0;; ++ordinal) {
                     const std::size_t at = record_of_type(*c, v1::kTypeInstruction, ordinal);
                     if (at == 0) {
                       break;
                     }
                     last = at;
                   }
                   v1::store_u16(c->at(last + v1::kRecordPayload + v1::kInstructionRecordAddrCount),
                                 8);
                 }});
  all.push_back({"an instruction record naming no static row", ids::kIntegrity,
                 "which is not a row of the instruction table", [](Container* c) {
                   const std::size_t at = record_of_type(*c, v1::kTypeInstruction, 0);
                   v1::store_u32(c->at(at + v1::kRecordPayload + v1::kInstructionRecordStaticId),
                                 c->instruction_count);
                 }});
  all.push_back({"a launch naming no function", ids::kIntegrity,
                 "which is not a row of the function table", [](Container* c) {
                   const std::size_t at = record_of_type(*c, v1::kTypeLaunchBegin, 0);
                   v1::store_u32(c->at(at + v1::kRecordPayload + v1::kLaunchBeginFunctionId),
                                 c->function_count);
                 }});
  all.push_back({"an address naming no allocation", ids::kIntegrity,
                 "which is not a row of the allocation table", [](Container* c) {
                   const std::size_t at = record_with_addresses(*c, 1);
                   v1::store_u16(c->at(at + v1::kRecordPayload + v1::kInstructionRecordFixed +
                                       v1::kAddressAllocationId),
                                 static_cast<std::uint16_t>(c->allocation_count));
                 }});
  all.push_back({"a memcpy naming no allocation", ids::kIntegrity,
                 "which is not a row of the allocation table", [](Container* c) {
                   const std::size_t at = record_of_type(*c, v1::kTypeMemcpyHtoD, 0);
                   v1::store_u32(c->at(at + v1::kRecordPayload + v1::kMemcpyAllocationId),
                                 c->allocation_count);
                 }});
  all.push_back({"a function name past the blob", ids::kIntegrity, "of a name blob of",
                 [](Container* c) {
                   v1::store_u32(c->function_row(0) + v1::kFunctionNameLength, c->blob_length + 1);
                 }});
  // The two halves of the function-range property of spec-01 s.4.3, one fixture
  // each. Both stay inside the instruction table, so the bound check on the
  // range accepts them and only the cross-table check can refuse them.
  //
  // The first shifts a range forward by one row: the range then reaches past
  // the last row of its own function into the first row of the next, which is
  // the range holding a row it does not own. The second shortens a range by one
  // row: the row it drops still names this function and is now in no range at
  // all, which is the coverage half. A shift alone would not reach the second
  // check, since the shifted range is the same length and the first check
  // refuses it before the coverage loop runs.
  all.push_back({"a function range shifted past its own rows", ids::kIntegrity,
                 "which belongs to function", [](Container* c) {
                   const std::uint32_t first =
                       v1::load_u32(c->function_row(0) + v1::kFunctionInstructionFirst);
                   v1::store_u32(c->function_row(0) + v1::kFunctionInstructionFirst, first + 1);
                 }});
  all.push_back({"a function range that drops one of its rows", ids::kIntegrity,
                 "does not hold it", [](Container* c) {
                   const std::uint32_t count =
                       v1::load_u32(c->function_row(0) + v1::kFunctionInstructionCount);
                   v1::store_u32(c->function_row(0) + v1::kFunctionInstructionCount, count - 1);
                 }});
  // The intra-table half of the same section: the order of the instruction
  // table itself. Instruction rows 0 to 3 are reduce_sum, at 0x00, 0x10, 0x20
  // and 0x30, and no spinloop region names any of them, so a program counter
  // moved here reaches the order check and nothing else.
  //
  // The reader states one property here, not two: a repeated pair fails strict
  // ascent exactly as an inverted pair does. The two containers are still worth
  // separating, because they pin the check against the two ways it is likely to
  // be weakened later. The first gives row 1 the program counter of row 0, so
  // the pair repeats and find_row would have two rows answering it; a check
  // written as non-strict ascent accepts it and still refuses the second. The
  // second gives row 1 a program counter past the last of its function, so
  // every pair stays distinct and only the order is wrong; a check written as
  // build()'s duplicate test alone accepts it and still refuses the first.
  all.push_back({"two instruction rows at one program counter", ids::kIntegrity,
                 "is out of canonical order", [](Container* c) {
                   v1::store_u32(c->instruction_row(1) + v1::kInstructionPcOffset,
                                 v1::load_u32(c->instruction_row(0) + v1::kInstructionPcOffset));
                 }});
  all.push_back({"an instruction table out of canonical order", ids::kIntegrity,
                 "is out of canonical order", [](Container* c) {
                   const std::uint32_t last =
                       v1::load_u32(c->instruction_row(3) + v1::kInstructionPcOffset);
                   v1::store_u32(c->instruction_row(1) + v1::kInstructionPcOffset, last + 16);
                 }});
  all.push_back({"a row naming no spinloop region", ids::kIntegrity,
                 "which is not a row of the region table", [](Container* c) {
                   const std::size_t row = row_matching(*c, [](const std::uint8_t* candidate) {
                     return v1::load_u16(candidate + v1::kInstructionSpinloopRegion) !=
                            nvarchsim::trace::kNoSpinloopRegion;
                   });
                   v1::store_u16(c->instruction_row(row) + v1::kInstructionSpinloopRegion,
                                 static_cast<std::uint16_t>(c->region_count));
                 }});
  // spec-01 section 5 lists this under identifier 4 with the cross-table
  // references, and it is the reader's own: identity is carried by a preceding
  // record in this encoding, so an instruction that has none names no warp. The
  // fixture removes the first ContextSelect rather than retyping it, because no
  // other record type has its length class and a retyped record would be
  // rejected as a (type, class) pair before reaching this check.
  all.push_back({"an instruction record before any ContextSelect", ids::kIntegrity,
                 "no ContextSelect record precedes it", [](Container* c) {
                   const std::size_t at = record_of_type(*c, v1::kTypeContextSelect, 0);
                   const std::size_t length = v1::kRecordHeaderSize + payload_length_at(*c, at);
                   c->bytes.erase(c->bytes.begin() + static_cast<std::ptrdiff_t>(at),
                                  c->bytes.begin() + static_cast<std::ptrdiff_t>(at + length));
                   const std::uint64_t dynamic = v1::load_u64(c->at(v1::kHeaderDynamicLength));
                   v1::store_u64(c->at(v1::kHeaderDynamicLength), dynamic - length);
                   const std::uint64_t records = v1::load_u64(c->footer() + v1::kFooterRecordCount);
                   v1::store_u64(c->footer() + v1::kFooterRecordCount, records - 1);
                 }});

  // 5. LIMIT-EXCEEDED, against two different bounds. Both are the reader's
  // configured numbers and neither is in the file.
  all.push_back({"a header count above its bound", ids::kLimitExceeded,
                 "instruction_count is 2000000", [](Container* c) {
                   v1::store_u32(c->at(v1::kHeaderInstructionCount), 2000000);
                 }});
  all.push_back({"a record's address count above its bound", ids::kLimitExceeded,
                 "the configured bound is 32", [](Container* c) {
                   const std::size_t at = record_of_type(*c, v1::kTypeInstruction, 0);
                   v1::store_u16(c->at(at + v1::kRecordPayload + v1::kInstructionRecordAddrCount),
                                 100);
                 }});

  // 6. UNKNOWN-RECORD.
  all.push_back({"an unimplemented record type", ids::kUnknownRecord, "which this reader does not",
                 [](Container* c) {
                   const std::size_t at = record_of_type(*c, v1::kTypeLaunchEnd, 0);
                   *c->at(at + v1::kRecordType) = 0x40;
                 }});

  // 7. RESERVED-VALUE, one fixture per check.
  all.push_back({"a reserved header byte", ids::kReservedValue, "header's reserved bytes",
                 [](Container* c) { *c->at(v1::kHeaderReserved + 7) = 1; }});
  all.push_back({"a reserved footer byte", ids::kReservedValue, "footer's reserved bytes",
                 [](Container* c) { c->footer()[v1::kFooterReserved + 2] = 1; }});
  all.push_back({"a reserved byte in a function row", ids::kReservedValue, "function row",
                 [](Container* c) { c->function_row(0)[v1::kFunctionReserved] = 1; }});
  all.push_back({"a reserved byte in an allocation row", ids::kReservedValue,
                 "reserved bytes at offset 24",
                 [](Container* c) { c->allocation_row(0)[v1::kAllocationReserved] = 1; }});
  all.push_back({"a reserved byte in an instruction row", ids::kReservedValue,
                 "reserved bytes at offset 49",
                 [](Container* c) { c->instruction_row(0)[v1::kInstructionReserved + 1] = 1; }});
  all.push_back({"a reserved byte in an operand slot", ids::kReservedValue,
                 "reserved byte at offset 3",
                 [](Container* c) { operand_slot(c, 0, 0)[v1::kOperandReserved] = 1; }});
  all.push_back({"a reserved byte in a record", ids::kReservedValue,
                 "reserved bytes at payload offset 44", [](Container* c) {
                   const std::size_t at = record_of_type(*c, v1::kTypeLaunchBegin, 0);
                   *c->at(at + v1::kRecordPayload + v1::kLaunchBeginReserved + 1) = 1;
                 }});
  all.push_back({"a reserved length class", ids::kReservedValue, "7 and above are reserved",
                 [](Container* c) {
                   const std::size_t at = record_of_type(*c, v1::kTypeLaunchEnd, 0);
                   *c->at(at + v1::kRecordLengthClass) = 7;
                 }});
  all.push_back({"a (type, class) pair that is not in the table", ids::kReservedValue,
                 "which is not a pair", [](Container* c) {
                   const std::size_t at = record_of_type(*c, v1::kTypeLaunchEnd, 0);
                   *c->at(at + v1::kRecordLengthClass) = v1::kClassEight;
                 }});
  all.push_back({"a predicate flag bit with no meaning", ids::kReservedValue,
                 "bit above bit 1",
                 [](Container* c) { c->instruction_row(0)[v1::kInstructionPredicateFlags] |= 0x04; }});
  all.push_back({"instruction_class", ids::kReservedValue, "instruction_class is out of",
                 [](Container* c) { c->instruction_row(0)[v1::kInstructionClass] = 9; }});
  all.push_back({"memory_space", ids::kReservedValue, "memory_space is out of",
                 [](Container* c) { c->instruction_row(0)[v1::kInstructionMemorySpace] = 9; }});
  all.push_back({"access_kind", ids::kReservedValue, "access_kind is out of",
                 [](Container* c) { c->instruction_row(0)[v1::kInstructionAccessKind] = 9; }});
  all.push_back({"async_group_op", ids::kReservedValue, "async_group_op is 2 or above",
                 [](Container* c) { c->instruction_row(0)[v1::kInstructionAsyncGroupOp] = 2; }});
  all.push_back({"subcore_rule", ids::kReservedValue, "subcore_rule is not",
                 [](Container* c) { c->instruction_row(0)[v1::kInstructionSubcoreRule] = 2; }});
  all.push_back({"spinloop_role", ids::kReservedValue, "spinloop_role is 6 or above",
                 [](Container* c) { c->instruction_row(0)[v1::kInstructionSpinloopRole] = 6; }});
  all.push_back({"predicate_register", ids::kReservedValue, "predicate_register is 9 or above",
                 [](Container* c) { c->instruction_row(0)[v1::kInstructionPredicateRegister] = 9; }});
  all.push_back({"dst_count", ids::kReservedValue, "dst_count is 3 or above",
                 [](Container* c) { c->instruction_row(0)[v1::kInstructionDstCount] = 3; }});
  all.push_back({"src_count", ids::kReservedValue, "src_count is 7 or above",
                 [](Container* c) { c->instruction_row(0)[v1::kInstructionSrcCount] = 7; }});
  all.push_back({"an operand kind", ids::kReservedValue, "operand kind is out of",
                 [](Container* c) {
                   const std::size_t row = row_matching(*c, [](const std::uint8_t* candidate) {
                     return candidate[v1::kInstructionDstCount] > 0;
                   });
                   operand_slot(c, row, 0)[v1::kOperandKind] = 9;
                 }});
  all.push_back({"an operand width", ids::kReservedValue, "width_regs is not 1, 2 or 4",
                 [](Container* c) {
                   const std::size_t row = row_matching(*c, [](const std::uint8_t* candidate) {
                     return candidate[v1::kInstructionDstCount] > 0;
                   });
                   operand_slot(c, row, 0)[v1::kOperandWidthRegs] = 3;
                 }});
  all.push_back({"an unused operand slot", ids::kReservedValue,
                 "unused operand slot is not entirely zero", [](Container* c) {
                   const std::size_t row = row_matching(*c, [](const std::uint8_t* candidate) {
                     return candidate[v1::kInstructionSrcCount] < 6;
                   });
                   operand_slot(c, row, 7)[v1::kOperandIndex] = 1;
                 }});
  all.push_back({"a threshold on no barrier", ids::kReservedValue,
                 "depbar_threshold is non-zero while depbar_barrier is 7", [](Container* c) {
                   const std::size_t row = row_matching(*c, [](const std::uint8_t* candidate) {
                     return candidate[v1::kInstructionDepbarBarrier] == 7;
                   });
                   c->instruction_row(row)[v1::kInstructionDepbarThreshold] = 3;
                 }});
  all.push_back({"a reserved barrier index", ids::kReservedValue, "write_barrier is 6",
                 [](Container* c) { c->instruction_row(0)[v1::kInstructionWriteBarrier] = 6; }});
  all.push_back({"a reserved dependence barrier index", ids::kReservedValue,
                 "depbar_barrier is 6",
                 [](Container* c) { c->instruction_row(0)[v1::kInstructionDepbarBarrier] = 6; }});
  all.push_back({"a region's operand count", ids::kReservedValue, "operand_count is 7 or above",
                 [](Container* c) { c->region_row(0)[v1::kRegionOperandCount] = 7; }});
  all.push_back({"an allocation's memory space", ids::kReservedValue,
                 "space is out of its stated set",
                 [](Container* c) {
                   v1::store_u32(c->at(c->allocations_at + v1::kAllocationSpace), 9);
                 }});
  // DR-0016. The record is framing-legal in v1 -- it shares its length class
  // with the instruction record, which is why one type byte produces it -- and
  // v1's validation refuses it because v1 carries no declaration a reader could
  // check the operand against.
  all.push_back({"a SpinloopOperand record", ids::kReservedValue, "DR-0016",
                 [](Container* c) {
                   const std::size_t at = record_of_type(*c, v1::kTypeInstruction, 0);
                   *c->at(at + v1::kRecordType) = v1::kTypeSpinloopOperand;
                 }});

  // 8. RANGE-BARRIER, separate from the reserved value 6 above because reserved
  // and out of range are separate statements about the file.
  all.push_back({"a barrier index of 8", ids::kRangeBarrier, "write_barrier is 8 or above",
                 [](Container* c) { c->instruction_row(0)[v1::kInstructionWriteBarrier] = 8; }});
  all.push_back({"a dependence barrier index of 8", ids::kRangeBarrier,
                 "depbar_barrier is 8 or above",
                 [](Container* c) { c->instruction_row(0)[v1::kInstructionDepbarBarrier] = 8; }});

  // 9, 10. The two control fields with their own identifiers. Both run before
  // the raw-word comparison, so neither fixture is satisfied by the mismatch it
  // also produces.
  all.push_back({"stall_count", ids::kRangeStall, "stall_count is 16 or above",
                 [](Container* c) { c->instruction_row(0)[v1::kInstructionStallCount] = 16; }});
  all.push_back({"wait_mask", ids::kRangeWait, "bit 6 or bit 7",
                 [](Container* c) { c->instruction_row(0)[v1::kInstructionWaitMask] |= 0x40; }});

  // 11. RANGE-LANE, one fixture per check.
  all.push_back({"a lane mask above lane 31", ids::kRangeLane, "above lane 31",
                 [](Container* c) {
                   const std::size_t at = record_of_type(*c, v1::kTypeInstruction, 0);
                   std::uint8_t* mask =
                       c->at(at + v1::kRecordPayload + v1::kInstructionRecordActiveMask);
                   v1::store_u64(mask, v1::load_u64(mask) | (1ull << 32));
                 }});
  all.push_back({"a lane index above 31", ids::kRangeLane, "is at lane", [](Container* c) {
                   const std::size_t at = record_with_addresses(*c, 1);
                   *c->at(at + v1::kRecordPayload + v1::kInstructionRecordFixed + v1::kAddressLane) =
                       40;
                 }});
  all.push_back({"a lane sequence that does not ascend", ids::kRangeLane, "strictly ascend",
                 [](Container* c) {
                   const std::size_t at = record_with_addresses(*c, 2);
                   const std::size_t first =
                       at + v1::kRecordPayload + v1::kInstructionRecordFixed;
                   *c->at(first + v1::kAddressElementSize + v1::kAddressLane) =
                       *c->at(first + v1::kAddressLane);
                 }});

  // 12. RAW-DECODE-MISMATCH: a control field that stays inside its own range,
  // so nothing above catches it and only the re-encoding of section 6.3 can.
  all.push_back({"a control field the raw word does not hold", ids::kRawDecodeMismatch,
                 "raw word holds", [](Container* c) {
                   const std::size_t row = row_matching(*c, [](const std::uint8_t* candidate) {
                     return candidate[v1::kInstructionReuseMask] != 5;
                   });
                   c->instruction_row(row)[v1::kInstructionReuseMask] = 5;
                 }});

  return all;
}

// Every identifier the twelve name, read out of the registry rather than
// written down here. A thirteenth trace rejection added without a fixture fails
// this, and so does a fixture that stops reaching the identifier it is for.
//
// The subsystem holds more than the twelve, so four are subtracted. The
// criterion is what the identifier is about, not what layer emits it: the
// twelve reject a container the reader was handed, and a fixture for one of
// them is a mutated container. The first two below are about the reader, the
// last two about the producer, and neither pair can be reached by mutating a
// container at all.
std::vector<std::string> the_twelve() {
  std::vector<std::string> out;
  const std::vector<std::string> registered =
      nvarchsim::support::project_diagnostics().identifiers_in(
          nvarchsim::support::diagnostic_subsystem::kTrace);
  for (std::size_t i = 0; i < registered.size(); ++i) {
    if (registered[i] == std::string(ids::kDecoderUnavailable) ||
        registered[i] == std::string(ids::kAccessModeUnavailable) ||
        registered[i] == std::string(ids::kOpcodeUnmapped) ||
        registered[i] == std::string(ids::kBlockInvariant)) {
      continue;
    }
    out.push_back(registered[i]);
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s <config/trace_reader.txt>\n", argv[0]);
    return 2;
  }
  Failures failures;

  std::vector<std::string> paths;
  paths.push_back(argv[1]);
  ConfigTree config;
  const Status loaded = nvarchsim::support::load_config(paths, &config);
  NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), describe(loaded));
  if (!loaded.is_ok()) {
    return failures.report("trace-v1-fixtures");
  }

  StaticTableStorage statics;
  V1WriteRequest request;
  const Status built = nvarchsim::test::build_sample_request(0, &statics, &request);
  NVARCHSIM_CHECK_MSG(failures, built.is_ok(), describe(built));
  std::vector<std::uint8_t> valid;
  const Status written = nvarchsim::trace::write_v1_container(request, &valid);
  NVARCHSIM_CHECK_MSG(failures, written.is_ok(), describe(written));
  if (!built.is_ok() || !written.is_ok()) {
    return failures.report("trace-v1-fixtures");
  }

  // The control. Without it a reader that refused everything would pass every
  // fixture below.
  V1Reader accepted(config);
  const Status opened = accepted.open_bytes(valid, "valid");
  NVARCHSIM_CHECK_MSG(failures, opened.is_ok(), describe(opened));

  const std::vector<Fixture> all = fixtures();
  std::vector<std::string> reached;
  for (std::size_t i = 0; i < all.size(); ++i) {
    const std::string identifier = run_fixture(failures, config, valid, all[i]);
    if (!identifier.empty()) {
      reached.push_back(identifier);
    }
  }

  const std::vector<std::string> expected = the_twelve();
  NVARCHSIM_CHECK_MSG(failures, expected.size() == 12,
                      "the registry holds " + std::to_string(expected.size()) +
                          " trace rejections");
  for (std::size_t i = 0; i < expected.size(); ++i) {
    bool covered = false;
    for (std::size_t j = 0; j < reached.size(); ++j) {
      covered = covered || reached[j] == expected[i];
    }
    NVARCHSIM_CHECK_MSG(failures, covered, expected[i] + " has no fixture that reaches it");
  }
  std::fprintf(stdout, "%zu fixtures over %zu identifiers\n", all.size(), expected.size());
  return failures.report("trace-v1-fixtures");
}
