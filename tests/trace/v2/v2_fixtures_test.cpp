// The rejections a v2 container can produce and a v1 container cannot.
//
// Six of the checks spec-01 section 5 assigns are unreachable in v1. Four of
// them are about the SpinloopOperand record, which DR-0016 permits only in v2,
// so in v1 the record is refused as identifier 7 before any of its fields is
// looked at and the checks behind it have nothing to reject. The other two are
// about the block index, which v1 has no field for.
//
// The fixture form is tests/trace/v1_fixtures_test.cpp's, and for its reasons: a
// valid container with one respect changed in the bytes. The
// four operand fixtures use the container written with the block index stage
// null, because there the dynamic section is a flat record stream and locating
// a record is the same walk the reader makes; the two index fixtures use the
// indexed container and change a header field, which needs no walk.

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
#include "trace/v2/stage.h"
#include "trace/v2_layout.h"
#include "trace/v2_reader.h"
#include "trace/v2_writer.h"
#include "v2_sample.h"

namespace {

namespace ids = nvarchsim::support::diagnostic_id;
namespace v1 = nvarchsim::trace::v1;
namespace v2 = nvarchsim::trace::v2;
using nvarchsim::support::ConfigTree;
using nvarchsim::support::Status;
using nvarchsim::test::Failures;
using nvarchsim::trace::StaticTableStorage;
using nvarchsim::trace::V2Reader;
using nvarchsim::trace::V2WriteRequest;

std::string describe(const Status& status) {
  if (status.is_ok()) {
    return "ok";
  }
  return std::string(status.identifier()) + ": " + status.detail();
}

// A container with its sections located, so a fixture names a field and not a
// file offset. Every offset is derived the way the reader derives it.
struct Container {
  std::vector<std::uint8_t> bytes;
  std::size_t allocations_at;
  std::size_t instructions_at;
  std::size_t regions_at;
  std::size_t dynamic_at;
  std::size_t dynamic_end;
  std::size_t index_at;
  std::uint32_t instruction_count;
  std::uint32_t index_entry_count;

  std::uint8_t* at(std::size_t offset) { return bytes.data() + offset; }
  const std::uint8_t* at(std::size_t offset) const { return bytes.data() + offset; }
  std::uint8_t* instruction_row(std::size_t i) {
    return at(instructions_at + i * v1::kInstructionRowSize);
  }
  std::uint8_t* allocation_row(std::size_t i) {
    return at(allocations_at + i * v1::kAllocationRowSize);
  }
  std::uint8_t* region_row(std::size_t i) { return at(regions_at + i * v1::kSpinloopRegionRowSize); }
  std::uint8_t* index_entry(std::size_t i) { return at(index_at + i * v2::kIndexEntrySize); }
};

Container locate(const std::vector<std::uint8_t>& bytes) {
  Container out;
  out.bytes = bytes;
  const std::uint8_t* base = out.bytes.data();
  const std::uint32_t functions = v1::load_u32(base + v1::kHeaderFunctionCount);
  const std::uint32_t allocations = v1::load_u32(base + v1::kHeaderAllocationCount);
  out.instruction_count = v1::load_u32(base + v1::kHeaderInstructionCount);
  const std::size_t static_at =
      static_cast<std::size_t>(v1::load_u64(base + v1::kHeaderStaticOffset));
  out.allocations_at = static_at + functions * v1::kFunctionRowSize;
  out.instructions_at = out.allocations_at + allocations * v1::kAllocationRowSize;
  out.regions_at = out.instructions_at + out.instruction_count * v1::kInstructionRowSize;
  out.dynamic_at = static_cast<std::size_t>(v1::load_u64(base + v1::kHeaderDynamicOffset));
  out.dynamic_end =
      out.dynamic_at + static_cast<std::size_t>(v1::load_u64(base + v1::kHeaderDynamicLength));
  out.index_at = static_cast<std::size_t>(v1::load_u64(base + v2::kHeaderIndexOffset));
  out.index_entry_count = v1::load_u32(base + v2::kHeaderIndexEntryCount);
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
    length =
        fixed + v1::load_u16(container.bytes.data() + at + v1::kRecordPayload + count_at) * element;
  } else {
    v1::fixed_payload_length(length_class, &length);
  }
  return length;
}

// The nth record of a type, as a file offset. Only correct over a container
// whose block index stage is null, since a block header is not a record; the
// four fixtures that call it use that container for exactly this reason.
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

std::size_t indexed_record_of_type(const Container& container, std::uint8_t type) {
  const std::uint8_t* entry = container.at(container.index_at);
  std::size_t at = static_cast<std::size_t>(
      v1::load_u64(entry + v2::kIndexStreamOffset));
  const std::size_t end =
      at + v1::load_u32(entry + v2::kIndexStreamBytes);
  while (at < end) {
    if (container.bytes[at + v1::kRecordType] == type) {
      return at;
    }
    at += v1::kRecordHeaderSize + payload_length_at(container, at);
  }
  return 0;
}

// The first instruction row at a given spinloop role. Named by role rather than
// by index, because the index is what canonical order assigns.
std::size_t row_at_role(const Container& container, std::uint8_t role) {
  for (std::size_t i = 0; i < container.instruction_count; ++i) {
    const std::uint8_t* row =
        container.bytes.data() + container.instructions_at + i * v1::kInstructionRowSize;
    if (row[v1::kInstructionSpinloopRole] == role) {
      return i;
    }
  }
  return 0;
}

// The two operand records the sample carries, by the role of the row they name.
// Ordinal 0 is the exit test and ordinal 1 is the release site, which is the
// order the sample appends them in, but the fixtures resolve the record through
// the static row it names so that a change to that order does not silently move
// a fixture onto the other record.
std::size_t operand_record_at_role(const Container& container, std::uint8_t role) {
  for (std::size_t ordinal = 0; ordinal < 2; ++ordinal) {
    const std::size_t at = record_of_type(container, v1::kTypeSpinloopOperand, ordinal);
    if (at == 0) {
      break;
    }
    const std::uint32_t static_id =
        v1::load_u32(container.at(at + v1::kRecordPayload + v1::kSpinloopRecordStaticId));
    if (static_id < container.instruction_count) {
      const std::uint8_t* row = container.bytes.data() + container.instructions_at +
                                static_id * v1::kInstructionRowSize;
      if (row[v1::kInstructionSpinloopRole] == role) {
        return at;
      }
    }
  }
  return 0;
}

struct Fixture {
  const char* respect;     // the one thing that differs from a valid container
  const char* identifier;  // the diagnostic spec-01 section 5 assigns it
  const char* detail;      // a phrase the detail must contain
  bool indexed;            // which of the two valid containers it starts from
  std::function<void(Container*)> mutate;
};

void run_fixture(Failures& failures, const ConfigTree& config,
                 const std::vector<std::uint8_t>& valid, const Fixture& fixture) {
  Container container = locate(valid);
  fixture.mutate(&container);
  NVARCHSIM_CHECK_MSG(failures, container.bytes != valid,
                      std::string(fixture.respect) + ": the mutation changed nothing");
  V2Reader reader(config);
  const Status opened = reader.open_bytes(container.bytes, fixture.respect);
  const bool right_identifier =
      !opened.is_ok() && std::string(opened.identifier()) == std::string(fixture.identifier);
  NVARCHSIM_CHECK_MSG(failures, right_identifier,
                      std::string(fixture.respect) + ": expected " + fixture.identifier + ", got " +
                          describe(opened));
  if (!right_identifier) {
    return;
  }
  NVARCHSIM_CHECK_MSG(failures, opened.detail().find(fixture.detail) != std::string::npos,
                      std::string(fixture.respect) + ": detail does not name \"" + fixture.detail +
                          "\": " + opened.detail());
  // The reader keeps the rejection, so a caller that ignored the return value
  // still cannot mistake a refused container for an empty one.
  NVARCHSIM_CHECK(failures, !reader.status().is_ok());
}

std::vector<Fixture> fixtures() {
  std::vector<Fixture> all;

  all.push_back({"an allocation mapping kind outside the v2 set", ids::kReservedValue,
                 "mapping kind is out of its stated set", false, [](Container* c) {
                   c->allocation_row(0)[v2::kAllocationMappingKind] = 0xFF;
                 }});
  all.push_back({"an allocation page class outside the v2 set", ids::kReservedValue,
                 "page class is out of its stated set", false, [](Container* c) {
                   c->allocation_row(0)[v2::kAllocationPageClass] = 0xFF;
                 }});
  all.push_back({"a non-zero byte after v2 allocation metadata", ids::kReservedValue,
                 "v2 reserved bytes at offset 26", false, [](Container* c) {
                   c->allocation_row(0)[v2::kAllocationReserved + 2] = 1;
                 }});

  // Identifier 4, the two halves of spec-01 s.4.4's rule about which row an
  // operand record may name. Both are unreachable in v1, where the record is
  // refused as identifier 7 before its static_id is read.
  all.push_back({"an operand record at spinloop role 4", ids::kIntegrity,
                 "DR-0016 permits an operand record only at role 2 or role 5", false,
                 [](Container* c) {
                   const std::size_t at = operand_record_at_role(*c, 2);
                   v1::store_u32(c->at(at + v1::kRecordPayload + v1::kSpinloopRecordStaticId),
                                 static_cast<std::uint32_t>(row_at_role(*c, 4)));
                 }});
  // The release site keeps role 5 and stops being a store, which is the case
  // s.4.4 states separately: at role 5 the value is the one the completing
  // access wrote, and a load completes nothing for it to attach to.
  all.push_back({"a release site that is neither a store nor an atomic", ids::kIntegrity,
                 "neither a store nor an atomic", false, [](Container* c) {
                   const std::size_t row = row_at_role(*c, 5);
                   c->instruction_row(row)[v1::kInstructionAccessKind] =
                       static_cast<std::uint8_t>(nvarchsim::trace::AccessKind::Load);
                 }});

  // Identifier 7. The bound at role 2 is the region's declared operand_count,
  // so lowering the declaration is what puts the record above its bound: the
  // record is unchanged and the thing it exceeds is the static declaration,
  // which is where DR-0016 puts the authority. What the record exceeds is the
  // slot bound rather than an element count -- the elements are (lane, slot)
  // pairs over the lanes that executed the instruction, so the declaration
  // bounds how many a lane contributes and never how many lanes there were.
  all.push_back({"an operand slot above the bound its role allows", ids::kReservedValue,
                 "is at slot 1 and its role allows slots below 1", false, [](Container* c) {
                   c->region_row(0)[v1::kRegionOperandCount] = 1;
                 }});

  // Identifier 11. The ordering rule of s.4.4 applies to (lane, slot) pairs and
  // not to lanes alone, and only an operand record has slots, so this is the
  // only fixture in the project that can state it.
  all.push_back({"operands repeating a (lane, slot) pair", ids::kRangeLane,
                 "do not strictly ascend by lane and slot", false, [](Container* c) {
                   const std::size_t at = operand_record_at_role(*c, 2);
                   const std::size_t first = at + v1::kRecordPayload + v1::kSpinloopRecordFixed;
                   std::uint8_t* second = c->at(first + v1::kOperandElementSize);
                   second[v1::kOperandElementLane] = c->at(first)[v1::kOperandElementLane];
                   second[v1::kOperandElementSlot] = c->at(first)[v1::kOperandElementSlot];
                 }});

  // Identifier 4 again, over the block index. The index states where a warp's
  // records are and the scan knows where they are, and a reader that trusted
  // the index would answer this container's seek_warp with a position inside
  // another warp's run. spec-01 section 8 commits that the two agree.
  all.push_back({"an index entry disagreeing with the scan", ids::kIntegrity,
                 "and its records are at block", true, [](Container* c) {
                   std::uint8_t* entry = c->index_entry(0);
                   const std::uint64_t stated = v1::load_u64(entry + v2::kIndexStreamOffset);
                   v1::store_u64(entry + v2::kIndexStreamOffset, stated + 2);
                 }});

  // Identifier 7 over a stage selection. It is the check that makes the stage
  // bytes load-bearing: a container written by a later build, naming a selection
  // outside the stated set of its stage, is refused by name rather than parsed
  // as though the stage had not run. Two beyond the decomposition's stated set,
  // which is 0 and 1.
  all.push_back({"a stage this build does not implement", ids::kReservedValue,
                 "the substream decomposition", true,
                 [](Container* c) { *c->at(v2::kHeaderStageFirst) = 2; }});

  return all;
}

// Every fixture above starts from a container this reader accepts, so that the
// one respect a fixture changes is the only respect that differs. A valid
// container that had stopped being valid would make every fixture pass for the
// wrong reason.
bool build_valid(Failures& failures, const ConfigTree& config, std::uint8_t block_index,
                 std::vector<std::uint8_t>* out) {
  StaticTableStorage statics;
  V2WriteRequest request;
  const Status built =
      nvarchsim::test::build_v2_sample_request(0, true, block_index, &statics, &request);
  NVARCHSIM_CHECK_MSG(failures, built.is_ok(), describe(built));
  const Status written = nvarchsim::trace::write_v2_container(request, out);
  NVARCHSIM_CHECK_MSG(failures, written.is_ok(), describe(written));
  if (!written.is_ok()) {
    return false;
  }
  V2Reader reader(config);
  const Status opened = reader.open_bytes(*out, "valid v2 container");
  NVARCHSIM_CHECK_MSG(failures, opened.is_ok(), describe(opened));
  return opened.is_ok();
}

void indexed_payload_validation_is_deferred(
    Failures& failures, const ConfigTree& config,
    const std::vector<std::uint8_t>& valid) {
  Container container = locate(valid);
  const std::size_t at =
      indexed_record_of_type(container, v1::kTypeInstruction);
  NVARCHSIM_CHECK(failures, at != 0);
  if (at == 0) {
    return;
  }
  v1::store_u32(container.at(at + v1::kRecordPayload +
                             v1::kInstructionRecordStaticId),
                container.instruction_count);

  V2Reader reader(config);
  const Status opened = reader.open_bytes(container.bytes, "deferred indexed payload");
  NVARCHSIM_CHECK_MSG(failures, opened.is_ok(), describe(opened));
  if (!opened.is_ok()) {
    return;
  }
  nvarchsim::trace::WarpCursor cursor;
  const Status sought = reader.seek_warp(0, &cursor);
  NVARCHSIM_CHECK_MSG(
      failures,
      !sought.is_ok() &&
          std::string(sought.identifier()) == std::string(ids::kIntegrity),
      describe(sought));
  NVARCHSIM_CHECK(failures, !reader.status().is_ok());
}

void indexed_address_diagnostic_is_preserved(
    Failures& failures, const ConfigTree& config,
    const std::vector<std::uint8_t>& valid, std::size_t address_field,
    std::uint8_t value, const char* identifier, const char* detail) {
  Container container = locate(valid);
  const std::size_t instruction =
      indexed_record_of_type(container, v1::kTypeInstruction);
  NVARCHSIM_CHECK(failures, instruction != 0);
  if (instruction == 0) {
    return;
  }
  *container.at(instruction + v1::kRecordPayload +
                v1::kInstructionRecordFixed + address_field) = value;

  V2Reader reader(config);
  const Status opened = reader.open_bytes(
      container.bytes, "deferred indexed address validation");
  NVARCHSIM_CHECK_MSG(failures, opened.is_ok(), describe(opened));
  if (!opened.is_ok()) {
    return;
  }
  nvarchsim::trace::WarpCursor cursor;
  const Status sought = reader.seek_warp(0, &cursor);
  NVARCHSIM_CHECK_MSG(
      failures,
      !sought.is_ok() &&
          std::string(sought.identifier()) == std::string(identifier),
      describe(sought));
  if (!sought.is_ok()) {
    NVARCHSIM_CHECK_MSG(failures,
                        sought.detail().find(detail) != std::string::npos,
                        sought.detail());
  }
}

void indexed_semantic_diagnostic_is_preserved(
    Failures& failures, const ConfigTree& config,
    const std::vector<std::uint8_t>& valid, bool address_failure,
    const char* expected_detail) {
  Container container = locate(valid);
  const std::size_t instruction =
      indexed_record_of_type(container, v1::kTypeInstruction);
  NVARCHSIM_CHECK(failures, instruction != 0);
  if (instruction == 0) {
    return;
  }
  const std::size_t payload = instruction + v1::kRecordPayload;
  if (address_failure) {
    v1::store_u64(container.at(payload + v1::kInstructionRecordPredicateMask), 0);
  } else {
    v1::store_u64(container.at(payload + v1::kInstructionRecordActiveMask), 1);
    v1::store_u64(container.at(payload + v1::kInstructionRecordPredicateMask), 3);
  }

  nvarchsim::trace::V2StageSelection stages = {};
  stages.substream_decomposition = v2::kDecomposeFour;
  stages.substream_transformation = v2::kTransformAll;
  stages.generic_compressor = v2::kCompressorZstd;
  stages.block_index = v2::kBlockIndexSorted;
  std::vector<std::uint8_t> stored;
  const Status transformed =
      v2::stage_forward(container.bytes, stages, 2, &stored, nullptr);
  NVARCHSIM_CHECK_MSG(failures, transformed.is_ok(), describe(transformed));
  if (!transformed.is_ok()) {
    return;
  }

  V2Reader reader(config);
  const Status opened = reader.open_bytes(stored, "deferred semantic validation");
  NVARCHSIM_CHECK_MSG(failures, opened.is_ok(), describe(opened));
  if (!opened.is_ok()) {
    return;
  }
  nvarchsim::trace::WarpCursor cursor;
  const Status sought = reader.seek_warp(0, &cursor);
  NVARCHSIM_CHECK_MSG(
      failures,
      !sought.is_ok() &&
          std::string(sought.identifier()) == std::string(ids::kIntegrity),
      describe(sought));
  if (!sought.is_ok()) {
    NVARCHSIM_CHECK_MSG(
        failures,
        sought.detail().find("the record at file offset ") != std::string::npos &&
            sought.detail().find(expected_detail) != std::string::npos,
        sought.detail());
  }
}

ConfigTree load_one(const std::string& path, Status* status) {
  std::vector<std::string> paths;
  paths.push_back(path);
  ConfigTree tree;
  *status = nvarchsim::support::load_config(paths, &tree);
  return tree;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s <config/trace_reader.txt>\n", argv[0]);
    return 2;
  }
  Failures failures;
  Status loaded;
  const ConfigTree config = load_one(argv[1], &loaded);
  NVARCHSIM_CHECK_MSG(failures, loaded.is_ok(), describe(loaded));
  if (!loaded.is_ok()) {
    return failures.report("trace-v2-fixtures");
  }

  std::vector<std::uint8_t> streamed;
  std::vector<std::uint8_t> indexed;
  const bool have_streamed = build_valid(failures, config, v2::kStageNull, &streamed);
  const bool have_indexed = build_valid(failures, config, v2::kBlockIndexSorted, &indexed);

  const std::vector<Fixture> all = fixtures();
  for (std::size_t i = 0; i < all.size(); ++i) {
    if (all[i].indexed ? have_indexed : have_streamed) {
      run_fixture(failures, config, all[i].indexed ? indexed : streamed, all[i]);
    }
  }
  if (have_indexed) {
    indexed_payload_validation_is_deferred(failures, config, indexed);
    indexed_address_diagnostic_is_preserved(
        failures, config, indexed, v1::kAddressLane, 32, ids::kRangeLane,
        "is at lane 32");
    indexed_address_diagnostic_is_preserved(
        failures, config, indexed, v1::kAddressReserved, 1,
        ids::kReservedValue, "has a non-zero reserved byte");
    indexed_semantic_diagnostic_is_preserved(
        failures, config, indexed, false,
        "has predicate lanes outside its active mask");
    indexed_semantic_diagnostic_is_preserved(
        failures, config, indexed, true,
        "address 0 belongs to a lane that does not execute the instruction");
  }
  return failures.report("trace-v2-fixtures");
}
