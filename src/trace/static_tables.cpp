#include "trace/static_tables.h"

#include <algorithm>
#include <sstream>

#include "support/diagnostic.h"

namespace nvarchsim {
namespace trace {

namespace {

namespace ids = support::diagnostic_id;

std::string row_reference(const char* table, std::size_t index) {
  std::ostringstream out;
  out << table << " row " << index;
  return out.str();
}

support::Status integrity(const std::string& detail) {
  return support::Status::error(ids::kIntegrity, detail);
}

support::Status reserved(const std::string& detail) {
  return support::Status::error(ids::kReservedValue, detail);
}

// The canonical key of each table, all six of them derived from row content.
// A function is identified by its name and SASS target, an allocation by its placement, an
// instruction by its function and program counter, a region by its three
// program counters. None of them is an arrival ordinal.
std::uint32_t effective_function_target(const FunctionInput& function,
                                        std::uint32_t container_target) {
  return function.target_id == 0 ? container_target : function.target_id;
}

bool function_before(const FunctionInput& a, const FunctionInput& b,
                     std::uint32_t container_target) {
  if (a.name != b.name) return a.name < b.name;
  return effective_function_target(a, container_target) <
         effective_function_target(b, container_target);
}

bool allocation_before(const AllocationInput& a, const AllocationInput& b) {
  if (a.space != b.space) {
    return a.space < b.space;
  }
  if (a.logical_base != b.logical_base) {
    return a.logical_base < b.logical_base;
  }
  if (a.length != b.length) {
    return a.length < b.length;
  }
  if (a.mapping_kind != b.mapping_kind) {
    return a.mapping_kind < b.mapping_kind;
  }
  return a.page_class < b.page_class;
}

bool allocation_same(const AllocationInput& a, const AllocationInput& b) {
  return a.space == b.space && a.logical_base == b.logical_base && a.length == b.length;
}

bool region_key_before(const SpinloopRegion& a, const SpinloopRegion& b) {
  if (a.function_id != b.function_id) {
    return a.function_id < b.function_id;
  }
  if (a.entry_pc != b.entry_pc) {
    return a.entry_pc < b.entry_pc;
  }
  if (a.exit_test_pc != b.exit_test_pc) {
    return a.exit_test_pc < b.exit_test_pc;
  }
  return a.back_edge_pc < b.back_edge_pc;
}

bool region_key_same(const SpinloopRegion& a, const SpinloopRegion& b) {
  return a.function_id == b.function_id && a.entry_pc == b.entry_pc &&
         a.exit_test_pc == b.exit_test_pc && a.back_edge_pc == b.back_edge_pc;
}

// The operand and instruction field domains of spec-01 s.4.3, over the decoded
// row. Every one of these lands on identifier 7 by the table in section 5.
support::Status validate_operand(const Operand& operand, bool in_use, const std::string& where) {
  if (!in_use) {
    if (operand.kind != OperandKind::None || operand.index != 0 || operand.width_regs != 0 ||
        operand.value != 0) {
      return reserved(where + ": an unused operand slot is not entirely zero");
    }
    return support::Status::ok();
  }
  if (static_cast<std::uint8_t>(operand.kind) > static_cast<std::uint8_t>(OperandKind::Label)) {
    return reserved(where + ": operand kind is out of its stated set");
  }
  if (operand.width_regs != 1 && operand.width_regs != 2 && operand.width_regs != 4) {
    return reserved(where + ": operand width_regs is not 1, 2 or 4");
  }
  return support::Status::ok();
}

support::Status validate_barrier(std::uint8_t value, const char* field, const std::string& where) {
  // spec-01 section 5 separates these two because DR-0011 states the separation
  // for exactly this pair: 6 is reserved and 8 and above is out of range.
  if (value == 6) {
    return reserved(where + ": " + field + " is 6, which is reserved");
  }
  if (value > 7) {
    return support::Status::error(ids::kRangeBarrier,
                                  where + ": " + field + " is 8 or above");
  }
  return support::Status::ok();
}

support::Status validate_instruction_fields(const StaticInstruction& row, std::size_t index,
                                            std::size_t function_count,
                                            std::size_t region_count) {
  const std::string where = row_reference("instruction", index);

  if (row.function_id >= function_count) {
    return integrity(where + " names function " + std::to_string(row.function_id) +
                     ", which is not a row of the function table");
  }
  if (static_cast<std::uint8_t>(row.klass) >
      static_cast<std::uint8_t>(InstructionClass::SpecialFunction)) {
    return reserved(where + ": instruction_class is out of its stated set");
  }
  if (static_cast<std::uint8_t>(row.space) > static_cast<std::uint8_t>(MemorySpace::Surface)) {
    return reserved(where + ": memory_space is out of its stated set");
  }
  if (static_cast<std::uint8_t>(row.access) > static_cast<std::uint8_t>(AccessKind::AsyncCopy)) {
    return reserved(where + ": access_kind is out of its stated set");
  }
  if (row.async_group_op > 1) {
    return reserved(where + ": async_group_op is 2 or above");
  }
  if (row.subcore_rule != 1) {
    return reserved(where + ": subcore_rule is not WARP_IDENTIFIER_MODULO_FOUR");
  }
  if (row.predicate_register > 8) {
    return reserved(where + ": predicate_register is 9 or above");
  }
  if (row.predicate_negate > 1 || row.predicate_uniform > 1) {
    return reserved(where + ": a predicate flag byte holds a value other than 0 or 1");
  }
  if (row.dst_count > 2) {
    return reserved(where + ": dst_count is 3 or above");
  }
  if (row.src_count > 6) {
    return reserved(where + ": src_count is 7 or above");
  }
  if (row.spinloop_role > 5) {
    return reserved(where + ": spinloop_role is 6 or above");
  }
  if (row.depbar_barrier == 6) {
    return reserved(where + ": depbar_barrier is 6, which is reserved");
  }
  if (row.depbar_barrier > 7) {
    return support::Status::error(ids::kRangeBarrier, where + ": depbar_barrier is 8 or above");
  }
  if (row.depbar_threshold > 63) {
    return reserved(where + ": depbar_threshold is above 63");
  }
  if (row.depbar_barrier == 7 && row.depbar_threshold != 0) {
    return reserved(where + ": depbar_threshold is non-zero while depbar_barrier is 7");
  }
  if (row.yield_encoded > 1) {
    return reserved(where + ": yield_encoded is 2 or above");
  }
  if (row.reuse_mask > 7) {
    return reserved(where + ": reuse_mask has a fourth bit set");
  }

  // The three range identifiers of spec-01 section 5. They run before the
  // raw-word comparison, which is what stops an out-of-range fixture from being
  // satisfied by the mismatch it also necessarily produces.
  if (row.stall_count > 15) {
    return support::Status::error(ids::kRangeStall, where + ": stall_count is 16 or above");
  }
  if ((row.wait_mask & 0xC0u) != 0) {
    return support::Status::error(ids::kRangeWait, where + ": wait_mask has bit 6 or bit 7 set");
  }
  const support::Status write_barrier = validate_barrier(row.write_barrier, "write_barrier", where);
  if (!write_barrier.is_ok()) {
    return write_barrier;
  }
  const support::Status read_barrier = validate_barrier(row.read_barrier, "read_barrier", where);
  if (!read_barrier.is_ok()) {
    return read_barrier;
  }

  for (std::size_t i = 0; i < 2; ++i) {
    const support::Status status =
        validate_operand(row.dst[i], i < row.dst_count, where + " dst[" + std::to_string(i) + "]");
    if (!status.is_ok()) {
      return status;
    }
  }
  for (std::size_t i = 0; i < 6; ++i) {
    const support::Status status =
        validate_operand(row.src[i], i < row.src_count, where + " src[" + std::to_string(i) + "]");
    if (!status.is_ok()) {
      return status;
    }
  }

  if (row.spinloop_region != kNoSpinloopRegion && row.spinloop_region >= region_count) {
    return integrity(where + " names spinloop region " + std::to_string(row.spinloop_region) +
                     ", which is not a row of the region table");
  }
  // spec-01 s.3.5: a release site binds to a region through the address it
  // writes at run time and not through a declaration, so it names none.
  if (row.spinloop_role == 5 && row.spinloop_region != kNoSpinloopRegion) {
    return integrity(where + " is a release site and names spinloop region " +
                     std::to_string(row.spinloop_region));
  }
  return support::Status::ok();
}

// The instruction row a program counter names, within one function. The table
// is sorted by (function_id, pc_offset), so this is a search and not a scan;
// it is written as a scan because a static table is tens of thousands of rows
// read once and the search would be the third place the sort order is assumed.
const StaticInstruction* find_row(const StaticTables& tables, std::uint32_t function_id,
                                  std::uint32_t pc_offset, std::size_t* index_out) {
  for (std::size_t i = 0; i < tables.instruction_count; ++i) {
    const StaticInstruction& row = tables.instructions[i];
    if (row.function_id == function_id && row.pc_offset == pc_offset) {
      *index_out = i;
      return &row;
    }
  }
  return nullptr;
}

support::Status validate_regions(const StaticTables& tables) {
  for (std::size_t i = 0; i < tables.spinloop_region_count; ++i) {
    const SpinloopRegion& region = tables.spinloop_regions[i];
    const std::string where = row_reference("spinloop region", i);

    if (region.function_id >= tables.function_count) {
      return integrity(where + " names function " + std::to_string(region.function_id) +
                       ", which is not a row of the function table");
    }
    if (region.operand_count > 6) {
      return reserved(where + ": operand_count is 7 or above");
    }

    const std::uint32_t pcs[3] = {region.entry_pc, region.exit_test_pc, region.back_edge_pc};
    const char* names[3] = {"entry_pc", "exit_test_pc", "back_edge_pc"};
    std::size_t exit_index = 0;
    for (std::size_t p = 0; p < 3; ++p) {
      std::size_t index = 0;
      const StaticInstruction* row = find_row(tables, region.function_id, pcs[p], &index);
      if (row == nullptr) {
        return integrity(where + ": " + names[p] + " " + std::to_string(pcs[p]) +
                         " names no instruction row of function " +
                         std::to_string(region.function_id));
      }
      if (p == 1) {
        exit_index = index;
      }
    }
    if (tables.instructions[exit_index].spinloop_role != 2) {
      return integrity(where + ": exit_test_pc names " + row_reference("instruction", exit_index) +
                       ", whose spinloop_role is " +
                       std::to_string(tables.instructions[exit_index].spinloop_role) +
                       " rather than 2");
    }

    // spec-01 s.3.5: a region with no role-4 row is malformed, because its exit
    // test would read nothing the memory hierarchy produces and no simulated
    // timing could change when it ends.
    bool has_poll_load = false;
    for (std::size_t r = 0; r < tables.instruction_count && !has_poll_load; ++r) {
      const StaticInstruction& row = tables.instructions[r];
      has_poll_load = row.spinloop_role == 4 && row.spinloop_region == i;
    }
    if (!has_poll_load) {
      return integrity(where + " is named by no instruction row whose spinloop_role is 4");
    }
  }
  return support::Status::ok();
}

}  // namespace

StaticTableStorage::StaticTableStorage() {
  target_id_ = 0;
  view_.target_id = target_id_;
  view_.functions = nullptr;
  view_.function_count = 0;
  view_.allocations = nullptr;
  view_.allocation_count = 0;
  view_.instructions = nullptr;
  view_.instruction_count = 0;
  view_.spinloop_regions = nullptr;
  view_.spinloop_region_count = 0;
}

std::uint32_t StaticTableStorage::name_offset(std::size_t function_index) const {
  return name_offsets_[function_index];
}

std::uint32_t StaticTableStorage::name_length(std::size_t function_index) const {
  return name_lengths_[function_index];
}

void StaticTableStorage::adopt(std::vector<FunctionRow> functions,
                               std::vector<AllocationRow> allocations,
                               std::vector<StaticInstruction> instructions,
                               std::vector<SpinloopRegion> regions, std::vector<RawWord> raw_words,
                               std::string name_blob, std::vector<std::uint32_t> name_offsets,
                               std::vector<std::uint32_t> name_lengths,
                               std::uint32_t target_id) {
  functions_ = std::move(functions);
  allocations_ = std::move(allocations);
  instructions_ = std::move(instructions);
  regions_ = std::move(regions);
  raw_words_ = std::move(raw_words);
  name_blob_ = std::move(name_blob);
  name_offsets_ = std::move(name_offsets);
  name_lengths_ = std::move(name_lengths);
  target_id_ = target_id;
  republish();
}

void StaticTableStorage::republish() {
  // The name views point into name_blob_, which is why they are set here and
  // not where the rows were filled: a view taken before the blob was complete
  // would point into a reallocated buffer.
  for (std::size_t i = 0; i < functions_.size(); ++i) {
    functions_[i].name =
        std::string_view(name_blob_.data() + name_offsets_[i], name_lengths_[i]);
  }
  view_.target_id = target_id_;
  view_.functions = functions_.empty() ? nullptr : functions_.data();
  view_.function_count = functions_.size();
  view_.allocations = allocations_.empty() ? nullptr : allocations_.data();
  view_.allocation_count = allocations_.size();
  view_.instructions = instructions_.empty() ? nullptr : instructions_.data();
  view_.instruction_count = instructions_.size();
  view_.spinloop_regions = regions_.empty() ? nullptr : regions_.data();
  view_.spinloop_region_count = regions_.size();
}

FunctionHandle StaticTableBuilder::add_function(const FunctionInput& function) {
  functions_.push_back(function);
  return static_cast<FunctionHandle>(functions_.size() - 1);
}

RegionHandle StaticTableBuilder::add_region(const RegionInput& region) {
  regions_.push_back(region);
  return static_cast<RegionHandle>(regions_.size() - 1);
}

void StaticTableBuilder::add_allocation(const AllocationInput& allocation) {
  allocations_.push_back(allocation);
}

void StaticTableBuilder::add_instruction(const InstructionInput& instruction) {
  instructions_.push_back(instruction);
}

support::Status StaticTableBuilder::build(StaticTableStorage* out,
                                          std::uint32_t target_id) const {
  // Functions first: every other table's canonical key contains a function
  // identifier, so nothing else can be ordered until these are.
  std::vector<std::uint32_t> function_order(functions_.size());
  for (std::size_t i = 0; i < functions_.size(); ++i) {
    function_order[i] = static_cast<std::uint32_t>(i);
  }
  std::sort(function_order.begin(), function_order.end(),
            [this, target_id](std::uint32_t a, std::uint32_t b) {
              return function_before(functions_[a], functions_[b], target_id);
            });

  std::vector<std::uint32_t> function_id_of_handle(functions_.size(), 0);
  for (std::size_t i = 0; i < function_order.size(); ++i) {
    function_id_of_handle[function_order[i]] = static_cast<std::uint32_t>(i);
    if (i > 0 &&
        functions_[function_order[i]].name == functions_[function_order[i - 1]].name &&
        effective_function_target(functions_[function_order[i]], target_id) ==
            effective_function_target(functions_[function_order[i - 1]], target_id)) {
      return integrity("two functions have the same name and target " +
                       functions_[function_order[i]].name +
                       ", so their canonical order is not a function of their content");
    }
  }

  std::vector<AllocationInput> allocations = allocations_;
  std::sort(allocations.begin(), allocations.end(), allocation_before);
  for (std::size_t i = 1; i < allocations.size(); ++i) {
    if (allocation_same(allocations[i], allocations[i - 1])) {
      return integrity("two allocations have the same space, base and length, so their canonical "
                       "order is not a function of their content");
    }
  }

  // Regions carry their function's canonical identifier before they are sorted,
  // because that identifier is the first component of their key.
  std::vector<SpinloopRegion> regions;
  regions.reserve(regions_.size());
  std::vector<std::uint32_t> region_key_of_handle(regions_.size(), 0);
  for (std::size_t i = 0; i < regions_.size(); ++i) {
    const RegionInput& input = regions_[i];
    if (input.function >= functions_.size()) {
      return integrity(row_reference("spinloop region", i) + " names an unknown function handle");
    }
    SpinloopRegion region;
    region.function_id = function_id_of_handle[input.function];
    region.entry_pc = input.entry_pc;
    region.exit_test_pc = input.exit_test_pc;
    region.back_edge_pc = input.back_edge_pc;
    region.operand_count = input.operand_count;
    regions.push_back(region);
  }
  std::vector<std::uint32_t> region_order(regions.size());
  for (std::size_t i = 0; i < regions.size(); ++i) {
    region_order[i] = static_cast<std::uint32_t>(i);
  }
  std::sort(region_order.begin(), region_order.end(),
            [&regions](std::uint32_t a, std::uint32_t b) {
              return region_key_before(regions[a], regions[b]);
            });
  std::vector<SpinloopRegion> ordered_regions;
  ordered_regions.reserve(regions.size());
  for (std::size_t i = 0; i < region_order.size(); ++i) {
    region_key_of_handle[region_order[i]] = static_cast<std::uint32_t>(i);
    if (i > 0 && region_key_same(regions[region_order[i]], regions[region_order[i - 1]])) {
      return integrity("two spinloop regions have the same function and program counters");
    }
    ordered_regions.push_back(regions[region_order[i]]);
  }
  if (ordered_regions.size() > kNoSpinloopRegion) {
    return integrity("the region table has more rows than a spinloop_region field can name");
  }

  // Instructions last, since their key needs the function order and their
  // spinloop_region field needs the region order.
  std::vector<StaticInstruction> instructions;
  std::vector<RawWord> raw_words;
  std::vector<std::uint32_t> instruction_order(instructions_.size());
  instructions.reserve(instructions_.size());
  raw_words.reserve(instructions_.size());
  std::vector<StaticInstruction> resolved;
  resolved.reserve(instructions_.size());
  for (std::size_t i = 0; i < instructions_.size(); ++i) {
    const InstructionInput& input = instructions_[i];
    if (input.function >= functions_.size()) {
      return integrity(row_reference("instruction", i) + " names an unknown function handle");
    }
    if (input.region != kNoRegionHandle && input.region >= regions_.size()) {
      return integrity(row_reference("instruction", i) + " names an unknown region handle");
    }
    StaticInstruction row = input.row;
    row.function_id = function_id_of_handle[input.function];
    row.spinloop_region = input.region == kNoRegionHandle
                              ? kNoSpinloopRegion
                              : static_cast<std::uint16_t>(region_key_of_handle[input.region]);
    resolved.push_back(row);
    instruction_order[i] = static_cast<std::uint32_t>(i);
  }
  std::sort(instruction_order.begin(), instruction_order.end(),
            [&resolved](std::uint32_t a, std::uint32_t b) {
              if (resolved[a].function_id != resolved[b].function_id) {
                return resolved[a].function_id < resolved[b].function_id;
              }
              return resolved[a].pc_offset < resolved[b].pc_offset;
            });
  for (std::size_t i = 0; i < instruction_order.size(); ++i) {
    const std::uint32_t source = instruction_order[i];
    if (i > 0) {
      const StaticInstruction& previous = instructions.back();
      if (previous.function_id == resolved[source].function_id &&
          previous.pc_offset == resolved[source].pc_offset) {
        return integrity("two instruction rows share function " +
                         std::to_string(previous.function_id) + " program counter " +
                         std::to_string(previous.pc_offset));
      }
    }
    instructions.push_back(resolved[source]);
    raw_words.push_back(instructions_[source].raw);
  }

  // The function rows, with the instruction range each function owns. The
  // range is contiguous because the instruction table is sorted by function
  // first, which is the property the header's two count fields rest on.
  std::vector<FunctionRow> function_rows;
  std::vector<std::uint32_t> name_offsets;
  std::vector<std::uint32_t> name_lengths;
  std::string name_blob;
  function_rows.reserve(functions_.size());
  for (std::size_t i = 0; i < function_order.size(); ++i) {
    const FunctionInput& input = functions_[function_order[i]];
    FunctionRow row;
    row.function_id = static_cast<std::uint32_t>(i);
    row.name = std::string_view();
    row.instruction_first = 0;
    row.instruction_count = 0;
    row.register_count = input.register_count;
    row.shared_bytes = input.shared_bytes;
    row.target_id = input.target_id == 0 ? target_id : input.target_id;
    for (std::size_t r = 0; r < instructions.size(); ++r) {
      if (instructions[r].function_id != row.function_id) {
        continue;
      }
      if (row.instruction_count == 0) {
        row.instruction_first = static_cast<std::uint32_t>(r);
      }
      ++row.instruction_count;
    }
    name_offsets.push_back(static_cast<std::uint32_t>(name_blob.size()));
    name_lengths.push_back(static_cast<std::uint32_t>(input.name.size()));
    name_blob += input.name;
    function_rows.push_back(row);
  }

  std::vector<AllocationRow> allocation_rows;
  allocation_rows.reserve(allocations.size());
  for (std::size_t i = 0; i < allocations.size(); ++i) {
    AllocationRow row;
    row.allocation_id = static_cast<std::uint32_t>(i);
    row.space = allocations[i].space;
    row.logical_base = allocations[i].logical_base;
    row.length = allocations[i].length;
    row.mapping_kind = allocations[i].mapping_kind;
    row.page_class = allocations[i].page_class;
    allocation_rows.push_back(row);
  }

  out->adopt(std::move(function_rows), std::move(allocation_rows), std::move(instructions),
             std::move(ordered_regions), std::move(raw_words), std::move(name_blob),
             std::move(name_offsets), std::move(name_lengths), target_id);
  return validate_static_tables(out->tables(), out->raw_words(), target_id);
}

support::Status validate_static_tables(const StaticTables& tables,
                                       const std::vector<RawWord>& raw_words,
                                       std::uint32_t target_id) {
  for (std::size_t i = 0; i < tables.function_count; ++i) {
    const FunctionRow& row = tables.functions[i];
    if (row.function_id != i) {
      return integrity(row_reference("function", i) + " states function_id " +
                       std::to_string(row.function_id));
    }
    if (!has_control_decoder(row.target_id)) {
      return support::Status::error(
          ids::kDecoderUnavailable,
          row_reference("function", i) + " names target " +
              std::to_string(row.target_id) +
              ", which has no registered control decoder");
    }
    if (row.instruction_count != 0) {
      const std::uint64_t last =
          static_cast<std::uint64_t>(row.instruction_first) + row.instruction_count;
      if (last > tables.instruction_count) {
        return integrity(row_reference("function", i) +
                         " names instruction rows past the end of the instruction table");
      }
    }
  }
  for (std::size_t i = 0; i < tables.allocation_count; ++i) {
    const AllocationRow& row = tables.allocations[i];
    if (row.allocation_id != i) {
      return integrity(row_reference("allocation", i) + " states allocation_id " +
                       std::to_string(row.allocation_id));
    }
    if (static_cast<std::uint8_t>(row.space) > static_cast<std::uint8_t>(MemorySpace::Surface)) {
      return reserved(row_reference("allocation", i) + ": space is out of its stated set");
    }
    if (static_cast<std::uint8_t>(row.mapping_kind) >
        static_cast<std::uint8_t>(AllocationMappingKind::ModuleGlobal)) {
      return reserved(row_reference("allocation", i) +
                      ": mapping kind is out of its stated set");
    }
    if (static_cast<std::uint8_t>(row.page_class) >
        static_cast<std::uint8_t>(AllocationPageClass::Page512MiB)) {
      return reserved(row_reference("allocation", i) +
                      ": page class is out of its stated set");
    }
  }

  for (std::size_t i = 0; i < tables.instruction_count; ++i) {
    const support::Status status = validate_instruction_fields(
        tables.instructions[i], i, tables.function_count, tables.spinloop_region_count);
    if (!status.is_ok()) {
      return status;
    }
  }

  // The instruction table's own order, which nothing above constrains: those
  // checks read one row at a time. spec-01 s.8 requires canonical ordering to be
  // a function of content, so that two producers observing one program emit
  // identical tables, and build() delivers that by sorting on
  // (function_id, pc_offset) and refusing two rows that share the pair. Stating
  // the same invariant here is what keeps the reader from being weaker than the
  // writer it reads for: without it the reader accepts a file this project
  // cannot have produced, and find_row, which resolves a spinloop region
  // through that pair, answers a repeated key with whichever row it reaches
  // first.
  //
  // Strict ascent over adjacent rows is the whole of it, and it is one check and
  // not two. A repeated pair fails this comparison exactly as an inverted pair
  // does, since equal keys do not ascend, so the no-duplicate half needs no
  // statement of its own; and ascent between neighbours makes the sequence
  // strictly increasing, so the pair is refused anywhere in the table and not
  // only between neighbours.
  for (std::size_t i = 1; i < tables.instruction_count; ++i) {
    const StaticInstruction& previous = tables.instructions[i - 1];
    const StaticInstruction& row = tables.instructions[i];
    const bool ascends =
        previous.function_id < row.function_id ||
        (previous.function_id == row.function_id && previous.pc_offset < row.pc_offset);
    if (!ascends) {
      return integrity(row_reference("instruction", i) + " is out of canonical order: function " +
                       std::to_string(row.function_id) + " program counter " +
                       std::to_string(row.pc_offset) + " does not come after function " +
                       std::to_string(previous.function_id) + " program counter " +
                       std::to_string(previous.pc_offset) + " of the row before it");
    }
  }

  // The function ranges against the instruction rows they name. The bound check
  // above only says a range ends inside the table, which leaves a file free to
  // shift a range, shorten it, or overlap two of them; spec-01 s.4.3 requires
  // more than that, and the instruction row carries function_id, so the whole
  // of it is decidable here rather than only the weaker property over the
  // ranges alone.
  //
  // The property is that the range of function i is exactly the set of
  // instruction rows naming function i, which is the reader's statement of the
  // canonical order the writer produces: the instruction table is sorted by
  // function first, so a function's rows are contiguous. The two loops are its
  // two halves. A row can name only one function, so the first loop also makes
  // the ranges disjoint, and the second makes them cover the table; that is why
  // there is no third loop over the ranges themselves.
  //
  // Both indexings are in range: the first from the bound check above, the
  // second because validate_instruction_fields has just rejected every
  // function_id that is not a row of the function table.
  for (std::size_t i = 0; i < tables.function_count; ++i) {
    const FunctionRow& function = tables.functions[i];
    for (std::uint32_t offset = 0; offset < function.instruction_count; ++offset) {
      const std::size_t at = function.instruction_first + offset;
      if (tables.instructions[at].function_id != i) {
        return integrity(row_reference("function", i) + " names " + row_reference("instruction", at) +
                         ", which belongs to function " +
                         std::to_string(tables.instructions[at].function_id));
      }
    }
  }
  for (std::size_t i = 0; i < tables.instruction_count; ++i) {
    const FunctionRow& owner = tables.functions[tables.instructions[i].function_id];
    const std::uint64_t last =
        static_cast<std::uint64_t>(owner.instruction_first) + owner.instruction_count;
    if (i < owner.instruction_first || i >= last) {
      return integrity(row_reference("instruction", i) + " belongs to function " +
                       std::to_string(tables.instructions[i].function_id) +
                       ", whose instruction range [" + std::to_string(owner.instruction_first) +
                       ", " + std::to_string(last) + ") does not hold it");
    }
  }

  const support::Status regions = validate_regions(tables);
  if (!regions.is_ok()) {
    return regions;
  }

  if (!has_control_decoder(target_id)) {
    return support::Status::error(
        ids::kDecoderUnavailable,
        "target " + std::to_string(target_id) +
            " has no registered control decoder");
  }

  // Last, and only after every structural check above has passed. The target
  // registry owns the raw-word layout; the semantic row remains common.
  for (std::size_t i = 0; i < raw_words.size() && i < tables.instruction_count; ++i) {
    const StaticInstruction& row = tables.instructions[i];
    const FunctionRow& owner = tables.functions[row.function_id];
    const RawWord& raw = raw_words[i];
    ControlFields stored;
    stored.stall_count = row.stall_count;
    stored.yield_encoded = row.yield_encoded;
    stored.write_barrier = row.write_barrier;
    stored.read_barrier = row.read_barrier;
    stored.wait_mask = row.wait_mask;
    stored.reuse_mask = row.reuse_mask;
    const support::Status control = validate_control_word(
        owner.target_id, raw, stored, row_reference("instruction", i));
    if (!control.is_ok()) {
      return control;
    }
  }
  return support::Status::ok();
}

AllocationStatistics scan_allocation_statistics(const StaticTables& tables) {
  AllocationStatistics stats = {};
  stats.rows = tables.allocation_count;
  for (std::size_t i = 0; i < tables.allocation_count; ++i) {
    switch (tables.allocations[i].mapping_kind) {
      case AllocationMappingKind::Unknown: ++stats.mapping_unknown; break;
      case AllocationMappingKind::Device: ++stats.mapping_device; break;
      case AllocationMappingKind::Managed: ++stats.mapping_managed; break;
      case AllocationMappingKind::ModuleGlobal: ++stats.mapping_module_global; break;
    }
    switch (tables.allocations[i].page_class) {
      case AllocationPageClass::Unknown: ++stats.page_unknown; break;
      case AllocationPageClass::Page4KiB: ++stats.page_4kib; break;
      case AllocationPageClass::Page64KiB: ++stats.page_64kib; break;
      case AllocationPageClass::Page2MiB: ++stats.page_2mib; break;
      case AllocationPageClass::Page512MiB: ++stats.page_512mib; break;
    }
  }
  return stats;
}

}  // namespace trace
}  // namespace nvarchsim
