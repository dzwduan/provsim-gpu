#ifndef NVARCHSIM_TRACE_STATIC_TABLES_H
#define NVARCHSIM_TRACE_STATIC_TABLES_H

#include <cstdint>
#include <string>
#include <vector>

#include "support/status.h"
#include "support/toolchain.h"
#include "trace/control_types.h"
#include "trace/target.h"
#include "trace/trace_seam.h"

// The four static tables of spec-01 s.3.2, their canonical order, and the
// validation both the producer and the reader run over them.
//
// Canonical order is a property of the schema and not of an encoding, and it is
// a function of content: the sort key is derived from a row's own fields and
// never from arrival order, file order or a counter. That is DR-0011's
// requirement, and it is what lets a dense identifier be a row index the
// dynamic section can reference.
//
// A producer therefore names rows by a handle while it observes them and never
// by an identifier. build() sorts, assigns the identifiers, and rewrites every
// handle into the identifier its row landed on. A producer that assigned
// identifiers as it went would be recording its own discovery order, which is
// exactly what two producers of the same program are required not to disagree
// about.

namespace nvarchsim {
namespace trace {

// A producer's arrival-order name for a row. Not an identifier: it is valid
// only against the builder that issued it and never appears in a container.
using FunctionHandle = std::uint32_t;
using RegionHandle = std::uint32_t;

constexpr RegionHandle kNoRegionHandle = 0xFFFFFFFFu;
constexpr std::uint16_t kNoSpinloopRegion = 0xFFFFu;
constexpr std::uint32_t kNoBranchTarget = 0xFFFFFFFFu;

struct FunctionInput {
  std::string name;
  std::uint32_t register_count;
  std::uint32_t shared_bytes;
  std::uint32_t target_id = 0;  // zero inherits StaticTableBuilder::build's target
};

struct AllocationInput {
  MemorySpace space;
  std::uint64_t logical_base;  // logical, never a device virtual address
  std::uint64_t length;
  AllocationMappingKind mapping_kind = AllocationMappingKind::Unknown;
  AllocationPageClass page_class = AllocationPageClass::Unknown;
};

struct AllocationStatistics {
  std::uint64_t rows;
  std::uint64_t mapping_unknown;
  std::uint64_t mapping_device;
  std::uint64_t mapping_managed;
  std::uint64_t mapping_module_global;
  std::uint64_t page_unknown;
  std::uint64_t page_4kib;
  std::uint64_t page_64kib;
  std::uint64_t page_2mib;
  std::uint64_t page_512mib;
};

// The row as the producer decoded it, plus the two things the schema does not
// carry: the function it belongs to and the region it is in, both by handle,
// and the raw word the v1 encoding stores so that spec-01 s.6.3 can compare
// against it. row.function_id and row.spinloop_region are written by build()
// and whatever the producer put in them is discarded.
struct InstructionInput {
  FunctionHandle function;
  RegionHandle region;  // kNoRegionHandle when the row is in no region
  StaticInstruction row;
  RawWord raw;
};

struct RegionInput {
  FunctionHandle function;
  std::uint32_t entry_pc;
  std::uint32_t exit_test_pc;
  std::uint32_t back_edge_pc;
  std::uint8_t operand_count;
};

// The four tables in canonical order, owning their storage. StaticTables is a
// view over it and stays valid as long as this object does.
class StaticTableStorage {
 public:
  StaticTableStorage();

  // Fixed in place, and not because copying is expensive. Every FunctionRow's
  // name is a view into name_blob_, and moving a string short enough to live in
  // the string object itself relocates the characters, so a moved copy would
  // publish views into the object that was moved from.
  StaticTableStorage(const StaticTableStorage&) = delete;
  StaticTableStorage& operator=(const StaticTableStorage&) = delete;

  const StaticTables& tables() const { return view_; }

  // The v1 encoding's field, kept beside the schema rather than inside it:
  // StaticInstruction has no raw_word member and that absence is what stops a
  // second decoder appearing above this layer. Index by instruction row.
  const std::vector<RawWord>& raw_words() const { return raw_words_; }

  const std::string& name_blob() const { return name_blob_; }
  std::uint32_t name_offset(std::size_t function_index) const;
  std::uint32_t name_length(std::size_t function_index) const;

  // Installs rows that are already in canonical order, and republishes the
  // views. The v1 reader is the caller: a container's rows are in canonical
  // order by the time they are written, and the reader checks that each
  // identifier equals its row index, so re-deriving the order here would
  // discard the check rather than perform it.
  void adopt(std::vector<FunctionRow> functions, std::vector<AllocationRow> allocations,
             std::vector<StaticInstruction> instructions, std::vector<SpinloopRegion> regions,
             std::vector<RawWord> raw_words, std::string name_blob,
             std::vector<std::uint32_t> name_offsets, std::vector<std::uint32_t> name_lengths,
             std::uint32_t target_id);

 private:
  friend class StaticTableBuilder;

  // Rebuilds view_ and the function name views after the vectors are filled.
  void republish();

  std::vector<FunctionRow> functions_;
  std::vector<AllocationRow> allocations_;
  std::vector<StaticInstruction> instructions_;
  std::vector<SpinloopRegion> regions_;
  std::vector<RawWord> raw_words_;
  std::vector<std::uint32_t> name_offsets_;
  std::vector<std::uint32_t> name_lengths_;
  std::string name_blob_;
  std::uint32_t target_id_;
  StaticTables view_;
};

class StaticTableBuilder {
 public:
  FunctionHandle add_function(const FunctionInput& function);
  RegionHandle add_region(const RegionInput& region);
  void add_allocation(const AllocationInput& allocation);
  void add_instruction(const InstructionInput& instruction);

  // Sorts by content, assigns the dense identifiers, resolves the handles and
  // runs validate_static_tables over the result. A producer cannot build a
  // container the reader would reject, which is deliberate: the twelve fixtures
  // of spec-01 section 5 are byte mutations of a valid container, and a writer
  // able to emit a malformed one would give the reader's fixtures a second
  // opinion about validity to test instead of the reader.
  support::Status build(StaticTableStorage* out,
                        std::uint32_t target_id) const;

 private:
  std::vector<FunctionInput> functions_;
  std::vector<AllocationInput> allocations_;
  std::vector<InstructionInput> instructions_;
  std::vector<RegionInput> regions_;
};

// Everything spec-01 section 5 assigns to the static section, over the decoded
// form. One implementation with two callers, the builder above and the v1
// reader, because a producer and a reader that disagreed about validity would
// produce containers only one of them accepts.
//
// The order inside is fixed and is part of the contract: the structural range
// checks run before the raw-word comparison, so an out-of-range field cannot be
// reported as the mismatch it also necessarily produces. spec-01 section 5.
//
// raw_words may be empty, in which case the round trip is skipped and only the
// structural checks run. Nothing in this project calls it that way; the
// parameter exists because a future encoding that does not store a raw word
// would still owe every other check here.
support::Status validate_static_tables(const StaticTables& tables,
                                       const std::vector<RawWord>& raw_words,
                                       std::uint32_t target_id);

AllocationStatistics scan_allocation_statistics(const StaticTables& tables);

}  // namespace trace
}  // namespace nvarchsim

#endif  // NVARCHSIM_TRACE_STATIC_TABLES_H
