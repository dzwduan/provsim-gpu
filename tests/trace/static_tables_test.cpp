// Subject: the four static tables are canonical as a function of content, and
// the cross-table references either resolve or are named.
//
// The two producers here differ in the order they observe the program, which is
// what AC-2 asks for and what the shuffle in sample_program.cpp performs on the
// input. Shuffling the result instead would compare a sort against itself, and
// the checks below therefore start by asserting that the orders really do
// differ before comparing anything the builder produced from them.

#include <cstdint>
#include <string>
#include <vector>

#include "check.h"
#include "conformance.h"
#include "sample_program.h"
#include "support/diagnostic.h"
#include "trace/static_tables.h"
#include "trace/trace_seam.h"

using nvarchsim::support::Status;
using nvarchsim::test::Failures;
using nvarchsim::test::SampleProgram;
using nvarchsim::test::sample_program;
using nvarchsim::test::sample_raw_payload;
using nvarchsim::test::sample_raw_word;
using nvarchsim::trace::StaticTables;
using nvarchsim::trace::StaticTableStorage;

namespace ids = nvarchsim::support::diagnostic_id;

namespace {

std::string status_text(const Status& status) {
  if (status.is_ok()) {
    return "ok";
  }
  return std::string(status.identifier()) + ": " + status.detail();
}

std::string order_text(const std::vector<std::size_t>& order) {
  std::string text;
  for (std::size_t i = 0; i < order.size(); ++i) {
    if (i != 0) {
      text += " ";
    }
    text += std::to_string(order[i]);
  }
  return text;
}

// Which row of the description a canonical instruction row came from, found by
// the pair that identifies it in both forms. Used to check that the raw words
// followed their rows through the sort rather than staying where they arrived.
std::size_t description_index_of(const StaticTables& tables, std::size_t row_index) {
  const SampleProgram& program = sample_program();
  const nvarchsim::trace::StaticInstruction& row = tables.instructions[row_index];
  const std::string_view function_name = tables.functions[row.function_id].name;
  for (std::size_t i = 0; i < program.instructions.size(); ++i) {
    if (program.instructions[i].row.pc_offset != row.pc_offset) {
      continue;
    }
    if (program.functions[program.instructions[i].function].name == function_name) {
      return i;
    }
  }
  return program.instructions.size();
}

bool raw_words_equal(const nvarchsim::trace::RawWord& a, const nvarchsim::trace::RawWord& b) {
  for (std::size_t i = 0; i < sizeof(a.byte); ++i) {
    if (a.byte[i] != b.byte[i]) {
      return false;
    }
  }
  return true;
}

// AC-2, the positive half: the same program observed in different orders.
void check_canonical_across_orders(Failures& failures) {
  const unsigned seeds[4] = {0, 1, 7, 4099};
  StaticTableStorage reference;
  const Status built = nvarchsim::test::build_sample_statics(seeds[0], &reference);
  NVARCHSIM_CHECK_MSG(failures, built.is_ok(), status_text(built));
  if (!built.is_ok()) {
    return;
  }

  const std::size_t instruction_count = sample_program().instructions.size();
  for (std::size_t s = 1; s < 4; ++s) {
    const std::vector<std::size_t> order =
        nvarchsim::test::sample_permutation(instruction_count, seeds[s]);
    const std::vector<std::size_t> reference_order =
        nvarchsim::test::sample_permutation(instruction_count, seeds[0]);
    NVARCHSIM_CHECK_MSG(failures, order != reference_order,
                        "seed " + std::to_string(seeds[s]) + " observes the same order as seed " +
                            std::to_string(seeds[0]) + ": " + order_text(order));

    StaticTableStorage other;
    const Status status = nvarchsim::test::build_sample_statics(seeds[s], &other);
    NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status_text(status));
    if (!status.is_ok()) {
      continue;
    }
    std::string difference;
    NVARCHSIM_CHECK_MSG(
        failures, nvarchsim::test::statics_equal(reference.tables(), other.tables(), &difference),
        "seed " + std::to_string(seeds[s]) + " against seed " + std::to_string(seeds[0]) + ": " +
            difference);
    NVARCHSIM_CHECK_MSG(failures, reference.name_blob() == other.name_blob(),
                        "name blob differs: " + reference.name_blob() + " against " +
                            other.name_blob());
    NVARCHSIM_CHECK(failures, reference.raw_words().size() == other.raw_words().size());
    for (std::size_t i = 0; i < reference.raw_words().size() && i < other.raw_words().size(); ++i) {
      NVARCHSIM_CHECK_MSG(failures, raw_words_equal(reference.raw_words()[i], other.raw_words()[i]),
                          "raw word of instruction row " + std::to_string(i) + " differs under seed " +
                              std::to_string(seeds[s]));
    }
  }
}

// AC-2, the second half: the identifier a row lands on is a stated function of
// its content, so the expected positions are written out here rather than left
// to agree with whatever the builder produced.
void check_identifiers_follow_content(Failures& failures) {
  StaticTableStorage storage;
  const Status status = nvarchsim::test::build_sample_statics(3, &storage);
  NVARCHSIM_CHECK_MSG(failures, status.is_ok(), status_text(status));
  if (!status.is_ok()) {
    return;
  }
  const StaticTables& tables = storage.tables();

  const char* expected_names[3] = {"reduce_sum", "spin_consumer", "vector_add"};
  NVARCHSIM_CHECK(failures, tables.function_count == 3);
  for (std::size_t i = 0; i < tables.function_count && i < 3; ++i) {
    NVARCHSIM_CHECK_MSG(failures, tables.functions[i].name == expected_names[i],
                        "function row " + std::to_string(i) + " is " +
                            std::string(tables.functions[i].name));
    NVARCHSIM_CHECK(failures, tables.functions[i].function_id == i);
  }

  // Allocations sort by space first and base second, so the shared one is last
  // even though its base is the lowest.
  NVARCHSIM_CHECK(failures, tables.allocation_count == 3);
  if (tables.allocation_count == 3) {
    NVARCHSIM_CHECK(failures, tables.allocations[0].space == nvarchsim::trace::MemorySpace::Global &&
                                  tables.allocations[0].logical_base == 0x10000);
    NVARCHSIM_CHECK(failures, tables.allocations[1].space == nvarchsim::trace::MemorySpace::Global &&
                                  tables.allocations[1].logical_base == 0x20000);
    NVARCHSIM_CHECK(failures, tables.allocations[2].space == nvarchsim::trace::MemorySpace::Shared &&
                                  tables.allocations[2].logical_base == 0);
  }

  // The instruction table is sorted by function and then by program counter,
  // which is what makes a function's rows one contiguous range and the two
  // count fields of the function row meaningful.
  for (std::size_t i = 1; i < tables.instruction_count; ++i) {
    const nvarchsim::trace::StaticInstruction& previous = tables.instructions[i - 1];
    const nvarchsim::trace::StaticInstruction& row = tables.instructions[i];
    const bool ascending = previous.function_id < row.function_id ||
                           (previous.function_id == row.function_id &&
                            previous.pc_offset < row.pc_offset);
    NVARCHSIM_CHECK_MSG(failures, ascending,
                        "instruction rows " + std::to_string(i - 1) + " and " + std::to_string(i) +
                            " are not in canonical order");
  }
  for (std::size_t f = 0; f < tables.function_count; ++f) {
    const nvarchsim::trace::FunctionRow& function = tables.functions[f];
    std::uint32_t counted = 0;
    for (std::size_t i = 0; i < tables.instruction_count; ++i) {
      if (tables.instructions[i].function_id == f) {
        ++counted;
      }
    }
    NVARCHSIM_CHECK_MSG(failures, counted == function.instruction_count,
                        "function row " + std::to_string(f) + " claims " +
                            std::to_string(function.instruction_count) + " instruction rows and " +
                            std::to_string(counted) + " name it");
    for (std::uint32_t i = 0; i < function.instruction_count; ++i) {
      NVARCHSIM_CHECK(failures,
                      tables.instructions[function.instruction_first + i].function_id == f);
    }
  }

  // The region's index is what the poll load names, and neither is an arrival
  // ordinal: the release site names none at all.
  NVARCHSIM_CHECK(failures, tables.spinloop_region_count == 1);
  if (tables.spinloop_region_count == 1) {
    NVARCHSIM_CHECK(failures, tables.spinloop_regions[0].function_id == 1);
    NVARCHSIM_CHECK(failures, tables.spinloop_regions[0].exit_test_pc == 0x40);
  }
  for (std::size_t i = 0; i < tables.instruction_count; ++i) {
    const nvarchsim::trace::StaticInstruction& row = tables.instructions[i];
    if (row.spinloop_role == 4) {
      NVARCHSIM_CHECK(failures, row.spinloop_region == 0);
    }
    if (row.spinloop_role == 5) {
      NVARCHSIM_CHECK(failures, row.spinloop_region == nvarchsim::trace::kNoSpinloopRegion);
    }
  }

  // The raw words are a parallel array, so the sort has to carry them. A
  // builder that sorted the rows and left the words where they arrived passes
  // every check above and fails this one.
  for (std::size_t i = 0; i < tables.instruction_count; ++i) {
    const std::size_t source = description_index_of(tables, i);
    NVARCHSIM_CHECK(failures, source < sample_program().instructions.size());
    if (source >= sample_program().instructions.size()) {
      continue;
    }
    const nvarchsim::trace::RawWord expected =
        sample_raw_word(sample_program().instructions[source].row, sample_raw_payload(source));
    NVARCHSIM_CHECK_MSG(failures, raw_words_equal(storage.raw_words()[i], expected),
                        "instruction row " + std::to_string(i) +
                            " carries the raw word of description row other than " +
                            std::to_string(source));
  }
}

// One rejection: a copy of the sample with one thing changed.
void expect_rejection(Failures& failures, const SampleProgram& program, const char* identifier,
                      const char* first_end, const char* second_end, const char* what) {
  StaticTableStorage storage;
  const Status status = nvarchsim::test::build_statics(program, 0, &storage);
  if (status.is_ok()) {
    failures.record(__FILE__, __LINE__, what, "was accepted");
    return;
  }
  NVARCHSIM_CHECK_MSG(failures, std::string(status.identifier()) == identifier,
                      std::string(what) + ": " + status_text(status));
  NVARCHSIM_CHECK_MSG(failures, status.detail().find(first_end) != std::string::npos,
                      std::string(what) + ": detail does not name " + first_end + ": " +
                          status.detail());
  NVARCHSIM_CHECK_MSG(failures, status.detail().find(second_end) != std::string::npos,
                      std::string(what) + ": detail does not name " + second_end + ": " +
                          status.detail());
}

// AC-2, the negative half. Every one of these is a defect only the producer's
// surface can express: a container states its identifiers as row indices, so a
// duplicate key or an unresolvable handle cannot survive into a file to be
// caught by the reader's fixtures.
void check_canonical_order_rejections(Failures& failures) {
  {
    // Two rows with the same canonical key have no canonical order between
    // them, so the identifiers would depend on the sort's tie-breaking, which
    // is arrival order however it is spelled.
    SampleProgram program = sample_program();
    program.functions[2].name = "vector_add";
    expect_rejection(failures, program, ids::kIntegrity, "vector_add", "content",
                     "two functions with one name");
  }
  {
    SampleProgram program = sample_program();
    program.allocations[1] = program.allocations[2];
    expect_rejection(failures, program, ids::kIntegrity, "allocations", "content",
                     "two allocations with one placement");
  }
  {
    SampleProgram program = sample_program();
    program.instructions[1].row.pc_offset = program.instructions[0].row.pc_offset;
    expect_rejection(failures, program, ids::kIntegrity, "instruction rows", "program counter",
                     "two instruction rows at one program counter");
  }
}

// AC-2's cross-table references, from the other side.
void check_cross_reference_rejections(Failures& failures) {
  {
    SampleProgram program = sample_program();
    program.regions[0].entry_pc = 0x70;
    expect_rejection(failures, program, ids::kIntegrity, "entry_pc", "function",
                     "a region pc naming no row");
  }
  {
    // The pcs are scoped by the region's function, so a pc that names a row of
    // another function reaches the same check as one that names no row at all.
    SampleProgram program = sample_program();
    program.regions[0].function = 2;  // reduce_sum, which has no row at 0x40
    expect_rejection(failures, program, ids::kIntegrity, "exit_test_pc", "function",
                     "a region pc naming a row of another function");
  }
  {
    SampleProgram program = sample_program();
    program.regions[0].exit_test_pc = 0x50;  // the back edge, whose role is 3
    expect_rejection(failures, program, ids::kIntegrity, "exit_test_pc", "spinloop_role",
                     "an exit test whose row is not role 2");
  }
  {
    // The poll load is the only row that names the region, so demoting it
    // leaves a region whose exit test reads nothing the memory hierarchy
    // produces.
    SampleProgram program = sample_program();
    for (std::size_t i = 0; i < program.instructions.size(); ++i) {
      if (program.instructions[i].row.spinloop_role == 4) {
        program.instructions[i].row.spinloop_role = 1;
      }
    }
    expect_rejection(failures, program, ids::kIntegrity, "spinloop region row 0",
                     "spinloop_role is 4", "a region with no poll load");
  }
  {
    SampleProgram program = sample_program();
    for (std::size_t i = 0; i < program.instructions.size(); ++i) {
      if (program.instructions[i].row.spinloop_role == 5) {
        program.instructions[i].region = 0;
      }
    }
    expect_rejection(failures, program, ids::kIntegrity, "release site", "spinloop region",
                     "a release site naming a region");
  }
}

}  // namespace

int main() {
  Failures failures;
  check_canonical_across_orders(failures);
  check_identifiers_follow_content(failures);
  check_canonical_order_rejections(failures);
  check_cross_reference_rejections(failures);
  return failures.report("trace static tables");
}
