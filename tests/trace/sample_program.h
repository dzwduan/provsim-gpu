#ifndef NVARCHSIM_TESTS_TRACE_SAMPLE_PROGRAM_H
#define NVARCHSIM_TESTS_TRACE_SAMPLE_PROGRAM_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "support/status.h"
#include "trace/static_tables.h"
#include "trace/v1_writer.h"

// One valid program, described once and used by every subject in this
// directory: the canonical-order test builds it twice in two orders, the writer
// test encodes it, the reader test reads it back, and the twelve fixtures are
// single-byte mutations of the container it produces. A second program written
// per subject would let a subject pass against a program only it accepts.
//
// The description names functions and regions by their position in the lists
// below and never by an identifier, because an identifier is what canonical
// order assigns and a description that stated one would be asserting the answer.
//
// It is small and it is not uniform: three functions whose canonical order is
// none of the orders they are listed in, allocations in two memory spaces, a
// spinloop region with a poll load and a release site, predicated and
// unpredicated rows, and rows with zero, one and two destinations. A program
// whose rows were all alike would leave a field that is never anything but its
// default indistinguishable from a field that is never written.

namespace nvarchsim {
namespace test {

// The instruction belongs to no spinloop region.
constexpr std::size_t kNoSampleRegion = static_cast<std::size_t>(-1);

struct SampleRegion {
  std::size_t function;  // index into SampleProgram::functions
  std::uint32_t entry_pc;
  std::uint32_t exit_test_pc;
  std::uint32_t back_edge_pc;
  std::uint8_t operand_count;
};

struct SampleInstruction {
  std::size_t function;  // index into SampleProgram::functions
  std::size_t region;    // index into SampleProgram::regions, or kNoSampleRegion
  trace::StaticInstruction row;  // function_id and spinloop_region are the builder's to write
};

struct SampleProgram {
  std::vector<trace::FunctionInput> functions;
  std::vector<trace::AllocationInput> allocations;
  std::vector<SampleRegion> regions;
  std::vector<SampleInstruction> instructions;
};

const SampleProgram& sample_program();

// The raw word a row's control fields imply, with the twenty control bits
// placed one at a time at the absolute positions DR-0023 fixes and the low 105
// bits carrying an unrelated pattern. It does not call the extractor's composer:
// a container whose raw words came from the encoder under test would make the
// round trip of spec-01 s.6.3 an identity on both sides.
trace::RawWord sample_raw_word(const trace::StaticInstruction& row, std::uint64_t payload);

// The pattern the row at instruction index i carries below bit 105.
std::uint64_t sample_raw_payload(std::size_t instruction_index);

// A permutation of [0, count) named by seed. Seed 0 is the identity, so a
// caller can ask for the order the description lists. Fisher-Yates over a
// generator stated here, rather than std::shuffle, so that the order a failure
// saw is reproducible from the seed alone on any standard library.
std::vector<std::size_t> sample_permutation(std::size_t count, unsigned seed);

// Adds every row of a program to a builder, visiting each of the four tables in
// the order sample_permutation names, and builds. Two seeds that produce
// different orders must produce the same tables; that is AC-2, and it is why
// the shuffle is over the input and not over the result.
//
// The program is a parameter so that a subject can copy the sample, break one
// thing in it, and see which rejection that one thing produces.
support::Status build_statics(const SampleProgram& program, unsigned seed,
                              trace::StaticTableStorage* out,
                              std::uint32_t target_id = trace::kTargetSm89);

support::Status build_sample_statics(
    unsigned seed, trace::StaticTableStorage* out,
    std::uint32_t target_id = trace::kTargetSm89);

// The instruction row a (function name, program counter) pair names, looked up
// through the built tables rather than assumed, because the identifier is what
// canonical order decides.
std::uint32_t sample_static_id(const trace::StaticTables& tables, const char* function_name,
                               std::uint32_t pc_offset);

// The dynamic side of the sample: two launches over four warps in two CTAs,
// with the warps interleaved so that identity has to be carried across records,
// and memcpys on both sides of them. Written against the built tables, since
// every identifier an event carries is one the tables assigned.
//
// The events are the same under every seed: they name rows by identifier, and
// an identifier is a function of content, so a stream built against one seed's
// tables is the stream every seed's tables describe.
std::vector<trace::V1Event> sample_events(const trace::StaticTables& tables,
                                          std::vector<trace::WarpKey>* warp_keys);

// The whole sample container, statics and events, ready to write.
support::Status build_sample_request(unsigned seed, trace::StaticTableStorage* statics,
                                     trace::V1WriteRequest* request,
                                     std::uint32_t target_id = trace::kTargetSm89);

}  // namespace test
}  // namespace nvarchsim

#endif  // NVARCHSIM_TESTS_TRACE_SAMPLE_PROGRAM_H
