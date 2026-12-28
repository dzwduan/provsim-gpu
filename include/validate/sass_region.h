#ifndef NVARCHSIM_VALIDATE_SASS_REGION_H
#define NVARCHSIM_VALIDATE_SASS_REGION_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "support/status.h"
#include "support/toolchain.h"

// spec-07 section 2: "every microbenchmark is validated by reading its SASS,
// not its CUDA source, and the SASS is stored with the result".
//
// This reads a `cuobjdump -sass` listing and answers two questions about one
// kernel in it. Both are questions about the region the measurement is over,
// and the region is delimited by the measurement itself: the two `CS2R` reads
// of `SR_CLOCKLO` that `clock64()` compiles to are the same two instructions
// whose difference the harness reports, so nothing outside the listing has to
// be trusted to say where the region starts and stops.
//
//     /*0180*/  CS2R R4, SR_CLOCKLO ;      <- t0, not counted
//     /*0190*/  FFMA R6, R6, R7, R8 ;      |
//     /*01a0*/  FFMA R6, R6, R7, R8 ;      |  the region, counted
//     ...                                 |
//     /*0400*/  CS2R R2, SR_CLOCKLO ;      <- t1, not counted
//
// The first question is region elimination. A compiler that deleted the region,
// or hoisted half of it out of the loop, changes the number of instructions
// between those two reads; the row manifest records that number per
// architecture and a run that disagrees fails rather than reporting a value
// taken through a region that is no longer the one the manifest describes.
//
// The second is the region's own control bits. The stall counter is set by the
// compiler to the producer's latency minus the instructions it scheduled in
// between (spec-04 section 5), so a dependent chain's issue cadence is stated in
// the binary before anything runs. That makes the counters an expected value
// for the measurement that is independent of the model and of any latency table
// this project ships.

namespace nvarchsim {
namespace validate {

// One disassembled instruction. `encoding_high` is zero and `encoded` false
// when the listing carried no encoding words for it, which is how a listing
// produced with a tool option that suppresses them is told apart from one whose
// control region happens to be zero.
struct SassInstruction {
  std::string address;  // the hex offset the listing prints, without 0x
  std::string text;     // opcode and operands, without the trailing semicolon
  std::uint64_t encoding_low;
  std::uint64_t encoding_high;
  bool encoded;
  std::size_t line;  // 1-based line of the listing this came from
};

// The instructions strictly between the two clock reads, with the reads
// themselves reported separately so a caller can name them in a failure.
//
// The two addresses are the reads' own, and they are what delimits the region
// in execution order rather than in the listing. The distinction matters for a
// region that calls: `instructions` holds what lies between the two reads in
// address order, so a subroutine the region calls is not in it -- the toolchain
// places a local subroutine after the function's straight-line code, past the
// second read -- while the hardware's clock difference charges for every
// instruction the warp ran between the two reads, the subroutine's included. A
// consumer that wants the same quantity the hardware measured has to follow
// execution from one address to the other, which is what these two are for.
struct SassRegion {
  std::string architecture;  // "sm_89", as the listing spells it
  std::string function;      // the Function: line that matched
  std::vector<SassInstruction> instructions;
  std::size_t begin_line;      // the line of the first clock read
  std::size_t end_line;        // the line of the second
  std::string begin_address;   // the first read's hex offset, without 0x
  std::string end_address;     // the second read's
};

// `symbol` matches a function whose listed name contains it. Two matches in one
// architecture is an error rather than a choice: a listing with both
// `probe_chain` and `probe_chain_wide` in it would otherwise silently measure
// whichever came first.
//
// NVSIM-E-REGION-NOT-DELIMITED when the architecture is absent from the
// listing, the symbol matches no function or more than one, or the matched
// function does not hold exactly two clock reads.
support::Status extract_sass_region(const std::string& listing, const std::string& architecture,
                                    const std::string& symbol, SassRegion* out);

// NVSIM-E-REGION-INSTRUCTIONS-CHANGED when the count differs from `declared`.
// The detail states both numbers, so the manifest can be corrected from the
// failure without a second run.
support::Status check_region_instructions(const SassRegion& region, std::size_t declared);

// The cycles the region's own control bits predict for one pass, for a single
// resident warp with no other warp to interleave: the sum of the effective
// stall of each instruction over the part of the region that repeats. This is
// spec-04 section 5's rule as model::effective_stall applies it, over the
// counters the compiler set in this binary, and it is the expected value for a
// dependent-chain row.
//
// One pass is one pass through the loop, not through the listing. The repeated
// part is the one backward branch and everything from its target; a region with
// no backward branch is itself one pass, and a region with two of them is
// NVSIM-E-REGION-NOT-DELIMITED, because a listing with two loops in it does not
// say which one the kernel counted passes of.
//
// It is a prediction about issue cadence and nothing else. It says nothing
// about a region whose instructions wait on a dependence counter rather than on
// the stall field -- a memory row, a tensor row -- and a caller that applies it
// to one is reading a number that does not describe it. NVSIM-E-REGION-NOT-
// DELIMITED when the listing carried no encoding words to read the counters
// from.
support::Status region_predicted_cycles(const SassRegion& region, std::uint64_t* out);

}  // namespace validate
}  // namespace nvarchsim

#endif  // NVARCHSIM_VALIDATE_SASS_REGION_H
