// Subject: spec-07 section 11's region-elimination row.
//
// The row is committed because the toolkit is the thing that changes underneath
// it. A compiler that deletes a measurement loop, hoists half of it out, or
// rotates it still produces a listing, a region and a number, and the number is
// wrong in the direction that makes the model look accurate. This project has
// already had that happen once: the first listing of the sub-core memory row
// held its eight loads and no backward branch at all, because the loaded values
// were unused and ptxas deleted the loop.
//
// What is checked here is the reader, over a listing that does not change:
// tests/fixtures/validate/region.sass. Eight functions in two architecture
// sections, one per shape the reader has to tell apart. The listing's own header
// records where its instructions and encoding words came from.
//
//     function              what the reader must say about it
//     -------------------   --------------------------------------------------
//     fixture_loop          sm_80: six instructions, one pass is the four from
//                           the branch target, 22 cycles
//     fixture_loop          sm_89: five instructions, 25 cycles. Same symbol,
//                           different section, so the architecture is read
//                           before the function and not after
//     fixture_flat_copy     no backward branch: the whole region is one pass
//     fixture_flat          the same name is a substring of fixture_flat_copy,
//                           so this symbol matches two functions and the reader
//                           refuses rather than measuring the first
//     fixture_two_loops     two backward branches: the listing does not say what
//                           one pass is
//     fixture_one_clock     one clock read: no region to take
//     fixture_bare          no encoding words: the control bits cannot be read,
//                           and that is not the same as a zero stall
//
// The two cycle counts are not transcribed from this reader. They are the sum of
// the stall counters the fixture's own header states, which were decoded by hand
// from the encoding words against the bit positions of spec-01 s.6.1, and 22 is
// also what the harness reported as the expected value for the original of this
// region when it ran on a800. A change to the decoder, to the effective-stall
// rule of spec-04 s.5, or to what this reader counts as one pass moves one of
// them and fails here.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#include "check.h"
#include "support/diagnostic.h"
#include "validate/sass_region.h"

using nvarchsim::support::Status;
using nvarchsim::test::Failures;
using nvarchsim::validate::SassRegion;
using nvarchsim::validate::check_region_instructions;
using nvarchsim::validate::extract_sass_region;
using nvarchsim::validate::region_predicted_cycles;

namespace {

bool read_file(const char* path, std::string* out) {
  std::FILE* file = std::fopen(path, "rb");
  if (file == nullptr) {
    return false;
  }
  char buffer[4096];
  std::size_t got = 0;
  while ((got = std::fread(buffer, 1, sizeof(buffer), file)) > 0) {
    out->append(buffer, got);
  }
  std::fclose(file);
  return true;
}

bool has_identifier(const Status& status, const char* identifier) {
  return !status.is_ok() && std::strcmp(status.identifier(), identifier) == 0;
}

// The region of one function, with its instruction count and its predicted
// cycles, so that a failure names the function rather than a line number.
void check_region(Failures& failures, const std::string& listing, const char* architecture,
                  const char* symbol, std::size_t instructions, std::uint64_t cycles) {
  SassRegion region;
  const Status extracted = extract_sass_region(listing, architecture, symbol, &region);
  NVARCHSIM_CHECK_MSG(failures, extracted.is_ok(), std::string(symbol) + ": " + extracted.detail());
  if (!extracted.is_ok()) {
    return;
  }
  NVARCHSIM_CHECK_MSG(failures, region.instructions.size() == instructions,
                      std::string(symbol) + ": " + std::to_string(region.instructions.size()) +
                          " instructions in the region");
  NVARCHSIM_CHECK(failures, region.architecture == architecture);

  std::uint64_t predicted = 0;
  const Status computed = region_predicted_cycles(region, &predicted);
  NVARCHSIM_CHECK_MSG(failures, computed.is_ok(), std::string(symbol) + ": " + computed.detail());
  NVARCHSIM_CHECK_MSG(failures, predicted == cycles,
                      std::string(symbol) + ": predicted " + std::to_string(predicted) +
                          " cycles, expected " + std::to_string(cycles));
}

}  // namespace

int main(int argc, char** argv) {
  Failures failures;
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s <region.sass>\n", argv[0]);
    return 2;
  }
  std::string listing;
  if (!read_file(argv[1], &listing)) {
    std::fprintf(stderr, "cannot read %s\n", argv[1]);
    return 2;
  }

  // A loop, on two architectures, with a different body in each section.
  check_region(failures, listing, "sm_80", "fixture_loop", 6, 22);
  check_region(failures, listing, "sm_89", "fixture_loop", 5, 25);

  // No backward branch: the whole region is one pass, and the two instructions
  // the loop case leaves out of its pass are in this one.
  check_region(failures, listing, "sm_80", "fixture_flat_copy", 3, 11);

  // The recorded count against the region. Both directions of one comparison:
  // the count the manifest records is the count the listing holds, and a
  // manifest recording anything else fails with both numbers in the detail.
  SassRegion loop;
  const Status extracted = extract_sass_region(listing, "sm_80", "fixture_loop", &loop);
  NVARCHSIM_CHECK_MSG(failures, extracted.is_ok(), extracted.detail());
  if (extracted.is_ok()) {
    NVARCHSIM_CHECK(failures, check_region_instructions(loop, 6).is_ok());
    const Status shortened = check_region_instructions(loop, 5);
    NVARCHSIM_CHECK_MSG(
        failures,
        has_identifier(shortened, nvarchsim::support::diagnostic_id::kRegionInstructionsChanged),
        shortened.detail());
    NVARCHSIM_CHECK_MSG(failures, shortened.detail().find("fixture_loop") != std::string::npos,
                        shortened.detail());
    NVARCHSIM_CHECK_MSG(failures, shortened.detail().find("holds 6 instructions") != std::string::npos,
                        shortened.detail());
    NVARCHSIM_CHECK_MSG(failures, shortened.detail().find("records 5") != std::string::npos,
                        shortened.detail());

    // The clock reads themselves are outside the region and their lines are
    // reported, so a failure can name them.
    NVARCHSIM_CHECK(failures, loop.begin_line < loop.end_line);
    for (std::size_t i = 0; i < loop.instructions.size(); ++i) {
      NVARCHSIM_CHECK(failures, loop.instructions[i].text.find("CS2R") == std::string::npos);
      NVARCHSIM_CHECK(failures, loop.instructions[i].line > loop.begin_line);
      NVARCHSIM_CHECK(failures, loop.instructions[i].line < loop.end_line);
    }
  }

  // The four refusals.
  SassRegion unused;
  const Status ambiguous = extract_sass_region(listing, "sm_80", "fixture_flat", &unused);
  NVARCHSIM_CHECK_MSG(
      failures, has_identifier(ambiguous, nvarchsim::support::diagnostic_id::kRegionNotDelimited),
      ambiguous.detail());
  NVARCHSIM_CHECK_MSG(failures, ambiguous.detail().find("fixture_flat_copy") != std::string::npos,
                      ambiguous.detail());

  const Status one_clock = extract_sass_region(listing, "sm_80", "fixture_one_clock", &unused);
  NVARCHSIM_CHECK_MSG(
      failures, has_identifier(one_clock, nvarchsim::support::diagnostic_id::kRegionNotDelimited),
      one_clock.detail());

  const Status absent_symbol = extract_sass_region(listing, "sm_80", "fixture_absent", &unused);
  NVARCHSIM_CHECK_MSG(
      failures,
      has_identifier(absent_symbol, nvarchsim::support::diagnostic_id::kRegionNotDelimited),
      absent_symbol.detail());

  // An architecture the listing holds no section for. This is the harness run
  // against a binary that was not built for the part it is running on, which
  // produces a listing rather than nothing.
  const Status absent_arch = extract_sass_region(listing, "sm_75", "fixture_loop", &unused);
  NVARCHSIM_CHECK_MSG(
      failures, has_identifier(absent_arch, nvarchsim::support::diagnostic_id::kRegionNotDelimited),
      absent_arch.detail());
  NVARCHSIM_CHECK_MSG(failures, absent_arch.detail().find("sm_75") != std::string::npos,
                      absent_arch.detail());

  // Two loops in one region: extraction succeeds, because the region is
  // delimited; it is the pass count that cannot be read out of it.
  SassRegion two_loops;
  const Status two = extract_sass_region(listing, "sm_80", "fixture_two_loops", &two_loops);
  NVARCHSIM_CHECK_MSG(failures, two.is_ok(), two.detail());
  if (two.is_ok()) {
    NVARCHSIM_CHECK(failures, two_loops.instructions.size() == 8);
    std::uint64_t predicted = 0;
    const Status computed = region_predicted_cycles(two_loops, &predicted);
    NVARCHSIM_CHECK_MSG(
        failures, has_identifier(computed, nvarchsim::support::diagnostic_id::kRegionNotDelimited),
        computed.detail());
  }

  // A listing with the encoding words suppressed. The region is there and the
  // instruction count is checkable; only the control bits are not, and that is
  // reported rather than read as a stall of zero.
  SassRegion bare;
  const Status bare_status = extract_sass_region(listing, "sm_80", "fixture_bare", &bare);
  NVARCHSIM_CHECK_MSG(failures, bare_status.is_ok(), bare_status.detail());
  if (bare_status.is_ok()) {
    NVARCHSIM_CHECK(failures, bare.instructions.size() == 1);
    NVARCHSIM_CHECK(failures, !bare.instructions[0].encoded);
    NVARCHSIM_CHECK(failures, check_region_instructions(bare, 1).is_ok());
    std::uint64_t predicted = 0;
    const Status computed = region_predicted_cycles(bare, &predicted);
    NVARCHSIM_CHECK_MSG(
        failures, has_identifier(computed, nvarchsim::support::diagnostic_id::kRegionNotDelimited),
        computed.detail());
  }

  return failures.report("validate-region-elimination");
}
