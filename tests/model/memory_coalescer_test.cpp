// spec-05 section 11's coalescing-arithmetic and shared-bank-conflict rows.
//
// Both are hand-built lane address sets with expected counts asserted
// literally, because both quantities are computed from exact addresses and the
// failure this guards against is not an off-by-one but a model that starts
// estimating. An average coalescing degree and an average conflict degree both
// produce plausible numbers on these inputs and neither reproduces them.

#include <cstdint>
#include <string>

#include "check.h"
#include "model/memory_coalescer.h"
#include "trace/trace_seam.h"

namespace {

using nvarchsim::model::CoalescedLine;
using nvarchsim::model::coalesce_lines;
using nvarchsim::model::shared_conflict_degree;
using nvarchsim::test::Failures;
using nvarchsim::trace::LaneAddress;

const std::uint32_t kLineBytes = 128;
const std::uint32_t kBankCount = 32;
const std::uint32_t kBankBytes = 4;
const std::size_t kWarp = 32;

LaneAddress lane_at(std::uint8_t lane, std::uint16_t allocation, std::uint64_t offset) {
  LaneAddress address;
  address.lane = lane;
  address.allocation_id = allocation;
  address.offset = offset;
  return address;
}

std::string named(const char* subject, std::size_t got, std::size_t want) {
  return std::string(subject) + ": got " + std::to_string(got) + ", want " + std::to_string(want);
}

void check_line_count(Failures& failures, const char* subject, const LaneAddress* lanes,
                      std::size_t lane_count, std::size_t expected) {
  CoalescedLine lines[kWarp];
  const std::size_t got = coalesce_lines(kLineBytes, 32, 4, lanes, lane_count, lines);
  NVARCHSIM_CHECK_MSG(failures, got == expected, named(subject, got, expected));

  // Ascending by allocation and then by offset, which is the order spec-05
  // section 3 requires the requests to be issued in, and distinct, which is
  // what makes two lanes in one line one request.
  for (std::size_t i = 1; i < got; ++i) {
    const bool ascending = lines[i - 1].allocation_id < lines[i].allocation_id ||
                           (lines[i - 1].allocation_id == lines[i].allocation_id &&
                            lines[i - 1].offset < lines[i].offset);
    NVARCHSIM_CHECK_MSG(failures, ascending, std::string(subject) + ": not ascending");
  }
  for (std::size_t i = 0; i < got; ++i) {
    NVARCHSIM_CHECK_MSG(failures, lines[i].offset % kLineBytes == 0,
                        std::string(subject) + ": a line offset is not line-aligned");
  }
}

void check_coalescing(Failures& failures) {
  LaneAddress lanes[kWarp];

  // Fully coalesced: 32 lanes, 4 bytes each, one 128-byte line.
  for (std::size_t i = 0; i < kWarp; ++i) {
    lanes[i] = lane_at(static_cast<std::uint8_t>(i), 1, i * 4);
  }
  check_line_count(failures, "fully coalesced", lanes, kWarp, 1);

  // The same access displaced by half a line: it straddles two lines, which is
  // the case a model that counted bytes rather than lines would get right and a
  // model that assumed alignment would get wrong.
  for (std::size_t i = 0; i < kWarp; ++i) {
    lanes[i] = lane_at(static_cast<std::uint8_t>(i), 1, 64 + i * 4);
  }
  check_line_count(failures, "straddling two lines", lanes, kWarp, 2);

  // Strided by exactly one line: 32 lines.
  for (std::size_t i = 0; i < kWarp; ++i) {
    lanes[i] = lane_at(static_cast<std::uint8_t>(i), 1, i * kLineBytes);
  }
  check_line_count(failures, "strided by a line", lanes, kWarp, 32);

  // Fully divergent: far apart, still 32 lines and not more.
  for (std::size_t i = 0; i < kWarp; ++i) {
    lanes[i] = lane_at(static_cast<std::uint8_t>(i), 1, i * 4096);
  }
  check_line_count(failures, "fully divergent", lanes, kWarp, 32);

  // Partially overlapping: pairs of lanes read one word, so 16 distinct words
  // inside one line and one request.
  for (std::size_t i = 0; i < kWarp; ++i) {
    lanes[i] = lane_at(static_cast<std::uint8_t>(i), 1, (i / 2) * 4);
  }
  check_line_count(failures, "partially overlapping", lanes, kWarp, 1);

  // A 128-bit access crosses a 128-byte line and two 32-byte sectors. This is
  // the production call shape, rather than the old one-byte helper overload.
  for (std::size_t i = 0; i < 4; ++i) {
    lanes[i] = lane_at(static_cast<std::uint8_t>(i), 0, 120 + i * 4);
  }
  CoalescedLine wide[kWarp];
  const std::size_t wide_count = coalesce_lines(kLineBytes, 32, 16, lanes, 4, wide);
  NVARCHSIM_CHECK(failures, wide_count == 2);
  NVARCHSIM_CHECK(failures, wide[0].sector_mask == 0x8 && wide[1].sector_mask == 0x1);

  // Descending input, ascending output. The lane order is the warp's and the
  // request order is the line's.
  for (std::size_t i = 0; i < kWarp; ++i) {
    lanes[i] = lane_at(static_cast<std::uint8_t>(i), 1, (kWarp - 1 - i) * kLineBytes);
  }
  check_line_count(failures, "descending lanes", lanes, kWarp, 32);

  // A partial warp. Divergence is not a function of the warp size.
  for (std::size_t i = 0; i < 5; ++i) {
    lanes[i] = lane_at(static_cast<std::uint8_t>(i), 1, i * 4096);
  }
  check_line_count(failures, "five active lanes", lanes, 5, 5);

  // No active lanes: no requests. An access that reaches the coalescer with an
  // empty lane set produces no line and therefore completes without one.
  check_line_count(failures, "no active lanes", lanes, 0, 0);
}

void check_bank_conflicts(Failures& failures) {
  LaneAddress lanes[kWarp];

  // Degree 1: one lane per bank.
  for (std::size_t i = 0; i < kWarp; ++i) {
    lanes[i] = lane_at(static_cast<std::uint8_t>(i), 1, i * 4);
  }
  NVARCHSIM_CHECK(failures, shared_conflict_degree(kBankCount, kBankBytes, lanes, kWarp) == 1);

  // Degree 2: an 8-byte stride puts two distinct words in each even bank.
  for (std::size_t i = 0; i < kWarp; ++i) {
    lanes[i] = lane_at(static_cast<std::uint8_t>(i), 1, i * 8);
  }
  NVARCHSIM_CHECK(failures, shared_conflict_degree(kBankCount, kBankBytes, lanes, kWarp) == 2);

  // Degree 32: a 128-byte stride puts every lane in bank 0 at a distinct word.
  for (std::size_t i = 0; i < kWarp; ++i) {
    lanes[i] = lane_at(static_cast<std::uint8_t>(i), 1, i * 128);
  }
  NVARCHSIM_CHECK(failures, shared_conflict_degree(kBankCount, kBankBytes, lanes, kWarp) == 32);

  // The broadcast case: 32 lanes at one address are one supply, not 32.
  for (std::size_t i = 0; i < kWarp; ++i) {
    lanes[i] = lane_at(static_cast<std::uint8_t>(i), 1, 0);
  }
  NVARCHSIM_CHECK(failures, shared_conflict_degree(kBankCount, kBankBytes, lanes, kWarp) == 1);

  // Broadcast within a conflicting bank: two halves of the warp read two
  // distinct words of bank 0. The conflict is 2 and not 32, which is the
  // combination a lane-counting implementation gets wrong in both directions.
  for (std::size_t i = 0; i < kWarp; ++i) {
    lanes[i] = lane_at(static_cast<std::uint8_t>(i), 1, i < 16 ? std::uint64_t{0} : std::uint64_t{128});
  }
  NVARCHSIM_CHECK(failures, shared_conflict_degree(kBankCount, kBankBytes, lanes, kWarp) == 2);

  // Sub-word offsets inside one word are one supply: a byte access by four
  // lanes to four bytes of one word costs one bank cycle.
  for (std::size_t i = 0; i < 4; ++i) {
    lanes[i] = lane_at(static_cast<std::uint8_t>(i), 1, i);
  }
  NVARCHSIM_CHECK(failures, shared_conflict_degree(kBankCount, kBankBytes, lanes, 4) == 1);

  // The tracer's supported shared namespace is allocation zero. Two distinct
  // words in that namespace remain two supplies.
  for (std::size_t i = 0; i < kWarp; ++i) {
    lanes[i] = lane_at(static_cast<std::uint8_t>(i), 0, i < 16 ? std::uint64_t{0} : std::uint64_t{128});
  }
  NVARCHSIM_CHECK(failures, shared_conflict_degree(kBankCount, kBankBytes, lanes, kWarp) == 2);

  // No active lanes: no bank cycles.
  NVARCHSIM_CHECK(failures, shared_conflict_degree(kBankCount, kBankBytes, lanes, 0) == 0);
}

}  // namespace

int main() {
  Failures failures;
  check_coalescing(failures);
  check_bank_conflicts(failures);
  return failures.report("model-memory-coalescer");
}
