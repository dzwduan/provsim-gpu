#ifndef NVARCHSIM_TRACE_SM89_CONTROL_H
#define NVARCHSIM_TRACE_SM89_CONTROL_H

#include <cstdint>
#include <string>

#include "support/toolchain.h"
#include "trace/control_types.h"
#include "trace/trace_seam.h"

// The Ampere control extractor, originally introduced for sm_89. The target
// registry also selects it for sm_80 and sm_86: all three use the common
// Ampere scheduling region, while target identity remains distinct.
// spec-01 section 6 is normative for the bit positions, DR-0023 for the field
// set, and spec-01 s.6.3 for the raw-word round trip.
//
// The decode is unconditional and total: the six fields map one to one and onto
// the twenty bits at 124-105 -- 4 plus 1 plus 3 plus 3 plus 3 plus 6 -- so every
// one of the 2^20 regions decodes and every decode re-encodes to the region it
// came from. That is why nothing here returns a Status. A value a field may not
// hold is a property of a v1 row's one-byte carriers, which can express a stall
// of 16 and a wait bit 6 that the region cannot, and rejecting those is the
// reader's structural range check running before this round trip.
//
// spec-01 s.6.5 draws the line this header repeats because it is the one a
// reader crosses without noticing: everything here is a decode fact. That a set
// yield bit prevents the same warp from issuing in the next cycle, and that the
// stall counter decrements once per cycle, are spec-04 section 5's and are
// unmeasured here.

namespace nvarchsim {
namespace trace {

// The region the round trip is over, and the three bits that are not in it.
// spec-01 s.6.3 excludes 127-125 from the round trip and checks them separately
// as required-zero, which is what accounts for all twenty-three bits.
constexpr unsigned kControlRegionFirstBit = 105;
constexpr unsigned kControlRegionBitCount = 20;
constexpr unsigned kControlReservedFirstBit = 125;
constexpr unsigned kControlReservedBitCount = 3;

// Bits 124-105 of the word, in the low twenty bits of the result.
std::uint32_t control_region_of(const RawWord& word);

// Bits 127-125 of the word, in the low three bits of the result. Non-zero is
// NVTRC-E-RESERVED-VALUE, checked separately from the round trip.
std::uint8_t control_reserved_of(const RawWord& word);

// Total on both sides: every region decodes, every ControlFields whose members
// are within their field widths encodes. encode_sm89_control masks each field
// to its width, so a stall of 16 stored in a v1 row's byte carrier does not
// silently overflow into the yield bit; the reader rejects that row at
// NVTRC-E-RANGE-STALL before it reaches here.
ControlFields decode_sm89_control(std::uint32_t region);
std::uint32_t encode_sm89_control(const ControlFields& fields);

// The diagnostic detail spec-01 s.6.3 keeps DR-0013's term list for: "bits
// differ" is not a usable failure message and "read_barrier is 3, re-encoded
// as 5" is. Six terms and not the seven DR-0013 names: the seventh is base
// opcode identity, which is not in the control region and which spec-01 section
// 6 states no table for, so there is nothing here to compare it against.
std::string describe_control_mismatch(const ControlFields& stored, const ControlFields& from_raw);

// The counts spec-01 s.6.2 requires a container to report rather than reject.
// Every one of these is a statement about the compiler that produced the
// container and not about the format, which is why each is counted here and
// none of them is a diagnostic.
struct ControlStatistics {
  std::uint64_t rows;
  std::uint64_t stall_zero_yield_set;  // stall_count == 0 && yield_encoded == 1
  std::uint64_t stall_high_yield_set;  // stall_count >= 12 && yield_encoded == 1
  std::uint64_t reuse_on_yielding;     // yield_encoded == 0 && reuse_mask != 0
};

// Over the decoded static instruction table, because the combinations are
// properties of static rows and the corpus figures spec-01 s.6.2 quotes were
// taken over static instruction scans.
ControlStatistics scan_control_statistics(const StaticTables& tables);

}  // namespace trace
}  // namespace nvarchsim

#endif  // NVARCHSIM_TRACE_SM89_CONTROL_H
