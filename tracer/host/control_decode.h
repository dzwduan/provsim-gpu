#ifndef NVARCHSIM_TRACER_CONTROL_DECODE_H
#define NVARCHSIM_TRACER_CONTROL_DECODE_H

#include <cstdint>

#include "support/status.h"

// The producer-side Ampere control extractor, selected by target metadata.
// spec-02 section 4 requires it to remain independent from the reader decoder.
//
// This is a second implementation of what src/trace/sm89_control.cpp does, and
// the duplication is the point rather than an accident. spec-01 s.6.3's round
// trip is a check on an encoding, and a check run against the composer that
// produced the value establishes nothing: if the producer called the reader's
// decoder, the container would carry whatever that decoder said and the
// reader would agree with itself. spec-02 section 4 states it directly -- "the
// two implementations are deliberately not shared" -- and plan-t-tracer AC-2
// makes a shared helper a review failure.
//
// So the field set is declared here too, with the same field names and
// different code behind them. Nothing in this file includes
// trace/sm89_control.h, and the agreement between the two is established by a
// committed check that includes both.
//
// The implementation is deliberately unlike the reader's in shape as well as in
// text. The reader composes the twenty-bit region first and decodes fields out
// of an integer; this one extracts every field directly from the three bytes of
// the word that hold it, and builds the region only as the second half of the
// round trip. Two implementations that differ only in variable names would
// share their mistakes.

namespace nvarchsim {
namespace tracer {

// spec-01 s.6.1: bits 124-105 of the 128-bit word, in six fields.
struct ControlFields {
  std::uint8_t stall_count;    // bits 108-105
  std::uint8_t yield_encoded;  // bit 109; 1 means do not yield
  std::uint8_t write_barrier;  // bits 112-110
  std::uint8_t read_barrier;   // bits 115-113
  std::uint8_t wait_mask;      // bits 121-116
  std::uint8_t reuse_mask;     // bits 124-122
};

// word is the sixteen bytes in file order, byte 0 holding bits 7-0, which is
// the order Instr::getSassBinary delivers them in and the order spec-01 s.4.3
// stores them in. Both are total: every word decodes and every field set
// encodes.
ControlFields decode_control(const std::uint8_t* word);
std::uint32_t encode_control(const ControlFields& fields);

// Bits 124-105 in the low twenty bits, and bits 127-125 in the low three.
std::uint32_t control_region(const std::uint8_t* word);
std::uint8_t control_reserved(const std::uint8_t* word);

// What the static pass calls, once per instruction, before the row reaches a
// container. Three refusals in a fixed order, and the order matters for the
// same reason it does in the reader: a field out of range also fails the round
// trip, so reporting it as a round-trip mismatch would name the symptom.
//
//   NVTRC-E-RESERVED-VALUE      bits 127-125 are not zero
//   NVTRC-E-RANGE-BARRIER       a barrier index of 6, which spec-01 s.6.1
//                               reserves and which the reader rejects
//   NVTRC-E-RAW-DECODE-MISMATCH the twenty bits do not re-encode to themselves
//
// A word that fails any of them never reaches a container, which is what
// spec-02 section 4 means by deciding this at the static pass rather than at
// flush time.
support::Status verify_control(const std::uint8_t* word, ControlFields* out);
support::Status verify_control(std::uint32_t sm_version,
                               const std::uint8_t* word,
                               ControlFields* out);

}  // namespace tracer
}  // namespace nvarchsim

#endif  // NVARCHSIM_TRACER_CONTROL_DECODE_H
