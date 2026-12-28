#ifndef NVARCHSIM_TRACER_OPCODE_TABLE_H
#define NVARCHSIM_TRACER_OPCODE_TABLE_H

#include <cstddef>
#include <cstdint>

#include "support/status.h"
#include "trace/trace_seam.h"

// The base-opcode table, spec-02 section 4.
//
// spec-01 section 6 says it owns this enumeration and states none, so the
// numbering is this table's. Two properties make it usable as a stored field
// rather than as a lookup convenience:
//
//   the identifier is explicit per entry and is never a row index, so adding
//   an opcode does not renumber the ones already written into containers;
//
//   an opcode string that is not in the table is a named failure and never a
//   zero. spec-02 section 4 puts it this way because the mapping is the one
//   part of this tool that degrades silently as SASS gains opcodes: a
//   catch-all class would let a new instruction be traced as something else
//   and be discovered by a timing residual rather than by a diagnostic.
//
// The seed set is measured rather than invented. It is the union of the
// distinct short opcodes of the sm_89 images in six CUDA 12.8 libraries
// (cublas, cufft, curand, cusparse, cusolver, nvjitlink), the sm_89 and sm_80
// instruction sequences recorded in evidence-sm89-control-bits.md, and the
// kernels of that document's corpus. Measured, not exhaustive: SASS has
// opcodes none of those emit, and the named failure is what makes reaching one
// visible.

namespace nvarchsim {
namespace tracer {

struct OpcodeEntry {
  const char* text;                 // stable key: usually short, full where timing differs
  std::uint32_t base_opcode;        // stable; never a row index
  trace::InstructionClass klass;
};

// Sorted by text, which is what makes the lookup a binary search and what the
// committed check asserts. base_opcode values are unique and are not the index.
const OpcodeEntry* opcode_entries(std::size_t* count);

// Target-only spellings. Empty for a registered architecture whose opcodes are
// all in the common table; null with count zero for an unregistered target.
const OpcodeEntry* target_opcode_entries(std::uint32_t sm_version,
                                         std::size_t* count);

// The opcode key. Most entries are the short string from getOpcodeShort;
// timing-distinct sub-operations use their full key. An unmapped key is a
// named failure and never a zero.
support::Status lookup_opcode(const char* short_opcode, const OpcodeEntry** out);

// Producer lookup with both NVBit strings. Timing-distinct F2F and MUFU forms
// select stable full-opcode entries; every other form selects its short entry.
support::Status lookup_opcode(const char* short_opcode, const char* full_opcode,
                              const OpcodeEntry** out);

// Module-target lookup. Target-specific spellings are checked first, then the
// shared semantic table. Unknown targets never fall through to a common row.
support::Status lookup_opcode(std::uint32_t sm_version,
                              const char* short_opcode,
                              const char* full_opcode,
                              const OpcodeEntry** out);

}  // namespace tracer
}  // namespace nvarchsim

#endif  // NVARCHSIM_TRACER_OPCODE_TABLE_H
