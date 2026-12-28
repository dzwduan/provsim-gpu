#ifndef NVARCHSIM_MODEL_MEMORY_TYPES_H
#define NVARCHSIM_MODEL_MEMORY_TYPES_H

#include <cstdint>

#include "engine/engine_seam.h"
#include "model/model_seam.h"
#include "support/parameter_provenance.h"
#include "trace/trace_seam.h"

// The shapes below the coalescer, spec-05 section 9.
//
// There are two request shapes in this hierarchy and the coalescer is the
// boundary between them. Above it the unit is a warp-level access still
// expressed in lanes, which is MemoryAccess at the seam. Below it the unit is a
// line, which is MemoryRequest here. Everything below the coalescer sees one
// uniform stream, and that is what lets the fidelity levels of section 8 be
// substituted for one another.

namespace nvarchsim {
namespace model {

// One line request. The field set is spec-05 section 9's, unchanged.
//
// There is no warp identifier and there must not be one: nothing below the
// coalescer needs a warp, and a field nothing reads is a field a later change
// will start reading. The token is opaque here -- compared for equality against
// PRT entries and echoed on completion -- and no component below this line
// decodes it, which is what keeps the completion path from becoming a second
// place where warp state lives.
struct MemoryRequest {
  RequestToken token;  // the access this line belongs to; opaque here
  std::uint32_t sm_id;
  std::uint32_t sub_core;
  std::uint32_t static_id;  // attribution only
  trace::MemorySpace space;
  trace::AccessKind kind;
  std::uint32_t allocation_id;
  std::uint64_t offset;  // of the line, not of a lane
  std::uint32_t bytes;
  std::uint8_t sector_mask;
};

// AddressRegisterKind, the third column of the spec-05 section 4 table, is
// declared in model_seam.h: it crosses the seam as a member of MemoryAccess,
// because static_id is attribution only and this layer never reads the static
// row, so the SM is the only side that can read it and it has to be carried.

// Where a latency row's number came from is spec-07 section 3's closed tag set,
// carried per row rather than per table. spec-05 section 14 is the reason it is
// per row: the capacity figures of section 8 are ada-measured and every cycle
// count of section 4 is not, so a report has to be able to say which of its
// numbers rest on which part.
//
// The tag set is support::ProvenanceTag and not a set of this layer's own. A
// second vocabulary is what was here before, and it could name only two of the
// five and could not be weighed against a tag the validation harness produced.
// It also could not admit ada-measured: that refusal existed because spec-07's
// microbenchmark had not run, and it has now run --
// docs/validation/measurements-sm89.md is its output on the correlation target.
// A row re-measured there is written by retagging it in config, which is what
// a per-row tag from a shared set is for.

// One row of the spec-05 section 4 table.
//
// WAR is the elapsed time from issue until an instruction that writes a source
// register of the access can issue. RAW/WAW is the elapsed time from issue
// until a consumer, or an instruction overwriting the destination, can issue.
// Both are here because spec-04's two barriers release on different events.
//
// has_raw is false for every store row, because the paper's table has no
// RAW/WAW column entry for a store: a store has no register destination, so
// there is nothing for a consumer to wait on and the measurement does not
// exist. It is a separate flag and not a sentinel cycle count, because every
// sentinel this table could use is also a legal latency.
struct LatencyRow {
  engine::Cycle war;
  engine::Cycle raw;
  bool has_raw;
  support::ProvenanceTag provenance;
};

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_MEMORY_TYPES_H
