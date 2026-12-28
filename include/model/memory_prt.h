#ifndef NVARCHSIM_MODEL_MEMORY_PRT_H
#define NVARCHSIM_MODEL_MEMORY_PRT_H

#include <cstdint>
#include <vector>

#include "engine/engine_seam.h"
#include "model/model_seam.h"

// The pending request table of spec-05 section 3.
//
// It exists because the line requests of one warp-level access are not
// independent: lanes that map to one line are merged and lanes that map to
// different lines produce requests that arrive at different times, while the
// access completes once. Without it a model must complete at the first line's
// arrival, which understates a divergent access, or at a fixed worst case,
// which overstates it.
//
// The table is finite and its exhaustion is back pressure, never a rejection.
// That is a property of the caller's protocol rather than of this class: this
// class reports that it is full and the environment turns that into
// would_accept returning false.

namespace nvarchsim {
namespace model {

// spec-05 section 3 states the entry's field set and nothing may be added to
// it. In particular no barrier index, no warp identifier and no dependence
// counter: their meaning is defined by spec-04 section 5, and a structure this
// spec substitutes cannot carry semantics that belongs to a layer the
// substitution does not touch. An earlier draft of the spec held the counters
// here and records why it does not survive a fidelity swap.
//
// The static instruction id stays because it indexes a table both layers read
// and is used only for attribution.
struct PendingRequestEntry {
  RequestToken token;
  std::uint32_t static_id;
  std::uint32_t outstanding;  // line requests not yet arrived
  engine::Cycle issued;
};

class PendingRequestTable {
 public:
  explicit PendingRequestTable(std::uint32_t capacity);

  bool has_free_entry() const;
  std::uint32_t in_use() const;
  std::uint32_t capacity() const;

  // Opens an entry and returns its slot index. Returns false when the table is
  // full; a caller that has asked has_free_entry never sees that, and a caller
  // that has not is the one case the environment refuses, because an access
  // admitted past the bound would make the bound unobservable.
  bool open(RequestToken token, std::uint32_t static_id, std::uint32_t outstanding,
            engine::Cycle issued, std::uint32_t* slot);

  // A line of this entry has arrived. Returns true when it was the last, in
  // which case the entry is still readable and close frees it. The two are
  // separate calls because the completion is built from the entry.
  bool arrive(std::uint32_t slot);
  void close(std::uint32_t slot);

  // Readable only while the slot is open.
  const PendingRequestEntry& entry(std::uint32_t slot) const;
  bool is_open(std::uint32_t slot) const;

 private:
  struct Slot {
    PendingRequestEntry entry;
    bool open;
  };

  std::vector<Slot> slots_;
  std::vector<std::uint32_t> free_slots_;  // a stack, so open and close are constant time
  std::uint32_t in_use_;
};

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_MEMORY_PRT_H
