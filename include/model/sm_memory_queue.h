#ifndef NVARCHSIM_MODEL_SM_MEMORY_QUEUE_H
#define NVARCHSIM_MODEL_SM_MEMORY_QUEUE_H

#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>

#include "engine/engine_seam.h"
#include "model/model_seam.h"
#include "model/sm_warp_slot.h"
#include "trace/trace_seam.h"

// The sub-core memory queue of spec-04 section 9, the arbiter for the shared
// port below it, and the table that maps a completion back to the warp that is
// waiting for it.
//
// A variable-latency instruction leaves the pipeline after Control and takes no
// execution pipe. RTX 4090 exposes separate LSU and MIO instruction queues, so
// global/local and shared rows have independent admission capacities. They feed
// the one address-calculation service below: the mixed-domain probe observes
// downstream contention, and no measurement supports duplicating that service.

namespace nvarchsim {
namespace model {

// One access between Control and the memory hierarchy, holding a queue entry.
//
// Not MemoryRequest: spec-05 section 9 gives that name to the line request
// below the coalescer and model/memory_types.h defines it, in this same
// namespace. The two shapes are the two sides of one seam and a translation
// unit that composes an SM with an environment sees both, so one name for both
// is a name that cannot be composed rather than a name that reads well.
struct MemoryQueueEntry {
  WarpInstruction instruction;
  std::size_t warp_local;
  std::uint8_t async_group;  // kNoAsyncGroup unless the row joined one
};

// Which register file the row's address operand came from, which is the third
// column of spec-05 section 4's table and the fourth index of its lookup.
//
// It is read here and not below the seam because static_id is attribution only
// and the memory hierarchy never reads the static row. spec-01 section 3.4
// states that this distinction is what the typed operand list exists for.
//
// The address is the first source operand: a store's sources are the address
// and then the data, which is the encoding order spec-01 section 3.4 preserves.
// A row whose sources name no register at all -- LDC from an immediate constant
// offset -- is the table's `immediate` row, which is why an absent register is
// a third answer and not a default to `regular`.
AddressRegisterKind address_register_of(const trace::StaticInstruction& row);

enum class MemoryQueueDomain : std::uint8_t { Lg = 0, Mio = 1 };

// The measured MIO boundary is for shared-memory rows. Other memory spaces stay
// on the LG side until an opcode-specific probe establishes another route.
MemoryQueueDomain memory_queue_domain_of(const trace::StaticInstruction& row);

class SubCoreMemoryQueue {
 public:
  SubCoreMemoryQueue();

  void configure(std::uint32_t lg_capacity, std::uint32_t mio_capacity,
                 std::uint32_t address_calculation_period,
                 std::uint32_t address_calculation_latency);

  // The configured capacities are the complete observed admission boundaries;
  // they do not claim how many slots are queue entries versus dispatch latches.
  // A row holds its domain's slot until address calculation releases its source.
  bool accepts(const trace::StaticInstruction& row) const;
  bool empty() const { return queue_.empty() && calculating_.empty(); }
  bool calculation_pending() const { return !calculating_.empty(); }
  bool holds(std::size_t warp_local) const;
  std::uint64_t generation() const { return generation_; }

  void push(const MemoryQueueEntry& request);

  // Whether the address calculation could start this cycle. It is asked before
  // any sub-core ticks, because the port the calculation presents to is shared,
  // so it counts nothing and changes nothing.
  bool waiting() const { return !queue_.empty(); }
  bool ready(engine::Cycle now) const { return !queue_.empty() && now >= next_calculation_; }

  // Earliest address-calculation period or source-release transition after the
  // current tick. False when the queue owns no deterministic future change.
  bool next_transition_after(engine::Cycle now, engine::Cycle* at) const;

  // Starts the address calculation on the front request. The caller has the
  // shared port and the memory hierarchy has said it will take the access, so
  // the request is presented this cycle; the unit holds it for the configured
  // latency and the returned pointer is valid until the next call.
  const MemoryQueueEntry* begin_calculation(engine::Cycle now);

  // The next request the unit has finished with, or null. Each is returned
  // once and in order, and the caller releases its read barrier: the sources of
  // a memory instruction are read by the address calculation, so a writer of
  // them may issue only when the calculation is done with them.
  const MemoryQueueEntry* take_released(engine::Cycle now);

 private:
  struct Calculating {
    MemoryQueueEntry request;
    engine::Cycle release_at;
  };

  std::deque<MemoryQueueEntry> queue_;
  std::deque<Calculating> calculating_;  // ascending by release_at
  MemoryQueueEntry released_;
  std::uint32_t capacity_[2];
  std::uint32_t depth_[2];
  std::uint32_t period_;
  std::uint32_t latency_;
  engine::Cycle next_calculation_;
  std::uint64_t generation_;
};

// The four sub-cores' shared way into the memory hierarchy, spec-04 section 9:
// "the shared structures accept one request every two cycles from any
// sub-core". The port itself is spec-05's and its interval follows from the
// line size and the port width; what is here is which sub-core presents to it
// when more than one could.
//
// It is decided once per cycle, before any sub-core runs, and not by letting
// the sub-cores race inside their own ticks. The tick order rotates with the
// cycle, which shares a resource that is free every cycle and does not share
// one that is free every two: the free cycles all have the same parity, so the
// rotation takes two of its four values there and two sub-cores are never
// first. The section 9 table is the measurement that separates the two --
// three active sub-cores hold a period of six each, not four, four and
// starvation.
class MemoryPortArbiter {
 public:
  MemoryPortArbiter();

  // requesting[i] is whether sub-core i has a request whose address
  // calculation could start this cycle.
  void arbitrate(const bool* requesting, std::size_t count);

  bool granted(std::uint32_t sub_core) const { return granted_ == sub_core; }

  // The grant was used. A grant the memory hierarchy then refused is not
  // consumed, because the sub-core that held it did not present anything.
  void consume();

 private:
  static const std::uint32_t kNoGrant = 0xFFFFFFFFu;

  std::size_t next_;  // where the scan starts, so no sub-core is always first
  std::uint32_t granted_;
};

// What the SM must remember about an access while the memory hierarchy holds
// only its token.
struct OutstandingAccess {
  std::uint32_t sub_core;
  std::size_t warp_local;
  const trace::StaticInstruction* row;
  std::uint8_t async_group;
  engine::Cycle issued;

  // A spinloop release site, spec-04 section 10.4. The address and the value
  // are taken at submission because the warp's lane store is what holds them
  // and a completion carries neither; the publication happens at the
  // completion, because that is the cycle the release becomes visible.
  bool release;
  std::uint32_t release_allocation;
  std::uint64_t release_offset;
  std::uint64_t release_value;
};

// Token allocation and the reverse mapping, one per SM. The high 16 bits of a
// token are the sm_id and the low 48 a counter, so two SMs sharing one
// environment never allocate the same token without a shared allocator.
class MemoryTokenTable {
 public:
  MemoryTokenTable();

  void configure(std::uint32_t sm_id);
  RequestToken allocate(const OutstandingAccess& access);

  // Removes and returns the record. False when the token names no live access,
  // which is a completion for an access this SM never submitted rather than a
  // structure to grow.
  bool take(RequestToken token, OutstandingAccess* out);

  std::size_t outstanding() const { return live_.size(); }

 private:
  std::uint32_t sm_id_;
  std::uint64_t next_;
  std::map<RequestToken, OutstandingAccess> live_;
};

}  // namespace model
}  // namespace nvarchsim

#endif  // NVARCHSIM_MODEL_SM_MEMORY_QUEUE_H
