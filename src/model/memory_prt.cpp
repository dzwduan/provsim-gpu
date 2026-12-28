#include "model/memory_prt.h"

namespace nvarchsim {
namespace model {

PendingRequestTable::PendingRequestTable(std::uint32_t capacity)
    : slots_(), free_slots_(), in_use_(0) {
  slots_.resize(capacity);
  free_slots_.reserve(capacity);
  for (std::uint32_t index = 0; index < capacity; ++index) {
    slots_[index].entry.token = 0;
    slots_[index].entry.static_id = 0;
    slots_[index].entry.outstanding = 0;
    slots_[index].entry.issued = 0;
    slots_[index].open = false;
    // Descending, so the first entry opened is slot 0. Nothing depends on it,
    // and a reproducible slot assignment makes a failing check name the same
    // slot on both hosts.
    free_slots_.push_back(capacity - 1 - index);
  }
}

bool PendingRequestTable::has_free_entry() const { return !free_slots_.empty(); }

std::uint32_t PendingRequestTable::in_use() const { return in_use_; }

std::uint32_t PendingRequestTable::capacity() const {
  return static_cast<std::uint32_t>(slots_.size());
}

bool PendingRequestTable::open(RequestToken token, std::uint32_t static_id,
                               std::uint32_t outstanding, engine::Cycle issued,
                               std::uint32_t* slot) {
  if (free_slots_.empty()) {
    return false;
  }
  const std::uint32_t index = free_slots_.back();
  free_slots_.pop_back();

  slots_[index].entry.token = token;
  slots_[index].entry.static_id = static_id;
  slots_[index].entry.outstanding = outstanding;
  slots_[index].entry.issued = issued;
  slots_[index].open = true;
  ++in_use_;

  *slot = index;
  return true;
}

bool PendingRequestTable::arrive(std::uint32_t slot) {
  Slot& target = slots_[slot];
  // No guard for a closed slot or for a count already at zero. A slot is freed
  // exactly when its last line arrives, so no scheduled event outlives the
  // entry it names, and a guard here would absorb a scheduling defect into a
  // completion that silently never happens.
  --target.entry.outstanding;
  return target.entry.outstanding == 0;
}

void PendingRequestTable::close(std::uint32_t slot) {
  slots_[slot].open = false;
  free_slots_.push_back(slot);
  --in_use_;
}

const PendingRequestEntry& PendingRequestTable::entry(std::uint32_t slot) const {
  return slots_[slot].entry;
}

bool PendingRequestTable::is_open(std::uint32_t slot) const { return slots_[slot].open; }

}  // namespace model
}  // namespace nvarchsim
