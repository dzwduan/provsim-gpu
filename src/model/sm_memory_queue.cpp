#include "model/sm_memory_queue.h"

namespace nvarchsim {
namespace model {

SubCoreMemoryQueue::SubCoreMemoryQueue()
    : queue_(),
      calculating_(),
      released_(),
      capacity_(),
      depth_(),
      period_(1),
      latency_(0),
      next_calculation_(0),
      generation_(0) {
  released_.warp_local = 0;
  released_.async_group = kNoAsyncGroup;
}

void SubCoreMemoryQueue::configure(std::uint32_t lg_capacity, std::uint32_t mio_capacity,
                                   std::uint32_t address_calculation_period,
                                   std::uint32_t address_calculation_latency) {
  capacity_[static_cast<std::uint8_t>(MemoryQueueDomain::Lg)] = lg_capacity;
  capacity_[static_cast<std::uint8_t>(MemoryQueueDomain::Mio)] = mio_capacity;
  period_ = address_calculation_period == 0 ? 1 : address_calculation_period;
  latency_ = address_calculation_latency;
}

bool SubCoreMemoryQueue::holds(std::size_t warp_local) const {
  for (std::size_t i = 0; i < calculating_.size(); ++i) {
    if (calculating_[i].request.warp_local == warp_local) {
      return true;
    }
  }
  for (std::size_t i = 0; i < queue_.size(); ++i) {
    if (queue_[i].warp_local == warp_local) {
      return true;
    }
  }
  return false;
}

AddressRegisterKind address_register_of(const trace::StaticInstruction& row) {
  for (std::uint8_t i = 0; i < row.src_count && i < 6; ++i) {
    if (row.src[i].kind == trace::OperandKind::UniformReg) {
      return AddressRegisterKind::Uniform;
    }
    if (row.src[i].kind == trace::OperandKind::Reg) {
      return AddressRegisterKind::Regular;
    }
  }
  return AddressRegisterKind::Immediate;
}

MemoryQueueDomain memory_queue_domain_of(const trace::StaticInstruction& row) {
  return row.space == trace::MemorySpace::Shared ? MemoryQueueDomain::Mio
                                                 : MemoryQueueDomain::Lg;
}

bool SubCoreMemoryQueue::accepts(const trace::StaticInstruction& row) const {
  const std::uint8_t domain = static_cast<std::uint8_t>(memory_queue_domain_of(row));
  return depth_[domain] < capacity_[domain];
}

void SubCoreMemoryQueue::push(const MemoryQueueEntry& request) {
  queue_.push_back(request);
  const std::uint8_t domain =
      static_cast<std::uint8_t>(memory_queue_domain_of(*request.instruction.row));
  depth_[domain] += 1;
  generation_ += 1;
}

const MemoryQueueEntry* SubCoreMemoryQueue::begin_calculation(engine::Cycle now) {
  Calculating entry;
  entry.request = queue_.front();
  entry.release_at = now + latency_;
  queue_.pop_front();
  calculating_.push_back(entry);
  next_calculation_ = now + period_;
  return &calculating_.back().request;
}

const MemoryQueueEntry* SubCoreMemoryQueue::take_released(engine::Cycle now) {
  if (calculating_.empty() || calculating_.front().release_at > now) {
    return nullptr;
  }
  released_ = calculating_.front().request;
  calculating_.pop_front();
  const std::uint8_t domain =
      static_cast<std::uint8_t>(memory_queue_domain_of(*released_.instruction.row));
  depth_[domain] -= 1;
  generation_ += 1;
  return &released_;
}

bool SubCoreMemoryQueue::next_transition_after(engine::Cycle now,
                                               engine::Cycle* at) const {
  bool found = false;
  engine::Cycle next = 0;
  if (!calculating_.empty()) {
    next = calculating_.front().release_at > now
               ? calculating_.front().release_at
               : now + 1;
    found = true;
  }
  if (!queue_.empty() && next_calculation_ > now &&
      (!found || next_calculation_ < next)) {
    next = next_calculation_;
    found = true;
  }
  if (found) *at = next;
  return found;
}

MemoryPortArbiter::MemoryPortArbiter() : next_(0), granted_(kNoGrant) {}

void MemoryPortArbiter::arbitrate(const bool* requesting, std::size_t count) {
  granted_ = kNoGrant;
  if (count == 0) {
    return;
  }
  next_ %= count;
  for (std::size_t i = 0; i < count; ++i) {
    const std::size_t at = (next_ + i) % count;
    if (requesting[at]) {
      granted_ = static_cast<std::uint32_t>(at);
      return;
    }
  }
}

void MemoryPortArbiter::consume() {
  if (granted_ == kNoGrant) {
    return;
  }
  next_ = static_cast<std::size_t>(granted_) + 1;
  granted_ = kNoGrant;
}

MemoryTokenTable::MemoryTokenTable() : sm_id_(0), next_(0), live_() {}

void MemoryTokenTable::configure(std::uint32_t sm_id) {
  sm_id_ = sm_id;
  next_ = 0;
  live_.clear();
}

RequestToken MemoryTokenTable::allocate(const OutstandingAccess& access) {
  // model_seam.h fixes the layout: sm_id in the high 16 bits and a per-SM
  // counter in the low 48. The counter is not reused when an access completes,
  // so a completion that arrives twice names a token that is no longer live
  // rather than a different access that has taken its place.
  const RequestToken token = (static_cast<RequestToken>(sm_id_ & 0xFFFFu) << 48) |
                             (next_ & 0x0000FFFFFFFFFFFFull);
  next_ += 1;
  live_[token] = access;
  return token;
}

bool MemoryTokenTable::take(RequestToken token, OutstandingAccess* out) {
  std::map<RequestToken, OutstandingAccess>::iterator at = live_.find(token);
  if (at == live_.end()) {
    return false;
  }
  *out = at->second;
  live_.erase(at);
  return true;
}

}  // namespace model
}  // namespace nvarchsim
