#include "model/sm_cta_barrier.h"

#include <algorithm>
#include <cstddef>
#include <sstream>

namespace nvarchsim {
namespace model {

CtaBarrierUnit::CtaBarrierUnit()
    : ctas_(), cta_of_(), stats_(nullptr), supply_generation_(nullptr) {}

void CtaBarrierUnit::bind_stats(SmStats* stats) { stats_ = stats; }

void CtaBarrierUnit::bind_supply_generation(std::uint64_t* generation) {
  supply_generation_ = generation;
}

void CtaBarrierUnit::register_cta(std::uint32_t slot,
                                  const std::vector<trace::WarpHandle>& warps) {
  Cta cta;
  cta.slot = slot;
  cta.warps = warps;
  const std::size_t index = ctas_.size();
  ctas_.push_back(cta);
  for (std::size_t i = 0; i < warps.size(); ++i) {
    cta_of_[warps[i]] = index;
  }
}

void CtaBarrierUnit::register_cta(std::uint32_t slot,
                                  trace::WarpHandle warp_first,
                                  std::size_t warp_count) {
  Cta cta;
  cta.slot = slot;
  cta.warps.reserve(warp_count);
  for (std::size_t i = 0; i < warp_count; ++i) {
    cta.warps.push_back(warp_first + static_cast<trace::WarpHandle>(i));
  }
  const std::size_t index = ctas_.size();
  ctas_.push_back(cta);
  for (std::size_t i = 0; i < warp_count; ++i) {
    cta_of_[cta.warps[i]] = index;
  }
}

void CtaBarrierUnit::unregister_cta(std::uint32_t slot) {
  std::size_t at = 0;
  while (at < ctas_.size() && ctas_[at].slot != slot) {
    ++at;
  }
  if (at == ctas_.size()) {
    return;
  }
  for (std::map<std::uint8_t, Barrier>::iterator barrier = ctas_[at].barriers.begin();
       barrier != ctas_[at].barriers.end(); ++barrier) {
    for (std::size_t i = 0; i < barrier->second.slots.size(); ++i) {
      barrier->second.slots[i]->barrier_waiting = false;
      barrier->second.slots[i]->mark_issue_dirty();
      barrier->second.slots[i]->mark_supply_wait_dirty();
    }
  }
  for (std::size_t i = 0; i < ctas_[at].warps.size(); ++i) {
    cta_of_.erase(ctas_[at].warps[i]);
  }
  ctas_.erase(ctas_.begin() + static_cast<std::ptrdiff_t>(at));
  for (std::size_t i = at; i < ctas_.size(); ++i) {
    for (std::size_t w = 0; w < ctas_[i].warps.size(); ++w) {
      cta_of_[ctas_[i].warps[w]] = i;
    }
  }
}

void CtaBarrierUnit::release_if_complete(engine::Cycle now, Cta& cta,
                                         Barrier& barrier) {
  if (barrier.handles.empty() || barrier.handles.size() != cta.warps.size()) {
    return;
  }
  for (std::size_t i = 0; i < barrier.slots.size(); ++i) {
    barrier.slots[i]->barrier_waiting = false;
    barrier.slots[i]->barrier_release_at = now + 1;
    barrier.slots[i]->mark_issue_dirty();
    barrier.slots[i]->mark_supply_wait_dirty();
    if (supply_generation_ != nullptr && !barrier.slots[i]->exited &&
        barrier.slots[i]->stream.empty() && barrier.slots[i]->buffer_occupancy() == 0) {
      *supply_generation_ += 1;
    }
  }
  barrier.handles.clear();
  barrier.slots.clear();
  if (stats_ != nullptr) {
    stats_->count(SmStats::kCtaBarrierReleases);
  }
}

bool CtaBarrierUnit::arrive(engine::Cycle now, WarpSlot* warp,
                            std::uint8_t barrier_id) {
  return arrive_impl(now, warp, barrier_id, true);
}

bool CtaBarrierUnit::arrive_deferred(engine::Cycle now, WarpSlot* warp,
                                     std::uint8_t barrier_id) {
  return arrive_impl(now, warp, barrier_id, false);
}

bool CtaBarrierUnit::arrive_impl(engine::Cycle now, WarpSlot* warp,
                                 std::uint8_t barrier_id, bool blocks_warp) {
  const std::map<trace::WarpHandle, std::size_t>::const_iterator owner =
      cta_of_.find(warp->handle);
  if (owner == cta_of_.end()) {
    return false;
  }
  Cta& cta = ctas_[owner->second];
  Barrier& barrier = cta.barriers[barrier_id];
  if (std::find(barrier.handles.begin(), barrier.handles.end(), warp->handle) !=
      barrier.handles.end()) {
    return true;
  }
  warp->barrier_waiting = blocks_warp;
  if (!blocks_warp) {
    warp->barrier_release_at = 0;
    warp->deferred_barrier_pending = true;
  }
  warp->mark_issue_dirty();
  warp->mark_supply_wait_dirty();
  barrier.handles.push_back(warp->handle);
  barrier.slots.push_back(warp);
  if (stats_ != nullptr) {
    stats_->count(SmStats::kCtaBarrierArrivals);
  }
  release_if_complete(now, cta, barrier);
  return true;
}

bool CtaBarrierUnit::retire_warp(engine::Cycle now, trace::WarpHandle warp) {
  const std::map<trace::WarpHandle, std::size_t>::iterator owner = cta_of_.find(warp);
  if (owner == cta_of_.end()) {
    return false;
  }
  Cta& cta = ctas_[owner->second];
  cta.warps.erase(std::remove(cta.warps.begin(), cta.warps.end(), warp),
                  cta.warps.end());
  for (std::map<std::uint8_t, Barrier>::iterator it = cta.barriers.begin();
       it != cta.barriers.end(); ++it) {
    Barrier& barrier = it->second;
    for (std::size_t i = 0; i < barrier.handles.size(); ++i) {
      if (barrier.handles[i] != warp) {
        continue;
      }
      barrier.slots[i]->barrier_waiting = false;
      barrier.slots[i]->mark_issue_dirty();
      barrier.slots[i]->mark_supply_wait_dirty();
      barrier.handles.erase(barrier.handles.begin() + static_cast<std::ptrdiff_t>(i));
      barrier.slots.erase(barrier.slots.begin() + static_cast<std::ptrdiff_t>(i));
      break;
    }
    release_if_complete(now, cta, barrier);
  }
  cta_of_.erase(owner);
  return true;
}

std::string CtaBarrierUnit::pending_detail() const {
  for (const Cta& cta : ctas_) {
    for (const auto& entry : cta.barriers) {
      if (entry.second.handles.empty()) continue;
      std::ostringstream detail;
      detail << "CTA slot " << cta.slot << " barrier "
             << static_cast<unsigned>(entry.first) << " has "
             << entry.second.handles.size() << " of " << cta.warps.size()
             << " warp arrivals";
      return detail.str();
    }
  }
  return std::string();
}

}  // namespace model
}  // namespace nvarchsim
