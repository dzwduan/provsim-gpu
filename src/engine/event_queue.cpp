#include "engine/event_queue.h"

namespace nvarchsim {
namespace engine {

EventQueue::EventQueue() : buckets_(), size_(0), peak_size_(0), next_sequence_(0) {}

void EventQueue::push(Cycle at, Component* target, const EventTag& tag) {
  ScheduledEvent event;
  event.cycle = at;
  event.sequence = next_sequence_;
  event.target = target;
  event.tag = tag;
  ++next_sequence_;
  buckets_[at].events.push_back(event);
  size_ += 1;
  if (size_ > peak_size_) peak_size_ = size_;
}

bool EventQueue::pop(ScheduledEvent* out) {
  if (buckets_.empty()) {
    return false;
  }
  std::map<Cycle, CycleBucket>::iterator first = buckets_.begin();
  CycleBucket& bucket = first->second;
  *out = bucket.events[bucket.next++];
  size_ -= 1;
  if (bucket.next == bucket.events.size()) {
    buckets_.erase(first);
  }
  return true;
}

bool EventQueue::empty() const { return size_ == 0; }

std::size_t EventQueue::size() const { return size_; }

std::size_t EventQueue::peak_size() const { return peak_size_; }

}  // namespace engine
}  // namespace nvarchsim
