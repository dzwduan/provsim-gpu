#include <sstream>

#include "engine/engine_seam.h"
#include "hard_failure.h"
#include "support/diagnostic.h"

namespace nvarchsim {
namespace engine {

// next_free is the whole of the state, per spec-03 section 5. If a second state
// variable appears here -- a queue of pending offers, a per-destination counter,
// a retry list -- this has stopped being the abstract bandwidth-plus-latency
// model the framework source describes, and spec-05's statements about which
// omissions bear on which statistic no longer hold.
struct Channel::Impl {
  Impl(Cycle channel_latency, std::uint32_t channel_bytes_per_cycle)
      : latency(channel_latency), bytes_per_cycle(channel_bytes_per_cycle), next_free(0) {}

  Cycle latency;
  std::uint32_t bytes_per_cycle;
  Cycle next_free;
};

Channel::Channel(Cycle latency, std::uint32_t bytes_per_cycle)
    : impl_(new Impl(latency, bytes_per_cycle)) {
  if (bytes_per_cycle == 0) {
    // offer divides by this, so a zero is undefined behaviour rather than a
    // wrong arrival cycle. It is refused where the parameter enters, because
    // the constructor has no Status to return and a division by zero further
    // away names neither the channel nor the parameter.
    std::ostringstream detail;
    detail << "a channel was constructed with bytes_per_cycle 0 and latency " << latency;
    fail_hard(support::diagnostic_id::kChannelBandwidthZero, detail.str());
  }
}

Channel::~Channel() {}

Cycle Channel::offer(Cycle now, std::uint32_t bytes) {
  // spec-03 section 5, and the three lines are the whole model:
  //
  //    start     = max(now, next_free)
  //    arrival   = start + latency
  //    next_free = start + ceil(bytes / bytes_per_cycle)
  //
  // The offer always succeeds. There is no retry: a request that cannot be
  // served at now is reported as a later arrival cycle and never as a rejection
  // the sender is expected to resend.
  const Cycle start = now > impl_->next_free ? now : impl_->next_free;
  const Cycle arrival = start + impl_->latency;

  // Integer throughout. A floating-point divide would put rounding inside the
  // arrival cycle, and the arrival cycle decides an ordering that spec-03
  // section 4 requires to reproduce across processes and across the two hosts.
  const Cycle size = static_cast<Cycle>(bytes);
  const Cycle rate = static_cast<Cycle>(impl_->bytes_per_cycle);
  const Cycle occupancy = (size + rate - 1) / rate;
  impl_->next_free = start + occupancy;

  return arrival;
}

bool Channel::would_block(Cycle now) const {
  // An optimisation of the caller's logic and not a second mechanism: a
  // component that ignores this and always offers gets the same timing, because
  // offer computes start from the same next_free this reads.
  return impl_->next_free > now;
}

Cycle Channel::next_accept_cycle(Cycle now) const {
  return impl_->next_free > now ? impl_->next_free : now;
}

}  // namespace engine
}  // namespace nvarchsim
