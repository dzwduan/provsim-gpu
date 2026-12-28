// Subject: the channel is latency plus serialisation at a bandwidth, and
// next_free is the whole of its state.
//
// The arrival cycles below are hand-computed from spec-03 section 5's three
// lines rather than read off an implementation, and the byte counts are chosen
// so that most of them are not divisible by the bandwidth: an implementation
// that truncated instead of rounding up agrees with a divisible case and
// disagrees with every one of these.

#include <cstdint>
#include <string>
#include <vector>

#include "check.h"
#include "engine/engine_seam.h"

using nvarchsim::engine::Channel;
using nvarchsim::engine::Cycle;
using nvarchsim::test::Failures;

namespace {

struct Offer {
  Cycle now;
  std::uint32_t bytes;
};

std::string at(std::size_t index) { return "offer " + std::to_string(index); }

void check_hand_computed_arrivals(Failures& failures) {
  // latency 4, bandwidth 8 bytes per cycle.
  //
  //   i  now  bytes  start=max(now,next_free)  arrival=start+4  next_free
  //   0    0     12                        0                4        0+2=2
  //   1    0      8                        2                6        2+1=3
  //   2    1      1                        3                7        3+1=4
  //   3   10      0                       10               14       10+0=10
  //   4   10     33                       10               14       10+5=15
  //
  // Offer 1 is an offer into a busy channel: it is made at cycle 0 and served
  // from cycle 2, which is back-pressure expressed as a later arrival and never
  // as a rejection the sender resends.
  //
  // Offer 3 carries no bytes and leaves next_free at now: a channel that had
  // rounded a zero up to one cycle of occupancy would shift offer 4.
  const Offer offers[] = {{0, 12}, {0, 8}, {1, 1}, {10, 0}, {10, 33}};
  const Cycle expected_arrival[] = {4, 6, 7, 14, 14};
  const Cycle expected_next_free[] = {2, 3, 4, 10, 15};

  Channel channel(4, 8);
  for (std::size_t i = 0; i < sizeof(offers) / sizeof(offers[0]); ++i) {
    const Cycle arrival = channel.offer(offers[i].now, offers[i].bytes);
    NVARCHSIM_CHECK_MSG(failures, arrival == expected_arrival[i],
                        at(i) + " arrived at " + std::to_string(arrival) + ", expected " +
                            std::to_string(expected_arrival[i]));
    // next_free is not readable, and would_block is what reads it: it is true
    // for every cycle below next_free and false from it on.
    NVARCHSIM_CHECK_MSG(failures, channel.would_block(expected_next_free[i] - 1), at(i));
    NVARCHSIM_CHECK_MSG(failures, !channel.would_block(expected_next_free[i]), at(i));
    NVARCHSIM_CHECK_MSG(
        failures,
        channel.next_accept_cycle(0) == expected_next_free[i], at(i));
    NVARCHSIM_CHECK_MSG(
        failures,
        channel.next_accept_cycle(expected_next_free[i] + 1) ==
            expected_next_free[i] + 1,
        at(i));
  }

  // A latency of zero and a bandwidth of one byte per cycle: the arrival is the
  // start cycle and the occupancy is the byte count.
  Channel narrow(0, 1);
  NVARCHSIM_CHECK(failures, narrow.offer(0, 5) == 0);
  NVARCHSIM_CHECK(failures, narrow.offer(0, 3) == 5);
  NVARCHSIM_CHECK(failures, narrow.offer(0, 1) == 8);
  NVARCHSIM_CHECK(failures, narrow.would_block(8));
  NVARCHSIM_CHECK(failures, !narrow.would_block(9));
}

std::uint64_t next_pseudo_random(std::uint64_t* state) {
  *state = (*state * 6364136223846793005ull) + 1442695040888963407ull;
  return *state >> 33;
}

// The same offer sequence twice, against a channel that has served nothing.
// Constructing a second channel is the reset: the seam has no reset member, and
// a channel whose only state is next_free is indistinguishable from a new one
// once next_free has been rewound.
void check_one_state_variable(Failures& failures) {
  std::vector<Offer> sequence;
  std::uint64_t state = 0xFEEDFACECAFEBEEFull;
  Cycle now = 0;
  for (std::size_t i = 0; i < 300; ++i) {
    now += next_pseudo_random(&state) % 5;
    Offer offer;
    offer.now = now;
    offer.bytes = static_cast<std::uint32_t>(next_pseudo_random(&state) % 257);
    sequence.push_back(offer);
  }

  std::vector<Cycle> first;
  Channel driven(6, 16);
  for (std::size_t i = 0; i < sequence.size(); ++i) {
    first.push_back(driven.offer(sequence[i].now, sequence[i].bytes));
  }

  Channel fresh(6, 16);
  for (std::size_t i = 0; i < sequence.size(); ++i) {
    const Cycle arrival = fresh.offer(sequence[i].now, sequence[i].bytes);
    NVARCHSIM_CHECK_MSG(failures, arrival == first[i],
                        at(i) + " differed between the driven channel and the reset one");
  }
}

// would_block and offer read the same next_free, so a component that consults it
// and one that always offers get the same timing. The two channels are driven
// identically, so their states are equal at every step and the prediction can be
// compared with the arrival it predicts.
void check_would_block_agrees_with_offer(Failures& failures) {
  const Cycle latency = 3;
  Channel predicted(latency, 4);
  Channel offered(latency, 4);

  std::uint64_t state = 0x0123456789ABCDEFull;
  Cycle now = 0;
  for (std::size_t i = 0; i < 200; ++i) {
    now += next_pseudo_random(&state) % 4;
    const std::uint32_t bytes = static_cast<std::uint32_t>(1 + (next_pseudo_random(&state) % 64));

    const bool blocked = predicted.would_block(now);
    const Cycle arrival = offered.offer(now, bytes);
    static_cast<void>(predicted.offer(now, bytes));

    // Blocked means the transfer cannot start at now, which is exactly an
    // arrival later than the latency alone would give.
    NVARCHSIM_CHECK_MSG(failures, blocked == (arrival > now + latency),
                        at(i) + ": would_block said " + (blocked ? "true" : "false") +
                            " and the arrival was " + std::to_string(arrival) + " at cycle " +
                            std::to_string(now));
  }
}

}  // namespace

int main() {
  Failures failures;
  check_hand_computed_arrivals(failures);
  check_one_state_variable(failures);
  check_would_block_agrees_with_offer(failures);
  return failures.report("engine channel");
}
