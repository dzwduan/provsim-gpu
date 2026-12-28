// Row: the spin loop, spec-04 section 10.4.
//
// A warp waiting on another CTA's release runs its poll loop until the release
// is observable. How many iterations that takes is not a property of the
// program: it is the wait divided by the period of the loop, and both terms
// belong to the machine. include/model/sm_spinloop.h exists because a trace
// carries the count the recording machine produced -- replaying it makes the
// simulated exit time equal the traced one by construction, and the
// operand-driven policy replaces that count with an exit read from the
// simulated hierarchy. This row measures the divisor of that count.
//
// Every warp of the group runs the same loop and the roles differ only in what
// ends it:
//
//     producer CTA  | guard | start release | poll x K | release | poll |
//     consumer CTAs |       ... poll .. hit |  poll poll poll poll poll |
//                                           ^ region begins           ^ ends
//
// The producer's delay is K iterations of the identical loop, so the wait is
// stated in the loop's own period rather than in cycles of some other pipe:
// whatever the poll costs on a part, the producer's delay is K of them and a
// waiting warp runs K plus the one or two it takes to see the store. That is
// the iteration count this row is the ground truth for, and it is the same
// number on both parts by construction. What the harness prints is the divisor,
// because its value is cycles over the operations the region reports and the
// operations here are the iterations: a count cannot be both the numerator's
// divisor and the printed value.
//
// Three points, one mechanism:
//
//     wait_k32     the producer polls 32 times before releasing
//     wait_k128    the producer polls 128 times before releasing
//     body_k128    128 times, with 16 dependent FFMA in the poll body
//
// The first two say the period does not depend on the wait: a warp that waits
// four times as long runs four times as many iterations of the same loop, which
// is what the model's iteration count rests on. The third says the period is
// the loop's serial cost and not a fixed poll cadence -- the body's chain feeds
// the address the poll load reads, so the load cannot start before the chain
// ends, and the period moves by the chain.
//
// The start release is what makes the delay exact. Without it a warp's region
// would begin when its CTA was scheduled and the wait would carry the launch
// skew between the producer's SM and the consumer's; with it, every warp of the
// group leaves its rendezvous on one store's arrival and the producer's K polls
// begin where the consumers' do. The guard before the start release is a
// dependent FFMA chain, outside the region on every warp, long enough that no
// CTA of the group is still reading its token when that store lands.
//
// The poll is ld.relaxed.gpu.global.u32 and the release is
// red.release.gpu.global.add.u32. Device scope is not decoration: it is the
// whole reason the loop costs what it does, because a poll that could hit in
// this SM's own L1 would never observe a store issued on another SM. The loop
// is serialised by its own exit test rather than by an address dependency --
// the branch waits for the load, which is the shape spec-01 section 3.3 encodes
// as roles 4, 2 and 3 and the shape the model reissues.
//
// This is the row that declares the co-residency exception. Every other row in
// the set fails if a second CTA reaches its SM, because a co-tenant would be
// competing for the structure being measured. Here one resident CTA cannot
// produce the measurement at all: there would be nobody to wait for. The
// manifest declares residency.expect = co-resident and the harness fails the
// run when the peak it observes is one.
//
// A warp that never observes its release would spin forever, so both waits are
// bounded and a warp that reaches the bound reports zero operations, which the
// harness rejects as a region that did not run. A number is therefore only
// produced when every warp of every group observed a store made by another CTA.

#include "../harness.cuh"
#include "../row.h"

// Passes of eight dependent FFMA the producer runs before the start release. It
// covers the skew between the CTAs of a group reaching their first poll and it
// is outside the region on every warp, so neither its cost nor its shape is
// part of what this row measures.
#define SPINLOOP_GUARD_PASSES 512

// Iterations either loop may run before the row gives up on the handshake.
#define SPINLOOP_SPIN_CAP 65536ull

__device__ __forceinline__ unsigned nvarchsim_poll(const unsigned* address) {
  unsigned observed;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(observed) : "l"(address) : "memory");
  return observed;
}

__device__ __forceinline__ void nvarchsim_release(unsigned* address, unsigned value) {
  asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(address), "r"(value) : "memory");
}

// The group is four CTAs: one produces the releases and three wait for them.
// Every one of the sixteen warp slots of a group reports cycles over its own
// iteration count, and because both roles run the same loop the whole
// population reports the same period -- the producer's slots are not outliers
// the median has to survive, they are the same measurement bounded by a count
// instead of by a store.
//
// The flag is a word of the sink buffer, one 128-byte line per group, and this
// is the one row that writes nothing else to the sink: the flag has to survive
// from one repetition to the next, and a warp waits for the word to differ from
// what it read on entry rather than for a particular value, so an uninitialised
// buffer and an incrementing one are equally good.
#define SPINLOOP_ROW(NAME, DELAY_ITERATIONS, POLL_BODY)                                      \
  extern "C" __global__ void NAME(RegionOutput out) {                                        \
    const unsigned raw0 = out.input[0];                                                      \
    const unsigned raw1 = out.input[1];                                                      \
    float acc = __uint_as_float(raw0);                                                       \
    unsigned* const flag = reinterpret_cast<unsigned*>(out.sink) + (blockIdx.x >> 2) * 32u;  \
    const bool producer = (blockIdx.x & 3u) == 0u;                                           \
    const unsigned token = nvarchsim_poll(flag);                                             \
    if (producer) {                                                                          \
      _Pragma("unroll 1") for (int pass = 0; pass < SPINLOOP_GUARD_PASSES; ++pass) {          \
        _Pragma("unroll") for (int r = 0; r < 8; ++r) {                                       \
          asm volatile("fma.rn.f32 %0, %0, %1, %2;"                                          \
                       : "+f"(acc)                                                           \
                       : "f"(__uint_as_float(raw0)), "f"(__uint_as_float(raw1)));            \
        }                                                                                     \
      }                                                                                       \
      if (threadIdx.x == 0u) {                                                                \
        nvarchsim_release(flag, 1u + (__float_as_uint(acc) >> 31));                            \
      }                                                                                       \
    }                                                                                          \
    unsigned started = token;                                                                  \
    unsigned long long arrivals = 0;                                                           \
    while (started == token && arrivals < SPINLOOP_SPIN_CAP) {                                 \
      started = nvarchsim_poll(flag);                                                          \
      ++arrivals;                                                                              \
    }                                                                                          \
    unsigned observed = started;                                                               \
    unsigned long long spins = 0;                                                              \
    const unsigned long long delay =                                                           \
        producer ? static_cast<unsigned long long>(DELAY_ITERATIONS) : SPINLOOP_SPIN_CAP;      \
    NVARCHSIM_REGION_BEGIN(out);                                                               \
    while (observed == started && spins < delay) {                                             \
      _Pragma("unroll") for (int r = 0; r < (POLL_BODY); ++r) {                                 \
        asm volatile("fma.rn.f32 %0, %0, %1, %2;"                                              \
                     : "+f"(acc)                                                               \
                     : "f"(__uint_as_float(raw0)), "f"(__uint_as_float(raw1)));                \
      }                                                                                         \
      observed = nvarchsim_poll(flag + (__float_as_uint(acc) >> 31));                            \
      ++spins;                                                                                   \
    }                                                                                             \
    if (producer && threadIdx.x == 0u) {                                                          \
      nvarchsim_release(flag, 1u + static_cast<unsigned>(spins >> 63));                            \
    }                                                                                              \
    while (observed == started && spins < SPINLOOP_SPIN_CAP) {                                      \
      _Pragma("unroll") for (int r = 0; r < (POLL_BODY); ++r) {                                     \
        asm volatile("fma.rn.f32 %0, %0, %1, %2;"                                                   \
                     : "+f"(acc)                                                                    \
                     : "f"(__uint_as_float(raw0)), "f"(__uint_as_float(raw1)));                     \
      }                                                                                              \
      observed = nvarchsim_poll(flag + (__float_as_uint(acc) >> 31));                                 \
      ++spins;                                                                                        \
    }                                                                                                 \
    const bool handshake = spins < SPINLOOP_SPIN_CAP && arrivals < SPINLOOP_SPIN_CAP;                 \
    NVARCHSIM_REGION_END(out, handshake ? spins : 0ull, spins);                                       \
  }                                                                                                   \
  static cudaError_t NAME##_launch(const BenchLaunch& launch, const RegionOutput& out) {              \
    return nvarchsim_launch(NAME, launch, out);                                                       \
  }

// acc is 1.0f and the chain is acc * 1.0f + 0.0f, so the shift that feeds the
// poll address is zero on every iteration and the address is the flag. ptxas
// cannot prove that, which is the point: with a body the address waits for the
// chain, and without one the whole expression is loop invariant and leaves the
// loop. The release value is 1 for the same reason -- it is one plus the sign
// of a count, so the store cannot be issued ahead of the loop it must follow.
SPINLOOP_ROW(spinloop_wait_k32, 32, 0)
SPINLOOP_ROW(spinloop_wait_k128, 128, 0)
SPINLOOP_ROW(spinloop_body_k128, 128, 16)

static const BenchPointCode kPoints[] = {
    {"spinloop_wait_k32", spinloop_wait_k32_launch},
    {"spinloop_wait_k128", spinloop_wait_k128_launch},
    {"spinloop_body_k128", spinloop_body_k128_launch},
};

const BenchPointCode* spinloop_points(unsigned* count) {
  *count = sizeof(kPoints) / sizeof(kPoints[0]);
  return kPoints;
}
