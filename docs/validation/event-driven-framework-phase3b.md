# Event-driven framework, Phase 3B

Status: deterministic local wakes implemented locally for request-port,
address-calculation, execution/write-back and warp timers.

## Scope

This slice consumes the exact `ready_cycle` published by a memory admission
blocked on the request port. It changes no channel bandwidth or latency. A
stable SM leaves the runnable set and re-enters at the first cycle the existing
channel state says an offer can start immediately.

The same local-wake path consumes the address-calculation unit's next period
boundary and source-release cycle. A calculating request or a queued request
whose issue period has not opened therefore schedules its exact next transition
rather than retaining the whole SM on `now + 1`.

It also consumes the earliest source-read or write-back cycle across fixed,
branch, barrier, special-function and tensor in-flight rows, plus the due cycle
of a memory completion waiting for the variable-latency write-back seat. The
wake only re-enters the existing `retire()` stage: fixed-result priority and a
variable result delayed by a collision remain decisions of that original stage.

Finally, the profile includes `stall_zero_at`, `yield_release_at` and the
one-cycle resume timer of an already released CTA barrier. An unreleased CTA
barrier and an active spinloop remain external waits and are not predicted.
Before a timer expires, buffer-empty is not a sole blocker and is not restored;
the sub-core's no-eligible cycle still is. Equal-cycle local timers share the
wake attribution, while a strictly earlier timer replaces the later reason.

## Local wake queue

Each sleeping SM owns a generation-tagged local wake. The full-GPU driver keeps
the wakes in a min-heap ordered by cycle and SM ID. An external completion or a
new CTA may wake the SM earlier; that cancels the local generation and leaves
the heap entry stale.

Top-level GPU wakes are also generation-tagged. A periodic `now + 1` wake can
supersede a later local event while other SMs remain runnable, so
`schedule_next()` republishes the earliest valid heap entry after every owner
event. When the last runnable SM sleeps, the local wake therefore remains in
the engine queue rather than being lost with the superseded event.

## Timing domains

- `engine::Channel::next_accept_cycle()` returns `max(now, next_free)`.
- The two-level model's `ServiceChannel` delegates to that rule in the SM clock
  domain.
- Its LTS-clock implementation inverts the existing `would_block()` tick
  conversion and rounds the first tick with remaining byte capacity back to an
  SM cycle.

The admission query and local wake use the same channel state; no second port
model or fitted interval is introduced.

## Accounting

The Phase 3A wait profile already snapshots the granted sub-core and other
ready queues. For a port wait, the omitted interval restores:

- buffer-empty and no-eligible issue counters;
- memory-environment and sibling queue structural stalls;
- the environment's L1-port wait cycles.

For a queued request before its address period, the profile restores one
address-calculation stall per affected sub-core per omitted cycle. A request
whose source release is pending owns a local wake but adds no address-stall
counter when no queued request waits behind it.

Reports retain the total `sm_wait_cycles_skipped` and split its admission
subset into PRT and request-port rows.

Address and execution rows identify the deterministic timer that selected the
local wake. A strictly earlier timer replaces the prior reason; equal-cycle
timers are both attributed because both transition on that wake.

## Focused validation

The full-GPU test adds one CTA with two warps, each issuing a global load whose
32 lanes touch 32 separate lines. The first access books the fixed-latency
request port for the line requests; the second access is address-ready and
waits on the port's exact ready cycle.

The run finishes without a fault and checks:

- request-port skipped cycles are non-zero;
- PRT skipped cycles are zero;
- SM memory-environment structural stalls cover the skipped port interval;
- memory-environment L1-port wait cycles cover the same interval.

The same test still runs the normal exact golden and the Phase 3A one-entry PRT
case. No other tests were added or run for this slice.

The normal fixture exercises address-period/release wakes. Its simulated
cycles, dispatch totals, no-eligible-warp total and buffer-empty total remain at
their exact pre-slice golden values, while address-wait skipped cycles become
non-zero. Generation supersession may now create stale scheduler events, so the
diagnostic invariant is accepted ticks plus observed stale wakes no greater
than scheduled wakes; stale events remaining after run completion are ignored.

The same normal fixture produces non-zero execution-wait skipped cycles while
retaining those exact architecture golden values. Execution timers add no
per-cycle counter of their own; the omitted issue scans remain buffer-empty and
no-eligible cycles under the stable wait predicate.

A final focused run emits one DADD with control stall 8 and the independently
measured 48-cycle opcode latency. It records non-zero warp-timer and execution
skips, zero memory/address/admission skips, one issued instruction and a clean
finish. This separates a true timer wake from the normal fixture where another
transition can remain earlier.

## Next

Phase 3C makes scheduler scans dirty-event driven. Profiling follows that
framework boundary and decides which remaining runnable state is worth further
host optimization; it does not select architecture parameters.
