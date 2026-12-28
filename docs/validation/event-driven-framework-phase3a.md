# Event-driven framework, Phase 3A

Status: implemented locally; focused validation complete.

## Scope

Phase 3A extends completion-only SM sleep to a stable PRT-full admission wait.
It changes no modeled latency, capacity, bandwidth, placement, mapping or queue
depth.

The memory seam now returns an admission result instead of only a boolean. It
distinguishes PRT capacity from request-port occupancy and carries the exact
request-port ready cycle when that cycle is deterministic. The latter is the
input to Phase 3B; this slice sleeps only on PRT-full waits, whose release is an
accepted request completion already wired to wake the owning SM.

## Sleep predicate

After the normal tick, an SM may enter the extended wait only when:

- trace supply is caught up and aggregate supplied depth is zero;
- every resident warp still owns an in-flight or queued memory access;
- control, fixed-latency results, pending completion write-back and active
  address calculations hold no local transition;
- every queued address calculation is ready now;
- the granted sub-core was denied specifically because the per-SM PRT is full;
- warp stall/yield/barrier/spinloop state is stable over the next cycle.

The denied grant is not consumed, so the same sub-core would receive the port
on every omitted cycle. Other ready sub-cores would record shared-port
structural stalls. The profile snapshots those two counts before sleeping.

## Exact accounting

For every omitted cycle, Phase 3A restores:

- buffer-empty blocked warp-cycles;
- no-eligible-warp sub-core cycles;
- one memory-environment structural stall for each PRT-denied grant;
- one memory-queue structural stall for every other ready sub-core;
- the memory environment's PRT-exhaustion wait cycle.

The completion closes the PRT entry before it wakes the SM, preserving the
existing same-cycle admission ordering.

## Focused validation

The existing 130-CTA/two-launch full-GPU fixture still passes its exact normal
configuration totals, including 5,768 simulated cycles, 163 blocked dispatch
cycles and 14 completion-only skipped SM-cycles.

The same container is replayed a second time with a test-only one-entry PRT.
That run finishes without a fault, skips additional PRT-full SM cycles and
checks that each of the following totals is at least the number of skipped
cycles it owns:

- SM memory-environment structural stalls;
- SM buffer-empty warp-cycles;
- memory-environment PRT-exhaustion wait cycles.

`engine-channel` also checks that `next_accept_cycle()` agrees with the same
channel state used by `would_block()`.

Only these two focused tests were run for this slice.

## Next

Phase 3B consumes the exact port-ready cycle and deterministic address,
execution and write-back timers. It gives sleeping SMs a local wake and removes
them from the ready queue until the earliest such cycle. Profiling remains
deferred until that interface is complete.
