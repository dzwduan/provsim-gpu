# Event-driven framework, phase 2

Status: implementation complete locally; remote large-trace validation in
progress. This phase advances [the design notes](../architecture/nvas-ref.md) section 1 but does not complete its
full acceptance criteria.

## Scope

Phase 2 removes an SM from the full-GPU ready queue when its only possible next
transition is an already accepted memory request completing. It changes no
modeled latency, capacity, bandwidth, placement, hash or queue depth.

An SM may sleep only when all of the following are true after its normal tick:

- the trace supplier generation is caught up;
- the aggregate supplied instruction depth is zero, which covers stream,
  fetched and decoded rows until issue;
- control, fixed-latency execution, address calculation, memory queues and
  pending completion write-backs contain no internal transition;
- every resident warp has at least one accepted outstanding memory request;
- no resident warp has an active spinloop region, CTA barrier wait or issue
  timer extending into the skipped interval.

The unique-warp outstanding count changes on the first accepted request for a
warp and on its final applied completion. A completion marks its owning SM
runnable before scheduling the GPU owner. Admission also marks the selected SM
runnable. The owner iterates a sorted runnable-SM queue, and CTA retirement
only queries SMs actually serviced in that owner event.

## Exact accounting

While the predicate above remains true, the omitted sub-core tick has one
fixed observable effect: every resident warp is solely blocked by an empty
instruction buffer, and each sub-core containing such a warp has no eligible
warp. On wake-up, the simulator therefore adds:

```
skipped cycles * resident warps       to issue.blocked.buffer_empty
skipped cycles * active sub-cores     to issue.cycles_no_eligible_warp
```

All other per-cycle counters are zero in this state. The profile is captured
when the SM sleeps, before a completion can change its live queues.

## Local verification

The full-GPU fixture exercises 130 CTAs that each reserve a 1024-thread block
on the 128-SM target, followed by a second launch. It reports:

```
gpu.dispatch_cycles_blocked              = 163
gpu.scheduler.sm_wait_cycles_skipped      = 14
gpu.launch_0.completed_at                 = 3078
gpu.launch_1.ready_at                     = 3078
gpu.launch_1.first_dispatch               = 5738
gpu.launch_1.activation_cycles            = 2660
```

The smaller pre-expansion smoke comparison preserved `sim.cycles = 2890` and
every non-elapsed, non-scheduler report field while reducing GPU tick events
from 231 to 218 and SM tick events from 458 to 430. The 28 omitted SM-cycles
were restored exactly in the existing issue counters.

The following local tests pass:

- engine queue;
- SM dependence, issue, memory, spinloop and composed environment;
- two-level memory environment;
- full-GPU replay driver.

`git diff --check` also passes.

## Fixed-overhead check

Before the final ready-queue compaction, eight same-host alternating Hotspot
pairs compared a reconstructed Phase 1 binary with the Phase 2 state machine.
All report fields other than elapsed/rate and scheduler diagnostics were
identical. Phase 1 averaged 3.290 seconds and Phase 2 averaged 3.301 seconds,
a 0.34% difference inside the overlapping run ranges. Final ready-queue
compaction must repeat this A/B before this phase is accepted.

Two rejected intermediate implementations are not retained: a post-tick scan
of every resident warp and an Issue-loop candidate classifier. Both produced
the right simulated report but added measurable Hotspot host time. The final
predicate uses O(1) supplied-depth and outstanding-warp aggregates and scans
resident state only after those aggregates prove a completion-only wait is
possible.

## Remaining validation

- Repeat the final ready-queue Hotspot A/B.
- Compare all eight workload reports byte-for-byte after removing only elapsed,
  rate and scheduler diagnostic rows.
- Run complete SpMV at least twice and report run-stage time, wall time, RSS,
  SM tick reduction and simulation rows/s against Phase 1.
- Profile complete SpMV. This phase is not section 1 completion unless the
  remaining periodic issue/fetch polling meets the thresholds in [the design notes](../architecture/nvas-ref.md).
- Complete the independent Claude review and resolve every supported-run high
  or medium finding.
