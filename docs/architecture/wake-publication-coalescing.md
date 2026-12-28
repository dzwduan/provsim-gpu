# Wake publication coalescing design

Status: implemented and measured; see
`docs/validation/wake-publication-coalescing.md`.

## Measured problem

Quiescent-SM wakes reduce retained BERT SM ticks from 28,069,341 to 8,718,487,
but the driver publishes 541,655 top-level wakes for 173,892 accepted tick
events. Generation checks discard 367,763 stale events.

The dominant redundant shape occurs inside one GPU owner event:

1. each serviced SM that becomes quiescent pushes a local wake and immediately
   calls `request_wake()`;
2. another serviced SM may publish an earlier local wake; and
3. `schedule_next()` publishes `now + 1` when any SM remains runnable, making
   every farther wake from steps 1 and 2 stale before the owner event returns.

Those publications cannot influence execution between steps because the engine
does not dispatch another event until the current callback returns.

## Contract

An owner event collects candidate cycles and publishes once, after dispatch,
all runnable SM service and CTA reap have completed.

Candidate priority is the minimum cycle, not a policy order:

- `now + 1` when at least one SM remains runnable;
- the earliest valid generation-tagged local SM wake;
- the current launch's activation-ready cycle;
- `now + 1` when a CTA is ready to attempt dispatch and the driver is not
  capacity-blocked.

If a runnable SM exists, `now + 1` is earlier than every retained local wake:
the quiescent profile already refuses a local wake at or before the next cycle.
The driver can therefore return after publishing `now + 1` without inspecting
the local heap.

When no SM is runnable, `schedule_next()` computes the minimum of the local and
dispatch candidates, then calls `request_wake()` once. A capacity-blocked
dispatch and a launch whose CTAs are all resident contribute no polling
candidate; their existing retirement/completion notification remains the
owner.

## External events

Memory completion remains outside the GPU callback and may publish an earlier
wake immediately. Its generation change necessarily leaves an already queued
later event stale because the engine queue has no cancellation operation. This
batch does not hide or reimplement that cost.

`schedule_local_wake()` is called only from `service_sm()` inside the GPU owner
callback. It continues to update the per-SM generation and local min-heap, but
no longer publishes a top-level event itself.

## Invariants

- Accepted top-level GPU event cycles and all simulated/architecture statistics
  remain identical.
- Local wake heap ordering and generation validation remain unchanged.
- A same-cycle external completion still follows `request_wake()`'s existing
  before/after-current-tick rule.
- No local wake is lost when all SMs become quiescent: the single publication
  at callback exit uses the heap minimum.
- No feature flag, timing parameter or alternate scheduler is introduced.

## Acceptance

The change is retained only if focused full-GPU parity passes, Kimi reports no
High or Medium correctness issue, retained BERT preserves every non-host
scheduler result, stale wake events fall materially, and mean run time does not
regress beyond normal two-run variation.
