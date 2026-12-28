# Event-driven transition contract

Status: Phase 3 design, following the completion-only SM sleep of Phase 2.

## Objective

The full-GPU driver currently keeps every runnable SM on a `now + 1` cadence.
Phase 2 removes an SM only when accepted memory completions are its sole
possible transition. It cannot skip a cycle when a queued address calculation
is waiting for memory admission, a pipe/timer has a known future release, or no
warp state changed since the previous scheduler scan.

Phase 3 makes each component state who owns its next transition. It changes no
latency, capacity, bandwidth, placement, mapping or queue depth.

## Transition ownership

| Transition | Owner | Wake form |
| --- | --- | --- |
| fetch/decode/control stage advance | sub-core | next local cycle |
| stall/yield/barrier timer expiry | sub-core | exact local cycle |
| fixed/tensor result read/write-back | execution pipe/sub-core | exact local cycle |
| address-calculation period/release | memory queue | exact local cycle |
| memory request-port availability | memory model | exact admission cycle |
| PRT space becoming available | memory environment | notification when an entry closes |
| accepted access completion | memory environment | existing completion notification |
| dependence counter change | producer transition | mark affected scheduler dirty |
| CTA barrier release | CTA barrier unit | mark participant schedulers dirty |
| trace supply | full-GPU supplier | generation change and SM wake |
| spinloop release publication | release map/environment | wake registered waiter |

The driver never predicts an externally owned cycle. An external owner either
returns an exact deterministic admission cycle or sends a notification when its
state changes.

## SM transition result

After servicing an SM at cycle N, the pipeline returns one transition result:

```
run_next_cycle       local pipeline work can change state at N + 1
local_wake           earliest later deterministic local transition, if any
external_waits       admission, completion, supply, CTA barrier, spin release
accounting_profile   counters that per-cycle polling would increment while idle
```

`run_next_cycle` dominates `local_wake`. If it is false, the driver removes the
SM from the runnable set and schedules at most one local wake at `local_wake`.
External notifications may move that wake earlier. Existing generation-tagged
wakes make the superseded event stale without changing simulated ordering.

The result is computed from state already visited by the normal tick. It must
not add a second all-warp scan after every tick.

## Memory admission

`would_accept()` currently combines two different waits:

- a request port with a deterministic next-free cycle;
- a full PRT whose release depends on a future line completion.

They become one admission result carrying `accepted`, a block reason and an
optional exact ready cycle. The memory model exposes the next request-port
acceptance cycle rather than its channel state. When the PRT is full, the
environment latches that an attached SM is waiting and notifies it after
`prt_.close()`; the completion itself still follows the existing token path.

A denied request remains in the sub-core queue. There is no resubmission of an
accepted request and no retry queue in the engine.

## Counter preservation

Skipping host work must preserve simulated statistics. A component records the
block reason and the first omitted cycle when it leaves the runnable set. On
wake it adds the exact number of omitted cycles to the same counter the old
per-cycle query incremented.

The ordering of checks remains observable. For example, `would_accept()` checks
PRT capacity before the request port; an interval during which both are blocked
is charged to PRT until the completion that frees it, then to the port only if
the port is still blocked. Phase 3 keeps that priority rather than splitting or
redistributing the cycles.

Issue-side per-warp block counters need a snapshot only when every scheduler is
stable over the skipped interval. If that cannot be proven, the SM remains
runnable. Conservative failure to sleep costs host time but does not change a
simulated result.

## Same-cycle ordering

- A GPU owner event runs at most once per simulated cycle.
- A notification delivered before that event joins the existing wake at N.
- A notification delivered after it schedules N + 1.
- PRT space is published after `prt_.close()` and before its completion sink is
  invoked, preserving the current completion-handler admission behavior.
- A stage transition created during a tick cannot advance a second stage in the
  same tick; reverse pipeline order remains unchanged.

## Implementation order

### 3A: memory admission

Replace request-port polling with exact ready cycles and PRT-full polling with a
latched notification. Extend the Phase 2 wait accounting to the two admission
reasons. This targets the large-workload PRT and memory-environment polling path
without changing the issue scheduler.

### 3B: deterministic local wake

Expose next transitions from `SubCoreMemoryQueue`, execution results,
completion write-back and warp timers. The SM returns their minimum and leaves
the ready queue until that cycle when no stage can advance earlier.

### 3C: dirty scheduler

Dependence, barrier, supply and timer transitions mark only affected warp
schedulers dirty. A sub-core with no dirty warp and no stage transition does not
rebuild the eligible set. This removes unchanged-warp scans after the framework
already has correct wake ownership.

## Validation policy

Each slice gets one focused synthetic before/after parity test covering the
transition it skips and one relevant existing test. Full regressions and remote
workload reruns are deferred until the Phase 3 interfaces are complete.

Profiling follows 3A and 3B on the fixed large-workload trace. It decides which
remaining transition path to optimize; it does not decide architecture timing
parameters.
