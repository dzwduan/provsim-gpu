# Dirty-warp scheduler design

Status: implemented through Phase 3C3; see the validation reports for the
rejected empty-warp experiment and the retained generation/bitmask design.

## Objective

Phase 3B removes an SM from the ready queue when all remaining transitions are
externally notified or have an exact local cycle. A runnable sub-core still
walks every resident warp in `issue()` each cycle, even when one issue changed
only one warp and every other warp's blocker is unchanged.

Phase 3C keeps the same scheduler policy and exact per-cycle counters while
reclassifying only warps whose relevant state changed.

## Cached classification

Each resident warp slot has one cached issue classification:

```
inactive
eligible
blocked by exactly one of:
  buffer empty, CTA barrier, stall timer, yield timer, wait mask,
  async-copy wait, pipe busy, memory queue full
blocked by multiple conditions
```

Constant-cache miss is not cached for every warp. The existing model performs
that cache lookup only after the arbiter chooses a candidate; Phase 3C retains
that behavior and dirties the chosen warp if the lookup blocks it.

The sub-core maintains:

- an ordered eligible set carrying the same warp identifiers the current
  arbiter receives;
- a count for every sole-blocker class;
- the active-warp count;
- a dirty slot list with one membership bit per slot.

At issue, all dirty slots are reclassified, then the counters are advanced from
the class counts in constant time. `issue.cycles_no_eligible_warp` increments
when the ordered eligible set is empty. The arbiter and youngest/greedy policy
receive the same sorted candidates as before.

## Dirty sources

| State change | Slots dirtied |
| --- | --- |
| warp admission/retirement | admitted/retired slot |
| fetch/decode/issue changes buffer front | that slot |
| stall/yield/released-barrier timer reaches its cycle | that slot |
| Control increments dependence counters | producer and any cached waiters on those counters |
| source read/write-back decrements a counter | waiters registered for that counter |
| CTA barrier arrival/release | affected CTA participants |
| async group open/close/completion | owning slot |
| memory queue changes from full to non-full | slots cached as queue-full in that domain |
| pipe reaches `next_free` | slots cached on that pipe |
| constant lookup changes selected row | selected slot |
| spinloop inserts/reissues rows | owning slot |

The first implementation may dirty all slots of one sub-core for a sub-core-wide
resource transition. It may not dirty all warps of all SMs. This preserves the
ownership boundary while avoiding an index structure before measurements show
one is necessary.

## Generation boundary

Every shared resource already represents readiness as a timestamp or an
explicit transition. Phase 3C adds a monotonically increasing generation only
where a state has no timestamp:

- dependence state per warp;
- memory queue capacity per domain;
- CTA barrier participant state;
- async-copy groups.

A cached classification records the generations it read. A generation mismatch
is equivalent to a dirty bit. No hash or fingerprint is used; generations are
the events that change simulation behavior.

## Timer ownership

The Phase 3B local-wake heap remains the owner of a sleeping SM. Inside a
runnable SM, a small per-sub-core timer queue dirties the slot or pipe waiters at
the exact ready cycle before classification. The timer queue never schedules a
second top-level event while the SM is already on `now + 1`; it becomes a local
wake source only when the sub-core has no other runnable transition.

## Counter preservation

The old scan increments a sole-blocker counter once per warp per cycle and the
no-eligible counter once per active sub-core per cycle. Phase 3C performs the
same additions from class counts:

```
counter[reason] += sole_blocked_warps[reason]
if eligible.empty() and active_warps != 0:
    issue.cycles_no_eligible_warp += 1
```

Multiple-blocker warps contribute to no sole-blocker counter, matching
`eligible_and_account()`. When a dirty transition occurs at cycle N, it is
applied in the same reverse-pipeline order as today before classification at N;
there is no interval approximation on a runnable sub-core.

## Implementation slices

### 3C1: cache buffer/timer state

Cache inactive, buffer-empty, CTA barrier, stall and yield classifications.
Fetch/decode/issue and timer transitions dirty one slot. Row-dependent checks
still run through the old path. This removes scans over empty resident warps,
the dominant population on wide-CTA memory waits.

Measured correction: on the retained BERT trace, stable empty buffers were only
3.9 million of 646 million classifications. The implementation preserved
behavior but regressed host time and was removed. Empty buffers are not the
dominant population for this workload, so this slice is closed as rejected.

### 3C2: row-state generations without ordered sets

Cache the classification of the current decoded row in fixed per-slot storage.
Reclassify on buffer-front, timer, dependence, async-group, pipe or memory-queue
generation changes. Rebuild the at-most-12-entry ordered eligible scratch only
from cached eligible bits at issue; do not maintain sorted sets on every
instruction transition.

### 3C3: shared resource waiter sets

Cache pipe-busy and memory-queue-full classes, with per-pipe and per-domain
waiter sets. Resource readiness dirties only those sets.

## Validation and profiling

Each slice compares one focused synthetic run against the pre-slice exact
cycles and all SM counters. The retained large SM120 BERT trace established
that row-dependent classification, not stable empty buffers, is the next
boundary. Further measurement uses generation-hit/miss counts before adding
the finer waiter indices of 3C3. These diagnostics select host-work priorities,
never model parameters.
