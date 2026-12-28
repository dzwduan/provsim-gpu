# MSHR retry batching

Status: behavior-equivalent batching complete for the two-level hierarchy.

The previous `CacheNode` held every request blocked by a full MSHR table or a
committing fill in one vector. Every fill completion scheduled one same-cycle
event per waiter. SpMV therefore performed many retries that immediately
returned to the same vector.

The retained implementation separates ownership while preserving the exact
legacy retry order:

```text
request blocked
  +-- same line is filling -> PendingFill.retry_waiters
  `-- MSHR table is full   -> CacheNode.capacity_waiters

fill commits
  -> snapshot all node waiters by enqueue sequence
  -> one same-cycle retry-batch event
  -> replay snapshot order inline
       +-- progress
       `-- requeue under the current blocker
```

The snapshot includes waiters owned by other filling lines. This is required
for behavior equivalence in this model: each retry calls
`SectorArray::resident()`, and a partial resident line advances exact LRU state.
Retry events also rotate old waiters behind requests that arrived earlier in
the same cycle. Two stricter directed-queue experiments changed SpMV from
1,379,559 cycles to 1,381,805 and 1,386,666 cycles, respectively, and were not
retained. Skipping those logical retries would be a memory-model change, not a
host-only optimization.

The final implementation removes only event publication overhead. New counters
report logical queue activity separately from batch events:

```text
memory.two_level.mshr-retry-waiters-enqueued
memory.two_level.mshr-retry-waiters-woken
memory.two_level.mshr-retry-waiters-progressed
memory.two_level.mshr-retry-waiters-requeued
memory.two_level.mshr-retry-batches
memory.two_level.mshr-retry-max-depth
```

## Validation

The local AppleClang core lane and the `ada-01` GCC 11.4/CUDA 12.6/NVBit lane
pass all 54 portable tests. A committed MSHR=1 fixture submits four distinct
lines, requires all four completions, checks retry accounting, and requires
fewer batch events than logical waiter wakes.

The fixed producer-v3 SpMV replay is under
`$HOME/nvarchsim-cache-results-20260825/p1-mshr-batched-exact`.
Stencil, which records no MSHR retry waiter, is under `p1-mshr-directed`.

| Workload | Sim cycles before | Sim cycles after | Existing non-host diff |
|---|---:|---:|---:|
| SpMV | 1379559 | 1379559 | empty |
| Stencil | 2976889 | 2976889 | empty |

SpMV reports:

| Metric | Value |
|---|---:|
| waiter enqueues | 153706034 |
| waiter wakes | 153706034 |
| waiter progress | 9599615 |
| waiter requeues | 144106419 |
| retry batch events | 9794600 |
| maximum node depth | 137 |

Batching reduces retry event publication by about 15.7 times. The single SpMV
process run was 420.75 seconds versus 408.33 seconds for the preceding lazy
reader run; this is not evidence of a runtime improvement. The result is kept
for its event reduction and exact behavior, not for a wall-time claim.
