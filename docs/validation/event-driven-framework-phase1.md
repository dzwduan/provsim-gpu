# Event-driven framework, phase 1

Status: implemented and behavior-verified on `ada-01`. This is the first
framework slice of [the design notes](../architecture/nvas-ref.md) section 1, not completion of that section:
active SM pipelines still advance once per simulated cycle.

## Scope

The baseline is the clean simulator at
`88c6a1e92d9109a6ba720fd9640fc2c6d5ebd002`, recorded in
`pre-eventization-baseline-88c6a1e.md`. Hardware lanes and producer-v3 traces
are reused unchanged from `campaign-dc37f80-v3-20260821`.

This phase changes host execution in two places and no modeled parameter:

1. `GpuReplayDriver` owns one generation-tagged wake event. An earlier wake
   invalidates the older event, a same-cycle memory completion cannot run the
   GPU twice, and kernel activation gaps jump directly to the known ready
   cycle. CTA-capacity wait statistics are restored by interval when a later
   completion wakes dispatch.
2. `SectorArray` retains the same tag, sector, dirty and exact LRU state, but
   builds a `(allocation,line) -> way` index after an array reaches
   `min(512, capacity)` resident lines. Before that point it uses the original
   linear lookup with no hash maintenance. Fill and eviction still scan the set
   and select the same `last_use` victim.

The index threshold selects when a host data structure amortizes its build. It
is not a cache parameter and is absent from simulator configuration. No
latency, capacity, bandwidth, hash, placement order, queue depth or trace value
changed.

## Behavior

All eight pinned workloads completed. After removing `sim.elapsed.*`,
`sim.rate.*` and the new `gpu.scheduler.*` diagnostics, every generated report
is byte-identical to the pre-eventization baseline. This includes launch and CTA
counts, total and per-launch cycles, all SM/cache/DRAM counters, MAPE inputs and
fault state.

The baseline and optimized behavior roots are:

```
$HOME/nvarchsim-cache-results-20260823/nvas-ref/
  pre-eventization-88c6a1e/
  final-framework/other-seven/
  final-framework-v2/spmv/
```

The scheduler diagnostics for the complete SpMV run are:

```
gpu.scheduler.tick_events          = 1246609
gpu.scheduler.wake_events          = 1246609
gpu.scheduler.stale_wake_events    = 0
gpu.scheduler.idle_cycles_skipped  = 132950
```

The skipped cycles are GPU-idle/activation intervals. This phase deliberately
does not claim that active SMs are eventized.

## Performance

SpMV is the predeclared large-trace point. The pre-eventization measurement is
one complete run; the final binary is run twice. Trace open remains separate
from run-stage time.

| Version | Wall s | Run-stage s | Peak RSS KiB |
|---|---:|---:|---:|
| `88c6a1e` baseline | 447.08 | 427.323814 | 9393404 |
| phase 1, repeat 1 | 407.11 | 387.933570 | 9393476 |
| phase 1, repeat 2 | 407.16 | 387.266987 | 9393488 |

The two final repeats average 387.600279 seconds in the run stage and 407.135
seconds wall time. Relative to the baseline, those are reductions of 9.3% and
8.9%. Mean peak RSS increases by 78 KiB (0.0008%).

Eight alternating-order Hotspot pairs check fixed overhead:

| Version | Mean wall s | Min | Max | Mean RSS KiB |
|---|---:|---:|---:|---:|
| `88c6a1e` baseline | 2.8675 | 2.80 | 2.90 | 133996.5 |
| phase 1 | 2.8863 | 2.86 | 2.93 | 133933.0 |

The 0.65% wall difference lies inside the overlapping run ranges; peak RSS is
flat. It is reported as flat rather than as a speedup.

## Discarded implementations

Two implementations were measured and removed:

- Per-subcore queue/wait blocker caches reduced the three-kernel BERT diagnostic
  but did not improve complete SpMV and initially regressed Hotspot by about 7%.
- A second full warp scan to discover external sleep skipped useful cycles but
  cost more on active workloads than it saved. Reusing Issue-loop summaries
  still retained measurable fixed overhead and was removed.

These failures are retained in the result root under `queue-block-cache-v1`,
`wait-mask-wake-v1`, `blocked-set-v1`, and the Hotspot A/B directories. The
phase does not keep a slower mechanism merely because it resembles the paper's
design.

## Verification

The following tests pass after the final implementation:

- engine queue;
- SM dependence, issue, memory, spinloop and composed environment;
- two-level memory environment;
- full-GPU replay driver;
- complete eight-workload behavior comparison;
- eight alternating Hotspot A/B pairs;
- complete SpMV repeats.

`git diff --check` also passes. Phase 2 must replace the active-SM periodic tick
with a ready-queue design without reintroducing the discarded scan/cache
overhead.

The final 45-second SpMV profile names the remaining boundary directly:
`SubCore::eligible_and_account` is 7.90% self cycles and `SubCore::issue` is
2.86%. Active SM scheduling is therefore not declared complete. The former
256-way linear tag scan no longer dominates `start_l1_miss`; that whole function
is 4.33% in the final profile. The profile is retained at
`final-framework-v2/profile-spmv/perf.data` under the result root.
