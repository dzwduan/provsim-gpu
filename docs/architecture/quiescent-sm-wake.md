# Quiescent SM wake design

Status: implemented and measured; see
`docs/validation/quiescent-sm-wake.md`.

## Objective

Phase 3B lets an SM sleep only when `supplied_depth == 0` and accepted memory
work owns every future transition. A full instruction buffer or a decoded row
therefore keeps the SM on a one-cycle cadence even when every issue candidate
is blocked until a known timer or an external completion.

This slice extends the existing local-wake contract to stable states with
supplied rows. It changes no architecture parameter, latency, capacity,
arbitration rule or trace-supply policy.

## Decision point

The profile is built after the normal cycle has completed, including
`apply_control()`. A sub-core must run again at `N + 1` when any of these is
true:

- Control still owns a row.
- Issue state is dirty or at least one issue candidate is eligible.
- A fetched row is decode-ready.
- A stream row is fetch-ready.
- A resident warp is inside a spinloop region.
- A ready memory request can make progress on the next arbitration cycle.

Otherwise the maintained state names every possible transition without a
second warp scan:

- `next_issue_recheck_` owns stall, yield, barrier-resume and pipe-release
  timers.
- `next_decode_ready_` owns the oldest pending instruction-fetch response.
- The memory queue owns address-period and source-release cycles.
- In-flight execution and pending completion state own read/write-back cycles.
- Memory admission, accepted memory completions, CTA barriers and dependence
  changes retain their existing external notifications.

The SM wake is the minimum deterministic local transition. An earlier external
notification invalidates that wake through the existing generation mechanism.

## Stable issue accounting

The dirty scheduler already holds an exact count of slots in every sole-blocker
class. A quiescent profile snapshots those eight counts, the tensor-pipe subset
and whether each sub-core has active slots. On wake, the driver multiplies the
snapshot by the number of omitted cycles and adds it to the same statistics as
the per-cycle issue path.

The snapshot is required even though the SM does not tick while asleep: a CTA
may be admitted on the wake cycle before the old wait interval is accounted.
Using live active masks at that point would charge the new CTA for cycles before
it existed.

The current cycle remains in Phase 3C4's normal issue-accounting run. The
quiescent interval starts at `N + 1` and ends immediately before the wake cycle,
so no cycle is counted twice.

## Front-end invariants

- `decode_ready_mask_ != 0` and `fetch_candidate_mask_ != 0` always require the
  next local cycle because each stage advances at most one row per sub-core.
- A non-empty `decode_pending_mask_` requires a nonzero future
  `next_decode_ready_`; that timestamp may schedule a later wake.
- A full instruction buffer with no ready decode or issue candidate is stable
  until an issue recheck, execution/memory transition or external notification.
- Trace supply remains synchronous with `pump_sm()`. A supply-generation change
  after the tick prevents sleep so an empty resident warp is refilled on the
  next cycle.

## Conservative boundary

This slice does not eventize an active spinloop region or an occupied Control
stage. A sub-core in either state stays on the normal one-cycle path. Static
spinloop metadata alone does not disable sleep: the tracker maintains the
number of resident warps actually inside a region. These states need separate
owner contracts and are not required for the retained BERT performance probe.

## Diagnostics and acceptance

The report distinguishes skipped cycles with supplied rows and attributes the
earliest local wake to issue or decode when either owns it. Existing memory,
address, execution and warp-timer skip counters retain their meanings.

The implementation is retained only when:

- focused full-GPU and SM issue results preserve simulated cycles and all
  pre-existing architecture statistics;
- the retained SM120 BERT trace preserves its full non-elapsed report;
- supplied-row skipped cycles are nonzero; and
- mean run time improves over the 25.639-second ready-mask endpoint.
