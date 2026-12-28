# RTX 4090 bounded CTA/CWD feedback model

Status: implemented and replayed; exact Ada later-wave tie-break remains open.

## Evidence boundary

The direct 16-point, three-repetition RTX 4090 matrix varies grid total and
empty-SM resident CTA capacity without using workload timing. Its campaign entry
point validates the retained SASS before analysis. Every raw run then passes the
per-run gates: unique consecutive linear CTA ids and tickets; equal entry and
exit SMIDs; positive held intervals; declared metadata and matching requested and
returned resident capacity; a ticket-selected first resident set equal to the
x-fastest `0..first_count-1` CTA-ID prefix; complete first-wave entry before any
first-wave exit; and floor-or-ceiling first-wave balance. Complete CTA-to-SM
arrays are nondeterministic at six points, so no fixed suffix is eligible.

The same data reports a narrower first-wave invariant on every training and
held-out repetition:

```text
S = physical SM count
C = resident CTA capacity on an empty SM
N = launch CTA count

first_wave_ctas = min(N, S * C)
raster_bundle = min(3, C, max(1, ceil(N / S) - 1))
```

The first run starts on SM 0 and no x-fastest same-SM run exceeds the computed
bundle. First-wave balance and the physical TPC-lane traversal are independently
measured. The value `3` is the direct matrix bound. It was not selected from
application cycles or counters.

The split analyzer additionally reports all 16 first-wave prefixes as stable
across three repetitions while leaving complete-map inference ineligible at six
suffix points. Its detailed quota, CTA-to-lane, run, and remainder
characterization is limited to the original training points and does not define
a new rule.

The bounded check requires all per-run measurement gates, identical first-wave
prefixes across repetitions, and an envelope match in every training and held-out
repetition. It does not require complete CTA-to-SM arrays to be deterministic;
suffix nondeterminism remains outside that check.

The first-wave window was selected after complete-map nondeterminism had been
observed. The original held-out points were not independently predeclared for
that narrower question; they may screen a future frozen candidate but cannot by
themselves authorize another simulator change. This methodological limitation
does not retroactively turn the current deterministic policy into measured Ada
tie-break behavior.

The matrix directly distinguishes the 384-CTA bundle of two from bundles of
three at 512 CTAs and above. For launches below 384 CTAs, the formula's value is
an extrapolated simulator policy constrained by the earlier small-grid
TPC-traversal sweep, not a result isolated by this matrix.

## Direct completion feedback

The follow-up same-launch campaign fills every SM to a requested resident CTA
capacity, keeps the first resident wave live, then has the entry-ticket-zero CTA
release selected peers. Each released CTA records its entry and exit SMID, a
global timer, and a completion ticket immediately before its exit barrier. Each
new CTA records the same entry fields. The CUDA 12.6 SASS gate retains one
CTAID.X and one TID.X read, two SMID reads, three global-timer reads, three ADD
atomics, two EXCH atomics, two CTA barriers, two delay-clock reads, five GPU
fences, and no local-memory spills.

The predeclared six-point matrix uses capacities 1, 2, and 4 with five
repetitions per point. Sequential rows release one CTA at a time and match the
released SM for 480 of 480 later CTA admissions, 160 on training and 320 on
held-out. This is the measured relation.

Batched rows delay earlier release commands so every one of 200 batches
completes in an order that differs from its command order, and all 200 later-CTA
SM sequences follow the instrumented exits. Pairing those same 480 batched
admissions by original command position instead leaves 2 matches, which is the
coincidence rate expected when two targets of one batch share an SM at capacity
2 or 4. The rank delay is far longer than CTA teardown and dispatch, so a batch
still has at most one free slot at any instant; these rows are therefore a
command-order control, not an observation of arbitration among several ready
credits.

This qualifies the single-slot completion-to-placement relation and rules out
command position as its source. It does not expose a timestamp after CTA
retirement: `completion_ticket` is the last instrumented leader event before the
exit barrier. Multi-credit arbitration and exact post-retirement and same-cycle
CWD tie-breaking therefore remain open. The retained result is documented in
`docs/validation/cta-completion-feedback-experiment.md`.

## Simulator policy

The task engine computes `C` through the existing thread, warp, register,
shared-memory, and CTA admission rules. It builds a floor-or-ceiling balanced
prefix over physical order `0,2,...,126,1,3,...,127`, consumed in runs bounded
by `raster_bundle`.

The trace index retains its encoding-level `(x,y,z)` canonical comparator for
validation. After validation, the driver sorts CTA descriptors by
`x + grid_x * (y + grid_y * z)` before dispatch and rewrites each warp's CTA
owner index. The warp handle ranges remain unchanged. Placement therefore
consumes CUDA's x-fastest linear CTA ids for 1D, 2D, and 3D launches.

```text
          first resident prefix                later CTA ids
CTA ids -> bounded balanced SM targets -> release-SM FIFO -> target FIFO head
                                                ^
                                                | actual CTA completion
```

Every release appends its physical SM id. Each post-prefix CTA consumes the
oldest release target after that SM has capacity. The simulator does not search
another SM when the head target is full. This makes placement deterministic
under the simulator's existing completion and same-cycle service order.

A queued target records historical completion order rather than promising that
the slot remains empty. A completion that occurs while the initial prefix is
still being admitted stays in the FIFO. If its SM is full when the suffix
reaches it, later targets wait behind it until that SM releases again. This
head-of-line behavior is deliberate policy, bounded by resource admission, and
is not attributed to measured Ada hardware.

The balanced quota order, head-of-line behavior, and same-cycle FIFO order remain
declared simulator policy. The direct probe qualifies completion-to-next-placement
for one free slot at a time and excludes command position as its source, but it
never queues two ready credits, so the FIFO itself is unmeasured. The
deterministic prefix still exactly matches only 3 of the 16 measured complete
first waves. These choices are not presented as an exact Ada permutation. RTX
5090 remains on `tpc_cyclic` because no corresponding Blackwell matrix exists.

## Observable report fields

```text
gpu.placement.kind
gpu.placement.raster_bundle_max
gpu.placement.initial_wave_admissions
gpu.placement.feedback_admissions
gpu.launch_N.placement_initial_wave_ctas
gpu.launch_N.placement_initial_wave_admitted
gpu.launch_N.placement_feedback_admitted
gpu.launch_N.placement_empty_sm_capacity
gpu.launch_N.placement_raster_bundle
```

## Replay result

The complete PGO lane replayed all eight retained workloads on `ssh 4090`; all
reports completed without a simulator fault. The artifacts were then copied to
`ada-01` for the existing hardware-report join.

| Workload | Simulated cycles | Initial CTAs | Feedback CTAs | Elapsed seconds | Peak RSS KiB |
|---|---:|---:|---:|---:|---:|
| Rodinia BFS | 104,455 | 128 | 0 | 0.33 | 67,032 |
| Rodinia Hotspot | 83,654 | 448 | 0 | 1.79 | 93,052 |
| Rodinia LUD | 190,905 | 24 | 0 | 0.13 | 67,148 |
| Rodinia NW | 121,661 | 64 | 0 | 0.13 | 64,300 |
| Rodinia Pathfinder | 24,206 | 20 | 0 | 0.10 | 64,032 |
| Parboil SGEMM | 292,652 | 528 | 0 | 133.12 | 6,207,808 |
| Parboil SpMV | 1,528,043 | 153,600 | 75,650 | 299.81 | 729,988 |
| Parboil Stencil | 2,974,708 | 6,400 | 0 | 174.87 | 401,432 |

Using the same hardware rows for both simulator revisions:

| Metric | `e665e77` baseline | Bounded feedback model |
|---|---:|---:|
| Mean workload MAPE | 5.993% | 7.347% |
| Aggregate signed cycle error | -3.672% | -0.739% |
| Aggregate simulated cycles | 5,163,062 | 5,320,284 |

The workload mean regresses. This is reported directly and does not trigger a
parameter adjustment. The direct CTA matrix qualifies the prefix envelope, and
the later controlled campaign independently qualifies the single-slot completion
relation. No placement behavior was selected from the application result.

An intermediate replay that dispatched the trace index's canonical coordinate
order reported 8.602% mean MAPE. It is superseded because that order is not the
x-fastest CTA-ID sequence the model claims. Its artifacts remain separate from
the final report rather than being overwritten.

Retained artifacts:

```text
ada-01:$HOME/nvarchsim-cache-results-20260820/
  cta-cwd-matrix-aaa98f1-20260823/
4090:$HOME/nvarchsim-evidence-20260826/
  cta-cwd-feedback-analysis-final/
  cta-first-wave-split-analysis-20260826-final-review2/
ada-01:$HOME/nvarchsim-cache-results-20260826/
  cwd-feedback-xfast-pgo/workload-summary.{csv,md}
ada-01:$HOME/nvarchsim-evidence-20260826/
  cta-completion-feedback-cu126-v5/
  cta-completion-feedback-cu126-v4/
4090:$HOME/nvarchsim-evidence-20260826/
  cta-first-wave-integrated-analysis-20260826/
ada-01:$HOME/nvarchsim-evidence-20260826/
  cta-completion-feedback-cu126-v5-integrated-analysis/
```

The `v4` artifact predates the ticket-table acquire fence, the probe fault path,
and the timer-resolution classification. It is retained unchanged and superseded
by `v5`.
