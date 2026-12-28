# RTX 4090 CTA/CWD grouping matrix

Status: collected on the RTX 4090; all first-wave prefixes are deterministic,
while complete-map inference is ineligible. Training-only characterization is
evidence output and does not authorize a simulator change.

The existing placement sweep proves the physical TPC-lane traversal and shows
that both grid total and empty-SM resident CTA capacity can change the large-grid
CTA-to-SM array. It does not establish a general CWD permutation. This follow-up
predeclares training and held-out points on those two inputs; it does not use a
workload mapping or application timing result. The analyzer now separates the
observed first resident prefix from the complete CTA-to-SM array instead of
assigning one eligibility verdict to both scopes.

## One-variable axes

Every point uses the retained `cta_mapping_probe` sm_89 kernel, a one-dimensional
grid, 128 threads per CTA, and a 1,000,000-cycle held body.  Each point runs three
times.

| Axis | Fixed input | Training points | Held-out points |
|---|---|---|---|
| Grid total | resident capacity 12 | 384, 768, 1152, 1536, 1920 CTAs | 512, 1024, 1280, 1664 CTAs |
| Empty-SM resident capacity | 528 CTAs | 12, 6, 3, 1 CTAs/SM | 8, 4, 2 CTAs/SM |

For the capacity axis, the host asks CUDA's occupancy API for the smallest
128-byte-granular dynamic shared allocation that realizes the declared
capacity.  Dynamic shared memory changes launch residency without changing the
kernel SASS or block dimensions.  The selected byte count and returned capacity
are recorded in every raw CSV and must agree across repetitions.

## Measurement gates

CUDA 12.6 moves the ticket atomic ahead of the source-level entry SMID read.
The retained SASS gate allows that one limited interchange: CTAID.X/Y/Z must
precede both the ticket atomic and entry SMID, both must precede the entry global
timer, and the timer must precede both barriers, exit SMID and exit global
timer. It does not accept another atomic/SMID/timer permutation. Both entry
orders are usable because the atomic only assigns the ordering key while the
SMID sample supplies placement. The analyzer then applies these per-run and
matrix-level measurement gates:

- metadata reports the declared grid total, thread count, hold cycles, requested
  capacity, and returned resident capacity;
- every expected one-dimensional linear CTA coordinate and ticket appears
  exactly once;
- every CTA records a valid physical SM, equal entry and exit SMIDs, no
  migration, and a positive held interval;
- ticket-selected first resident CTAs equal the x-fastest CTA-ID prefix;
- every CTA in the first resident wave to enter before any of that wave exits;
- floor-or-ceiling balanced SM counts in that first wave;
- selected dynamic shared bytes agree across repetitions, and every point
  reports the same physical SM count.

Together, unique tickets and the first-wave timer overlap establish that the
ticket-selected CTAs were concurrently held; equal entry/exit SMIDs establish
which SM held each CTA. The SASS order is not sufficient without those host
checks. A failed SASS, metadata/occupancy, ticket, SMID, timer,
x-fastest-prefix, or first-wave balance gate makes both first-wave and
complete-map inference ineligible. Cross-repetition dynamic-shared-size or
SM-count disagreement has the same effect.

After the per-run gates pass, the analyzer evaluates two independent
cross-repetition properties:

- `first_wave` compares only the first `min(grid_total, capacity * sm_count)`
  x-fastest CTA ids;
- `complete_map` compares the complete linear-CTA-to-SM arrays.

An unstable suffix therefore leaves first-wave determinism intact while making
complete-map inference ineligible.

## Result

The `aaa98f1` campaign completed all 16 points and three repetitions per point;
all 48 probe processes returned zero. The retained CUDA 12.6 SASS passes the
qualified partial order with the ticket atomic before entry SMID, and every
individual repetition passes the ticket, SMID, timer-overlap, and first-wave
balance checks. In all 48 repetitions, the ticket-selected first resident set
equals the x-fastest `0..first_count-1` CTA-ID prefix. Process status zero means
collection completed, not that the matrix is eligible.

The complete linear-CTA-to-SM mapping is stable at 10 points and differs across
repetitions at 6:

| Axis | Stable across all three repetitions | Not deterministic |
|---|---|---|
| Grid total, capacity 12 | 384, 512, 768, 1024, 1152, 1280, 1536 | 1664, 1920 |
| Capacity, 528 CTAs | 12, 8, 6 | 4, 3, 2, 1 |

At the six failing points, the first pairwise differences occur only at or
after the second resident-wave boundary: CTA 1536 for the two grid-total rows,
512 for capacity 4, 384 for capacity 3, 256 or 257 for capacity 2, and 128 or
130 for capacity 1. This retains the balanced concurrent first-wave evidence,
but it does not rescue the predeclared full-mapping determinism invariant.

The split analyzer reports:

```text
measurement_gates.eligible = true
first_wave.eligible = true
first_wave.stable_points = all 16 declared points
first_wave.unclassified_points = []
complete_map.eligible = false
complete_map.stable_points = 10 declared points
complete_map.nondeterministic_points = grid-1664, grid-1920,
                                       capacity-4, capacity-3,
                                       capacity-2, capacity-1
complete_map.unclassified_points = []
bounded_model.eligible = true
bounded_model.measurement_failures = []
bounded_model.determinism_failures = []
bounded_model.training_failures = []
bounded_model.heldout_failures = []
candidates = []
simulator_change.applied = false
```

No exact-permutation candidate is evaluated or rejected after complete-map
determinism fails. Process status zero is not an eligible exact-mapping verdict.
Raw output and analysis are retained under
`$HOME/nvarchsim-cache-results-20260820/cta-cwd-matrix-aaa98f1-20260823/`
on `ada-01`.

The split analysis reuses those retained raw repetitions without recollection or
replacement. Its schema-2 JSON and generated Markdown are retained under
`4090:$HOME/nvarchsim-evidence-20260826/cta-first-wave-split-analysis-20260826-final-review2/`.

## Training-only first-wave characterization

When all first-wave measurement and determinism gates pass, the analyzer emits
`first_wave_characterization.points` for `split=train` points only. Each record
contains observations rather than a predicted array:

```text
first_count
physical_sm_order
physical_sm_quota_vector
cta_to_lane_sequence
contiguous_runs with CTA range, physical SM, lane position, and length
remainder with floor quota, count above the floor, and observed lane/SM positions
```

The operation does not evaluate a first-wave candidate. Held-out measurements
are deliberately absent from these records.

| Training point | `first_count` | Contiguous runs | Maximum run | Remainder lane positions |
|---|---:|---:|---:|---|
| grid-384 | 384 | 320 | 2 | none |
| grid-768 | 768 | 448 | 3 | none |
| grid-1152 | 1152 | 576 | 3 | none |
| grid-1536 | 1536 | 704 | 3 | none |
| grid-1920 | 1536 | 512 | 3 | none |
| capacity-12 | 528 | 368 | 3 | 0 through 15 |
| capacity-6 | 528 | 368 | 3 | 0 through 15 |
| capacity-3 | 384 | 224 | 3 | none |
| capacity-1 | 128 | 128 | 1 | none |

The full quota vectors and CTA-to-lane sequences remain in `analysis.json`; the
table is only a compact rendering of those arrays.

This scope has methodological debt: the first-wave window was selected after
complete-map nondeterminism had already been observed. The original held-out
points were predeclared for the complete-map question, not independently for
this narrower question. They may screen a future candidate family that is
frozen before inspection, but they cannot alone authorize a simulator change.
A surviving candidate would require a new confirmation matrix selected before
that candidate's result is observed. Zero survivors would remain a valid
outcome.

## Exact-permutation candidates

Candidates use the already measured traversal `0,2,...,126,1,3,...,127`:

- cyclic assignment;
- one global balanced contiguous assignment;
- per-resident-wave balanced contiguous assignment with remainder at the front;
- the same per-wave rule with remainder at the tail;
- capacity-sized contiguous chunks per SM.

A candidate rejected by any training point is never evaluated against held-out
data.  A training-perfect candidate is accepted only when it exactly predicts
every held-out grid total and capacity.  No numerical score or closest rule is
used.  Zero accepted rules leaves the CWD grouping gap explicit; multiple
accepted rules leave it ambiguous.  A unique exact rule is reported as eligible
on this matrix, but the analyzer itself still makes no simulator placement
change.

## Existing bounded feedback check

For launch size `N`, SM count `S`, and empty-SM resident capacity `C`, the
qualified envelope is:

```text
first_wave_ctas = min(N, S * C)
raster_bundle = min(3, C, max(1, ceil(N / S) - 1))
```

The measured TPC-lane order is `0,2,...,126,1,3,...,127`. The simulator gives
the first `first_wave_ctas` x-fastest CTA ids floor-or-ceiling SM quotas in that
order and consumes each quota in runs no longer than `raster_bundle`. The exact
choice among schedules inside that measured envelope is deterministic simulator
policy, not a claimed Ada tie-break.

After that prefix, each actual CTA release appends its physical SM id to a FIFO.
The next x-fastest CTA targets the SM at the FIFO head; it is not redirected to
another SM if that target is temporarily full. This models the observed
post-first-wave instability as completion feedback rather than encoding one of
the six nondeterministic arrays.

The constant `3` and the formula above were selected only from the direct CTA
matrix. Workload cycles, cache counters, and MAPE were not inputs. This check
predates the training-only characterization added here; the new output does not
define another candidate or strengthen its authorization. Bounded eligibility
requires every per-run measurement gate, cross-repetition determinism of the
first-wave prefix, and no training or held-out envelope failure. It does not
require complete-array determinism. This probe does not observe the causal
completion-to-next-placement relation; the FIFO remains declared simulator
policy motivated by the nondeterministic suffix. The analyzer itself remains
evidence-only (`simulator_change.applied=false`).

## Run

```bash
python3 scripts/cta-mapping-campaign.py run \
  --binary BUILD/microbench/cta-mapping-probe \
  --sass BUILD/microbench/cta-mapping-probe.sass \
  --output ARTIFACT_DIRECTORY
```

The runner requires device 0 to be an RTX 4090 with compute capability 8.9.  It
retains the source, runner, binary, SASS check, raw repetitions, target metadata,
JSON analysis, and Markdown result.
