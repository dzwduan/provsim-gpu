# RTX 4090 workload comparison

Status: complete for the eight workloads pinned in
`config/accel_sim_workloads.json`.

Simulator replay commit: `6d514b06b5a27bee5341d609b50f8a997056b579`.
Its measured branch-redirect patch is integrated on the target branch as
`5748828`. This is the final behavior/performance replay point: it contains the
measured register endpoint behavior, the host-only resident-tracking
optimization, and the measured taken-direct-BRA issue floor. Commit `43703b0`
follows it only to audit assumption coverage; it does not change simulator
behavior or performance.
Hardware and traces are reused unchanged from the `dc37f80` campaign.
Its trace producer is NVBit producer ID 1, version 3, and every workload's
Nsys/NCU hardware lane and trace was freshly collected there.
Hardware: RTX 4090 on `ada-01`, CUDA 12.6, driver 565.57.01. NCU ran with
`--cache-control none --clock-control none`; the account cannot lock clocks, so
cross-campaign hardware cycles may move. Accel-Sim supplies programs, inputs,
and commands only; no Accel-Sim prediction is read or compared.

`HW cycles` is the sum of NCU `sm__cycles_elapsed.max` over the workload's
kernel launches. `Sim cycles` is the sum of `gpu.launch_N.cycles`. `Total err`
is the signed error between those sums, while `MAPE` is the mean absolute
per-launch error. `HW us` is the Nsys kernel-duration sum. `Sim wall s` and peak
RSS come from `/usr/bin/time`; `Sim run s` is the report's
`sim.elapsed.run_seconds`, excluding trace open and report emission. Rows/s
divides dynamic warp-level trace rows by wall time. `Slowdown` is simulator wall
time divided by Nsys GPU kernel time. `Streams` is the number of distinct CUDA
stream identifiers in the trace; `1 zero` means every launch carried stream
identifier zero, the legacy default-stream value used by these workloads. Every
row passed
simulator-fault, launch-count, CTA-completion,
known shared-conflict degree, and tensor-support eligibility checks.

| Workload | Status | Kernels | Streams | HW cycles | Sim cycles | Total err % | MAPE % | HW us | Sim wall s | Sim run s | Rows/s | Slowdown | RSS MiB | Trace MiB | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| rodinia-bfs | ok | 16 | 1 zero | 108137 | 114324 | 5.72 | 5.66 | 35.04 | 0.720 | 0.661741 | 222203 | 20548 | 66.11 | 0.37 | |
| rodinia-hotspot | ok | 7 | 1 zero | 90314 | 84253 | -6.71 | 6.51 | 31.78 | 3.850 | 3.650033 | 293830 | 121149 | 131.16 | 0.29 | |
| rodinia-lud | ok | 10 | 1 zero | 196200 | 200973 | 2.43 | 4.19 | 73.38 | 0.470 | 0.418783 | 84970 | 6405 | 62.09 | 0.21 | |
| rodinia-nw | ok | 15 | 1 zero | 136737 | 130387 | -4.64 | 4.57 | 47.97 | 0.370 | 0.321410 | 114108 | 7713 | 60.46 | 0.19 | |
| rodinia-pathfinder | ok | 4 | 1 zero | 25842 | 26125 | 1.10 | 6.39 | 8.38 | 0.150 | 0.107051 | 187973 | 17891 | 60.02 | 0.02 | |
| parboil-sgemm | ok | 1 | 1 zero | 288033 | 274863 | -4.57 | 4.57 | 119.46 | 133.110 | 111.563736 | 375578 | 1114302 | 10972.76 | 0.16 | RTX 4090 large-grid CTA-id swizzle beyond TPC-spread SM traversal is measured but not yet modeled |
| parboil-spmv | ok | 50 | 1 zero | 1366042 | 1379559 | 0.99 | 1.24 | 525.60 | 626.540 | 604.318338 | 102175 | 1192045 | 9173.17 | 138.49 | RTX 4090 large-grid CTA-id swizzle beyond TPC-spread SM traversal is measured but not yet modeled |
| parboil-stencil | ok | 100 | 1 zero | 3148599 | 2976889 | -5.45 | 6.51 | 1201.44 | 219.680 | 200.912822 | 297691 | 182847 | 8883.20 | 1.51 | RTX 4090 large-grid CTA-id swizzle beyond TPC-spread SM traversal is measured but not yet modeled |

All eight reports have `sim.finished = 1` and `sim.fault.identifier = none`.
Their launch counts match the campaign one for one: 203 simulated launches for
203 hardware launches, with per-workload counts equal to the `Kernels` column.

All eight workloads have MAPE at or below 6.512%; five are below 6%. The mean of
the eight workload MAPEs is 4.955%, the maximum is 6.512%, and summing all
hardware cycles (5,359,904) and simulator cycles (5,187,373) gives a -3.219%
signed error. These are report outputs, not calibration targets. No latency,
bandwidth, placement, or cache parameter was selected from this table.

Relative to the preceding `d7dafa1` table, the measured taken-direct-BRA floor
changes BFS by +207 cycles, Hotspot by +395, LUD by +7,503, NW by +1,850,
Pathfinder by +110, SGEMM by +1,058, SpMV by -3,263, and Stencil by +29,181.
The floor is monotone for each warp, while changed inter-warp scheduling can
reduce a whole-launch makespan, as in SpMV. The ten-cycle value and its `max`
semantics came from the isolated control-stall sweep; the lower aggregate MAPE
was observed only afterward and is not a reason to retain the change.

The previous `3e624ef` table's large SGEMM and SpMV errors are absent after the
measured 36-slice LTS model, the architecture slice whose isolated before/after
evidence changes those workloads; their current MAPEs are 4.57% and 1.24%.
Hotspot is 6.51% after F32/F64 conversions were routed through the measured
shared FP64 seat. The measured store policy moved Pathfinder from 3.81% to 6.24%
and Stencil to 7.46% in the preceding table; the current replay reads 6.39% and
6.51%. Aggregate MAPE is not a reason to retain or revert a
measured mechanism. The known CTA-id swizzle gap remains stated on the three
large-grid workloads even where aggregate error is low.

Relative to the preceding store-policy table, the measured register-file read
allocation and opcode-specific DFMA latency move BFS by +188 cycles, Hotspot by
+132, SGEMM by +1,614, and SpMV by +2,995; LUD, NW, Pathfinder, and Stencil are
unchanged. The measured UPOPC override is behavior-preserving because its
four-cycle value equals the prior assumed uniform fallback. Cache-line, VMM
translation, and instruction-supply slices added direct evidence without
enabling new timing. These outcomes were observed after the architecture work;
none was an input to it.

Relative to the preceding `f423098` table, the independent one-request-per-LTS-
tick ceiling changes BFS by -67 cycles, Hotspot by -10, SpMV by -964, and
Stencil by +1,273; LUD, NW, Pathfinder, and SGEMM are unchanged. The request
ceiling was selected from native per-instance NCU peaks and a controlled
L2-resident probe, not from these application outcomes.

Relative to the preceding `373aef7` table, allowing source-read release and
fixed-latency write-back in their existing order in the same cycle changes BFS
by +190 cycles, Hotspot by +64, LUD by -5, Pathfinder by -52, SGEMM by -191,
SpMV by +912, and Stencil by -156; NW is unchanged. Mean workload MAPE moves
from 5.474% to 5.503%. The endpoint was selected from the spec's three-cycle
read window, the model's issue/Control/retire order, and measured four-cycle
FFMA/IADD3 chains. These application outcomes were observed only afterward.

Relative to the pre-policy simulator reports, BFS changes by -192 cycles,
Pathfinder by +1, SpMV by -2,303, and Stencil by +16,596; Hotspot, LUD, NW
and SGEMM are unchanged. SpMV eliminates 8,501 DRAM requests and 586,784 DRAM
bytes, while Stencil adds 60,480 L2 read misses after dirty-only store sectors
stop appearing as readable fills. These are the expected directions of the
measured state transitions, not an application-fit input.

Pathfinder's four launch-cycle changes are -333, +334, 0, and 0. Their +1 total
therefore coexists with a higher per-launch MAPE rather than contradicting it.
Store accesses now contribute measured hit/miss outcomes to the L1 sector
counters, where the old model counted every store as a miss. `l2-mshr-merges`
also includes stores joining an existing pending line even when they add no
fetch sector. Those counters are not directly comparable across this change;
the L2 read-miss and DRAM traffic counters quoted above retain their meanings.

This campaign's hardware columns supersede earlier hardware rows for this
table. `docs/evidence/evidence-rtx4090-full-gpu.md` records SGEMM 290074, SpMV
1366930, and Stencil 3150538 hardware cycles, while
`docs/evidence/evidence-rtx4090-config.md` records Hotspot 88763. With unlocked
clocks/cache, this fresh campaign reads 288033, 1366042, 3148599, and 90314.
Accuracy comparisons pair each current simulator report with that campaign's
hardware lane rather than mixing baselines across runs.

Total simulator wall time is 984.890 seconds and total reported run time is
921.953914 seconds. SpMV dominates at 626.540 wall / 604.318338 run seconds,
followed by Stencil at 219.680 / 200.912822 seconds and SGEMM at 133.110 /
111.563736 seconds. The five Rodinia workloads finish in 0.150 to 3.850 wall
seconds and 0.107051 to 3.650033 run seconds. These are the final branch-redirect
single-run observations; the controlled before/after host-performance claim
remains the alternating Hotspot experiment below. Peak RSS is 10972.76 MiB for
SGEMM. Runtime and memory are reported alongside accuracy so a lower error
cannot hide an impractical replay cost.

The campaign JSON, generated CSV/Markdown, NCU/Nsys kernel JSON, producer-v3
trace containers, simulation reports, logs, and `/usr/bin/time` records are
retained under
`$HOME/nvarchsim-cache-results-20260820/campaign-dc37f80-v3-20260821/`
on `ada-01`. The generated summaries are `workload-summary-dc37f80.csv` and
`workload-summary-dc37f80.md`. The historical `3e624ef` generated summaries and
override reports remain under `$HOME/nvarchsim-cache-results-20260820/`
as `workload-summary-3e624ef.csv`, `workload-summary-3e624ef.md`, and
`sim-3e624ef/`; its end-to-end Stencil lane is in `campaign-stencil-v1/`.
The preceding `373aef7` `replay.json`, simulator reports, time records and
generated `workload-summary.csv`/`.md` are under
`$HOME/nvarchsim-cache-results-20260820/l2-request-final-373aef7-20260821/`.
The preceding endpoint-only `f7ac3f6` replay, including all eight simulator
reports, time records, peak RSS values and generated summaries, is under
`$HOME/nvarchsim-cache-results-20260822/rf-endpoint-f7ac3f6-20260822/`.
The preceding final integrated `d7dafa1` replay, including `replay.json`, all
eight reports and timing records, and the generated `workload-summary.csv` and
`workload-summary.md`, is under
`$HOME/nvarchsim-cache-results-20260822/final-8workloads-d7dafa1-20260822/`.
The superseding branch-redirect replay used by the table above is under
`$HOME/nvarchsim-cache-results-20260822/branch-redirect-6d514b0-8workloads/`.
The preceding `f423098` replay remains under
`$HOME/nvarchsim-cache-results-20260820/alignment-final-f423098-20260821/`.
The preceding store-policy replay remains under
`$HOME/nvarchsim-cache-results-20260820/store-policy-20260821/e2e-final/`.
The eight raw stream-inventory reports are under
`$HOME/nvarchsim-stream-inventory-20260821/*.streams.txt`; each was
produced by draining the unchanged `dc37f80` campaign trace with `nvas-size`.

## Post-campaign host optimization

A 30-second run-stage `perf` window over SpMV attributes 11.31% of child cycles
and 8.37% self cycles to `SmPipeline::supplied_depth()`, which walked every
resident warp's `std::map` entry on each supply-budget query. The count changes
only on supply, issue, spinloop drain, and spinloop reissue, so the SM now
maintains it incrementally at those transitions. Fetch and decode only move rows
between queues.

One baseline and one optimized full replay give:

| Metric | `dc37f80` campaign | Incremental supplied depth | Observation |
|---|---:|---:|---|
| trace open | 16.739 s | 19.843 s | n=1; variation not attributed |
| simulator run | 619.526 s | 592.266 s | -4.40% |
| wall time | 639.38 s | 615.68 s | n=1; includes open-stage variation |
| peak RSS | 9,393,532 KiB | 9,393,480 KiB | -52 KiB (-0.0006%) |

The run-stage reduction is the performance conclusion; wall/open differences
are single-run observations. The profile percentage describes one run-stage
window, not the whole replay, so it is not expected to equal the end-to-end run
reduction. The optimized report preserves `sim.cycles = 1382182` and every
simulated statistic, differing from the campaign report only in
`sim.elapsed.*`. A second run-stage profile no longer shows `supplied_depth()`
above the 0.5% self-cycle threshold. Tests compare the aggregate against public
per-warp depths through ordinary fetch/issue, spinloop reissue, and released-loop
drain. Reports, time records and the two perf profiles are retained under
`$HOME/nvarchsim-cache-results-20260820/supplied-depth-20260821/`.

The next host-only change combines the resident, CTA-barrier and per-warp depth
queries made by `pump_sm()` into one resident-map lookup. In matched 30-second
SpMV run-stage windows, `warp_resident()`, `warp_waits_at_cta_barrier()` and
`warp_supplied_depth()` account for 8.53% self cycles in total; the combined
query accounts for 6.26%, while `pump_sm()` itself moves from 2.41% to 1.99%.
This is a profile-local reduction, not evidence of an equally sized replay
speedup.

One complete SpMV replay preserves `sim.cycles = 1382182` and every simulated
statistic, but run time changes from 592.266 to 595.003 seconds (+0.46%) and wall
time from 615.68 to 617.22 seconds (+0.25%). A five-pair, alternating-order
Hotspot A/B changes mean run time from 4.978812 to 4.950240 seconds (-0.57%) and
mean wall time from 5.200 to 5.160 seconds (-0.77%). These small, conflicting
host-time observations are reported rather than treated as a speedup claim. They
do not affect simulated cycles or the workload accuracy table. The change is
retained because it removes redundant map traversals and leaves one coherent
supply-state query at the call sites, independently of the timing observations.
The SpMV reports, profiles and Hotspot A/B records are retained under
`$HOME/nvarchsim-cache-results-20260820/supply-state-20260821/`.

The next host-only pass used `ed500c6` to identify the cost. A complete Hotspot
profile attributes 16.39% of cycles to `SubCore::busy()`, 3.74% to
red-black-tree iteration, and 3.38% to resident-warp retirement. A bounded
60-second SpMV profile independently attributes 4.84% to the resident lookup
inside `warp_supply_state()`, 2.33% to red-black-tree iteration, and 1.96% to
resident-warp retirement. The resident set has at most 48 entries and the old
map iterated them in warp-handle order. It is now a reserved vector kept in the
same order, so lookup and retirement retain that order without node allocation
or pointer chasing.

The full-GPU driver also no longer scans `SubCore::busy()` for every empty SM.
`release_drained()` removes a warp only after its stream, instruction buffer,
control and execution state, memory queue, outstanding accesses, and pending
completions have drained. Resident count is therefore the exact full-GPU tick
condition; the generic single-SM path keeps its existing `busy()` query.

After rebasing the implementation onto `1709462`, five alternating-order
complete Hotspot pairs give:

| Metric | Baseline | Resident-state optimization | Change |
|---|---:|---:|---:|
| simulator run | 5.313141 s | 3.584778 s | -32.5% (1.48x) |
| wall time | 5.536 s | 3.808 s | -31.2% (1.45x) |
| peak RSS | 134220.0 KiB | 134212.0 KiB | -8.0 KiB (-0.006%) |

The optimized replay preserves `sim.cycles = 83858`, all seven launch-cycle
values, and every simulated statistic. The complete reports differ only in
`sim.elapsed.*`. This is a host-speed change only; it does not alter a latency,
resource, placement, event order, or the workload accuracy table. The profiles
are retained under
`$HOME/nvarchsim-cache-results-20260822/replay-performance-ed500c6/`;
the rebased binaries, five A/B pairs, semantic reports, and timing records are
under
`$HOME/nvarchsim-cache-results-20260822/replay-performance-1709462-20260822/`.

### Current trace readability and 128-SM active set

After footer digest removal at `98fe501`, the reader initially required the
former 96-byte digest area to be zero. The unchanged producer-v3 workload
containers use that area, so the current branch rejected its published eight-
workload trace set before replay. Schema version did not change. The area is now
unused on read, while current writers continue to emit zero; no digest is
computed or restored. v1 and v2 tests cover nonzero legacy footer payloads.

The full-GPU tick now keeps the sorted set of SM ids with resident warps. It
visits that set in the same `(now + sm_id) mod 128` order as the previous scan,
and retirement collection remains in ascending SM-id order, but empty SMs are
not asked for supply, pipeline, or retirement state on every simulated cycle.
DRAM, L2/LTS, request-fabric, placement, and event timing are unchanged.

Six alternating-order complete 128-SM Hotspot pairs on `ada-01` give:

| Metric | Baseline | Active-SM set | Change |
|---|---:|---:|---:|
| simulator run | 3.500812 s | 3.397982 s | -2.94% |
| wall time | 3.708333 s | 3.601667 s | -2.88% |
| peak RSS | 134200.7 KiB | 133943.3 KiB | -0.19% |

All six report pairs are identical after excluding `sim.elapsed.*` and the new
derived `sim.rate.*` field. Each has `sim.target.sm_count = 128`, 448 completed
CTAs over seven launches, 1,131,246 loaded warp instructions,
`sim.cycles = 84419`, and no simulator fault. Sources, binaries, reports, and
timing records are retained under
`$HOME/nvarchsim-cache-results-20260822/active-sm-128-20260822/`.

### Large-trace simulation throughput

A 45-second run-stage profile of the current 128-SM SpMV replay attributes
6.37% self cycles to `SpinloopTracker::shape`. The producer-v3 SpMV container
declares zero spinloop regions, yet each active subcore called the tracker for
every resident warp on every simulated cycle. The subcore now skips that stage
when the immutable static table has no spinloop regions. Release-site operand
delivery remains independent and unchanged.

Complete 128-SM SpMV replays over the unchanged 145 MiB container give:

| Metric | `d551f0d` baseline | No-region fast path | Combined scheduler pass |
|---|---:|---:|---:|
| simulator run | 604.318338 s | 531.519869 s (-12.05%) | 520.407554 s (-13.89%) |
| warp instructions/s | 105931.8 | 120440.5 (+13.70%) | 123012.2 (+16.12%) |

Both optimized reports have `sim.finished = 1`, 50 completed launches, 229,250
completed CTAs, 64,016,500 loaded warp instructions, and
`sim.cycles = 1379559`. After excluding `sim.elapsed.*` and the derived
`sim.rate.*` field, each is byte-identical to the published baseline report.

The scheduler previously called `eligible()` and, for every blocked warp,
immediately recomputed the same dependence, pipe, async-copy, and memory-queue
conditions in `account_blocked()`. One combined pass retains the exact sole-
blocker accounting. Eight alternating-order complete 128-SM Hotspot pairs
measure its incremental effect on top of the no-region fast path:

| Metric | No-region fast path | Combined scheduler pass | Change |
|---|---:|---:|---:|
| simulator run | 2.894765 s | 2.785768 s | -3.77% |
| simulation throughput | baseline | 1.0391x | +3.91% |

Every paired report is identical outside timing and derived-rate fields. The
profiles, sources, binaries, complete reports, and timing records are retained
under
`$HOME/nvarchsim-cache-results-20260822/large-trace-performance-d551f0d-20260822/`
on `ada-01`.

### Post-`ec373fe` peak search

A new 45-second SpMV run-stage profile after the no-region and combined-
scheduler changes attributes self cycles to `start_l1_miss` 12.31%,
`eligible_and_account` 9.22%, event-queue pop/push 5.19%/3.26%,
`warp_supply_state` 5.15%, `finish_fill` 4.81%, and `on_l1_tag_done` 4.17%.
Three host-only candidates were implemented and measured rather than retained
from profile percentages alone:

| Candidate | Complete 128-SM Hotspot A/B | Decision |
|---|---:|---|
| `std::map` line-to-way cache index | 2.752680 -> 2.811469 s (+2.14%) | reject |
| custom event-queue sift | 2.761749 -> 2.762317 s (+0.02%) | reject as flat |
| flat open-addressing cache index | 2.751343 -> 2.776977 s (+0.93%) | reject |

Each comparison used eight alternating-order pairs and every report was
identical outside `sim.elapsed.*` and derived `sim.rate.*` fields. The flat
index additionally passed a dirty-eviction/stale-entry test. An independent
Kimi review found no implementation defect: the negative result is attributable
to the existing contiguous way scan being cheaper than dependent index probes
plus fill-time index maintenance. All three changes were removed after missing
their predeclared performance bars. The profile and A/B artifacts are retained
under
`$HOME/nvarchsim-cache-results-20260822/large-trace-performance-ec373fe-profile/`
and `$HOME/nvarchsim-peak-index.efsHLi/` on `ada-01`.
