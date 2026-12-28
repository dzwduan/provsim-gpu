# ProvSim design notes and NVArchSim references

Status: implementation reference for work after the full-GPU behavior baseline
at `e665e77`, including the remaining host-performance and predictive-scope
work.

## Design position

This project follows the design principles of the HPCA 2021 NVArchSim paper; it
does not claim to reproduce NVIDIA's complete internal NVAS implementation. The
primary accuracy scope is a deterministic, single-threaded SASS-trace simulator
for the RTX 4090 campaign. The trace
and replay boundary now also supports homogeneous `sm_120` containers on RTX
5090, but that path has only bring-up evidence and makes no Blackwell timing
accuracy claim. The project already implements the paper's principal choices:

- trace-driven timing with operand-driven execution for supported
  non-deterministic regions;
- loose cycle accuracy and deliberately different fidelity by component;
- full control-bit dependence tracking rather than an outstanding-load proxy;
- configuration-selected mechanisms and parameter provenance;
- indexed per-warp trace traversal without hardware timestamps;
- application validation against hardware without fitting parameters to MAPE.

`docs/validation/workload-summary-rtx4090.md` is the latest published complete
eight-workload hardware comparison: 203 hardware and simulated launches, 4.955%
mean workload MAPE, and -3.219% signed aggregate error. Its table predates the
measured memory-queue-domain behavior change and is not a behavior oracle for
HEAD. `docs/validation/cta-cwd-feedback-model.md` separately records the current
placement replay against the same retained hardware rows: 7.347% mean workload
MAPE and -0.739% signed aggregate error. `docs/validation/accelsim-comparison-rtx4090-20260823.md` is newer but is a
separate simulator-speed experiment on another replay point. The two reports'
Rodinia cycles and Parboil MAPE must not be mixed.

The work below is ordered by what prevents the current implementation from
delivering the paper's intended large-workload turnaround and predictive scope.

## Non-fitting invariant

Application error is an output, never a parameter-selection input. No latency,
capacity, bandwidth, hash, placement order or queue depth may be changed because
it lowers workload MAPE. An accuracy change begins with an independent hardware
experiment that identifies a microarchitectural mechanism, then changes the
corresponding modeled state transition or resource. The application suite is
run afterward to validate predictive behavior, including regressions.

Host-performance changes may replace data structures, cache derived state or
skip redundant work only when all simulated cycles and non-elapsed statistics
remain identical. If a mechanism cannot be measured, it remains assumed,
unmodelled or explicitly unattributed; workload fitting is not a substitute.

## Cross-cutting MVP constraints

### Target identity

The canonical correlation device is NVIDIA GeForce RTX 4090, compute capability
8.9, with 128 SMs. The label `ada-01` in these notes is a pseudonym for the
hardware host used for the campaign.
`docs/architecture/correlation-target.md` records this decision and the handling
of earlier evidence. The former `4090` lane is retained only as historical
provenance. No 114-SM RTX 4090 D result is used as 128-SM application or
placement evidence.

Trace target identity is now explicit rather than inferred from the replay
host. The registry maps `sm_80` and `sm_89` to the shared Ampere control
encoding and `sm_120` to its own decoder. The tracer derives the target from CUDA ELF flags,
the V1/V2 container carries it, and replay rejects a trace/model target
mismatch. Resource envelopes, shared-memory carveout tiers, latency overlays,
opcode extensions and tensor implementations are selected by compute
capability. Adding another card on a registered architecture requires a
measured resource configuration and supported timing mechanisms. Adding a new
SASS architecture also requires a descriptor and independent decoder. The
current SM120 smoke composition still uses unvalidated generic loose-cycle
timing where no Blackwell row exists, so it is bring-up only and is not an
architecture-accuracy result.

`docs/architecture/multi-target-boundary.md` is the implementation contract.
It distinguishes a trace architecture from a GPU SKU: another card on an
already registered architecture adds resource and timing evidence, not another
control decoder or container ID. A new SASS architecture adds the decoder and
opcode boundary as well.

### Trace size and replay cost

`--modeled-sm-count` is an execution-scope control for host-throughput
measurement, not a hardware parameter override. The task engine retains the
provenance-checked physical `target.sm_count`; the report records the smaller
instantiated count separately, and workload accuracy reporting rejects the run.
One-SM mode reduces private SM/L1 instances while retaining the configured
whole-device L2 and DRAM resources. No value of this control may be selected
from workload error or MAPE.

The plan's one-byte-per-warp-instruction trace objective is an MVP requirement,
not later paper-level scope. Across the eight pinned containers the aggregate is
about 0.82 stored bytes per warp instruction, but SpMV is about 2.27 bytes per
row and its 138.49 MiB trace accompanies the largest decode and run-time cost.
Peak RSS is instead SGEMM's 10.7 GiB despite its 0.16 MiB trace, so trace size is
not used as an RSS proxy. Reports must retain aggregate and per-workload values;
one regular workload cannot stand in for irregular address streams.

`docs/validation/indexed-v2-lazy-reader.md` records the indexed-reader update.
V2 files are mapped read-only, indexed frames decode on CTA admission, cursors
exist only for live warp streams, and CTA topology retains handle ranges. The
fixed SGEMM and SpMV replays preserve every existing non-elapsed model statistic
while reducing peak RSS from 10.7 GiB to 5.9 GiB and from 9.0 GiB to 0.7 GiB.
SGEMM still needs all 33 large frames concurrently, so future trace production
must use smaller independently decoded frames before its remaining canonical
payload peak can fall further.

`docs/validation/mshr-retry-batching.md` records the MSHR retry update. Per-line
and capacity ownership are separated, while one ordered retry-batch event
preserves the legacy same-cycle ordering and exact LRU touches. SpMV publishes
about 15.7 times fewer retry events with every existing non-host statistic
unchanged; its single-run wall time did not improve.

`docs/validation/sm-drain-transition-queues.md` records the SM drain and timed
transition update. Per-warp pending counts and drain-candidate bits replace the
resident-warp retirement scan; cycle-keyed execution/completion buckets replace
future-record scans while preserving insertion order and fixed-writeback
collision behavior. SGEMM keeps every existing non-host statistic and reduces
in-flight/completion record visits by about 58%/31%.

`docs/validation/bitmask-scheduler.md` records the warp and SM scheduler update.
The warp arbiter selects a local slot directly from the existing eligibility
mask, eliminating 71,358,601 SGEMM candidate materializations. Dynamically
sized active/runnable SM masks replace sorted-vector insertion, removal, and
compaction while preserving the cycle-rotated SM service order. SGEMM retains
250,386 cycles and every other non-elapsed statistic.

`docs/validation/cache-mshr-compact-structures.md` records the cache/MSHR host
profile and retained data structures. Exact per-set head/tail LRU removes the
duplicate full-way victim scans, while a fixed pending-fill slab replaces the
red-black tree and preserves retry order through the existing enqueue sequence.
The 4090 core lane and sanitizer-directed memory tests pass. Same-host fixed
SpMV replay retains 1,379,559 cycles and all model statistics while process time
falls from 415.33 to 364.28 seconds, about 12.3%.

`docs/validation/host-performance-builds.md` records the inline statistics and
compiler lanes. Fixed SM counters are inline array updates, generic counter
accessors are header-inline, and the constant-fill table is fixed-size. Named
performance and two-stage GCC PGO lanes record IPO, native tuning, profile mode,
flags, directory, and profile-file count in provenance. Core, performance,
PGO-generate, and PGO-use each pass all 54 portable tests on `4090`. Fixed
SGEMM replay retains 250,386 cycles and all model statistics while IPO/native
reduces process time from 151.13 to 140.03 seconds and PGO-use to 133.82
seconds.

### Behavior baseline before optimization

`docs/validation/behavior-baseline-e665e77.md` is the target-HEAD behavior
oracle for host-performance changes. It names the commit, fixed campaign,
simulator binary, and complete report root for all eight pinned workloads.
Hardware lanes and traces were reused from the fixed campaign and were not
recollected. Later behavior-preserving changes compare simulated cycles and all
non-elapsed statistics against those complete reports.

## 1. Finish event-driven execution

Phase 1 is implemented and measured in
`docs/validation/event-driven-framework-phase1.md`. It adds the GPU wake seam,
activation/dispatch interval scheduling and behavior-preserving cache tag
indexing. It does not complete this item: active SM issue/fetch/memory stages
still tick each simulated cycle, and the final profile names their scheduler
scan as the next boundary.

Phase 2 is implemented locally in
`docs/validation/event-driven-framework-phase2.md`. An SM whose resident warps
can advance only through already accepted memory completions leaves a sorted
ready queue and is reinserted by the completion. Omitted buffer-empty and
no-eligible statistics are restored by exact interval accounting. This still
does not complete the item: a runnable SM continues to tick each cycle while it
waits on deterministic pipeline timers, address calculation, resource release
or memory-environment backpressure. Remote full-workload and SpMV validation is
also still pending.

Phase 3 follows
`docs/architecture/event-driven-transition-contract.md`: components publish the
owner of their next transition, memory admission separates deterministic port
release from completion-driven PRT release, and only then do scheduler scans
become dirty-event driven. Profiling is deliberately after the admission and
local-wake interfaces, not before them.

Phase 3A is implemented in
`docs/validation/event-driven-framework-phase3a.md`. Stable PRT-full waits now
leave the SM ready queue and wake on the completion that frees admission; SM and
memory-environment counters are restored by interval accounting. Deterministic
request-port, address, execution and write-back wakes remain Phase 3B.

The request-port part of Phase 3B is implemented in
`docs/validation/event-driven-framework-phase3b.md`. A generation-tagged
per-SM local wake and min-heap now consume exact port-ready,
address-calculation-period, source-release, execution source-read and write-back
cycles plus stall/yield/released-barrier timers. This completes the deterministic
local-wake interface; dirty scheduler scans remain Phase 3C.

The first Phase 3C1 cache experiment is recorded and rejected in
`docs/validation/event-driven-framework-phase3c1.md`. It removed only about
0.6% of 646 million classifications and regressed BERT run time, so its code was
removed. The next scheduler slice targets row-dependent classification through
state generations or waiter ownership, without per-instruction ordered-set
maintenance.

Phase 3C2 is implemented in
`docs/validation/event-driven-framework-phase3c2.md`. Explicit generations give
the row-dependent classification cache a 96.6% hit rate on BERT and preserve
all architecture results, but run time is neutral while every blocked warp is
still visited. Phase 3C3 consumes those cached classes through fixed bitmasks
and blocker counts.

Phase 3C3 is implemented and measured in
`docs/validation/event-driven-framework-phase3c3.md`. Fixed slot masks and class
counts remove 96.4% of full row classification visits on the retained BERT
trace and reduce mean run time from 55.120 to 43.560 seconds while preserving
all simulated cycles and architecture statistics.

Phase 3C4 is implemented and measured in
`docs/validation/event-driven-framework-phase3c4.md`. Interval accounting of
unchanged blocker class counts reduces mean BERT run time further to 42.261
seconds, a cumulative 23.3% reduction from the retained result, with identical
simulation output.

The subsequent no-eligible interval experiment is rejected in
`docs/validation/event-driven-framework-phase3c5.md`: it preserved behavior but
regressed mean run time, so Phase 3C4 remains the retained endpoint.

The next-batch fetch/decode ready masks are implemented and measured in
`docs/validation/frontend-ready-masks.md`. They replace 2.646 billion front-end
slot checks with 6.304 million selected candidates and reduce mean BERT run time
from 42.261 to 25.639 seconds, while preserving all simulation output.

The subsequent quiescent-SM wake is implemented and measured in
`docs/validation/quiescent-sm-wake.md`. Stable SMs can now sleep with supplied
rows until an exact issue, decode, address or execution wake, or an existing
external notification. It reduces SM tick events by 68.9% and mean BERT run
time from 25.639 to 14.902 seconds with identical architecture output.

Wake publication coalescing is implemented and measured in
`docs/validation/wake-publication-coalescing.md`. It publishes one minimum wake
per GPU owner callback instead of a superseded event per sleeping SM, reducing
retained BERT stale wakes from 367,763 to 283 with unchanged accepted ticks and
architecture output. An adjacent before/after pair is runtime-neutral.

### Current status

The engine is event-ordered, the full-GPU supplier uses generation
notifications, stable SMs leave the runnable set even while retaining supplied
rows, and one GPU owner callback publishes only its minimum wake. Retained BERT
schedules 174,175 wakes for 173,892 accepted ticks; the remaining 283 stale
events are external notifications correctly superseding a later event.

A fresh full-GPU profile on the active RTX 4090 lane is recorded in
`docs/validation/v2-validation-context-performance.md`. The current SpMV trace
executes 105,010,313 SM ticks, 420,036,497 sub-core issue cycles, and
364,899,468 issue-slot reclassifications. That experiment left
per-sub-core sleep open because shared resources still require ordered service.

The current pipeline checks each sub-core's deadline in the existing rotated
service order. A stable sub-core can skip its stages until issue, decode,
execution or completion work is due. New trace supply, CTA barrier changes and
memory completions can advance that deadline. Shared FP64 users, queued memory
work and active spinloops keep their sub-core runnable. Shared port arbitration
and whole-SM sleep accounting remain with the SM.

The retained host optimizations remove diagnostic record-label construction
from successful compact V2 validation and full-GPU indexed supply. From one
adjacent baseline and two final observations, native Hotspot and SpMV wall means
decrease by 12.50% and 20.20%, respectively. All eight fixed-workload model
reports remain identical after excluding elapsed/rate rows, the later
container-path and modeled-SM identity rows, and documented V2 representation
counters. The change uses no model parameter, workload error, or MAPE.

This differs from the paper's rule: a blocked component retries only after
another component signals the transition that may unblock it.

### Required interfaces

- A memory environment publishes a wake-up when a blocked PRT or submission port
  may accept work. The two-level model cannot predict this cycle in advance:
  cross-SM contention and variable L2/DRAM completions decide it.
- The address-calculation unit schedules its own deterministic period/release
  transitions, while environment backpressure remains notification-driven.
- Pipeline resources expose deterministic next-free cycles; dependence and
  barrier transitions mark affected warp schedulers dirty.
- A sub-core with no useful local transition before cycle N schedules one local
  wake-up at N. It does not execute N-current empty ticks.
- Blocked-cycle statistics support interval accounting so skipped host work
  produces exactly the same counters as per-cycle accounting.
- The full-GPU driver schedules the earliest known dispatch, SM or memory
  transition instead of unconditionally scheduling `now + 1`.

### Acceptance

- Every row in the freshly generated pre-eventization target-HEAD baseline
  preserves launch count, simulated cycles, MAPE and non-elapsed statistics.
- On a predeclared SpMV run-stage profile, unconditional GPU ticks,
  `would_accept` polling and unchanged-warp eligibility scans are each below
  0.5% self cycles. BERT attention may be retained as a host-performance probe,
  but it is not an architecture-accuracy target.
- Eight alternating-order before/after Hotspot pairs show no host-time
  regression; the large-trace run-stage rows/s is reported from at least two
  complete runs per version. Trace open time remains separate. Decode performed
  lazily by the supply path remains part of run time and is not falsely
  subtracted.
- The optimized report preserves existing `sim.elapsed.open_seconds`,
  `sim.elapsed.run_seconds` and run-rate fields and adds no incompatible timing
  denominator.

## 2. Run complete GPT-2 and BERT workloads

### Current gap

The current auxiliary evidence covers two GPT-2 kernels and three native
BERT-attention kernels. A production model process loads native sm_89
application modules and precompiled sm_80 CUDA-library modules; cuBLASLt 12.8
has directly observed sm_80 and sm_89 images, not an observed sm_86 requirement.
The target registry now supports independent sm_89 and sm_120 decoders, but a
container remains target-homogeneous and the tracer correctly refuses a second
target or a target for which no decoder exists.

Accepting Ampere control words as Ada or silently dropping CUDA-library kernels
would create a plausible but incorrect trace. The new multi-target seam is a
prerequisite for this work; it does not resolve a production execution that
loads mixed-target modules.

### Required design decision

Choose one based on trace-schema and decoder evidence, not implementation cost:

1. A container carries a target per module/function and the reader dispatches
   each static instruction through a target-specific decoder.
2. The workload is built as a genuinely all-sm_89 production execution stack,
   including GEMM/attention kernels, without substituting pedagogical kernels.
3. Multiple target-homogeneous containers preserve CUDA-stream order,
   allocation identity, memory visibility and cache state across boundaries.

Before tracing, add a checked-in workload manifest fixing model revision,
checkpoint identity, executable build, input, batch, sequence length, dtype,
command line and expected hardware launch count for one GPT-2 124M forward and
one BERT encoder forward.

### Acceptance

- Both complete forwards run under the project tracer with no omitted dynamic
  kernels.
- NCU kernel count and project-trace launch count agree. Unsupported targets or
  opcodes are blockers, not exclusions from the denominator.
- nvarchsim finishes every launch and reports speed and per-launch hardware
  error for the complete forward.
- Accel-Sim uses these programs and inputs as the plan requires. If its tracer
  can capture and replay the complete forward, its independent result is a
  useful speed cross-check; an Accel-Sim tracer failure does not block the
  project's MVP and is reported rather than worked around.

## 3. Close first-order accuracy and assumption gaps

### Current gap

The published pre-change eight-workload baseline is 4.955% mean MAPE; the
current bounded-feedback evaluation is 7.347%. Important structures remain
assumed or contradicted by direct evidence. The ordered
source of priorities is `docs/validation/assumption-coverage-rtx4090.md`, not an
application's aggregate error.

The first open group is:

- address-calculation source-release latency, while LSU/LG and MIO capacities
  are already measured;
- PRT capacity, currently build-ineligible pending a source shape satisfying the
  documented probe contract;
- L1 MSHR capacity, which needs observability rather than another timing sweep;
- data-L1 mapping/replacement, where the current selector already contradicts a
  held-out direct experiment;
- L2 slice/set mapping, whose next step depends on whether per-instance LTS
  counters can expose controlled bit flips.

Large-grid CTA placement uses a bounded feedback model. Direct measurements
qualify the first-wave x-fastest run envelope on both declared matrix splits;
the controlled completion campaign additionally matches 480/480 unique-slot
admissions across capacities 1, 2, and 4, and its 200/200 delayed batches rule
out command position as the source. Later CTA ids therefore consume physical-SM
release feedback instead of a fixed observed suffix. Those batches keep at most
one slot free at a time and the completion ticket still precedes retirement, so
multi-credit arbitration and the exact post-retirement and same-cycle tie-break
remain open and cannot be selected from application error. Atomic timing is
deferred: the eight pinned workloads contain zero dynamic atomic rows and the
normal configuration intentionally has no atomic latency fallback.

The hand-written three-kernel BERT attention corpus is a performance and engine
diagnostic. Its 37.43% MAPE may identify a simulator bug, but the kernel is not a
production BERT implementation and must not select architecture parameters.
Accuracy work for BERT starts from the complete production forward in section 2.

### Required measurements

- Run the ada-01 PMU comparison first. Close direct instruction and L1 traffic
  counters, and classify logical-pipe, NCU-attribution, L2-scope, and
  scoreboard rows before selecting any latency experiment.
- Treat PMU error as experiment prioritization only. It must not be converted
  into a latency, bandwidth, queue, or cache value; the current comparison
  record is `docs/validation/pmu-counter-alignment-rtx4090-ada-01-20260901.md`.
- Complete the already specified source-release probe before changing address
  calculation timing.
- Do not run the PRT campaign until its source/toolchain gate passes.
- Resume L1-MSHR work only when a counter or instrument observes outstanding
  misses.
- Replace data-L1 or L2 mapping only with a held-out direct mapping experiment;
  record an alternative observability path if NCU cannot expose per-instance
  LTS values.
- Refine the bounded CTA feedback policy only after an observation exposes
  arbitration among several ready credits, post-retirement CWD consumption, or
  same-cycle slot-return order; the unique-slot completion relation is already
  measured and does not need repeating.
- After section 2, compare production GPT-2/BERT NCU counters with simulated
  issue, CTA-wave, cache and DRAM counts to classify first-order residuals.

### Acceptance

- Every architecture change cites an independent hardware experiment and
  parameter provenance; application MAPE is never the parameter selector.
- Each measured mechanism predicts a held-out point or parameter-sweep trend in
  the same direction as hardware.
- Unresolved residuals remain explicitly unattributed; no residual class or
  fallback timing row is invented to absorb them.

## Later paper-level scope

The following work is required for a complete system-level NVAS analogue, but
does not block the single-GPU MVP above:

- general partial functional execution beyond the current spinloop path;
- CPU/API, Unified Memory, TLB/page-walk and copy-engine timing;
- PCIe, NVLink, NVSwitch and multi-GPU placement;
- interchangeable low- and high-fidelity interconnect/DRAM components;
- validation over hundreds of application traces and complete ML workloads.

## Execution order

Work first regenerates the target-HEAD behavior baseline required by section 1.
It then proceeds in the numbered order above. Eventization establishes enough
throughput to make complete model forwards practical. Complete production
forwards then expose real coverage and accuracy gaps. Accuracy work follows
those measurements so a pedagogical kernel window cannot drive architecture
decisions for an application it does not represent.
