# RTX 4090 full-GPU microarchitecture

Status: implementation design for the stage after the single-SM model.
Target: NVIDIA GeForce RTX 4090, compute capability 8.9, 128 SMs.

This document fixes the architecture that application workloads are replayed
through. It is written before those workloads are admitted so that an
application error cannot decide which component or parameter the model gains.
Accel-Sim supplies programs, command lines, and input data only. Its predicted
cycles, IPC, cache rates, and stall breakdowns are not calibration data and are
not compared with this model.

The two primary sources are Figure 2 and Section III of
*NVArchSim* (HPCA 2021), for the event-driven GPU hierarchy and fidelity
choices, and Sections 4-6, Figure 1, and Tables 1-2 of
*Dissecting and Modeling the Architecture of Modern GPU Cores* (MICRO 2025),
for the modern SM pipeline. Values specific to RTX 4090 come from direct device
queries, ptxas/SASS, clock64 microbenchmarks, and PMU measurements on `ada-01`.

The [structural baseline](../validation/rtx4090-structural-baseline.md)
summarizes the instruction-cache and data-L1 measurements. The configuration
files below record the corresponding latency assumptions.

## 1. Design decisions

1. The simulator remains single-threaded and event-driven. Components schedule
   their next state transition; no full-GPU component is ticked while idle.
2. The unit of reported time is one SM clock cycle. A kernel begins when its
   launch becomes ready in the task engine and ends when its final CTA releases
   its resources. The independently measured GPU task/CTA activation window is
   part of kernel time; host API overhead remains separate.
3. The existing four-subcore `SmPipeline` remains the execution core. Full-GPU
   work adds ownership above it and shared resources below it; it does not add
   another instruction pipeline.
4. All 128 SMs share one task engine and one device-level memory state. Each SM
   has a `SingleClientEnvironment` front end and owns its warp slots, CTA state,
   instruction/constant/L1 state, shared-memory banks, and subcore pipelines.
   The front ends are views, not independent L2/DRAM copies.
5. L2, DRAM, atomics, and device-scope visibility are shared GPU resources.
   They cannot be implemented as one independent copy per SM.
6. The memory hierarchy uses 128-byte lines with four 32-byte sectors. Lane
   addresses form a sector mask before lookup; fetching a sector does not make
   the other three sectors resident.
7. The default on-chip interconnect and DRAM models are latency plus bandwidth
   channels. Detailed router and DRAM-bank state are added only when a hardware
   experiment shows that the low-fidelity roofline is wrong for a supported
   workload.
8. Trace data selects executed control flow and memory addresses. It does not
   supply simulated timing, CTA placement, cache outcomes, or PMU-derived
   answers.
9. A parameter changes only after an independent hardware experiment identifies
   the corresponding architectural quantity. Workload MAPE is never an input.

The current PMU gate is the same-binary ada-01 Hotspot comparison in
`docs/validation/pmu-counter-alignment-rtx4090-ada-01-20260901.md`. Direct
instruction and global-L1 sector counts are compared before any latency work.
The simulator reports both logical `ExecPipe` buckets and an observational
`hw_pipe` taxonomy; the latter follows the Ada instruction table and does not
steer scheduling. NCU attribution gaps and aggregate L2 source gaps remain
diagnostic until an independent counter closes their scope.

## 2. Component hierarchy

```
GpuReplayDriver
  TaskEngine
    stream dependency state
    launch queue
    CTA allocator
  SmCore[128]
    SmPipeline
      SubCore[4]
      L0 instruction cache[4]
      shared L1 instruction cache
      register files and RFC[4]
      execution pipes
      CTA barrier state
    L1 data/texture tag array
    constant caches
    shared-memory banks
  SingleClientEnvironment[128]
    coalescer, PRT, constant cache, shared-memory front end
  TwoLevelMemoryState
    time-ordered request fabric
    LTS slice[36]
      sector tag/data state
      miss/status queue
      atomic serialization table
    DRAM controller[12]
    device-scope release state
  Statistics
    per launch, SM, CTA, cache level, partition, and stall cause
```

The task engine owns placement. `SmCore` owns execution. `TwoLevelMemoryState`
owns every request after an SM misses its private L1. No component may infer
another component's state by reading its counters.

## 3. Target resources

The directly queried RTX 4090 limits are:

```
SMs                         128
subcores per SM               4
warp size                     32
resident warps per SM         48
resident threads per SM     1536
resident CTAs per SM          24
registers per SM           65536 32-bit registers
shared memory per SM      102400 bytes
block opt-in maximum      101376 bytes
reserved shared per block   1024 bytes
L2 capacity             75497472 bytes
memory interface             384 bits
```

Register and shared-memory allocation granularities are target parameters, not
constants embedded in the allocator. They remain unconfigured until measured
or taken from an authoritative compute-capability table with that provenance.

## 4. Launch and stream model

`TaskEngine` consumes the CUDA envelope independently from warp instructions.
It holds one `LaunchState` per launch sequence:

```
Queued -> Ready -> Dispatching -> Draining -> Complete
```

A launch becomes Ready when all earlier work in its CUDA stream is complete.
The legacy default stream also waits for work already issued in other streams,
and later streams wait for prior legacy-default-stream work. Explicit event
dependencies require trace event records; until those records exist, a trace
that uses CUDA events across streams is reported unsupported rather than
serialized silently.

The current implementation executes launches in API order. The trace records a
stream identifier, but concurrent streams are not enabled until CUDA event and
stream-wait records provide the dependency edges needed to do so correctly.

Memcpy records update dependency state and the shared L2 sector state before the
next launch but do not consume SM cycles. HtoD and DtoH transfers therefore
affect the following kernel's cache outcomes, while their copy-engine time
remains outside kernel cycles and is reported separately.

Each memcpy identifies an allocation subrange as `(allocation_id, offset,
length)`. Replay rejects a range outside the allocation rather than truncating
it, and installs only the L2 sectors intersecting that subrange.

## 5. CTA construction and placement

Warp-index entries are grouped by `(launch_seq, cta.x, cta.y, cta.z)`. One CTA
is dispatchable only after all of its warp cursors are known. A cursor ending is
the end of that warp's instruction stream; `LaunchEnd` is not used as a proxy
for every warp ending.

Before dispatch, full-workload replay checks the grid and block products in
64-bit arithmetic, requires every CTA coordinate to be inside the grid, and
requires exactly `ceil(block_threads / 32)` contiguous warp identifiers for
every CTA. The expected CTA count comes from the launch grid rather than from
the observed warp index.

For a CTA with `T` threads, `R` registers per thread, and `S` dynamic plus
static shared bytes, the allocator computes:

```
warps       = ceil(T / 32)
registers   = target-rounded(R * T)
shared      = target-rounded(S + reserved_shared_per_block)
```

Admission to SM `s` requires all of:

```
resident_ctas[s] + 1       <= 24
resident_warps[s] + warps  <= 48
resident_threads[s] + T    <= 1536
resident_registers[s] + registers <= 65536
resident_shared[s] + shared       <= 102400
```

The allocator traverses physical SMs one lane of every TPC at a time. On the
RTX 4090's 64 TPCs and 128 SMs, the measured order is
`0,2,...,126,1,3,...,127`. The `tpc_cyclic` policy retains the prior resume
cursor, meaning that the next scan starts at the logical SM after the last
successful placement. RTX 4090 replay instead selects `cwd_feedback`; both
policies retain one-CTA-per-cycle dispatch. Changing dispatch width requires a
hardware experiment, not an application fit.

The normative boundary is CUDA 12.6's PTX ISA 8.5, not the observed Ada order.
Sections 3.1, 10.6, and 10.8 state that blocks are enumerated and distributed to
SMs with available capacity, `%ctaid` is the logical grid coordinate, and
`%smid` is a volatile diagnostic sample whose numbering need not be contiguous.
They specify no CTA-to-SM permutation. Cluster CTA registers require `sm_90` and
are unavailable on this `sm_89` target. Consequently a placement probe records
all three CTA coordinates and `%smid` at entry and exit, rejects samples whose
SM changes, and may establish only a measured RTX 4090 scheduling policy, never
a PTX guarantee.

The implementation detail is established below PTX: every candidate probe is
compiled by the campaign's CUDA 12.6 `ptxas`, and its retained sm_89 SASS must
show CTA-coordinate reads followed by the unique-ticket atomic and entry SMID
in either order, then the entry timer, both held-body barriers, exit SMID and
timer. Host checks additionally require unique tickets, equal entry/exit SMIDs,
overlapping balanced first waves and deterministic repetitions. Only then may
grid-shape and resource sweeps be interpreted. PTX source or a single
application mapping without those checks is not placement evidence.

The resulting Ada experiment does not supply an exact general permutation.
Equal-size grids preserve x-fastest linear CTA order across the tested 1D, 2D,
and 3D shapes, but changing either total CTA count or empty-SM capacity can
change the SM sequence.

The implemented scope is consequently narrower:

```text
launch begin
  -> compute empty-SM capacity from CTA resources
  -> issue a balanced first resident prefix in bounded x-fastest runs
  -> append an SM id whenever a CTA actually releases
  -> assign each later CTA to the oldest release SM
launch end
```

A controlled same-launch probe now directly exercises the feedback suffix at
empty-SM capacities 1, 2, and 4. With one released slot at a time, all 480 later
CTAs enter the released CTA's SM. Delayed batches of two or four reorder the
instrumented exits against the commands that released them in all 200 batches,
and the later CTA SM sequence follows the exits; the rank delay exceeds CTA
teardown and dispatch, so those batches also keep at most one slot free at a
time. Together these qualify completion-created capacity as the placement source
and remove command position as an alternative. They do not present CWD with
several ready credits, so FIFO arbitration among them is untested, and the
completion ticket is written before the CTA exit barrier rather than after
hardware retirement, so the exact post-retirement and same-cycle tie-break
remain simulator policy.

For launch size `N`, SM count `S`, and capacity `C`, the initial prefix contains
`min(N, S*C)` CTAs. Its run bound is
`min(3, C, max(1, ceil(N/S)-1))`, established by the predeclared CTA/CWD matrix
on both training and held-out points. Floor-or-ceiling quota order inside that
bound and same-cycle release ordering are deterministic simulator policy. The
direct feedback result does not qualify those choices as exact hardware
behavior. This boundary permits a feedback-driven later-wave model without
selecting a fixed array from nondeterministic repetitions or using application
error.

Each SM may hold several CTAs. The allocator assigns each CTA a resident warp
base; warp placement follows `(resident_warp_base + warp_id_within_cta) % 4`.
Using `warp_id_within_cta % 4` alone would send warp 0 of every CTA to the same
subcore and cannot represent 24 resident one-warp CTAs. Register allocation and
the 12 warp slots per subcore use the same mapping. Resources are released only
after every warp of the CTA has retired and all of its memory completions have
returned. Warp drain is delivered to the task engine as a retirement event; the
driver does not poll every CTA and warp on every simulated cycle.

## 6. CTA synchronization

Each resident CTA owns barrier slots. `BAR.SYNC id` parks a warp after its
sources are read. The barrier releases when every non-exited warp in that CTA
has arrived at the same slot. The release is scheduled once and wakes all
arrivals together. The counted `BAR.SYNC id, count` form is rejected by the
tracer until the trace and barrier unit carry its participant count; treating
it as a whole-CTA barrier can deadlock a valid producer/consumer CTA.

Barrier state is scoped by `(sm_id, cta_slot, barrier_id)`. A barrier in one CTA
cannot observe another CTA. Reduction barriers require value semantics and are
reported unsupported until the trace carries the reduction result; they are
not treated as plain sync barriers.

`MEMBAR.CTA`, `.GPU`, and `.SYS` order the issuing warp's earlier memory
requests at the corresponding scope. Their configured issue cost remains an SM
cost; completion additionally waits for the relevant outstanding-request set.

## 7. SM execution model

The implemented SM structure remains:

- four subcores, each issuing at most one instruction per cycle;
- per-warp instruction buffers and control-bit dependence counters;
- CGGTY warp selection;
- two measured register banks, duplicate-source broadcast, fixed-window scalar
  read-slot allocation, grouped tensor reads, and the measured RFC policy;
- per-subcore scalar and tensor execution-pipe occupancy;
- timing-distinct MUFU RCP/RSQ variants with separately evidenced measured
  latencies;
- one SM-shared double-precision pipe for double arithmetic and F32/F64 F2F;
- per-subcore LG and MIO admission capacities feeding one ordered address
  service, followed by the SM-shared memory port;
- per-subcore 64 KiB L0 instruction caches (32 sets x 16 ways, an assumed
  organization; see `config/sm_core.txt`) and one
  SM-shared approximately 128 KiB L1 instruction cache (128 sets x 8 ways);
- traced active masks and executed control flow.

The capacity levels come from the retained AD102 straight-line instruction
footprint probe. The footprint experiment does not expose the physical index
hash or replacement policy; the set/way organization above is the quoted Ada
frontend organization and is kept separate from the still-open mapping
experiment. The L0/L1 hit and miss latencies remain in the latency layer.

An isolated RTX 4090 PMU probe measures three additional
`branch_resolving` warp-cycles for a taken, runtime-uniform immediate `BRA`
relative to its not-taken execution. A control-stall sweep with the direct
target rewritten to the sequential next instruction separately measures the
timing rule: a taken direct BRA floors that warp's next issue at branch issue
plus ten cycles. Replay applies that floor with `max`, so an encoded stall of
ten or more already covers it. The generic branch-pipe latency remains
separate: it also serves `BSSY`, `BSYNC`, `EXIT`, `CALL`, `RET`, and not-taken
`BRA`, so the measured taken-only cost does not replace it or its interval.

The full-GPU path implements CTA barriers, per-access shared-bank conflict
degree, and bounded instruction supply. Write-port contention remains disabled
until measured. None is replaced with an application-specific delay.

## 8. Memory request lifecycle

The request path is:

```
warp access
  -> lane coalescer and sector mask
  -> subcore address queue
  -> SM shared port
  -> shared-memory banks, or private L1
  -> request fabric
  -> LTS slice
  -> DRAM channel on an L2 miss
  -> L2 fill
  -> L1 fill when the access policy allocates
  -> one warp-level completion
```

One PRT entry tracks the warp access and one child request per distinct line.
The warp completes after every child request completes. Merged L1 or L2 misses
retain every parent PRT entry and wake all parents on fill.

### 8.1 Shared memory

Shared accesses never enter L1 or L2. The tracer records a dynamic bank-conflict
degree computed from the executed lanes' shared offsets. The bank array serves
one 128-byte phase through the existing 64-byte-per-cycle shared port; degree
`N` therefore occupies the port for `2N` cycles. The conflict-free latency row
already contains one phase, so the completion adds `2(N-1)` cycles. This is the
`max(4, 2N)` structure independently measured by the shared-bank campaign: the
subcore address unit supplies the four-cycle floor. An address-less shared event
is legal only for an old container and is reported as unknown conflict degree,
not assumed conflict-free in workload accuracy reports.

### 8.2 L1

Each SM has one sector cache shared by its four subcores. Its usable data
capacity follows the launch's L1/shared carveout. Tags, associativity,
replacement, write allocation, and MSHR count are explicit target parameters.
The shared-memory carveout is reserved at CTA admission, while cache capacity
changes only at a kernel boundary.

The structure baseline uses 32 sets with the effective way count selected by
the shared-memory carveout. The current implementation selects a set as
`line_number % sets` and uses LRU; those index and replacement rules are still
assumptions, not measured RTX 4090 behavior. The earlier four-set candidate was
directly rejected: a dependent `.ca` ring whose 512-byte stride kept
`line_number % 4` constant retained more than 256 physical lines. A VMM probe
additionally shows that virtual aliases of one physical line occupy distinct
L1 entries and corroborates the existing 712-tag conflict-free retention floor
for the 32 KiB shared carveout without a distinct data footprint. It does not
provide an upper bound or identify which aliases are congruent, so the capacity
tiers and 32-set organization remain an explicit structural hypothesis. Until
an experiment identifies the real hash, L1 set-conflict and replacement results
are reported as assumed rather than as hardware-derived structure.

Loads may hit resident sectors or merge with an outstanding sector miss. A
store allocates its written sector in L1 and passes the write through to L2. An
L2 store miss allocates the line tag and dirty sector mask without issuing a
DRAM read or making the sector readable to a later load. That later load misses,
fetches the sector, merges the dirty mask, and only then exposes a readable
sector. At L1, the probe directly establishes that the written word is readable;
marking its whole 32-byte sector readable is the granularity of this sector
model, not a separately measured byte-mask result. Dirty L2 sectors reach DRAM
on eviction rather than on every store.

`CCTL.IVALL` is distinct from the address-bearing CCTL forms. It carries no
memory address, so it occupies the model's MIO issue seat instead of entering
the memory request queue. When an executing warp issues it, the valid lines in
that SM's L1 data cache are invalidated. Existing MSHR and fill state is
retained; an older request that completes later may fill the cache again. The
instruction keeps its captured wait mask and five-cycle stall. The seat
placement and its interval and latency (`sm.pipe.mio.*` in
`config/sm_core.txt`) are assumptions with no measurement, and none of the
eight RTX 4090 workloads executes CCTL.IVALL, so this behavior adds no fitted
timing parameter.

The cache pipeline is fine-grained, following NVArchSim's high-fidelity memory
component boundary. One access moves through explicit states:

```
request queue
  -> tag-bank arbitration and tag latency
  -> sector hit: data-bank arbitration and data latency
  -> sector miss: MSHR allocate or merge
  -> lower-level request queue
  -> fill queue
  -> dedicated fill port
  -> wake every merged parent
```

Tag banks and data banks are separate `Channel` resources. Set conflicts,
sector masks, replacement, MSHR exhaustion, merge limits, fill-queue pressure,
and writeback-queue pressure are modelled state and reported separately. A cache
miss does not install a sector until its fill event executes, and an access to
an outstanding sector merges rather than observing a premature hit. A store
that joins an older load miss keeps its own data-bank service and hit-latency
floor; its dirty update becomes visible only after that service completes.

### 8.3 Address mapping and request fabric

The GPU address mapper owns allocation bases and lengths. It converts
`(allocation_id, offset)` into a stable logical line before the request crosses
the SM seam. This is where `packed_logical` belongs; the memory model must not
invent a base from an allocation identifier.

The LTS slice is selected from the logical line by a configured, named hash.
The current `allocation_xor_line` mapping is a known-inconsistent deterministic
placeholder: direct per-instance counters reject both it and plain line-number
modulo placement. Those counters expose only whether two requests share an LTS
instance, not the selected instance or a general replacement hash. The
IPOLY-style mapping described by the modern-GPU paper therefore remains future
work. The request fabric is a set of bandwidth/latency channels to slices. It
models queueing and packet bytes, not routers or topology.

### 8.4 L2 and DRAM

The 72 MiB L2 is split across 36 measured LTS instances. Each 2 MiB slice owns
512 sets, 32 ways, a sector tag array, replacement state, and a miss/status
queue. The model groups three logical slices behind each of the 12 DRAM
controllers; the counts are measured/published, while the exact physical slice
to-controller wiring is not. The low-fidelity DRAM model enforces independently
measured base latency and sustainable bytes per SM clock per controller. It
does not model banks or row buffers.

LTS service is clocked separately from the SM. The model advances its demand
request occupancy at 852 LTS ticks per 1000 SM cycles. Each slice accepts at
most one request and two 32-byte request sectors per LTS tick; both ceilings are
measured per-instance NCU metrics. Separate channels arbitrate the request count
and then its sector payload. Existing tag/data latency values remain in SM
cycles: the throughput experiments do not measure those latencies and are not
used to retune them. The two data banks remain an assumed organization, each
serving one sector per LTS tick and selected by slice-local set parity.

Atomics and reductions serialize at one L2 line. An atomic completion returns a
value to the warp; a reduction completes without a register destination.
Device-scope release visibility is published when the L2 operation completes,
not when the instruction leaves the SM.

A store releases its address-source WAR when the SM address-calculation unit is
finished, so later independent instructions may continue. Its memory token stays
outstanding until the store is committed in L2. Consequently a CTA and kernel
cannot retire with posted stores still below the SM, and a spin-loop release is
not published at the shorter instruction WAR latency.

All per-SM memory front ends reference one device-scope release map owned by the
GPU driver. A release published by one SM is therefore observable by a polling
warp on another SM once the recorded L2 completion cycle is reached; no SM keeps
a private copy of this visibility state.

Each LTS slice uses the same fine-grained cache pipeline as L1 with its own
set/way geometry, tag/data banks, MSHRs, fill queue, writeback queue, and atomic
line locks. L1 misses enter the request fabric only after an L1 MSHR is
allocated. DRAM responses enter L2 through the bounded fill queue and dedicated
fill port. Demand lookups separately arbitrate the tag and data banks. L1 tag,
L2 request/tag/data, DRAM response, fill, and writeback are engine events. A
channel is therefore offered only at the event's actual arrival cycle; an SM
visited first by the driver cannot reserve future L2 or DRAM service ahead of a
request that arrives earlier from another SM. The per-partition L2 request-port
bandwidth is an explicit assumed parameter with provenance, separate from DRAM
bandwidth. The request fabric and DRAM service remain the low-fidelity channel
models recommended by NVArchSim; cache arrays do not.

## 9. Translation

Allocation-relative pages can provide stable page identities without exposing
host virtual addresses, but the front-end hierarchy is not per SM. NVIDIA's
565.57.01 Ada UVM source identifies two LTP uTLBs per TPC and one RGG uTLB per
GPC, with T1, PE, and TPCCS clients routed to those TPC-local units. Ada inherits
the Ampere page-table format, whose supported PTE sizes are 4 KiB, 64 KiB,
2 MiB, and 512 MiB. These are supported formats, not evidence that every CUDA
allocation uses one fixed page size.

Actual page-size selection, uTLB capacity and replacement, downstream TLB
topology, and fill/page-walk latency remain unmeasured. Producer-v4 v2 traces
carry each allocation's observed mapping kind and an explicitly sourced page
class; ordinary device, managed, and queried module-global APIs do not expose a
GPU PTE size and therefore record the class as unknown. Translation timing stays
ideal. The full-GPU report counts the trace's mapping/page classes but adds no
unique-page, TLB-hit, or page-walk claim. A future timing implementation must use
the SM-to-TPC mapping and must not instantiate the withdrawn per-SM TLB design.

## 10. Trace contract required by workloads

The existing schema already carries launch geometry, stream, CTA coordinates,
warp identifiers, register count, memory allocation lifetimes, executed masks,
and global lane addresses. Full-GPU replay additionally requires:

1. indexed launch envelopes for every launch, not one envelope plus all warps;
2. an explicit end for each indexed warp run;
3. dynamic shared-memory bank-conflict degree;
4. module-scope global allocations obtained from module symbols;
5. CUDA event and stream-wait records before concurrent streams are supported;
6. cache-policy and scope modifiers already decoded by the static pass;
7. kernel static shared bytes and per-thread register count, already present in
   function metadata, preserved through every encoding;
8. a timing-distinct stable opcode identifier decoded from the full SASS
   opcode. The existing `base_opcode` field carries MUFU fallback 65, RCP 106
   or RSQ 107, plus F2F.F32.F64 108 or F2F.F64.F32 109; no closed v1/v2 row or
   reserved byte changes. NVBit producer version 3 identifies the current
   observable mapping in the existing header.

The indexed reader exposes launch ranges over its warp index so supply can seek
only the warps of the launch currently dispatched. It must not decode another
launch's rows to make progress and must not reject a valid multi-launch file.

## 11. Reported statistics

Every workload report includes:

```
per launch: start, end, makespan, CTA count, completed CTA count
per SM: active cycles, resident-CTA histogram, issued instructions
task engine: ready cycles, admission attempts, resource refusal by cause
L1/L2: accesses, sector hits, misses, merged misses, evictions
fabric/DRAM: bytes, occupied cycles, queue delay
atomics: line serialization cycles
translation (planned): page-size mix, unique pages, uTLB/downstream hits, page walks
trace fidelity: unsupported rows, unmapped addresses, unknown shared conflicts
```

A kernel with missing CTAs, unsupported instructions, unmapped memory traffic,
or an unresolved synchronization primitive is not assigned an accuracy number.
The report still contains its partial counters and the reason.

## 12. Hardware-only workload comparison

Workload definitions come from the checked-out Accel-Sim
`gpu-app-collection` at commit `1d6922b8` and its
`util/job_launching/apps/define-all-apps.yml`. The source checkout, executable,
arguments, input directory, CUDA toolkit, and SASS image are pinned in each
record.

Each workload is executed twice from the same binary and input:

1. uninstrumented on RTX 4090, with CUPTI activity timestamps and selected PMU
   counters recorded per kernel;
2. under this project's tracer, then replayed by this simulator.

The comparison uses per-kernel GPU duration converted to observed SM cycles,
kernel makespan from simulation, total GPU kernel time, dynamic warp
instructions, and memory traffic. Accel-Sim is not run and contributes no
predicted value.

The initial application set is deliberately diverse:

```
Rodinia 2.0-ft  bfs, hotspot, lud, nw, pathfinder
Parboil         sgemm, spmv, stencil
```

Rodinia exercises multi-CTA scheduling, barriers, divergence, atomics, and
repeated launches. Parboil adds regular compute, irregular memory, and sustained
DRAM traffic. A workload is skipped only when its unmodified Accel-Sim source
does not build or its published input is unavailable; the reason is recorded.

## 13. Implementation order

1. Generalize indexed supply to launch ranges and per-warp end-of-stream.
2. Add `TaskEngine`, 128 `SmCore` instances, resource-aware CTA admission, and
   CTA barriers while retaining the current fixed-latency memory model.
3. Replace the unavailable `shared` environment and `two_level` fidelity with
   the hierarchy in Section 8.
4. Add CUPTI hardware recording and the workload manifest/runner.
5. Run the initial workload set and report discrepancies by the component
   statistics above. Only a separate hardware microbenchmark may then change a
   parameter or architecture rule.

This order is dependency order. Application correlation starts only after a
trace can account for every launch and CTA and after the shared memory
environment is active; otherwise the comparison would be against an admitted
fraction of the workload rather than the workload.
