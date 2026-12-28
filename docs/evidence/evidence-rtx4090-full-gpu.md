# RTX 4090 full-GPU architecture evidence

Status: measured on `ada-01` (`ada-01.example`, RTX 4090, driver
565.57.01, CUDA 12.6) on 2026-08-20 and 2026-08-21. None of the values below
was selected from application MAPE.

The 2026-09-01 structure refresh (instruction-cache organization, data-L1
baseline, and global-store policy) is recorded in
`docs/validation/rtx4090-structural-baseline.md` and the cross-repository
`nv_patent` artifact; the older timing tables below remain historical inputs.

## Source architecture

- *NVArchSim* (HPCA 2021), Figure 2 and Section III: single-threaded
  event engine, detailed caches, low-fidelity interconnect/DRAM channels.
- *Dissecting and Modeling the Architecture of Modern GPU Cores* (MICRO 2025),
  Figure 1 and Sections 4-6: four subcores, shared memory pipeline, sectored
  caches, and IPOLY-style indexing.
- The paper artifact's tested `SM89_RTX4090/gpgpusim.config` supplied the
  historical `S:4:128:256` L1 candidate, four L1 banks, the 128 KiB unified
  L1/shared array, and the 0/8/16/32/64/100 KiB carveout choices. The retained
  AD102 prime/probe rejects its four-set linear selector. The structure baseline
  now uses the 32-set, carveout-dependent organization documented in
  `config/memory_structure.txt`; the physical hash and replacement policy stay
  unresolved. Its L2 row is `S:512:128:24`; this model carries over the quoted
  512-set/128-byte-line geometry, not the artifact's aggregate slice count or
  24-way value.

## Translation structure

The installed NVIDIA 565.57.01 UVM source under
`/usr/src/nvidia-srv-565.57.01/` on `ada-01` provides architecture structure
that was absent from the original per-SM TLB design:

- `nvidia-uvm/uvm_ada_fault_buffer.h` states that Ada has two LTP uTLBs per
  TPC plus one RGG uTLB per GPC, and gives the routing of T1, PE, and TPCCS
  clients to the two TPC-local units.
- `nvidia-uvm/uvm_hal.c` makes AD100 inherit GA100's MMU-mode HAL.
  `nvidia-uvm/uvm_ampere_mmu.c` reports supported 4 KiB, 64 KiB, 2 MiB, and
  512 MiB PTE formats. This is a capability set, not the page-size mix chosen
  for a CUDA allocation.

The driver's debug procfs switch is disabled on this host
(`/sys/module/nvidia_uvm/parameters/uvm_enable_debug_procfs = 0`), so the
UVM GPU info's RM-selected `big_page_size` is not in the readable output.
Nsight Compute 2024.3.2 exposes no metric named for a TLB, MMU translation, or
page walk on this RTX 4090. Capacities and timing therefore still require a
direct benchmark. No page size, TLB capacity, or latency is added to the model
from this source inspection, and the former per-SM TLB design is withdrawn.

### VMM alias translation reach

`microbench/tlb_probe.cu` separates translation from cache state with CUDA VMM
aliases. The RTX 4090 driver reports both the minimum and recommended VMM
allocation granularity as 2,097,152 bytes. The probe creates one physical
allocation of that size, maps it once as a dense range and up to 2,048 times as
sparse aliases, and assigns physical line `i` to point `i` in both chains. A
fixed random cycle visits the same physical 128-byte L2 lines in the same order;
only the virtual address naming each line changes. Dependent
`LDG.E.64.STRONG.GPU` loads bypass L1, warm for eight complete traversals of the
chain, and time 32 complete traversals. Each reported point is the median of
seven kernel launches.

Three independent process runs around the boundary report:

| Aliases | Sparse minus dense cycles/load, run 1 | run 2 | run 3 |
|---:|---:|---:|---:|
| 15 | -0.027 | -0.038 | -0.062 |
| 16 | -0.025 | -0.043 | 0.113 |
| 17 | 10.015 | 10.099 | 10.046 |
| 24 | 9.977 | 10.134 | 10.014 |
| 2,048 | 10.037 | 10.020 | 10.031 |

The single-thread `.cg` path therefore has a 16-entry first-level reach for
distinct 2 MiB VMM mappings. A cyclic 17-mapping chain enters a second stable
translation regime about 10 cycles slower, with no further boundary through
2,048 mappings. The benchmark does not expose a hardware unit identifier, so
the 10-cycle regime is not named as an L2 TLB or page walk and the result is not
generalized to every Ada translation client.

Producer-v4 trace support records an allocation mapping kind and an explicitly
sourced page class in the v2 allocation row. Existing v2 zeroes mean
unknown/unknown. Ordinary device allocations, managed allocations, and module
globals returned by `cuModuleGetGlobal_v2` expose ranges but no GPU PTE size, so
their page class remains unknown; no hardware timing or capacity conclusion is
changed by this schema support. The encoding and observability boundary are in
`docs/validation/translation-trace-metadata.md`.

At 17 points, NCU captures exactly 680 L1TEX load requests/sectors/set accesses
and 680 LTS read requests/sectors for both dense and sparse runs, with zero DRAM
read sectors. Their GPU durations are 81,280 and 83,968 ns. The retained SASS
contains only dependent device-scope `LDG` operations between the two `CS2R`
timestamps. Thus the 10-cycle difference is not an L1/L2/DRAM traffic change.

This result describes explicitly created 2 MiB VMM mappings. Existing
producer-v3 workload traces predate the mapping/page fields, and the new
producer records unknown rather than assigning this VMM result to ordinary
`cudaMalloc` allocations. Translation timing remains ideal. Source, binary,
SASS, seven raw timing runs and the two NCU
captures are retained under
`$HOME/nvarchsim-cache-results-20260820/tlb-feasibility-20260821-root/`
on `ada-01`; no workload error was consulted.

## Memory hierarchy

| Quantity | RTX 4090 result | Model value | Evidence |
|---|---:|---:|---|
| cache tag/request bytes | 128 B | 128 B | NCU L1 set-access and LTS request counters |
| sector bytes | 32 B | 32 B | NCU L2/DRAM sector counters |
| warmed L2 dependent load | 295.63 cycles | 296 cycles | 4 MiB `.cg` pointer chase |
| cold DRAM dependent load | 623.47 cycles | 623 cycles | 128 MiB chase after 256 MiB L2 eviction |
| streaming DRAM bandwidth | 978.8 GB/s | 12 x 32 B/SM-cycle | 512 MiB streaming probe |
| L2 capacity | 75,497,472 B | 75,497,472 B | CUDA device property |
| L2 slice geometry | 36 x 2 MiB, 512 sets -> 32 ways (derived) | same | NCU instances + capacity + paper sets; associativity remains assumed |

An L2 throughput probe warms a 48 MiB working set, then streams 8.016 GiB with
`ld.global.cg` while 384 CTAs provide enough concurrency to reach the LTS roof.
NCU records zero L1 hits, 268.97 million L2 read sectors, and only 2.0-2.3 KiB
of DRAM reads. Three independent runs report 1,821.742, 1,821.178, and
1,821.297 bytes per SM cycle (0.031% spread).

NCU's raw and derived metrics expose the underlying roof rather than only the
achieved traffic:

| Quantity | RTX 4090 result | Model value |
|---|---:|---:|
| LTS instances (`sum / avg`) | 36 | 36 |
| peak sectors per instance per LTS cycle | 2 | 2 |
| LTS / SM clock ratio, three-run mean | 0.852182 | 0.852 |
| aggregate peak bytes per SM cycle | 1,963.43 | 1,963.01 |

The three clock-ratio runs span 0.073%. A 64 MiB working set begins to spill
(105.9 MiB DRAM reads), while 32-48 MiB and 256-768 CTAs form the stable
4.8-5.0 TB/s event-time plateau. The model therefore separates 36 LTS slices
from 12 DRAM controllers and applies the measured LTS clock only to demand
request/data occupancy. No workload error or fitted latency enters these
values.

The peak above is a sector ceiling, not a complete request-port model. A
second probe visits the same contiguous 24 MiB set of 128-byte lines in two
forms. `l2_service_one_sector` sends each lane to a different line, producing
one sector per LTS request; `l2_service_four_sectors` sends each warp to one
line, producing four sectors per request. Both issue exactly 100,663,296
requests. The retained sm_89 SASS has one `LDG.E.STRONG.GPU` in each target
loop. Three application-replay NCU runs report:

| Shape | LTS requests | LTS sectors | request/tick (peak 1) | sectors/tick (peak 2) |
|---|---:|---:|---:|---:|
| one sector/request | 100,663,296 | 100,663,296 | 0.99 (99.0-99.4%) | 0.99 (49.5-49.7%) |
| four sectors/request | 100,663,296 | 402,653,184 | 0.45 (45.0-45.3%) | 1.80-1.81 (90.0-90.7%) |

NCU defines these `avg.peak_sustained` metrics per LTS instance; the one
request/tick limit is therefore not an aggregate roof divided by the measured
36 instances. At most one initial pass over the 196,608 lines missed L2
(0.195% of requests), while the rest hit. The model consequently arbitrates
one request/tick separately from its existing two-sector/tick payload service.
Tag-bank count, data-bank count, and their two-cycle latencies remain assumed:
these aggregate ceilings do not identify those internal structures. Source,
binary, raw CSV, NCU/tool versions and SASS are retained under
`$HOME/nvarchsim-cache-results-20260820/l2-request-service-20260821-agent-l2/`
on `ada-01`; the three final files per shape are named
`resident24-{one,four}-{1,2,3}.csv`. No workload result or application error
was consulted.

### L2 hit latency decomposition

`microbench/l2_hit_latency_probe.cu` tests whether the complete warmed-L2
interval can be split into the model's tag and data channel latencies. CUDA
12.6's [PTX ISA 8.5 cache-operator definition](https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/index.html#cache-operators)
states that `.cg` bypasses L1 and caches at L2 and below. The probe follows a
fixed-seed random 4 MiB ring using one active thread and a 64-bit `.cg` load.
Its retained sm_89 SASS is a chain of `LDG.E.64.STRONG.GPU` instructions in
which each result is the next address; no independent load can hide a
predecessor.

Three independent processes, each with 15 repetitions, report median intervals
of 289.966076, 289.967163 and 289.964840 cycles/load. These are complete
dependent-load intervals, like the earlier 295.63-cycle result in the table,
not direct observations of an LTS-internal boundary. The source, SASS, and raw
runs behind the older value are not retained in the repository, so the 1.9%
difference is unexplained. It is not assigned to either cache stage and does
not replace the existing combined configuration value.

An NCU application replay of the timed 524,288-load kernel reports 524,288
TEX-sourced LTS read lookup hits, zero read lookup misses, and 98.14% long
scoreboard wait. Four DRAM read sectors appear in the whole kernel capture, but
none of the timed reads missed L2. The AD102 metric catalog exposes lookup
hit/miss counts and data-bank sector counts, but no tag-stage or data-stage
latency counter. Consequently the hardware observations cannot distinguish
`memory.l2.tag_latency_cycles` from `memory.l2.data_latency_cycles`; both remain
2-cycle assumptions. No workload error or MAPE was consulted.

Source, binary, ptxas report, SASS, three direct timing runs, the NCU capture,
and the queried AD102 metric catalog are retained on `ada-01` under:

```
$HOME/nvarchsim-cache-results-20260822/l2-hit-latency-20260822-agent/
```

### Cache line and request granularity

`microbench/cache_line_probe.cu` issues one warp-wide four-byte load. Its
aligned entries cover bytes `[0,127]` of a device allocation; the crossed
entries cover `[4,131]`. Every measured allocation reported `address % 256 =
0`. The retained sm_89 SASS has exactly one target LDG and one result STG in
each entry. The two `.ca` entries use `LDG.E.STRONG.SM`, the two `.cg` entries
use `LDG.E.STRONG.GPU`, and aligned/crossed pairs differ at the load only by
the `+0x4` offset.

Nsight Compute 2024.3.2.0 ran with `--cache-control all` and
`--clock-control none`. It describes `l1tex__t_set_accesses...` as cache-set
accesses and distinguishes LTS requests from LTS sectors. The four entries
reported:

| Entry | L1 requests | L1 sectors | L1 set accesses | LTS requests | LTS sectors |
|---|---:|---:|---:|---:|---:|
| `.ca` aligned | 1 | 4 | 1 | 1 | 4 |
| `.ca` crossed | 1 | 5 | 2 | 2 | 5 |
| `.cg` aligned | 1 | 4 | 1 | 1 | 4 |
| `.cg` crossed | 1 | 5 | 2 | 2 | 5 |

With the observed 256-byte alignment, a 32-byte tag would give 4/5 set
accesses, a 64-byte tag 2/3, a 128-byte tag 1/2, and a 256-byte tag 1/1. The
measured 1/2 set accesses and LTS requests therefore identify a 128-byte
tag/request granularity, while 4/5 sectors independently retain the 32-byte
transfer granularity. This changes only the provenance of the existing 128-byte
model value; no latency, bandwidth, capacity, or workload error was consulted.
The generic DRAM counter reported 88-96 sectors without following the access
footprint and is treated as profiler activity rather than evidence.

Source, binary, raw NCU CSV, tool versions and retained SASS are under
`$HOME/nvarchsim-cache-results-20260820/cache-line-tag-20260821-agent-cacheline/`
on `ada-01`.

### Store policy

`microbench/store_policy_probe.cu` adapts the modern-GPU paper artifact's write
policy experiment into three independently visible SASS groups: a store to a
load-warmed control sector, two stores to one cold sector, and a store followed
by a load from another cold sector. The L1 entry uses `LDG.E.STRONG.SM`; the L2
entry uses `LDG.E.STRONG.GPU` and places `MEMBAR.SC.GPU` between the last cold
store and load. Both sm_89 entries contain exactly two LDG and five ordinary
`STG.E.STRONG.SM` instructions.

Nsight Compute 2024.3.2.0 used `--replay-mode application`,
`--cache-control all`, and `--clock-control none` on the RTX 4090. All three
runs of each entry returned the same policy counters:

| Entry | L1 load hit/miss | L1 store hit/miss | L1 to L2 writes | LTS read hit/miss | LTS writes | DRAM writes |
|---|---:|---:|---:|---:|---:|---:|
| L1 (`.ca`) | 1 / 1 | 3 / 2 | 4 | 0 / 1 | 4 | 0 |
| L2 (`.cg`, fenced) | 0 / 2 | 1 / 4 | 4 | 0 / 2 | 4 | 0 |

The second cold-sector store accounts for one L1 store hit, so a store miss
allocates in L1. The L1 cold-store/load pair hits, while four write sectors
continue to L2, establishing write allocation plus write-through rather than a
private dirty L1: the five stores cover three unique sectors, so write-back
would send three sectors, while write-through with one same-sector merge
sends the measured four. On the L2 path, the `.cg` load does not populate L1;
the final A-sector store after `MEMBAR.SC.GPU` accounts for the change from the
unfenced 2/3 to the retained 1/4 L1 store hit/miss count. The following
`LDG.E.STRONG.GPU` bypasses L1 and still misses L2, so the earlier store
allocated a dirty sub-sector mask, not readable data fetched from DRAM. Four
LTS writes with zero DRAM writes establish L2 write-back. The
generic DRAM-read counter contained 92-96 sectors of profiler activity even in
a one-pass collection and is not used in this conclusion.

The raw CSV, stdout/stderr, tool versions and retained SASS are under
`$HOME/nvarchsim-cache-results-20260820/store-policy-20260821/final-fenced/`
on `ada-01`. The policy changes the cache state machine and provenance;
store allocations use the existing data-bank service, and no latency or
bandwidth parameter was added, changed, or selected from workload error.

### L1 miss-status capacity feasibility

The modern-GPU artifact's `l1_mshr` program was rebuilt for sm_89 before use.
Its final SASS is a dependent `LDG.E` pointer chase with a `CS2R` after every
load, not a batch of independent misses. It also traverses a cold 4 GiB array.
Across its 32 warps, the first interval ranges from 1,642 to 3,119 cycles and
later intervals remain around 1.5k cycles, grouped by scheduler position. That
mixes DRAM latency, warp scheduling, and miss-status capacity, so it is not used
to set a parameter.

A smaller feasibility probe then warmed distinct lines through
`LDG.E.STRONG.GPU`, synchronized one 1,024-thread CTA, and timed one
`LDG.E.STRONG.SM` instruction per active warp. Active lanes select distinct
128-byte lines. A second timed pass to the same addresses supplies an L1-hit
control with identical warp and barrier overhead. Nsight Compute 2024.3.2.0 used
`--replay-mode application --cache-control all --clock-control none` and
validated every one of 12 launches at the 128-request point: 256 L1 lookup
misses in total, split at LTS into 128 warm-up misses and 128 timed hits.

With 32 active warps fixed, the batch medians are:

| Timed sectors | L1-miss batch cycles | L1-hit control cycles |
|---:|---:|---:|
| 32 | 529 | 284 |
| 64 | 557 | 285 |
| 96 | 618 | 311 |
| 128 | 667 | 346 |
| 160 | 720 | 330 |
| 192 | 783 | 354 |
| 256 | 890 | 402 |
| 320 | 987 | 468 |
| 384 | 1,091 | 520 |
| 448 | 1,206 | 573 |
| 512 | 1,303 | 625 |

There is no discrete wave at the configured 64 entries or another identifiable
knee. Both curves include the finite L1 issue/data path, while early misses can
return as later warps are still injecting sectors. More importantly, available
counters do not establish that several sector requests from one warp
instruction consume the same unit as this model's per-line pending map. The
experiment therefore does not justify an exact MSHR count: 64 remains assumed,
and no workload result is consulted. Source, binaries, SASS, NCU CSV and sweeps
are retained under
`$HOME/nvarchsim-cache-results-20260820/l1-mshr-feasibility-20260821/`
on `ada-01`.

A follow-up removes the remaining coalescing ambiguity.
`microbench/l1_mshr_instruction_probe.cu` uses one active lane in each of 32
warps and emits K separate one-line load instructions per warp. The retained
sm_89 SASS contains exactly K `LDG.E.STRONG.GPU` warm loads and 2K
`LDG.E.STRONG.SM` miss/hit loads for each K=1..12 entry, using 14..20 registers
with zero stack or local memory. Three independent process sweeps report:

| One-line miss instructions | Miss-batch median cycles, three runs | L1-hit median cycles, three runs |
|---:|---:|---:|
| 32 | 508 / 509 / 508 | 276 / 285 / 286 |
| 64 | 625 / 627 / 626 | 337 / 335 / 336 |
| 96 | 738 / 738 / 741 | 399 / 410 / 399 |
| 128 | 751 / 754 / 751 | 488 / 490 / 490 |
| 192 | 900 / 871 / 884 | 593 / 590 / 593 |
| 256 | 1002 / 1004 / 1005 | 702 / 703 / 703 |
| 384 | 1288 / 1284 / 1284 | 987 / 987 / 989 |

NCU checks the two points around the configured count. At 64 miss instructions
it reports 192 one-sector L1 requests: 64 hits, 128 misses, 128 LTS reads and
zero DRAM reads. At 96 it reports 288 requests: 96 hits, 192 misses, 192 LTS
reads and zero DRAM reads. Thus every source load is a distinct one-line
instruction and all misses hit in the warmed L2, but neither the miss curve nor
the paired hit control has a discrete capacity wave at 64 or another count.
Injection, L1 service and returning misses remain overlapped even in this
instruction-shaped form, so the experiment still cannot identify a hardware
entry count. `memory.l1.mshr_entries = 64` remains assumed; simulator MSHR wait
counters and workload error are not used to choose it. Source, binary, SASS,
three sweeps and NCU CSVs are retained under
`$HOME/nvarchsim-cache-results-20260820/l1-mshr-instruction-20260821-root/`
on `ada-01`.

### Pending warp-access table probe: hardware negative result

`microbench/prt_capacity_probe.cu` and
`scripts/prt-capacity-campaign.py` prepare the source-gated direct PRT
experiment. The first CUDA 12.6 build-only attempt at `e56d40e`
stopped before launch. Its two kernels each contained nine static LDGs, not the
old gate's expected five, because the serial warm loop compiled to five paths;
the clock interval itself correctly contained four measured LDGs. More
importantly, optimized ptxas folded twelve source `+1` operations into one
`IADD3 ... 0xc` after all four loads. The retained report and listing are under:

```
$HOME/nvarchsim-cache-results-20260822/prt-capacity-20260822-root/
```

No capacity result is inferred from that build. Two follow-up address WAR
constructions also failed compile-only inspection because ptxas renamed the
address registers and moved their additions across a load.

The revised source uses one 640-thread, 20-warp CTA and a smaller straight-line
inline-PTX measured region. Its first three waves would submit 60 accesses and
its fourth zero through eight. CUDA 12.6 O3 still removes all three gap chains
and places the four LDGs adjacently. Target-only O0 retains four scoped LDGs,
three consecutive four-IADD chains, two measured barriers, no local memory, and
a `41 x 5 = 205` static issue-slot count, but every gap IADD carries encoded
`stall_count=15`. That schedule is not the intended four-cycle spacing and five
warps per SMSP cannot hide it. The gate now reads the control word and rejects
O0 as well as O3.

The source result is an explicit build-ineligible instrument. A separate
exploratory run extracted the historical sm_89 image, patched only the 24
selected gap IADD3 stall fields after encoding checks, and loaded that cubin
through the Driver API launcher on ada-01. At both 64 and 65 accesses, NCU
reported zero `smsp__warps_issue_stalled_lg_throttle` for the `.ca` and `.cg`
controls; direct cycles decreased rather than showing a repeatable transition.
This is an ineligible negative result, not a capacity measurement. The source
gate is unchanged and `memory.prt.entries = 64` remains assumed.

The automated report qualifies the 64-entry candidate only if all 15 samples
remain unthrottled through 64 and all 15 report
`smsp__warps_issue_stalled_lg_throttle > 0` at 65, with retained sm_89 SASS and
both traffic controls intact. It explicitly rejects a timing-only knee and
does not edit `memory.prt.entries`. The serialized command and complete
eligibility rule are in `docs/validation/prt-capacity-probe.md`; the current
build stops before launch, and `memory.prt.entries = 64` remains assumed.

Application replays are a cross-check, not an input to these parameters. With
instruction and memory-traffic counts held fixed:

| Workload | Hardware cycles | Before LTS model | 36-slice LTS model | Result |
|---|---:|---:|---:|---|
| Parboil SGEMM | 290,074 | 827,949 | 272,382 | signed error -6.10% |
| Parboil SpMV (50 launches) | 1,366,930 | 5,415,243 | 1,382,182 | MAPE 1.22% |
| Parboil Stencil (100 launches) | 3,150,538 | 3,171,540 | 2,929,995 | MAPE 7.00% |

SGEMM and Stencil retain identical L1/L2/DRAM counters before and after the
change. SpMV retains 586,784 DRAM bytes and changes its L1/L2 sector counts by
less than 0.4% under the finer slice geometry. The Stencil regression from
0.80% to 7.00% is kept: it is evidence against selecting the measured roof from
aggregate MAPE, not a reason to reduce the independently observed LTS width.
The before/after delta is not attributable to the roof alone: changing from 12
aggregate partitions to 36 slices also triples device-wide capacity of the
per-slice assumed MSHR, fill-queue, writeback-queue, and tag-bank structures.

HtoD and DtoH events are applied to L2 sector state before the next launch.
This was required by BFS PMU data: kernel-only DRAM traffic was 2,048 B while a
model that ignored the preceding copies generated 159,776 B.

## Shared memory

The tracer now records CTA-relative lane offsets. All 16,384 loads in each
shared-bank probe landed in the expected exact conflict bucket.

| Conflict degree | Hardware cycles | Simulated cycles | Error |
|---:|---:|---:|---:|
| 1 | 70,948 | 71,661 | 1.00% |
| 8 | 267,812 | 268,781 | 0.36% |
| 16 | 529,956 | 530,925 | 0.18% |
| 32 | 1,054,244 | 1,055,213 | 0.09% |

The mechanism is one 128-byte bank phase through a 64-byte/cycle shared port.
Degree N occupies 2N port cycles and adds 2(N-1) cycles beyond the conflict-free
latency row.

## L1/shared carveout

A dependent `.ca` pointer chase swept working-set size, dynamic shared bytes,
and 32/256/512/1024-thread blocks. The probe used 24 registers per thread, as
reported by ptxas.

| Shared carveout | Current model tag span |
|---:|---:|
| 32 KiB | 80 KiB |
| 64 KiB | 48 KiB |
| 100 KiB | 16 KiB |

These are retained model tiers from a sweep spaced in 8 KiB increments, not
exact physical capacity boundaries. The VMM alias experiment below corroborates
the first tier's measured conflict-free tag floor without supplying the upper
bound needed to replace an exact cache-geometry parameter.

The selected carveout is the smallest tier that can hold `(static + dynamic +
1 KiB reserved) x maximum resident CTAs before shared-memory limiting`. With
the current 32-set structural representation, the three measured capacities
activate 20, 12, or 4 model ways. The capacities are direct target evidence;
the set count and replacement behavior remain explicit structural assumptions.

### L1 set-map negative result

The `l1-set-probe` build-only target runs one 1024-thread CTA with 16 KiB of
dynamic shared memory. Thread zero follows a fixed-seed random dependent `.ca`
ring for four warm traversals and 64 measured traversals. The retained sm_89
SASS uses 20 registers and carries every next address from the preceding
`LDG.E.STRONG.SM`; the allocation base is 4 KiB aligned. No workload error was
consulted.

A 512-byte stride increments the 128-byte line number by four, so every address
has the same `line_number % 4` even across physical pages. If the artifact's
four-set, 256-way geometry used the model's simple modulo selector and LRU,
257 lines would thrash one set. Hardware instead reports:

| Stride | Lines | Unique bytes | Cycles/load | L1 lookup misses / requests |
|---:|---:|---:|---:|---:|
| 512 B | 256 | 32,768 | 39.887 | 256 / 17,408 |
| 512 B | 257 | 32,896 | 39.887 | 257 / 17,476 |
| 512 B | 320 | 40,960 | 39.884 | 320 / 21,760 |
| 128 B | 712 | 91,136 | 39.879 | 712 / 48,416 |
| 128 B | 713 | 91,264 | 41.002-41.220 | 925-966 / 48,484 |
| 4 KiB | 712 | 91,136 | 39.879 | 712 / 48,416 |
| 4 KiB | 713 | 91,264 | 41.169-41.286 | 979-984 / 48,484 |

At 256, 257, 320, and 712 lines, the miss count equals the number of unique
lines: only the first warm traversal misses, and the measured traversals hit.
The 128-byte and 4 KiB rings both begin to evict at 713 lines, then degrade
gradually rather than crossing the all-or-nothing boundary of an LRU congruent
ring. The equal boundary across spans from 89 KiB to 2.8 MiB also excludes a
page-span or address-arithmetic explanation for the timing change.

This directly rejects the model's linear four-set selector as the hardware set
map, but by itself it does not identify the real hash, associativity,
replacement policy, or whether 712 is a capacity boundary rather than a
property of these address sequences. Raw timing, NCU CSVs, SASS, tool versions,
and resource usage are retained under
`$HOME/nvarchsim-cache-results-20260820/l1-set-assoc-20260821-agent-l1assoc/`
on `ada-01`.

### L1 virtual-alias retention floor

`l1-alias-probe` removes the address-span and distinct-data explanations. It
creates one 2 MiB VMM backing allocation, maps it once as a dense range and
again at 2 MiB intervals, warms translations through `.cg`, and uses `.ca` for
the L1 observations. The pair mode carries a dependent ring through both
paths; the reuse mode repeatedly visits the aliases of physical line zero.
The retained sm_89 SASS has no stack or local memory and keeps separate
device-scope `LDG` paths for the translation warm-up and L1 passes. In pair
mode, the two `CS2R` timestamps bracket exactly 256 dependent `.SM` loads.

The pair mode first warms 256 physical lines through their dense names. Reading
the same physical lines through their sparse virtual names then changes all 256
measured accesses from hits to misses:

| Measured name | Cycles/load, seven processes | L1 hits | L1 misses | LTS reads | DRAM reads |
|---|---:|---:|---:|---:|---:|
| dense | 46.992 in every run | 1,024 | 1,280 | 1,280 | 0 |
| 2 MiB alias | 311.855-312.387 | 768 | 1,536 | 1,536 | 0 |

Both modes issue 2,304 loads. Within the captured memory counters, exactly 256
L1 hits become 256 L1 misses and LTS reads. The lookup is therefore sensitive
to the virtual alias; a physical-line-only tag identity is not a valid L1
mapping candidate, while index derivation remains unresolved. The timing column
is not a pure L1 delta: the earlier VMM probe measured an additional
approximately 10 cycles/load once more than 16 distinct 2 MiB mappings are
active. The counter transition, not that timing delta, supports the lookup
conclusion.

The reuse mode maps every virtual name to physical line zero. At two aliases,
NCU records 144 requests, 10 misses, and 134 hits: eight `.cg` translation
warm-up misses, two first `.ca` references, then every revisit hits. Distinct
aliases therefore coexist as distinct L1 entries rather than invalidating each
other. NCU launch statistics report `CachePreferNone`, a 32,768-byte shared
memory configuration, and 1,024 bytes of driver shared memory per block, so the
result belongs to the configured small-carveout tier. A sweep of those entries
stays all-hit through 712 aliases and changes at 713. Two independent NCU
captures at each side report identical values:

| Aliases | Requests | L1 hits | L1 misses | Misses beyond `.cg` plus first `.ca` | DRAM reads |
|---:|---:|---:|---:|---:|---:|
| 712 | 51,264 | 47,704 | 3,560 | 0 | 0 |
| 713 | 51,336 | 47,501 | 3,835 | 270 | 0 |

The alias transition agrees with the 712/713 boundary of the independent
128-byte and 4 KiB unique-line rings. It removes address span and distinct data
footprint as explanations, but it does not remove set conflict: 712 all-hit
entries establish a lower bound, while the sparse repeat misses at 713 do not
supply a capacity upper bound. The loads touch one 32-byte sector per tag, so
this is a tag-retention floor rather than a measured full-line data capacity.

`memory.l1.capacity_by_shared_carveout.0.bytes` directly sets the model's ways and
replacement behavior. It therefore remains 81,920 instead of mapping the
712-tag lower bound to an exact number of ways. The gradual miss onset still
does not distinguish a hash, set count, associativity, or replacement policy.
The structure baseline now carries the 32-set/32-way hypothesis from the
frontend specification; its modulo/LRU selector is still a provisional model
rule and is not presented as hardware behavior. No application error was
consulted. Source,
binary, SASS, timing sweeps, and NCU CSVs are retained under
`$HOME/nvarchsim-cache-results-20260822/l1-alias-identity-20260822/`
on `ada-01`.

### Direct L1 prime/probe matrix

`l1-mapping-probe` turns the earlier whole-ring negative result into a direct
target observation. Each repetition loads a target through `.ca`, walks one
ordered candidate group through dependent `.ca` loads, and times exactly one
final target load. The probe image is deliberately zero, so every dependent
load returns zero or the host-side sink check fails. The preceding walk result
and final load each feed an `ISETP.NE` against `RZ`. CUDA 12.6 lowers the
source-level nonzero-only `NANOSLEEP` to an inverted conditional branch directly
targeting the corresponding clock, with `NANOSLEEP` on the nonzero fallthrough
path. The normal zero path must resolve the load-dependent predicate and take
the branch, but never executes the filler. The interval therefore excludes the
preceding load and cannot close before the target completes. The normal path
also avoids the roughly 2.5-thousand-cycle `NANOSLEEP` cost. Candidate addresses
are fetched through `.cg`, so
the address table does not consume data-L1 entries. Sixteen KiB of dynamic
shared memory keeps the launch in the same small-carveout regime as the retained
712/713 observations and holds timing samples until the measured rounds finish.

The fixed 46-case plan declares two training base-line offsets and two held-out
offsets before measurement. At each base it compares 256-entry dense groups at
strides 1, 2, 4, 8, 16, 32 and 64 lines, 256 VMM aliases of one physical line,
and a 1,024-alias evicting reference. The former `line_number % 4`, 256-way LRU
rule made a discrete prediction for every sequence. Two additional training
and held-out groups reverse the 1,024 aliases or refresh the target after entry
768 versus 769, leaving 256 versus 255 candidates after the refresh. Those
adjacent sequences begin testing replacement order without converting the
known 712-entry retention floor into an associativity claim.

The collection script refuses to report results unless the retained sm_89 SASS
contains exactly two `CS2R` timestamps with exactly one `.SM` load between them,
proves each relevant load destination feeds an `ISETP.EQ/NE` against `RZ`, and
then requires the predicate polarity to make a zero result either skip a
predicated `NANOSLEEP` or take a conditional branch whose decoded target equals
that clock's instruction address. Merely branching to the clock is insufficient
when zero falls through the filler. It also retains the other
prime/refresh `.SM` sites and
the `.GPU` address-table load, and has no local-memory spill. It runs direct
timing and NCU as separate lanes;
the report retains L1 hit/miss, LTS-read and DRAM-read counters beside every
timing classification. Training and held-out labels remain visible in both CSV
and Markdown output.

An initial campaign from `856d8e6` demonstrated why the polarity is part of the
gate: NCU separated hot and evicting groups, but every direct timing median was
about 2,580 cycles because zero followed the `NANOSLEEP` path. Those timings are
ineligible. A compile-only rebuild with nvcc 12.6.85 retains `ISETP.NE` followed
by `@!P BRA` to each clock; no GPU execution was used to qualify that SASS.

The qualified campaign ran the clean `e56d40e` revision on the RTX 4090. Its
retained SASS passes both zero-path branch-to-clock gates, contains four `.SM`
load sites and one `.GPU` address-table load, and has no local-memory spill.
All 46 planned cases produced direct samples and NCU rows, and none of the NCU
CSV/stdout/stderr files contains a fatal profiler line. The four per-base
references separate cleanly:

| Split | Base line | Hot median | 1,024-alias eviction median | Selector match / mismatch |
|---|---:|---:|---:|---:|
| training | 0 | 64 | 326 | 5 / 3 |
| training | 37 | 64 | 320 | 6 / 2 |
| held-out | 509 | 64 | 325 | 5 / 3 |
| held-out | 997 | 64 | 322 | 5 / 3 |

The direct target classification uses the midpoint of those references for
each base. NCU's aggregate hit/miss counts include the entire prime stream and
therefore do not classify the final timed target. Across the 32 selector rows,
the former four-set modulo selector plus 256-way LRU prediction matches 11 and
misses 5 training rows, then matches 10 and misses 6 held-out rows. The complete
set of selector contradictions from `summary.csv` is:

| Split/base | Predicted hit but observed evicted-like | Predicted evicted but observed hit-like |
|---|---|---|
| training / 0 | dense strides 1, 2 | 256 aliases |
| training / 37 | dense stride 1 | 256 aliases |
| held-out / 509 | - | dense strides 4, 16; 256 aliases |
| held-out / 997 | - | dense strides 4, 8, 16 |

The contradictions occur on both predeclared splits, so they directly reject
`line_number % 4` plus 256-way LRU as a joint RTX 4090 rule. They also show why
one observed stride is not a substitute selector. The rejection does not depend
on the alias rows: dense groups alone contribute three training and five
held-out mismatches. The primary direct lane classifies the 256-alias row as
hit-like at bases 0, 37 and 509 and evicted-like at base 997, but base 997 flips
to hit-like in the retained NCU-lane program re-execution. The alias rows are
therefore not used to infer a stable cross-base rule.

The six replacement-order rows give a second, narrower negative result:

| Split/base | 1,024 aliases reversed | Refresh after 768 | Refresh after 769 |
|---|---:|---:|---:|
| training / 0 | 326, evicted-like | 64, hit-like | 64, hit-like |
| held-out / 509 | 325, evicted-like | 64, hit-like | 64, hit-like |
| Current model prediction | evicted | evicted | hit |

Refresh after 768 leaves 256 later alias touches, while refresh after 769 leaves
255. Both hardware rows remain hit-like on training and held-out bases, so the
768 result rejects the exact current LRU prediction twice. It does not identify
replacement in isolation: the selector and congruent set are still unknown, so
effective associativity, candidate membership and replacement policy remain
confounded. The reversed 1,024-alias eviction is consistent with the current
prediction but does not resolve those alternatives.

The 8 calibration/reference rows all match their declared side. Including them,
the complete 46-row CSV has 33 matches and 13 mismatches; considering only the
32 selector and 6 replacement rows gives 25 matches and 13 mismatches. No rule
was fitted to these outcomes or to application error. The campaign therefore
does not justify a replacement selector, set count, associativity or policy,
and the simulator source and configuration remain unchanged. Raw direct output,
NCU records, SASS, metadata, plan, and generated summaries are retained under
`$HOME/nvarchsim-cache-results-20260822/l1-mapping-prime-probe/`
on `ada-01`.

The serialized `ada-01` collection command is:

```sh
cmake -S . -B build-l1-mapping -DCMAKE_BUILD_TYPE=Release
cmake --build build-l1-mapping --target l1-mapping-probe -j 16
python3 scripts/l1-mapping-experiment.py run \
  --binary build-l1-mapping/microbench/l1-mapping-probe \
  --sass build-l1-mapping/microbench/l1-mapping-probe.sass \
  --ncu /usr/local/cuda/bin/ncu \
  --device 0 \
  --output $HOME/nvarchsim-cache-results-20260822/l1-mapping-prime-probe
```

A future selector is eligible to replace the simulator assumption only if one
rule derived from training observations predicts held-out dense and alias
groups. A replacement claim additionally needs a demonstrated congruent set.
Application replay error is not an input.

## Kernel activation

An empty-kernel timeline probe stamped `%globaltimer` at the first and last user
instruction of every CTA while Nsys measured the whole GPU kernel window.

| Grid | Whole window | User window | Outside user window |
|---|---:|---:|---:|
| 1 x 32 | 1,183 ns | 64 ns | 1,119 ns |
| 8 x 512 | 1,184 ns | 128 ns | 1,056 ns |
| 128 x 512 | 1,216 ns | 128 ns | 1,088 ns |

The same unmodified-clock PMU run measured 3,755 cycles over 1,536 ns. The
central 1,088 ns outside window therefore gives the configured 2,660-cycle GPU
task activation stage. An 8 x 512 empty trace replays in 3,260 cycles against
3,402 PMU cycles.

## Known open structure

The specification reference for placement is
[CUDA 12.6 PTX ISA 8.5](https://docs.nvidia.com/cuda/archive/12.6.0/parallel-thread-execution/),
sections 3.1 and 10.6-10.17. It guarantees logical CTA coordinates but no
CTA-to-SM ordering. `%smid` is explicitly volatile, intended for profiling and
diagnostics, and its numbering may be non-contiguous. The cluster identifiers
that could add a hardware grouping level require `sm_90`; Ada `sm_89` exposes
none. The mappings below are therefore retained device measurements. They do
not narrow the PTX contract or justify a rule for an unmeasured launch.

Concrete scheduling details are instead tested with CUDA 12.6 `ptxas` plus a
retained-SASS benchmark. A result is eligible only when the sm_89 listing keeps
the logical CTA-coordinate reads, unique-ticket atomic, both SMID samples,
global timers and barriers in the qualified order; the benchmark then sweeps
grid shape and CTA resources independently of cycle error.

The NVIDIA Ada whitepaper states that the RTX 4090 has 64 TPCs and 128 SMs.
Held `%smid` probes from 64 through 1,024 CTAs show the CWD visiting the first
SM of every TPC before the second: `0,2,...,126,1,3,...,127`. The mapping for
528 CTAs was identical across five 1D/2D grid shapes, 14/36/52-register probe
kernels, and a directly instrumented Parboil SGEMM whose ptxas resource usage
remained 54 registers and 512 B static shared. The task engine models this
TPC-spread physical traversal.

The raw probe sources, binaries, and CSVs are retained under
`$HOME/nvarchsim-cache-results-20260820/` on `ada-01`. The grid
sweep covers 64, 128, 129, 192, 256, 257, 384, 512, 528, and 1,024 CTAs. At
528 CTAs, `8x66`, `66x8`, `33x16`, `528x1`, and `1x528` grids produce the same
linear-CTA-to-SM mapping.

Large grids add a second grouping of x-fastest linear CTA ids. The earlier
528-CTA SGEMM measurements were deterministic, with 112 SMs receiving four CTAs
and 16 receiving five, but the broader predeclared matrix below finds
post-first-wave nondeterminism at six points. The public CUDA contract does not
expose the general CTA-id behavior. An exact hardware permutation therefore
remains a known gap rather than a grid-specific fitted rule. Its effect is
visible in inter-CTA L1 locality: SGEMM hardware records 2,690,542 L1 load
sector hits while the pre-change round-robin model records zero, despite exact
agreement on 49,993,152 issued instructions and DRAM bytes within 0.05%.
Changing only the physical traversal leaves SGEMM's cache and DRAM counters
unchanged and moves its simulated cycles from 829,502 to 827,949 (-0.19%).
That negative result rules out the physical traversal as the source of the L1
gap and leaves the unmodeled CTA-id grouping as the remaining placement
candidate; it provides no reason to adjust a cache latency.

### CUDA 12.6 ptxas placement sweep

`microbench/cta_mapping_probe.cu` replaces the earlier single-SMID probes with
the PTX-constrained instrument described above. CUDA 12.6 ptxas uses 18
registers, one barrier, and no spills. The retained sm_89 SASS reads
`SR_CTAID.X/Y/Z`, executes the ticket `ATOMG`, then reads
`SR_VIRTUALSMID` and `SR_GLOBALTIMER` before the held body. It executes the
entry barrier, body, and exit barrier, then reads `SR_VIRTUALSMID` and
`SR_GLOBALTIMER` again. The eligibility check permits only the ticket atomic and
entry SMID to exchange order: both must follow all CTAID reads and precede the
entry timer. Timer/barrier/exit order remains fixed. It does not generalize the
compiler reorder into an arbitrary interchange rule.

The atomic-before-SMID sequence is valid only together with the raw-data gates.
Every launch must report the declared grid, thread count, hold cycles, requested
capacity, and matching returned resident capacity. Every expected x-fastest
one-dimensional CTA coordinate and ticket must appear exactly once; every CTA
must have a valid, equal entry and exit SMID, no migration, and a positive
interval. The ticket-selected first resident set must equal the x-fastest CTA-ID
prefix, and every complete first-ticket wave must finish all entry timestamps
before any exit timestamp while giving each SM floor-or-ceiling shares. Dynamic
shared bytes must agree across repetitions, and all points must report one
physical SM count. The ticket therefore selects a concurrent first wave; the
following SMID sample, not the atomic, supplies its placement. Cross-repetition
first-wave and complete-map determinism are evaluated separately after these
measurement gates pass.

### Predeclared CTA/CWD matrix result

The retained `aaa98f1` campaign completes all 16 declared points with three
repetitions each; all 48 probe processes exit zero. Its SASS check records
`CTAID -> ticket atomic -> entry SMID -> entry timer -> barriers -> exit SMID ->
exit timer`, the qualified CUDA 12.6 order. Every individual raw run has
consecutive unique tickets, equal entry and exit SMIDs, positive held intervals,
a fully overlapping balanced first-ticket wave, the requested occupancy, and a
ticket-selected resident set equal to the x-fastest CTA-ID prefix. Those facts
qualify the collection, not the matrix verdict.

| Axis | Stable complete mapping | Mapping differs across repetitions |
|---|---|---|
| Grid total at capacity 12 | 384, 512, 768, 1024, 1152, 1280, 1536 | 1664, 1920 |
| Capacity at 528 CTAs | 12, 8, 6 | 4, 3, 2, 1 |

The six differences begin only at or after their second resident-wave boundary:
CTA 1536 for grid totals 1664 and 1920; CTA 512, 384, 256/257, and 128/130 for
capacities 4, 3, 2, and 1 respectively. The first wave remains concurrent and
balanced and all 16 first-wave prefixes match across their repetitions. Exact
complete-map inference requires the full linear-CTA-to-SM array to match, so it
is ineligible at the six suffix-varying points.

This first-wave scope was selected only after complete-map nondeterminism was
observed. The original held-out points may screen a future candidate frozen
before inspection, but they cannot authorize a simulator change for the narrower
scope. Any stronger first-wave claim requires a new confirmation matrix declared
before its results are observed, as detailed in the
[CTA/CWD matrix protocol](../validation/cta-cwd-matrix-experiment.md).

The analyzer deliberately emits no exact-permutation candidate records when
complete-map eligibility fails.
Its empty `candidates` and `accepted_rules` arrays mean the five deterministic
rules were not evaluated, not that they were all rejected. Selection remains
ineligible and the exact CWD grouping gap remains open. The campaign's zero
process status must not be read as exact-permutation eligibility.

A separate bounded check does not require the complete arrays to match, but it
requires every per-run measurement gate and the first-wave prefix to match
across repetitions. Across all training and held-out repetitions, the first
resident prefix starts on SM 0 and its x-fastest same-SM runs satisfy
`min(3, capacity, max(1, ceil(grid_total/128)-1))`. It reports zero training and
held-out, measurement, or first-wave determinism failures. Complete-array
determinism is unnecessary for this bounded verdict. This qualifies a
first-wave envelope. This mapping probe observes no causal
completion-to-next-placement pair, so it says nothing about the suffix; the
separate completion campaign below measures that relation for one free slot at
a time. The exact order inside the envelope, arbitration among several ready
credits, and the hardware tie-break remain unspecified.
Source, binary, retained SASS, 48 raw CSVs, stderr, campaign metadata, and the
ineligible analysis are retained under
`$HOME/nvarchsim-cache-results-20260820/cta-cwd-matrix-aaa98f1-20260823/`
on `ada-01`.

The schema-2 split analysis, including stable, nondeterministic, and unclassified
point partitions, is retained under
`4090:$HOME/nvarchsim-evidence-20260826/cta-first-wave-split-analysis-20260826-final-review2/`.

For 528 CTAs of 128 threads, three identical 1D runs and the equivalent
`8x66x1`, `8x11x6`, and `3x4x44` grids produce the same 528-entry SM array.
The directly instrumented Parboil SGEMM and three 14/36/52-register synthetic
SGEMM probes also match that array at every CTA. Grid dimensionality and the
tested register range therefore do not select the mapping for this shape.

Block resources and total grid size do select it:

| Change from the 528-CTA, 128-thread reference | First differing linear CTA | Total differing CTAs |
|---|---:|---:|
| 32, 64, or 256 threads | none | 0 |
| 384 threads | 512 | 16 |
| 512 threads | 384 | 143 |
| 768 threads | 2 | 523 |
| 1024 threads | 1 | 525 |

The divergence begins when the 1,536-thread SM limit permits only 4, 3, 2, or
1 resident CTAs respectively. This is not merely a full-SM retry effect: all
3,072 CTAs of a 32-thread launch enter within 2,048 ns, while the held bodies
last 398-401 microseconds, and NCU reports an occupancy limit of 24 CTAs per SM.
Nevertheless, changing that launch's grid total from 3,072 to 384 changes the
mapping at CTA 2. In that earlier sweep, totals 512, 768, 1,152, 1,536, 1,920,
2,304, and 2,688 each repeated one balanced sequence. The broader matrix above
shows that this historical observation does not generalize to every repetition
or later resident wave; its first waves still give each SM floor-or-ceiling
shares.

NVIDIA's published CWD descriptions call the operation hardware load balancing but do not specify its
tie-breaking or pipeline feedback order.

Encoding one observed 528-CTA array would therefore be a workload/grid fit, not
a measured architecture rule. The simulator now uses the bounded envelope and
an actual-release FIFO for later CTA ids; it does not encode a measured suffix.
The exact hardware tie-break remains explicit. Source, binary, ptxas log, retained SASS, NCU
occupancy data, and all mapping CSVs are retained under
`$HOME/nvarchsim-cache-results-20260820/cta-mapping-ptx85-20260821/`
on `ada-01`.

### Direct completion feedback

A controlled same-launch CUDA 12.6 campaign fills every SM to resident CTA
capacities 1, 2, and 4, then releases selected first-wave CTAs while retaining
all other resident CTAs. Sequential training and held-out points place all 480
later CTAs on the uniquely released SM. That is the measured result: later-wave
placement consumes completion-created SM capacity.

Delayed batches of two and four are a separate control on the same probe. Their
rank delay of 150,000 to 200,000 SM cycles is far longer than CTA teardown and
dispatch, so a batch also keeps at most one slot free at a time. All 200 batches
reorder their instrumented exits against the commands that released them, and
all 200 follower SM sequences follow the exits. Of the 480 follower positions in
those batches, 2 are also consistent with the original command rank; at capacity
2 and 4 two targets of one batch can share an SM, so the command-rank pairing can
coincide without explaining placement. The control therefore removes command
position as the placement source; it does not observe arbitration among several
ready credits, because the design never creates them.

Globaltimer samples are classified apart from placement. Of 480 sequential
positions, 330 are strictly earlier, 150 equal at sampling resolution, 0
reversed; of 480 batched positions, 321, 159, and 0. Equal samples are reported
as inconclusive, not as strict ordering evidence.

The retained SASS has one CTAID.X and one TID.X read, two SMID reads, three
global timers, two delay-clock reads, three ADD atomics, two EXCH atomics, two
CTA barriers, five GPU fences, and no local-memory spill. Each count equals the
static source sites, so the release loop is not unrolled in this listing.
The completion ticket precedes the exit barrier, so it orders the last
instrumented leader event rather than a post-retirement CWD timestamp. Exact
same-cycle tie-breaking and multi-credit arbitration remain open. The full
protocol and result are in
`docs/validation/cta-completion-feedback-experiment.md`; retained artifacts are
under `$HOME/nvarchsim-evidence-20260826/cta-completion-feedback-cu126-v5/`
on `ada-01`, with the superseded schema-1 `...-v4/` artifact retained unchanged.

### Bounded feedback replay result

The current RTX 4090 target selects `cwd_feedback` and records placement phase,
empty-SM capacity, raster bundle, and admission counts globally and per launch.
The complete PGO replay on `ssh 4090` admitted 161,212 CTAs in initial prefixes
and 75,650 through completion feedback. Only Parboil SpMV reached the feedback
suffix: 153,600 initial and 75,650 feedback admissions. SGEMM's 528 CTAs and
Stencil's 6,400 CTAs all fit their per-launch initial prefixes.

Against the same retained hardware rows, mean workload MAPE changed from
5.993% at `e665e77` to 7.347% with the feedback model. Aggregate signed cycle
error changed from -3.672% to -0.739%. These are evaluation outputs, not model
inputs; no placement rule or constant was adjusted after observing them.
SGEMM L1 sector hits changed from 135,168 to 509,092 and SpMV hits from
28,072,914 to 32,828,425, while their DRAM request counts remained unchanged.
The direction is consistent with altered inter-CTA locality, but SGEMM remains
well below the hardware's 2,690,542 L1 hits. The bounded placement model is
therefore implemented and observable, not an accuracy closure claim.

The full-GPU driver validates topology in the trace index's canonical
coordinate order, then dispatches CTA descriptors in CUDA x-fastest linear
order. An intermediate 8.602% report that omitted this reorder is retained but
superseded; its lower SGEMM cycle count acted on the wrong 2D CTA-ID sequence.

The retained replay and same-basis summaries are under
`$HOME/nvarchsim-cache-results-20260826/cwd-feedback-xfast-pgo/` on
`ada-01`. Direct-matrix reanalysis is under
`$HOME/nvarchsim-evidence-20260826/cta-cwd-feedback-analysis-final/` on
`ssh 4090`.

`docs/validation/workload-summary-rtx4090.md` now records the complete
`373aef7` simulator replay after the later architecture slices, using the
unchanged hardware and traces from the `dc37f80` collection campaign. The
earlier `3e624ef` generated table and `sim-3e624ef/` reports remain under the
retained `$HOME/nvarchsim-cache-results-20260820/` artifact root;
the before/after rows above keep their original hardware lanes and are not
silently recomputed against the newer replay.

The current 36-slice representation preserves measured capacity, instance
count, and service width but still uses a known-inconsistent linear
allocation-XOR placeholder. It does not yet reproduce the paper's IPOLY-style
slice/set mapping; that refinement needs a measurement that identifies a
general selector rather than fitting an application result.

### L2 slice-selection negative result

`microbench/l2_mapping_probe.cu` launches one active thread and issues two
one-line `ld.global.cg` requests. For every accepted launch, NCU reports
`lts__t_requests_srcunit_tex_op_read.sum = 2`. Its per-instance maximum is two
when both requests use one LTS instance and one when they use different
instances. The retained sm_89 SASS uses `LDG.E.STRONG.GPU`; ptxas reports 12
registers, no spills, and no barriers.

The dense baseline paired one 2 MiB-aligned base with each of the next 2,048
128-byte line offsets. Fifty-six offsets used the base's LTS instance, arranged
as 14 groups of four:

```text
0-1, 4-5                 242-243, 246-247       338-339, 342-343
466-467, 470-471         568-569, 572-573       792-793, 796-797
920-921, 924-925         1000-1001, 1004-1005   1088-1089, 1092-1093
1520-1521, 1524-1525     1658-1659, 1662-1663   1674-1675, 1678-1679
1786-1787, 1790-1791     1882-1883, 1886-1887
```

A plain line-number modulo-36 selector would instead put every thirty-sixth
line with the base. Of its 57 predicted offsets in this window, only 0 and 792
appear in the measured set. The configured `(line ^ allocation) % 36` selector
is also rejected. For a fixed allocation identifier, XOR with that constant
cannot make an even logical line and its adjacent line equal modulo 36: the two
XOR results differ by one. The measured groups repeatedly place such adjacent
lines together.

The 14 measured groups are XOR cosets of the local kernel `{0, 1, 4, 5}`. Two
targeted repeats then tested that structure under the address changes supported
by the probe:

| Base selection | Tested offsets | Same-LTS offsets | Observation |
|---|---:|---|---|
| next 2 MiB region of a fresh allocation | 0-128 | 0, 1, 4, 5, 128 | offset 128 is an additional match; allocation placement and region changed together |
| aligned region plus 257 lines of a fresh allocation | 0-5 | 0, 3, 4 | matches the local kernel for all six offsets under `257 ^ (257 + offset)` |

Both repeats ran sequentially on the baseline's physical GPU. Every row retained
the request sum of two and a maximum of one or two, and both profiler stderr
files are empty. At the tested bases, flipping line-index bit 0 or bit 2 did not
change the selected slice, while offset 2, which flips bit 1 from the aligned
base, did. The shifted-base repeat confirms that this is an XOR relation rather
than a translation-invariant set of arithmetic strides. The offset-128 change
in the other repeat shows that the local kernel alone is incomplete, but the
fresh allocation and 2 MiB region changed together, so it does not identify
which higher address input caused the difference.

The maximum counter exposes equality to one base but not the selected LTS
identity, while CUDA virtual addresses do not provide the physical address bits
needed to generalize the result. The counters therefore reject the current hash
without uniquely establishing a low-cost replacement. The simulator retains
`allocation_xor_line` only as a known-inconsistent deterministic placeholder;
its runtime behavior is unchanged.

Source, binary, ptxas log, retained SASS, raw NCU CSV, stdout, and derived
classifications are under
`$HOME/nvarchsim-cache-results-20260820/l2-mapping-20260822-agent/`
on `ada-01`. The accepted captures are `slice-dense2048-*`,
`slice-final-page1-line0-prefix129-*`, and
`slice-final-page0-line257-prefix6-*`; no application result was consulted.

An initial conflict experiment on 2026-08-21 did not justify changing the hash.
The probe formed dependent `.cg` pointer rings from addresses predicted to
share a slice and set under four candidates. Two candidates approximate the
artifact's 24-channel, 2-subpartition organization with linear or IPOLY(512)
set indexing; this reconstruction uses the default mask-1 bit positions and
does not reproduce the config's explicit `dramid@8` mapping or its exact bank
bit selection, and it uses linear partition selection instead of the config's
`gpgpu_memory_partition_indexing=2`. The other two use the model's 36-slice
decomposition with linear or IPOLY(512) set indexing. The artifact
reconstructions used 40 lines: the probe incorrectly used two bits for the
two-way subpartition, doubling the congruence classes and limiting the search
window to about 40 candidates. The 36-slice candidates used the probe's
64-entry maximum. Three 10,000-pass repetitions produced:

| Candidate | Cycles per dependent load |
|---|---:|
| artifact decoder + linear set | 314.154, 314.155, 314.155 |
| artifact decoder + IPOLY set | 311.114, 312.033, 311.686 |
| 36-slice + linear set | 312.264, 312.263, 312.537 |
| 36-slice + IPOLY set | 314.456, 312.463, 311.601 |

Fixed-stride control rings with adjacent elements separated by 36 through
32,768 lines remained between 301.88 and 313.57 cycles/load. The four candidate
rings fall in the same band as those controls, though all include loop/address
arithmetic and sit above the standalone 295.63-cycle L2 latency measurement.
None approached the independently measured 623-cycle DRAM path, even with 40
or 64 lines above the derived 32-way count. That is still weak eviction
pressure if the real associativity exceeds the derived value or replacement is
not LRU. NCU hit/miss counters showed extra traffic for candidate groups, but
profiler/internal traffic was not separable and the counters did not
distinguish linear from IPOLY, so those counters are not used here.

The experiment therefore validates neither candidate set hash nor the 32-way
associativity; both remain explicitly assumed. A later change needs per-slice
visibility or a repeatable eviction boundary, not a direct port of the artifact
formula. The temporary source and raw outputs are retained as
`rtx4090_l2_conflict_probe.cu`, `l2-prof-*`, `l2-conflict-*`, and `l2-stride-*`
under `$HOME/nvarchsim-cache-results-20260820/` on `ada-01`; the
directory is the existing campaign root, not the experiment date.

The generated cross-workload accuracy/performance table is produced by
`scripts/workload-report.py` from hardware campaign JSON plus the selected
simulation reports.
