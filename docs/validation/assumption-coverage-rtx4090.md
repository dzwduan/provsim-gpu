# RTX 4090 assumption coverage

Status: audit of the current full-GPU configuration; no model value or runtime
behavior is changed by this document.

The composed configuration has 35 `assumed` and 19 `paper-quoted` hardware
keys. This audit groups keys only when the same experiment would have to
separate them. It also includes four explicitly unmodelled, hard-coded, or
disabled structures that the configuration census cannot count: the data-L1
set selector, large-grid CTA swizzle, translation timing, and RF write-port
contention. The separately keyed taken-direct-BRA issue floor is Ada-measured
and implemented, so it is no longer in that list.

Dynamic counts come from sequentially draining the eight unchanged producer-ID
1, producer-v3 containers under
`$HOME/nvarchsim-cache-results-20260820/campaign-dc37f80-v3-20260821/`
and joining every instruction event to its static `base_opcode`, class, memory
space, access kind, width, and address-register kind. Stall and cache counts
come from the full replay generated with simulator commit `d7dafa1` and
published by the documentation-only target commit `e20c33a`, under
`$HOME/nvarchsim-cache-results-20260822/final-8workloads-d7dafa1-20260822/`.
`e20c33a` changes only the published workload table; it does not name a newer
simulator binary or replay. The measured branch floor at its child `5748828`
landed after that full replay, so the trace census describes the current
workload inputs while pressure counters are explicitly the last complete
pre-redirect replay, not a claim about a new `5748828` workload run. No GPU
experiment or new simulator replay was run for this audit.

`Touched` below means that the workload selected the modeled path. It does not
mean that a configured capacity became limiting, and a zero simulator counter
does not prove that the corresponding hardware structure has zero pressure.
It only makes that parameter low priority for these eight fixed workloads.

## PMU-first gate

The current ada-01 Hotspot PMU comparison is recorded in
[`pmu-counter-alignment-rtx4090-ada-01-20260901.md`](pmu-counter-alignment-rtx4090-ada-01-20260901.md).
Global/shared instruction classes, the physical LSU/ADU/ALU/FMA/FP64/XU/Tensor
pipe buckets, global-L1 sectors, and DRAM bytes are directly closed. NCU CBU
and Uniform attribution, aggregate L2 source scope, and scoreboard attribution
remain separate diagnostic gaps. They do not select a latency or capacity
value. Latency alignment stays gated on resolving those observation boundaries
with an independent experiment.

| ID | Workload | Issued rows | Memory rows | Branch rows | Constant-bearing rows |
|---|---|---:|---:|---:|---:|
| B | rodinia-bfs | 159,986 | 38,584 | 12,189 | 2,048 |
| H | rodinia-hotspot | 1,131,246 | 123,559 | 131,653 | 21,504 |
| L | rodinia-lud | 39,936 | 13,988 | 4,542 | 320 |
| N | rodinia-nw | 42,220 | 14,400 | 7,936 | 92 |
| P | rodinia-pathfinder | 28,196 | 5,528 | 2,300 | 320 |
| G | parboil-sgemm | 49,993,152 | 11,066,880 | 266,112 | 8,448 |
| V | parboil-spmv | 64,016,500 | 20,595,050 | 3,504,950 | 3,543,500 |
| S | parboil-stencil | 65,396,800 | 18,420,800 | 8,487,200 | 947,200 |
| **Total** | | **180,808,036** | **50,278,789** | **12,416,882** | **4,523,432** |

Memory shape is narrower than the opcode total suggests. All eight have
regular-address global accesses. B uses 1- and 4-byte global accesses; every
other global access is 4 bytes. H, L, N, P, G, and S use shared memory; the
shared widths are 4 bytes except for 16-byte loads in L and G, and L alone has
744 uniform-address 4-byte shared loads. V has 3,085,000 regular-address LDC
loads at 4 or 8 bytes. There are no dynamic local, generic, texture, surface,
atomic, reduction, or asynchronous-copy rows. All dynamic stores are regular
addressed and 1 or 4 bytes.

Zero DRAM requests do not contradict L1 activity in these reports. Memcpy HtoD
events install input sectors in L2 before launches; V, for example, installs
946,090 sectors. L2 sector misses also include write-allocate dirty-subsector
state that does not fetch readable data under the measured store policy. These
semantics reconcile V's 1,147,200 L2 sector misses with zero DRAM requests.
They do not turn any zero queue-full counter into a hardware observation.

## Ordered audit

Rows are ordered by direct dynamic exposure and whether a controlled experiment
can distinguish the structure. `Do next` means there is both application
exposure and a plausible direct measurement. `Need observability` means another
aggregate timing sweep would not identify the value. `Defer` is a judgment for
this fixed workload set, not a claim that the structure does not exist.

| Disposition | Parameter or mechanism; current value and source | Dynamic reach in B/H/L/N/P/G/V/S | Existing evidence boundary | Next direct experiment or decision |
|---|---|---|---|---|
| **Resolved queue domains; source release remains open** | Per-subcore LSU/LG capacity `5` and MIO/shared capacity `7` are Ada-measured. Their common address period `4` remains paper-quoted; address-calculation latency `9` remains assumed. | Memory rows are in the basis table. Queue-full warp-cycles are `97,184 / 20,927 / 16,576 / 0 / 1,756 / 59,517,105 / 766,928,749 / 0`; address-calculation stalls are `59,086 / 123,165 / 9,992 / 3,684 / 7,056 / 28,751,953 / 53,933,972 / 24,539,908`. | Retained one-SMSP bursts use NCU's named LSU and MIO instruction-queue events. LG fits K=5 and throttles at K=6; conflict-free LDS fits K=7 and throttles at K=8, each in 15/15 repetitions. Mixed traffic shows downstream backpressure, so the model keeps one common service. | Queue capacity needs no further sweep. For the remaining latency, patch and verify one physical address register is both read by LDG and overwritten, then time that WAR release. Do not infer it from queue stalls or workload error. |
| **Hardware run ineligible; need source observability** | Pending request table: `memory.prt.entries=64` assumed. | 8/8 submit memory. PRT-exhaustion wait cycles are `0 / 0 / 0 / 0 / 0 / 1,119,032 / 39,826,584 / 0`. | The source CUDA 12.6 O3 and O0 builds are rejected by the retained-SASS gate. An explicitly extracted/stall-patched sm_89 cubin was run on ada-01, but `.ca`/`.cg` controls had zero `smsp__warps_issue_stalled_lg_throttle` at both 64 and 65, and timing decreased across the points. This is a negative ineligible run, not a PRT observation. | Do not change the count. A future source/toolchain result must pass [prt-capacity-probe.md](prt-capacity-probe.md) and show the named counter transition with valid traffic controls; never infer the count from a timing knee or workload error. |
| **Need observability** | L1 miss status: `memory.l1.mshr_entries=64` assumed. | L1-MSHR full waits are `855 / 0 / 0 / 0 / 0 / 29,181 / 9,616,809 / 0`. | Both coalesced-sector and one-line-instruction sweeps through 384 misses had no discrete wave; injection, service, and returns overlapped. | Do not repeat the same timing sweep. Resume only when a counter or instrument can observe outstanding L1 misses, then sweep synchronized one-line instructions while checking all misses remain L2 hits. |
| **Measured contradiction; structural hypothesis retained** | Data-L1 mapping and replacement: the former `sets=4`, `associativity=256` artifact is rejected. The baseline now uses `sets=32`, maximum `associativity=32`, with effective ways selected by carveout; the modulo selector and LRU remain assumed. | L1 sector hit/miss pairs are `63,768/25,384; 1,962/26,544; 1,780/2,048; 896/6,224; 112/4,172; 135,168/9,563,136; 28,132,806/75,615,497; 0/16,333,600`. Evictions are nonzero in N/G/V/S: `80 / 2,570,752 / 13,903,826 / 1,846,400`. | The qualified 46-case direct target matrix rejects the former four-set linear selector and exact 256-way LRU. It does not identify the 32-set index hash, associativity independently of the measured carveout capacities, or replacement policy. Aggregate NCU traffic contains the prime stream and is not the target classifier. | Keep the 32-set organization as an explicit structural hypothesis from the frontend specification. Construct candidate congruent groups and require one selector learned without held-out rows to predict every held-out base; only then isolate replacement with order/refresh tests. Application error is not an input. |
| **Do next** | L2 slice mapping: `memory.l2.hash=allocation_xor_line` assumed and known inconsistent. `sets_per_partition=512` is paper-quoted; `associativity=32` is derived but tagged assumed. | All 8 reach L2. L2 hit/miss pairs are `32,730/0; 28,506/0; 3,828/0; 7,120/0; 3,350/290; 9,563,136/135,168; 60,017,703/1,147,200; 16,207,584/126,016`. L2 evictions are zero in all 8, so associativity is not binding here. | Per-instance maxima reject modulo-36 and allocation-XOR placement and expose a small XOR kernel, but not the selected LTS identity or higher physical-address inputs. | Obtain per-instance LTS values for controlled single-request bit flips, if NCU can expose them, and validate a candidate on unseen bases. Without instance identity, leave the declared placeholder rather than fitting these applications. |
| **Codegen attempted; exact pairs unresolved** | Generic uniform pipe: interval `1`, latency `4`, both assumed. Opcode-specific UIADD3, ULDC, and UPOPC values are already Ada-measured. | 98,640 rows still use the generic fallback: `0 / 46,592 / 560 / 128 / 160 / 0 / 0 / 51,200`. Observed forms are S2UR, UIMAD, UISETP, ULEA, ULOP3, UMOV, USEL, and USHF. | Direct chains establish UIADD3=4, ULDC=2, and UPOPC=4 only; the RTX 4090 exposes no named uniform-pipe PMU event. CUDA 12.6 compile-time 64/128/192 kernels remove the prior 40/120-site partial unroll, but every dependency target remains regular and retained throughput targets still change the non-target POPC/UPOPC datapath. No exact pair qualifies and no timing run is eligible. | Keep the generic fallback. Resume an exact base only when a source shape retains the requested dependency and throughput spelling with the unchanged full non-target equality gate; UISETP, UMOV, and USEL currently retain no target spelling at all. |
| **Resolved redirect; generic seat remains** | Branch pipe interval `1` and latency `4` remain assumed. `sm.branch.taken_immediate_issue_floor=10` is Ada-measured and implemented separately. | Branch counts are in the basis table. Of 5,552,918 BRA rows, taken/not-taken counts are B `2,517/2,153`, H `49,262/26,514`, L `1,902/1,456`, N `896/1,088`, P `795/885`, G `259,776/4,224`, V `1,388,000/741,450`, S `1,522,400/1,549,600`. | With the direct target rewritten to the sequential successor, stalls 1..11 give `not_taken=20+stall` and `taken=max(30,20+stall)` in 15/15 samples. NCU still reads 7/10 `branch_resolving` warp-cycles. Replay therefore floors the taking warp's next issue at `issue+10`; this is not additive latency or generic branch-pipe occupancy. | No further redirect experiment is pending. For the two generic assumed keys, first isolate multi-warp branch-seat acceptance for the observed BRA/BSSY/BSYNC/CALL/RET/EXIT forms and establish what state the configured latency holds; never promote the taken-only floor to that seat. |
| **Unique-slot feedback measured; arbitration, tie-break, and first-wave confirmation unresolved** | RTX 4090 uses `cwd_feedback`: measured TPC-lane traversal, `raster_bundle_max=3`, a resource-derived first resident prefix, and a FIFO of actual CTA-release SM ids for later CTAs. Exact quota, head-of-line behavior, FIFO arbitration among several ready credits, and same-cycle order are declared deterministic policy. CTA descriptors are dispatched by x-fastest linear id after canonical topology validation. | G/V/S contain `528 / 229,250 / 6,400` CTAs. Across all eight workloads, 161,212 admissions are in initial prefixes and 75,650 use feedback; only V reaches the feedback suffix. | The qualified 16-point x 3-run matrix still rejects a fixed complete permutation at grid totals 1664/1920 and capacities 4/3/2/1. Independently, all 16 first-wave prefixes are deterministic and the bounded run envelope has zero failures on both predeclared training and held-out points; complete-array determinism is not required for that bounded verdict. The first-wave scope was selected after observing suffix nondeterminism, so the original held-out points can only screen a future frozen candidate; a stronger first-wave claim requires a newly predeclared confirmation matrix. A separate same-launch CUDA 12.6 campaign matches 480/480 uniquely released SMs, and its 200/200 delayed batches leave only 2 of 480 follower positions consistent with command rank, at the coincidence rate expected when two batch targets share an SM. Those batches keep at most one slot free at a time, and the ticket is recorded before the CTA exit barrier, not after retirement, so neither arbitration nor retirement order is observed. QMD headers expose raster dimensions and empty-SM capacity, but no CTA-to-SM tie-break. Same-basis mean MAPE changes from 5.993% to 7.347%; this result did not select or alter the model. | Keep multi-credit arbitration and exact post-retirement and same-cycle tie-breaking open. A stronger claim needs several credits ready at once, an observation after slot return, or a hardware event that exposes CWD consumption order. A stronger first-wave claim needs a newly predeclared confirmation matrix. Do not infer any of it from workloads, and do not repeat the now-resolved unique-slot experiment. |
| **Capacity baseline updated; mapping open** | Instruction buffer `3` is paper-quoted. AD102 structural evidence fixes the L0 capacity (approximately 64 KiB/SMSP); its organization is an assumed `32 sets x 16 ways` since 2026-10-19 and L1I `128 x 8` (approximately 128 KiB/SM); hit `1`, hit `20`, miss `200` remain unchanged latency assumptions. Stream-buffer hit `4` is paper-quoted. | The front end handles all 180,808,036 rows. Final full-GPU reports do not retain aggregate L0/stream/L1 fetch outcomes, so per-level dynamic use cannot be recovered from this artifact. | The AD102 footprint probe has no 32 KiB knee, a first knee at 64 KiB, and a second knee at 128--144 KiB. It supports capacity organization but not the physical index hash, replacement policy, or IBuffer depth. | For IB depth and exact set/replacement behavior, use an occupancy-specific or address-controlled probe. Do not infer latency splits or mapping from workload error. |
| **Need observability** | RF timing: operand read `3`, Allocate lookahead `3`, RFC subentries `3`, all assumed. | All workloads read sources. Aggregate Allocate stalls are nonzero only in G/V: `261,354 / 4,085`; the final `d7dafa1` reports do not retain RF read/RFC hit counters. | Two banks, duplicate-source broadcast, and overlapping per-bank reservation are measured. A physically patched demand sequence did not match any 2/3/4-cycle fixed-window candidate, showing instruction-order or collector behavior the aggregate model does not isolate. | Use a larger matrix of physically patched sequences with equal per-bank totals but independently varied order and reuse bits. A value is eligible only if one discrete mechanism predicts controls and stresses; numerical closeness is not evidence. |
| **Need observability** | L1 internal path: total hit latency `29`, tag/data latency `1/1` assumed; tag/data banks `4/4` paper-quoted. | 8/8 have L1 outcomes above. Upstream shared-port contention stalls are `182,754 / 167,312 / 8,792 / 0 / 11,454 / 32,085,367 / 271,530,536 / 24,056,277`, but they do not identify tag/data banks. | A dependent all-hit `.ca` chain measures 36 cycles issue-to-use; issue, dependency release, delivery, tag, and data stages are inseparable. | First identify address-to-bank mapping with equal-hit traffic, then compare same-bank and different-bank throughput. Keep the 36-cycle endpoint as a consistency check, not a budget to divide among stages. |
| **Need observability** | Variable-latency completion adds `1` write-back cycle, assumed. RF write-port contention is explicitly disabled and has no key. | The completion rule is reached by the 50,278,789 memory rows; fixed-result write-back is also present in all 8. No final-report counter attributes a collision to either rule. | No direct RTX 4090 measurement separates completion arrival, result delivery, and write-port arbitration. | Use paired SASS sequences whose fixed and dependent-load results are moved onto or off the same expected completion cycle while holding issue and cache state fixed. Implement only a repeatable discrete collision rule. |
| **Need observability** | Constant scheduling/L1: abandon window `4`, modeled shared-L1 capacity `256` lines, and shared-L1 miss penalty `200` are assumed. The 256-line value equals a directly measured 16 KiB floor, not an exact capacity. Line=64 B, immediate L0=32 lines, and L0 miss penalty=64 are Ada-measured. | Constant-bearing rows are in the basis table; constant-miss stall cycles are `229,888 / 229,376 / 18,768 / 1,024 / 35,920 / 226,096 / 93,952 / 8,192`. Reports do not separate shared-L1 hits from misses. | The scheduler-window probe could switch warps between its clock and constant lookup. A fixed-footprint LDC sweep is flat after its L0 transition through 64 KiB, cold and ring-warmed immediate controls are both 85 cycles, and generic NCU traffic metrics do not expose LDC. | Retry the abandon window only with final SASS that makes the observed lookup adjacent to the timestamp. Do not change the L1 capacity or penalty until a probe distinguishes shared-L1 residency from the deeper path; current workload stalls cannot do so. |
| **Need page source and timing observability** | Translation timing is ideal and unkeyed. | All 8 have memory addresses. Producer-v4 v2 rows can carry mapping kind and page class, but the unchanged producer-v3 workload traces predate the field and ordinary `cudaMalloc` still exposes no GPU PTE size. | Ada source gives two LTP uTLBs per TPC plus an RGG uTLB per GPC. VMM aliases show a 16-entry first regime for explicit 2 MiB mappings and about 10 extra cycles beyond it. The new trace field records unknown rather than inferring a class from allocation alignment or length. | Capture a known class only from a mapping API that actually exposes it, then repeat controlled VMM and ordinary-allocation walks by observed class. Do not instantiate the withdrawn per-SM TLB. |
| **After L2 mapping** | L2 internals: tag/data banks `2/2`, tag/data latency `2/2`, MSHR `64`, fill queue `32`, writeback queue `32`, all assumed. | 8/8 reach L2. MSHR-, fill-, and writeback-full waits and L2 evictions are all zero in all 8. | A dependent L2-resident `.cg` chain measures the complete roughly 290-296-cycle path; AD102 metrics do not expose tag/data timestamps. Measured request and sector service roofs already constrain throughput. | Mapping must be known before same-bank/different-bank probes are interpretable. Defer queue-depth work for these workloads while all three full counters remain zero. |
| **Defer for these workloads** | L1 fill and writeback queues are `32/32`, assumed. | Both full-wait counters are zero in all 8. | The queues are modeled and reported, but no fixed workload makes either capacity limiting. | No experiment is justified by this workload set. Revisit when a supported workload produces nonzero pressure or a direct cache-fill/writeback probe is the explicit target. |
| **Defer for these workloads** | Generic special-function latency `16` and generic FP64 latency `48` are assumed. | Special rows are 14,336 H and 156 L, all measured MUFU.RCP opcode 106. All 147,941 FP64 rows are H's measured DADD, DFMA, and F32/F64 conversion overrides. Generic fallback exposure is zero. | The exact dynamic forms already have opcode-specific Ada measurements; promoting those values to unobserved MUFU, DMUL, or DSETP forms would overclaim. | None for the eight-workload MVP. Add exact opcode probes only when a trace dynamically exposes an unmeasured form. |
| **Defer for these workloads** | Uniform-address 64/128-bit global stores and shared stores are paper-quoted latency rows. | Dynamic exposure is zero. Every store is regular addressed and 1 or 4 bytes. | The trace census directly excludes these four rows from the fixed workload set. | None until a supported trace contains one of the exact shapes. |
| **Accepted published input** | DRAM controller count `12` is paper-quoted. | DRAM requests are `0 / 0 / 0 / 0 / 50 / 33,792 / 0 / 16,384`. | The Ada whitepaper states twelve 32-bit controllers; sustainable per-controller bytes/cycle and DRAM latency are independently measured. Exact LTS-to-controller wiring remains intentionally low fidelity. | No new experiment for the MVP. Revisit wiring only if per-controller observations become available and a workload reaches that distinction. |
| **Accepted published input** | `target.register_allocation_granularity=256` and shared allocation granularity `128` are paper-quoted vendor occupancy rules. `sm.warps_per_sm=48` is now `ada-measured` from the ada-01 device query. | Admission evaluates all 203 launches and 236,862 CTAs; reports do not attribute an occupancy limit to the rounding unit. | CUDA 12.6's installed occupancy header states both granularities. The target's directly queried `max_warps_per_sm=48` independently equals the SM value. | No boundary probe is necessary for the current MVP. Do not infer a new occupancy rule from application cycles. |

The first five rows dominate structural uncertainty in the last complete full
replay, generated with `d7dafa1` and published at `e20c33a`. That conclusion
comes from direct path and pressure counters, not from MAPE: the queue, PRT,
and L1 MSHR assumptions are limiting in at least one report, while the
configured L1 and L2 mappings process tens of millions of observed sectors and
are already contradicted by focused hardware experiments. A future
post-redirect replay may refresh pressure magnitudes but cannot turn those
direct mapping contradictions into measurements. Conversely, zero dynamic
fallback or zero full-queue counts are sufficient reason not to spend the next
measurement slice on those rows.
