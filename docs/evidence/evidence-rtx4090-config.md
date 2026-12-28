# RTX 4090 target configuration evidence

Status: measured on `ada-01` and recorded on 2026-08-20.
Host: `ada-01.example`, device 0 of four NVIDIA GeForce RTX 4090 GPUs.
Driver: 565.57.01. CUDA: 12.6.85. Nsight Compute: 2024.3.2.

## Target identity

`cudaGetDeviceProperties`, `deviceQuery`, and `nvidia-smi` reported:

```
compute capability                  8.9
SM count                            128
warp size                           32
maximum threads per SM              1536
registers per SM                    65536
shared memory per SM                102400 bytes
shared memory per block, opt-in      101376 bytes
reserved shared memory per block     1024 bytes
L2                                  75497472 bytes
nominal SM clock                    2520000 kHz
memory clock                        10501000 kHz
memory bus                          384 bits
```

The Stage 4 model is one SM and reports cycles, so only the target identity is
new configuration. `config/target_rtx4090.txt` records `rtx4090`, sm_89, and
128 SMs. The existing SM, memory, and tensor layers remain the timing source;
no latency, interval, bandwidth, or cache parameter was changed for this lane.

## Ground truth

The complete harness passed all 69 points and wrote
`docs/validation/measurements-rtx4090.md`. All repetitions survived the clock
stability check. The account could not lock clocks, which the record states;
the values are in SM `clock64()` cycles and the harness rejected no repetition
for clock movement.

The rows that directly bind the current Stage 4 structure reproduce the 4090D
measurements:

```
row                         RTX 4090                 RTX 4090D
FFMA latency                4.141                    4.141
FFMA interval               1.110                    1.110
IADD3 interval              2.204                    2.204
MUFU interval               8.188                    8.188
HMMA.16816.F32 interval     32.016                   32.016
shared, 1..4 subcores       4.330/4.340/6.306/8.240 4.330/4.340/6.306/8.239
FFMA, 1/2/4/8 warps         4.146/4.181/7.993/15.930 4.145/4.181/7.992/15.930
```

CUDA 12.6 emits 39, 39, and 73 instructions in the three sm_89 spinloop
regions, versus 32, 32, and 67 under the previous CUDA 12.8 build. Disassembly
shows the repeated poll loop unchanged; 12.6 lowers the producer's one-time
release reduction through an elected active lane. The manifest now records the
12.6 SASS actually used on the active 4090 lane. This is a compiler-output
change, not a model timing change.

### Register-file read allocation and RFC

The CUDA 12.6 harness was rerun under the shared GPU measurement lock on the
same RTX 4090. Its complete record, including the executed sm_89 SASS, is
retained at:

```
$HOME/nvarchsim-cache-results-20260820/rf-rfc-20260821/rerun/measurements.md
```

```
point                       cycles/FFMA  interval cycles  repetitions
rf_bank_one_register              1.094            35856  15 kept
rf_bank_two_registers             1.095            35867  15 kept
rf_bank_three_registers           1.478            48427  15 kept
rf_cache_repeated                 1.102            36110  15 kept
rf_cache_rotated                  1.478            48427  15 kept
```

The first two streams run at the FFMA interval (1.094-1.095 cycles here, against
the independently measured 1.110-cycle control) even though the same physical
register appears at three operand positions in the first and the accumulator
appears twice in the second. A physical register is therefore read once and
broadcast within the instruction; charging each operand position as a separate
port request is refuted.

The three-distinct-register stream and its independently written rotated-RFC
control reproduce exactly the same 48427-cycle interval. Their 2-1 and 1-2 bank
distributions are serviced across adjacent instructions rather than by making
each instruction reserve one contiguous busiest-bank interval. This matches the
published Allocate structure: it reserves each bank read in the fixed operand
read window, with no operand collector and no variable execution latency.

Nsight Compute 2024.3.2 exposes MIO-to-RF writeback and MIO operand-queue
counters on this part, but no regular-register-file read, RFC-hit, or RF-bank
conflict event. The conclusion therefore rests on controlled SASS and in-kernel
`clock64()` differentials, not on a renamed L1/shared-bank metric. That
experiment alone did not retag RF geometry or latency, and no workload MAPE was
consulted.

### Register-file bank count

`microbench/rf_bank_count_probe.cu` separates two candidate physical-register
maps without selecting a numeric latency. Every timed body contains 128 FFMA or
IMAD instructions over eight independent chains. Each instruction reads three
distinct physical registers, the timed bodies have no `.reuse` flags, and the
CUDA 12.6 sm_89 binary uses 33 registers with no stack or local-memory spill.
The classification below comes from the retained cubin before its timing result
is considered:

| Stream | `mod 2` read demand per 8 instructions | `mod 4` read demand per 8 instructions | measured cycles/instruction, median of 15 |
|---|---:|---:|---:|
| FFMA 0/1, `mod 4`-balanced control | 13 | 7 | 1.719 / 1.719 |
| FFMA 5, first residue-pair concentration | 12 | 10 | 1.602 |
| FFMA 6, second residue-pair concentration | 12 | 10 | 1.594 |
| IMAD 0/6 control | pipe-limited | pipe-limited | 2.086 / 2.086 |

With one read port per bank and the measured Allocate reservation rule, the
physical sequences give discrete rates of 1.625 then 1.500 cycles/instruction
for two banks. Four banks give the opposite ordering, 1.000 then 1.250. Both
independent FFMA stress patterns follow only the two-bank ordering. The IMAD
pair is the blind control: its independently measured two-cycle pipe interval
forces both bank candidates to 2.000, and hardware accordingly does not split
the pair. The comparison uses only these discrete classes, not a fit to the
absolute cycle values.

This identifies `sm.rf.banks = 2` as `ada-measured`. Operand-read latency,
Allocate lookahead, RFC capacity, and port count remain unchanged assumptions.
No workload MAPE was consulted. Source, binary, final SASS, ptxas report, and
all 15 samples are retained on `ada-01` under:

```
$HOME/nvarchsim-cache-results-20260820/rf-bank-count-20260821-agent-rfbank/
```

### Register-file timing decomposition limitation

The three-cycle operand-read duration remains assumed for Ada. It is the
normative core structure transferred from spec-04, not a value extracted from
workload error. The measured four-cycle dependent FFMA and IADD3 chains do
expose an endpoint error around it. A row issued at cycle `t` reaches Control
and Allocate at `t+1`; three read cycles put `read_end` at `t+4`, the same cycle
as its measured fixed-latency write-back. `retire()` releases the read barrier
before processing write-back in that cycle, so equality preserves the required
ordering. The previous `write_back <= read_end` test incorrectly moved equality
to `t+5`. Treating `read_end` as the exclusive end of read occupancy and the
inclusive release/write-back cycle reproduces the measured four-cycle path
without changing the three-cycle architectural assumption. A result scheduled
earlier is clamped to `read_end`, not one cycle later.

| Cycle | Model action |
|---|---|
| `t` | Issue records `issued_at = t`; reverse pipeline order prevents Control in this cycle |
| `t+1` | Control and Allocate run without an intervening pipeline register; operand-read cycle 1 starts |
| `t+2` | operand-read cycle 2 |
| `t+3` | operand-read cycle 3 |
| `t+4` | `retire()` observes `read_end`, releases the read barrier, then processes the measured four-cycle write-back before Issue selects a consumer |

The values `sm.rf.operand_read_cycles = 3`,
`sm.rf.allocate_lookahead_cycles = 3`, and `sm.rfc.sub_entries = 3` therefore
remain assumed. Only the endpoint behavior is target-measured here.

A separate RTX 4090 probe tried to distinguish Allocate windows of two, three,
and four cycles using only final physical register numbers. Its four-instruction
stress body had bank-read demands `3/0, 2/0, 0/3, 0/2`; an unmodified control
spread the same five reads per bank as `1/2, 1/1, 2/1, 1/1`. Both bodies had 64
FFMA instructions, four independent accumulator chains, one-cycle SASS control
stalls, and no `.reuse` flags. Under the model's fixed-window allocator, the
stress body gives distinct steady-state candidates of 2.00, 1.50, and 1.25
cycles per instruction, while the control remains at 1.25.

ptxas twice balanced the source-level stress across banks, so its generated
timing was rejected. The retained cubin was then changed only at the first
source-register field of those 64 FFMA instructions. Disassembly of the changed
cubin confirms 16 copies of each intended demand and no other instruction
change in the body. On an otherwise idle RTX 4090, 15 repetitions gave:

| Cubin | stress median | control median |
|---|---:|---:|
| ptxas output | 1.429596 | 1.632736 |
| physical-source change | 1.695236 | 1.632736 |

The changed stress value is none of the three discrete candidates. More
importantly, the two unmodified bodies have equal aggregate bank demand but
already differ by 0.20 cycles per instruction. Instruction order or collector
behavior outside this fixed-window abstraction is therefore visible in the
measurement. Choosing three because 1.695 is numerically closer to 1.50 would
be fitting, not a measurement, so Allocate lookahead is unchanged.

The MICRO 2025 paper's register file cache holds one entry per bank and source
operand position, and scalar SASS disassembled by `cuobjdump` exposes three
`.reuse` positions. The simulator's `rfc.sub_entries` counts those source
positions per bank. The SASS encoding can reject fewer than three only when the
third position is independently isolated, but it cannot distinguish three from
an unused fourth entry. The existing aggregate RFC row does not make that
isolation. Consequently these two sources support the interpretation of the key
but do not retag its exact value as an RTX 4090 measurement.

Source, original and changed cubins, before/after SASS, ptxas output, and every
timing sample are retained on `ada-01` under:

```
$HOME/nvarchsim-cache-results-20260822/rf-timing-20260822-agent/
```

### Address-register WAR feasibility

`sm.memory_queue.address_calculation_latency = 9` remains assumed. Nine is not
a directly observed Ada interval: the model derives it by subtracting its own
two cycles of issue-to-address-unit placement from the paper's 11-cycle global
load WAR. A target experiment would first have to preserve one physical regular
register as the address source of an `LDG` and then overwrite that same register.

Three CUDA 12.6 inline-PTX forms were inspected in sm_89 SASS before any GPU
timing run. A repeated load plus reset was collapsed to one `LDG`. An immediate
128-byte advance became 16 offset-addressed loads with no address-register
write. Adding PTX-volatile loads and a runtime stride retained all 64/128 loads,
but ptxas renamed the address chain across R4-R37 and interleaved independent
`IADD3` and `LDG` operations. The source-level `+l` constraint therefore did not
preserve the physical-register WAR whose release was to be measured.

No cycle result from these forms is valid evidence for address-calculation
latency, so none was run on the GPU and no configuration or provenance changed.
The final source and SASS that demonstrate the renaming are retained under
`$HOME/nvarchsim-cache-results-20260820/memory-war-20260821-root/`
on `ada-01`. A later attempt needs a lower-level assembler constraint or a
hardware counter that names address-source release; workload MAPE cannot supply
the missing decomposition.

### Sub-core LSU and MIO instruction queues

Nsight Compute 2024.3.2 names two separate admission structures on AD102. Its
own metric descriptions define `smsp__warps_issue_stalled_lg_throttle` as warps
waiting for a free entry in the LSU instruction queue and
`smsp__warps_issue_stalled_mio_throttle` as the same observation for the MIO
instruction queue. The capacity experiment therefore uses these named events,
not a timing knee or an application error.

`microbench/memory_queue_domains_probe.cu` keeps only warp ids `0,4,8,...` so
all target warps reside on one SMSP. The MIO form retains `BAR -> LDS` in sm_89
SASS and uses one conflict-free shared load per target warp. The LG form first
warms each target line serially, with a value dependence before each barrier,
then retains `BAR -> LDG` for the synchronized measured burst. NCU confirms
that every LG sample contains exactly K warm misses and K final L1 hits.

| Domain | Fits, 15/15 | First throttle, 15/15 | Executed target loads | Other queue throttle |
|---|---:|---:|---:|---:|
| LSU/LG | K=5: 0 | K=6: 6 warp-cycles | K=5: 10; K=6: 12 | MIO: 0 |
| MIO/shared | K=7: 0 | K=8: 2 warp-cycles | K=7: 7; K=8: 8 | LG: 0 |

These are complete observable admission capacities of five and seven. The
configuration records those capacities directly; it does not subtract a latch
and relabel the remainder as an independently measured internal entry count.

`microbench/memory_queue_overlap_probe.cu` then holds eight target warps on the
same SMSP and executes 128 retained loads per warp. Each loop body has eight
distinct SASS loads and repeats 16 times. Pure LG, pure MIO, and 4+4 mixed modes
all execute 1024 timed loads. Fifteen `clock64()` samples give:

| Timed mode | Median minimum warp cycles | Median completion cycles |
|---|---:|---:|
| 8 LG | 6201 | 6255 |
| 8 MIO | 4004 | 4230 |
| 4 LG + 4 MIO | 4604 | 5042 |

The mixed-capacity form also records MIO backpressure with only four active LDS
rows alongside four L1-hit LDGs, below the isolated seven-row MIO boundary. This
shows that separate front-end capacities do not imply two independent complete
memory paths. The MVP therefore keeps the existing
single FIFO order and address-calculation service while accounting occupancy
separately for LG and MIO. The experiment does not identify a cross-domain
arbiter or a new service interval, so neither is added.

`sm.memory_queue.lg_capacity = 5` and
`sm.memory_queue.mio_capacity = 7` are `ada-measured`. The four-cycle shared
address-calculation period remains `paper-quoted`; its nine-cycle source-release
latency remains `assumed`. No workload MAPE was consulted. Source, CUDA 12.6
binaries, retained SASS, raw NCU CSV, and all timing samples are under:

```
$HOME/nvarchsim-cache-results-20260822/memory-queue-domains-20260822-root/
```

### Data-L1 dependent hit latency boundary

`microbench/l1_hit_latency_probe.cu` measures a 16-slot 64-bit pointer ring
contained in one aligned 128-byte line. One warp broadcasts every explicit
`ld.global.ca.u64` reference. Both counter entries first issue 64 loads, or four
ring traversals; the measured entry then places 8192 dependent loads between two
`clock64()` reads. Its retained sm_89 SASS has a 32-load dependent body repeated
256 times, emits `LDG.E.64.STRONG.SM`, uses 22 registers, and has no stack or
spill traffic.

All 15 timing repetitions report 35.999268 cycles per dependent load. A
warm-only entry supplies the PMU baseline for traffic before the timed region:

| Entry | load sectors | L1 hits | L1 misses | LTS read sectors |
|---|---:|---:|---:|---:|
| 64-load warm control | 64 | 60 | 4 | 4 |
| warm plus 8192 timed loads | 8256 | 8252 | 4 | 4 |
| measured-region difference | 8192 | 8192 | 0 | 0 |

The timed chain is therefore wholly L1-resident and directly measures a
36-cycle issue-to-use dependency interval. It does not identify an L1-array
lookup time: instruction issue, dependency-scoreboard release, result delivery,
tag lookup and data access remain inseparable in this observation, and the
available PMU events expose hit/miss traffic rather than those internal
timestamps. Consequently `memory.l1.hit_latency_cycles = 29`,
`memory.l1.tag_latency_cycles = 1` and `memory.l1.data_latency_cycles = 1` all
remain explicit assumptions; no numeric value or provenance changes, and no
workload error was consulted.

CUDA 12.6 source, binary, complete SASS, resource usage, all timing samples and
raw NCU CSV are retained on `ada-01` under:

```
$HOME/nvarchsim-cache-results-20260820/l1-hit-latency-20260822-agent/
```

### Immediate-constant line boundary

`microbench/constant_line_probe.cu` first references 96 constants 128 bytes
apart over a disjoint 12 KiB range, then warms a constant at the 16 KiB-aligned
SASS address `c[3][0x4000]` and times one immediate-constant operand. The
retained sm_89 SASS places only that operand-carrying `IADD3` between two
`CS2R` timestamps. Three independent process runs of the direct build and one
CMake-target run give the same result in all 15 repetitions per point:

| Warm byte | Target byte | Cycles |
|---:|---:|---:|
| 0 | 4, 32, or 60 | 7 |
| 0 | 64, 68, 96, or 128 | 83 |
| 32 | 0 | 7 |

The first forward miss at byte 64 rules out a 128-byte immediate-constant line.
The reverse hit from byte 32 to byte zero rules out interpreting the forward
byte-32 hit as a 32-byte line plus only next-line prefetch. The directly
observed fill/tag boundary is therefore 64 bytes. This changes only the
provenance of the existing `memory.constant.line_bytes = 64` value; the 7/83
single-reference intervals are not used to change either configured miss
penalty.

CUDA 12.6 source, binaries, complete SASS and the four raw runs are retained
under
`$HOME/nvarchsim-cache-results-20260820/constant-line-20260821-root/`
on `ada-01`. No workload cycle error or MAPE was consulted.

### Immediate-constant L0 capacity

`microbench/constant_l0_capacity_probe.cu` refines the existing `constant_set`
row's 32-to-96-line bracket with dependent cyclic sweeps immediately around 32
64-byte lines. CUDA 12.6 sm_89 SASS retains every immediate-constant operand:
the 31, 32, 33 and 34-line kernels contain 93, 96, 99 and 102 references per
loop pass, and each back edge targets the first reference rather than a folded
body. A 99-reference control has the same instruction footprint as the 33-line
kernel but aliases its final site back into the first 32 lines.

Device 0 on `ada-01` ran 15 repetitions per point under the shared GPU lock:

| Point | Unique lines | Reference sites | Min cycles/ref | Median cycles/ref | Max cycles/ref |
|---|---:|---:|---:|---:|---:|
| 31 lines | 31 | 93 | 4.749664 | 4.750672 | 4.752184 |
| 32 lines | 32 | 96 | 4.738932 | 4.739421 | 4.740885 |
| 32 lines, shifted by one line | 32 | 96 | 4.770996 | 4.771810 | 4.772461 |
| 32-line equal-footprint control | 32 | 99 | 4.716225 | 4.717330 | 4.717961 |
| 33 lines | 33 | 99 | 16.202809 | 16.203598 | 16.204545 |
| 33 lines, shifted by one line | 33 | 99 | 16.202494 | 16.203598 | 16.204388 |
| 34 lines | 34 | 102 | 26.962163 | 26.962929 | 26.964308 |

The shifted 32-line window includes the first address above 2 KiB without a
step, ruling out that address boundary. Both 33-line windows show the same
discrete increase, while the equal-footprint control remains with the 32-line
points, ruling out the three extra SASS sites. The first eviction boundary is
therefore 32 to 33 lines, directly identifying the existing
`memory.constant.l0_lines = 32` value. Only its provenance changes to
`ada-measured`; the partial-miss intervals at 33 and 34 lines do not identify a
miss latency and are not used to change one.

Source, binary, complete SASS, and raw samples are retained under
`$HOME/nvarchsim-cache-results-20260820/constant-l0-capacity-20260821-agent/final/`
on `ada-01`. No workload cycle error or MAPE was consulted.

### Shared constant-L1 capacity limitation

A runtime-indexed dependent `LDC` ring held the instruction footprint fixed
while sweeping 64-byte constant lines. Its steady-state latency steps from
about 34.1 cycles per load at 32 lines to about 121.0 cycles at 40 lines, then
stays flat through 1024 lines (64 KiB). This brackets the `LDC`-side L0
transition above 32 and no later than 40 lines; it does not identify an exact L0
capacity. It also shows no second timing boundary from which to determine the
capacity of the shared constant level.

A state-control experiment then traversed all 1024 lines before timing an
immediate-constant reference. Four targets spread across that ring all took 85
cycles in every one of 15 repetitions. The matching cold-process control also
took 85 cycles after its first 87-cycle sample. The retained sm_89 SASS places
only the target constant-bearing `IADD3` and its required volatile store between
the clock reads. Generic Nsight Compute L1TEX/LTS/DRAM request metrics do not
count the `LDC` traffic on this target, so they cannot identify which lower
constant level served either case.

The warmed and cold controls are therefore observationally identical: this
probe cannot distinguish residency in a shared constant L1 from service by a
deeper constant path. It does not strengthen the existing 16 KiB capacity floor
or measure the 200-cycle miss penalty. `memory.constant.l1_lines = 256` remains
a conservative model value equal to that measured floor, not an exact measured
capacity. Its provenance therefore changes from `ada-measured` to `assumed`. The
`memory.constant.l1_miss_penalty_cycles = 200` value also remains assumed. The
CUDA 12.6 source, retained
SASS, raw sweep, four-target controls, cold controls and NCU CSV files are under
`$HOME/nvarchsim-cache-results-20260820/constant-l1-capacity-20260821-root/`
on `ada-01`. No workload result was used.

### Constant-miss scheduler-window feasibility

`sm.issue.constant_miss_abandon_cycles = 4` remains assumed. A feasibility
probe placed warps 0 and 4 on the same subcore, made youngest warp 4 trash the
immediate-constant L0, and compared a cold reference with a version that warmed
the target line before the CTA barrier. Warp 4 stamped a clock before its target
reference; warp 0 stamped the clock at the start of its branch path.

The retained sm_89 SASS shows why this does not expose the abandon window. Warp
4's `CS2R` and target `IADD3 ... c[3][0x4000]` are separate issue instructions;
the scheduler can select warp 0 after the clock and before the constant lookup.
Three independent processes consequently report 12 cycles for every cold and
warm pair, 15/15 each. Equality says the observed switch preceded the event
being varied, not that a constant miss has zero scheduler cost. Nsight Compute
2024.3.2 exposes no metric named for an immediate-constant miss-pending or
abandon event on this target.

No timing result from this shape is used and no configuration or provenance
changes. Source, SASS and the three raw runs are retained under
`$HOME/nvarchsim-cache-results-20260820/constant-abandon-20260821-root/`
on `ada-01`; workload stalls and MAPE are not used to infer the four-cycle
window.

### Taken immediate-BRA redirect

`microbench/branch_pipe_probe.cu` uses one kernel parameter as a warp-uniform
runtime predicate. CUDA 12.6's optimized ptxas pass converted the first source
shape into predicated stores and exits, so its retained SASS contained no
dynamic `BRA`; that shape was rejected before execution. The probe target uses
`ptxas -O0` solely to preserve the requested control flow. Its retained sm_89
SASS contains one `@P0 BRA 0x2f0`, with the predicate derived from the runtime
parameter. The fall-through range at `0x1e0` and target range at `0x2f0` each
execute the same non-branch opcode sequence:

```
8 IADD3, 5 MOV, 2 R2UR, 1 STG, 1 EXIT
```

The paths select different sink pointers so ptxas cannot merge them. Both
produce the expected value. There is no loop, no `BSSY`/`BSYNC`, and NCU reports
one uniform branch target and zero divergent targets in every launch.

Physical device 3 on `ada-01` ran 15 alternating not-taken/taken pairs. The
exact counters were identical in all 15 pairs:

| Quantity | Not taken | Taken | Difference |
|---|---:|---:|---:|
| `smsp__warps_issue_stalled_branch_resolving.sum` | 8 | 11 | 3 warp-cycles |
| `smsp__inst_executed_op_branch.sum` | 2 | 2 | 0 |
| `smsp__inst_executed_pipe_cbu.sum` | 1 | 1 | 0 |
| uniform branch targets | 1 | 1 | 0 |
| divergent branch targets | 0 | 0 | 0 |

The only dynamic distinction is therefore the initial `BRA` being taken. Its
immediate redirect adds three branch-resolving warp-cycles on this target. This
direct PMU differential is the measurement used here.

The eight fixed workloads contain 5,552,918 dynamic warp-level `BRA` rows out
of 180,808,036 instructions. All eight expose both outcomes:

| Workload | Instructions | Branch class | BRA | Taken | Not taken |
|---|---:|---:|---:|---:|---:|
| parboil-sgemm | 49,993,152 | 266,112 | 264,000 | 259,776 | 4,224 |
| parboil-spmv | 64,016,500 | 3,504,950 | 2,129,450 | 1,388,000 | 741,450 |
| parboil-stencil | 65,396,800 | 8,487,200 | 3,072,000 | 1,522,400 | 1,549,600 |
| rodinia-bfs | 159,986 | 12,189 | 4,670 | 2,517 | 2,153 |
| rodinia-hotspot | 1,131,246 | 131,653 | 75,776 | 49,262 | 26,514 |
| rodinia-lud | 39,936 | 4,542 | 3,358 | 1,902 | 1,456 |
| rodinia-nw | 42,220 | 7,936 | 1,984 | 896 | 1,088 |
| rodinia-pathfinder | 28,196 | 2,300 | 1,680 | 795 | 885 |
| **Total** | **180,808,036** | **12,416,882** | **5,552,918** | **3,225,548** | **2,327,370** |

This is not a replacement value for `sm.pipe.branch.latency`. That existing row
is a generic issue-to-write-back fallback for every branch-class opcode, while
the three-cycle counter difference applies only to a taken immediate redirect.
Applying it to all `BRA`, `BSSY`, `BSYNC`, `EXIT`, `CALL`, and `RET` rows would
be architecturally wrong. The interval and latency therefore remain assumed,
and no workload error or MAPE was consulted.

The source snapshot, CUDA 12.6 build logs, rejected optimized SASS, accepted
sm_89 SASS, 30 raw NCU CSV files, and workload trace inventory are retained
under:

```
$HOME/nvarchsim-cache-results-20260820/branch-pipe-20260821-agent-branch/
```

#### Target-entry clock follow-up

`microbench/branch_target_clock_probe.cu` asks where the three PMU
branch-resolving warp-cycles belong. It reads `clock64` before the same
runtime-uniform immediate `BRA`; the fall-through and taken target each read
`clock64` as their first instruction.

The accepted sm_89 SASS has the starting `CS2R` at `0x2d0`, the `@P0 BRA` at
`0x350`, the fall-through `CS2R` at `0x360`, and the taken-target `CS2R` at
`0x590`. A mechanical comparison confirms that both target-entry ranges contain
the same 35-opcode sequence through `EXIT`, with `CS2R` first. There is no
executed loop, `BSSY`, or `BSYNC`. The same check also exposes the measurement
boundary: six `MOV` instructions and one `PLOP3` lie between the starting
`CS2R` and the `BRA` under `-O0`, so the absolute clock difference is not a
branch-only interval.

After one unreported not-taken/taken warm-up pair, physical device 3 ran 15
alternating pairs. Two independent diagnostic processes reproduced the exact
same sequence:

| Pair in each process | Not taken | Taken | Difference |
|---|---:|---:|---:|
| first | 135 | 141 | 6 cycles |
| remaining 14 | 135 | 135 | 0 cycles |

Both paths produced the expected sink value, and all three stderr records are
empty. Decoding the retained branch control word explains the steady equality:
the `-O0` branch carries stall 15, so it cannot expose a shorter redirect floor.
The result still rules out adding three cycles unconditionally.

The follow-up retained ptxas's optimized SASS with the starting `CS2R` at
`0x40`, `@P0 BRA` at `0x80`, fall-through `CS2R` at `0x90`, and a control stall
of five. Experimental cubins changed only that BRA's four control-stall bits
and its direct target displacement. The target was first set to `0x90`, the
same physical successor the not-taken path executes. This removes target-line,
opcode, and path-body differences from the timed endpoint. Stalls 1 through 11
then produced, exactly in all 15 alternating pairs at every point:

```
not_taken = 20 + encoded_stall
taken     = max(30, 20 + encoded_stall)
```

The boundaries are 29/30 at stall 9, 30/30 at stall 10, and 31/31 at stall 11.
NCU still classifies the target-equals-fall-through case as taken: its
`branch_resolving` sum is 7 for predicate false and 10 for predicate true, the
same three-warp-cycle differential as the original PMU probe. The kernel has
one BRA and its common successor is a CS2R, so neither branch-pipe occupancy nor
a producer result can cause this endpoint delay.

The implemented rule is consequently a ten-cycle floor on the issuing warp's
next instruction:

```
next_issue = max(encoded_stall_ready, branch_issue + 10)
```

It applies only to stable opcode 7 (`BRA`) with a direct target and a nonempty
traced execution mask. It does not change the branch pipe interval or generic
branch write-back latency. The timing sweep itself is runtime-uniform; applying
the same warp-level floor when any traced lane takes a divergent BRA is the
minimal SIMT extrapolation, and no separate divergent magnitude is claimed.
The original source and evidence remain under:

```
$HOME/nvarchsim-cache-results-20260820/branch-pipe-20260821-agent-branch/target-clock-20260821/
```

The control-stall sweep, target-equals-fall-through cubins, ptxas SASS, raw
clock records and NCU CSV are retained under:

```
$HOME/nvarchsim-cache-results-20260820/branch-redirect-semantics-20260822/
```

No workload cycle error or MAPE was used.

### UPOPC result latency

`microbench/uniform_pipe_probe.cu` contains two fully unrolled dependency
chains over the same runtime kernel parameter. The sm_89 SASS has no branch in
either timed interval. The short entry contains 63 dependent `UPOPC` followed
by one vector `POPC`; the long entry contains 127 dependent `UPOPC` followed by
the same vector `POPC`. Their two `CS2R` boundaries, parameter reads, final
store, and epilogue are otherwise instruction-for-instruction identical. The
only measured increment is therefore 64 `UPOPC` instructions.

Physical device 3 on `ada-01` ran both entries as a pair after one warm-up:

```
quantity                 all 15 repetitions
64-operation entry       366 cycles
128-operation entry      622 cycles
difference               256 cycles
difference / 64          4 cycles per UPOPC
```

The result records opcode 98 at four cycles without changing replay timing. The
pipe-wide fallback remains assumed: one `UPOPC` chain does not measure the
result latency of every uniform opcode. No regression, workload cycle error, or
MAPE selected the value.

The CUDA 12.6 source, executable, 15 raw pairs, and complete sm_89 SASS are
retained under:

```
$HOME/nvarchsim-cache-results-20260820/uniform-pipe-20260821-agent-uniform/
```

### High-frequency uniform variants

The eight producer-v3 workload containers were drained through the trace seam
and counted by stable base opcode. The two dominant previously unmeasured
uniform opcodes are `UIADD3` and `ULDC`:

| opcode | dynamic warp instructions | selection evidence |
|---|---:|---:|
| UIADD3 (90) | 888442 | selected; 888442 x 1 register |
| ULDC (93) | 332316 | selected; 36512 x 1 register, 295804 x 2 registers |
| UMOV (96) | 51368 | not selected |
| UIMAD (91) | 7236 | not selected |

CUDA 12.6 disassembly of the eight workload binaries confirms that every
UIADD3 site is the measured plain form, with no `.X`, carry-out or `.64`
variant, and that the ULDC sites are only `ULDC` and `ULDC.64`; no narrower
modifier is hidden inside the single-register trace rows. This matters because
the timing override is keyed by base opcode and therefore must be valid for
every shape that reaches it.

`microbench/uniform_variants_probe.cu` measures `UIADD3` by pairing it with the
already measured `UPOPC`. The short and long SASS regions contain 63 and 127
strictly alternating `UPOPC`/`UIADD3` pairs; the controls contain the same 63
and 127 `UPOPC` chain. All 15 repetitions report:

```
UPOPC control             366 -> 622, delta 256
UPOPC + UIADD3 pair       623 -> 1135, delta 512
UIADD3 latency            (512 - 256) / 64 = 4 cycles
```

ULDC uses matched cold/warm kernels. After the first `CS2R`, each warm region
starts at the common dependent consumer, while the cold region differs by one
`ULDC` or `ULDC.64` immediately before that consumer. The remaining timed SASS
and its control words are identical. All 15 repetitions report 42 versus 40
cycles for `ULDC`, and 47 versus 45 for `ULDC.64`: two cycles for both widths.

Opcode 90 therefore records four cycles without changing the prior fallback;
opcode 93 records two cycles instead of inheriting four. The current replay
floors fixed-latency writeback behind its three-cycle operand-read stage, so
both values complete on the same simulated cycle as the old four-cycle
fallback. This is architecture evidence, not an application-timing adjustment.
The earlier uniform-variants collection did not request a named uniform/UDP
pipe counter, so that run could not infer the pipe-wide one-cycle acceptance
interval. The current ada-01 PMU collection requests
`smsp__inst_executed_pipe_uniform.sum` explicitly; its attribution boundary is
recorded separately below. No workload error or MAPE selected any value.

The source, executable, complete sm_89 SASS, raw 15-pair output and workload
opcode counts are retained under:

```
$HOME/nvarchsim-cache-results-20260822/uniform-variants-20260822/
```

### Exact-base uniform fallback codegen attempted

The remaining reached fallback bases are S2UR 80, UIMAD 91, UISETP 92, ULEA
94, ULOP3 95, UMOV 96, USEL 100, and USHF 101.
`microbench/uniform_fallback_scope.json` records the pre-hardware prediction of
latency 4 and interval 1 for each exact base, inherited from the current assumed
generic row. The record fixes 64/128 fit points, a 192-pass held-out point,
eight target sites per pass, 15 repetitions, and the acceptance tolerances.

`microbench/uniform_fallback_probe.cu` contains UPOPC-controlled dependency and
eight-chain throughput entries at each of the three compile-time pass counts per
base. The source expression is not accepted as an opcode claim.
`scripts/uniform-fallback-campaign.py` reads
the retained sm_89 binary listing and requires the target clock region to add
exactly eight instances of the declared base while every non-target opcode
spelling count matches its control. It also requires the 64/128 fit to predict
all 15 held-out samples. Dependency and throughput entries qualify independently
and must retain the same extra SASS spelling before the report lists a
base-opcode candidate.

The first CUDA 12.6 build used one runtime pass count and ptxas partially
unrolled its regions to 40 or 120 sites. Separate compile-time 64/128/192
kernels remove that partial unroll: UIMAD, ULEA, and USHF throughput entries now
retain eight target sites in every specialization. They still change the
non-target consumer from regular POPC to uniform UPOPC, while all dependency
entries retain zero requested uniform sites. S2UR and ULOP3 also retain three
and twenty-four throughput sites respectively; UISETP, UMOV, and USEL retain none. The
unchanged gate therefore accepts zero styles. No timing or NCU campaign was run,
and the generic fallback remains unchanged. The complete count table is in
`docs/validation/uniform-fallback-probe.md`.

This matrix cannot authorize a pipe-wide value: the report hard-codes
`pipe_wide_override_eligible = false`, skips source patterns ptxas did not
retain, and never edits simulator timing. NCU output containing `==ERROR==` or
`Failed to open/create lock directory` invalidates capture even at exit zero.
The serialized command and exact qualification rules are in
`docs/validation/uniform-fallback-probe.md`.

### Dependent DADD, DFMA and MUFU.RSQ latency

The latency row was extended with two single-opcode dependent chains and run
again on `ada-01`. The final 71-point record passed every region-count,
co-residency and repetition check and is retained at:

```
$HOME/nvarchsim-cache-results-20260820/measurements-latency-committed-20260821.md
```

```
point                     target SASS sites  region rows  cycles/op  spread  repetitions
alu_latency_dadd          64 DADD             71           47.999     0.0000  15 kept, 0 discarded
alu_latency_mufu_rsq      64 MUFU.RSQ         68           17.000     0.0001  15 kept, 0 discarded
```

Both kernels ran at peak one CTA per SM. The DADD chain measured 786408 cycles
over 16384 operations and the RSQ chain 278535 cycles over 16384 operations.
The configured DADD fallback was already 48, so an opcode-16 override records
the measured provenance without changing replay timing. That DADD result alone
does not extend the claim to DFMA, DMUL or DSETP.

A later run added a pure DFMA chain to the same row. Its complete acceptance
record, build logs and retained CUDA 12.6 SASS are under:

```
$HOME/nvarchsim-cache-results-20260820/dfma-latency-20260821-codex-WdA9Fk/
```

```
point                     target SASS sites  region rows  cycles/op  spread  repetitions
alu_latency_dfma          64 DFMA             70           54.000     0.0000  15 kept, 0 discarded
```

The measured interval is 884742 cycles over 16384 dependent operations and 256
passes, at peak one CTA per SM. `ptxas -v` reports 22 registers, a zero-byte
stack frame and zero spill loads/stores for sm_89; the retained region contains
the 64 DFMA sites plus only its clock and loop-control rows. Stable opcode ID 18
therefore selects a 54-cycle result latency. The shared FP64 pipe remains at its
separately measured 16-cycle acceptance interval, and its 48-cycle producer
latency remains the fallback for unmeasured operations on that pipe.

The same CUDA 12.6 fat binary's `--report-regions` output records 70 rows for
both sm_80 and sm_89 and is retained as `regions.txt` in that directory. This
only supplies the sm_80 manifest count; the latency above is an sm_89 hardware
measurement and makes no Ampere timing claim.

The specialized results must not replace the pipe-wide special-function
fallback. The stable opcode enumeration gives MUFU.RCP identifier 106 and
MUFU.RSQ identifier 107; identifier 65 remains the fallback for old containers
and unmeasured EX2, LG2, SIN, COS, TANH and 64H forms. All three use the existing
`base_opcode` field, so the closed v1/v2 row layout and its reserved bytes do
not change. New traces select the measured 17-cycle rows for 106 and 107.

The campaign's CUDA 12.6 Hotspot SASS contains nine static MUFU.RCP sites and
one MUFU.RSQ site; the retained listing is:

```
$HOME/nvarchsim-cache-results-20260820/hotspot-cuda12.6.sass
```

A static RCP chain was rejected because ptxas removed all even reciprocal
pairs. The negative-control record retained a runtime one-RCP loop, but it and
an otherwise identical RSQ control both measured 31.004 cycles with the same
five-row region, while the valid unrolled RSQ chain measured 17.000. The runtime
result is therefore loop-bound and supplies no RCP latency. Neither 31 nor 17
is written into the generic MUFU key. That raw negative-control record is
`measurements-latency-final-20260821.md` beside the accepted record above; its
runtime points are deliberately absent from the committed acceptance manifest.

A second instrument prevents reciprocal-pair elimination with two independent
runtime predicates. Both predicates are true under the harness seed, and the
retained sm_89 regions contain 64/64 predicated target instructions. Its
identically shaped RSQ control isolates predicate and loop-boundary cost:

```
point                                  region  interval cycles  cycles/op  spread  repetitions
unpredicated MUFU.RSQ chain                68           278535     17.000  0.0000  12 kept, 3 discarded
predicated MUFU.RCP chain                  72           280335     17.110  0.0000  15 kept, 0 discarded
predicated MUFU.RSQ control                72           280335     17.110  0.0000  15 kept, 0 discarded
```

The predicated RCP and RSQ totals are exactly equal over 16384 operations. Their
common 1800-cycle excess is control cost, while the unpredicated RSQ chain pins
the underlying whole-cycle latency at 17. The excess cannot hide a per-operation
latency difference: 1800 / 64 is the non-integer 28.125, and it decomposes into
seven cycles per pass across 256 passes plus eight one-time cycles. Opcode 106
is therefore retagged and changed from the 16-cycle assumption to the measured
17-cycle RCP latency. The complete 73-point record and its region SASS are
retained at:

```
$HOME/nvarchsim-cache-results-20260820/measurements-mufu-rcp-20260821.md
```

### F32/F64 conversion pipe and latency

Hotspot exposed a second base-opcode ambiguity. NCU attributes 147941 dynamic
instructions to the FP64 pipe. The variant-aware trace contains exactly:

```
DADD                  42212
DFMA                  31659
F2F.F64.F32           63517
F2F.F32.F64           10553
sum                  147941
```

Thus the 74070 F2F instructions involving F64 account exactly for the gap
between the trace's DADD/DFMA count and NCU's FP64-pipe count. The same NCU run
records 375680 active FP64-pipe cycles for 23480 instructions in each full
launch and 112976 for 7061 in the tail, exactly 16 cycles per instruction. This
places both conversions on the existing SM-shared double-precision seat and
measures its acceptance interval for the aggregate.

Three dependent chains then measure result latency. The pair alternates both
directions. The direction chains close their dependency through PTX register
packing, which produces no instruction between F2F operations; the retained
regions contain 64 target conversions plus only preheader and loop control.

```
point                 sm_89 region  interval cycles  cycles/op  spread  repetitions
alternating pair                68           688110     41.999  0.0000  15 kept
F2F.F64.F32 up                 69           690957     42.173  0.0000  15 kept
F2F.F32.F64 down               74           689640     42.092  0.0000  15 kept
```

All three round to the same whole-cycle latency of 42. Stable opcode IDs 108
and 109 therefore select the shared double-precision pipe with latency 42. The
complete 76-point record and region SASS are retained at:

```
$HOME/nvarchsim-cache-results-20260820/measurements-f2f-f64-20260821.md
```

#### Producer version 2: MUFU specialization

The first specialized-opcode NVBit producer was rebuilt with CUDA 12.6 and used
to retrace Hotspot. Its container header reports producer ID 1, version 2;
version 1 precedes MUFU specialization. Reading that v2 container back through
`V2Reader` reported:

| | MUFU 65 | RCP 106 | RSQ 107 |
| --- | ---: | ---: | ---: |
| static opcode sites | 0 | 9 | 1 |
| dynamic instructions | 0 | 14336 | 0 |

The static count matches the independent SASS listing. Before the RCP
measurement, opcode 106 retained the same 16-cycle latency as fallback 65 and
the one RSQ site was not executed, so the opcode-specialization replay remained
unchanged:

```
sim.cycles                       63648
gpu.launch_0.execution_cycles     7085
gpu.sm.instructions_issued     1131246
elapsed_seconds                    4.00
max_rss_kib                      133784
```

The trace, replay report, logs and time record are retained under
`$HOME/nvarchsim-cache-results-20260820/mufu-opcode-v2-final-20260821/` on
`ada-01`. No workload error was used to select either specialized latency; the
unchanged baseline follows from its dynamic opcode mix and the then-equal RCP
and fallback values.

The block above quotes `execution_cycles`, the post-dispatch execution span.
The hardware comparison below uses `gpu.launch_N.cycles`, which also includes
the 2660-cycle activation interval and is the workload table's established
per-launch comparison metric.

After the differential hardware measurement changed opcode 106 from 16 to 17,
the same trace replayed twice at exactly 63565 simulated cycles. All simulated
statistics were identical between repetitions; only the report's wall-clock
fields differed. Per-launch cycles were:

```
launch                         0     1     2     3     4     5     6
hardware                   13862 13032 12747 12759 12756 12922 10685
RCP 16 baseline             9745  9744  9111  9116  9101  9111  7720
RCP 17 measured             9762  9742  9094  9102  9094  9082  7689
```

The hardware sum is 88763 cycles. The RCP-17 replay sums to 63565, a -28.388%
signed error, and its seven-launch MAPE is 28.372%; the RCP-16 baseline MAPE was
28.272%. Thus the measured correction worsens MAPE by 0.100 percentage points
and is retained anyway. Increasing one producer latency need not increase the
whole-GPU makespan: it changes deterministic warp-arbitration and shared-resource
request order, and launch 0 rises while the later launches fall. The RCP-17
reports and logs are retained under
`$HOME/nvarchsim-cache-results-20260820/mufu-rcp17-20260821/`.

Producer-version-1 containers retain generic MUFU ID 65 and therefore continue
to use the 16-cycle fallback; producer-version-2 containers distinguish RCP as
ID 106 and use 17. Producer version 3 additionally distinguishes the two F64
conversion directions as IDs 108 and 109. These are producer-mapping
distinctions, not v1-versus-v2 encoding distinctions: both writers store their
stable ID in the same `base_opcode` field.

#### Producer version 3: F2F specialization

The current container header reports producer ID 1, version 3. This version
additionally specializes F2F; reading its trace back gives:

| | F2F fallback 24 | F2F.F32.F64 108 | F2F.F64.F32 109 |
| --- | ---: | ---: | ---: |
| static opcode sites | 0 | 1 | 8 |
| dynamic instructions | 0 | 10553 | 63517 |

With the measured F2F routing and latency, the producer-version-3 trace replayed
twice at 83672 simulated cycles. All simulated statistics matched between the
two runs; only wall-clock fields differed. The hardware comparison becomes:

```
launch                         0     1     2     3     4     5     6
hardware                   13862 13032 12747 12759 12756 12922 10685
RCP 17, F2F on FMA          9762  9742  9094  9102  9094  9082  7689
RCP 17, measured F2F       12692 12692 12044 12056 12044 12024 10120
```

The measured-F2F sum is 83672 cycles, a -5.735% signed error and 5.699% MAPE.
Simulator wall time was 5.20 seconds with 134024 KiB peak RSS. MAPE improves by
22.673 percentage points from the RCP-17/FMA-routed baseline, but that is not
the acceptance argument: the exact NCU/trace FP64 instruction-count equality,
the 16-cycle pipe occupancy and the three latency-chain measurements are. The
trace, reports, logs and time record are retained under
`$HOME/nvarchsim-cache-results-20260820/f2f-opcode-v3-20260821/`.

## PMU evidence

`/proc/driver/nvidia/params` reports `RmProfilingAdminOnly: 0`. All three NCU
runs completed without `ERR_NVGPUCTRPERM`.

```
kernel                         counter                                      value
warp_scheduling_w4             sm__inst_executed_pipe_fma.sum               262243
                               sm__inst_executed.sum                         275245
                               sm__issue_active.sum                           68848.25
                               sm__cycles_active.sum                         133633

subcore_memory_w4              sm__sass_inst_executed_op_shared_ld.sum        65536
                               sm__inst_executed_pipe_lsu.sum                  65595
                               shared bank conflicts                              0
                               sm__cycles_active.sum                         137691

mma_interval_16816_f32_w1      sm__inst_executed_pipe_tensor_v2.sum            8192
                               sm__inst_executed_pipe_tensor_op_hmma_v2.sum     8192
                               sm__pipe_tensor_cycles_active_v2.sum           131072
                               sm__cycles_active.sum                          264442
```

The shared row executed exactly 65536 shared loads and recorded zero bank
conflicts. This supports representing each active address-less shared trace row
as one shared-port request; it does not supply lane addresses or a conflict
degree. The tensor row executed exactly the kernel's 8192 HMMA instructions on
the tensor pipe. The warp row is dominated by its intended FMA stream.

These counters establish which hardware resources the rows exercised. They are
not fitted timing inputs, and MAPE was not consulted while writing the target
configuration.

### Hotspot FP64 occupancy and cycle aggregates

The Rodinia Hotspot trace exposed a large cycle residual, so a separate NCU run
measured its FP64 resource occupancy and cycle aggregates without changing any
model parameter. The run used the campaign's CUDA 12.6 binary and inputs with
`--cache-control none --clock-control none`; NCU therefore warned that caches
and clocks were uncontrolled. Its raw CSV files are retained on `ada-01` at:

```
$HOME/nvarchsim-cache-results-20260820/hotspot-pipes.csv
$HOME/nvarchsim-cache-results-20260820/hotspot-active-fp64.csv
```

The first six launches execute the same dynamic instruction stream. The final
launch is the shorter tail:

```
launches  sm__cycles_active.max  sm__cycles_elapsed.max  max difference*  FP64 inst.sum  FP64 active.sum  ratio
0..5      10192..10241           12852..12888             2636..2677       23480          375680           16.000
6          8208                   10825                    2617               7061          112976           16.000
```

Here `FP64 inst.sum` is `smsp__inst_executed_pipe_fp64.sum` and `FP64
active.sum` is `sm__pipe_fp64_cycles_active.sum`. The exact ratios measure
`sm.pipe.double_precision.interval = 16` on the target, so that value is now
tagged `ada-measured`; its configured value did not change. Static SASS contains
four DADD, three DFMA, eight F2F.F64.F32 and one F2F.F32.F64 sites on this pipe.
NCU aggregates that dynamic mix rather than reporting the opcodes separately,
but both the six full streams and the different tail stream produce the same
exact occupancy per instruction.

The `max difference` column subtracts two separately reduced maxima; the SM
providing `active.max` need not be the SM providing `elapsed.max`. It is a
coarse launch-boundary observation, not a per-SM inactive interval and not a
timing input. At simulator commit `e7e1f85`, the first launch reports
`gpu.launch_0.execution_cycles = 7085`, while this NCU run reports
`sm__cycles_active.max = 10194`. Their roughly 3100-cycle difference keeps the
active-phase residual visible, but the model's full-launch execution span and
the hardware's maximum per-SM active count are not identical metrics. No timing
parameter is derived from that comparison. This evidence rules out the measured
FP64 issue interval as a place to tune for the residual. The pipe-wide producer
latency remains tagged `assumed` for unmeasured FP64 operations; the DADD and
DFMA overrides are the independently measured 48- and 54-cycle values recorded
above.

### 2026-09-01 PMU counter closure

The same-binary ada-01 Hotspot replay now carries an explicit PMU comparison
record in [`docs/validation/pmu-counter-alignment-rtx4090-ada-01-20260901.md`](../validation/pmu-counter-alignment-rtx4090-ada-01-20260901.md).
Global/shared instruction counts, global-L1 sectors, and the physical
LSU/ADU/ALU/FMA/FP64/XU/Tensor buckets are all exactly equal between NCU and the
128-SM replay. The existing logical pipe buckets remain a separate simulator
resource abstraction.

The NCU CBU metric omits the trace's direct `BRA` rows and the NCU uniform
metric omits the trace's `UIMAD` rows; both are labeled attribution gaps rather
than timing discrepancies. Aggregate LTS sectors remain scope-mismatched
because the driver exposes no usable `srcunit_l1` sector/request values. The
comparison ranks no timing parameter and carries `parameter_transfer=false`.

## Tensor trace repair

The first indexed replay exposed a trace semantic failure rather than a timing
error:

```
sm.tensor.mma_issued       0
sm.tensor.rows_unsupported 8192
```

NVBit 1.8 reports each textual MMA operand as one 32-bit register even when the
SASS operand is a group. For `HMMA.16816.F32 R8, R4, R2, R8`, the trace
therefore carried source widths 1/1/1 instead of 4/2/4. The model correctly
refused that shape and the instructions fell through without tensor-pipe
occupancy.

The producer now recovers grouped widths from NVBit's full ptxas opcode. No
tensor rate, interval, or latency changed. Re-tracing the three tensor rows
gave:

```
point                         hardware   model     issued  unsupported
mma_interval_16816_f32_w1     262277.5   262478      8192            0
interval_source_16816_f16     131099.0   131319      8192            0
interval_source_1688_f32      131213.5   131461      8192            0
```

The complete post-repair campaign again traced and replayed 69/69 points.

## Instruction-buffer depth remains unmeasured on Ada

The MICRO 2025 paper motivates a three-entry instruction buffer as the
smallest depth that preserves its greedy issue policy across one fetch and one
decode stage. Its text explicitly calls three an assumption: the demonstrated
case excludes a two-entry buffer when all instruction-cache accesses hit and
all warp instruction buffers start full, but it cannot distinguish three from
four.
The instruction-supply footprint and line-boundary experiments below measure
different structures and do not strengthen that bound.

`microbench/ib_depth_probe.cu` tested whether the same distinction can be made
directly on the RTX 4090 without changing SASS control fields. One CTA places
one, two, or four warps on each sub-core, and each warp times 32 independent
FFMAs over eight accumulators. The retained CUDA 12.6 sm_89 SASS contains all
32 timed FFMAs, uses 21 registers with no stack, spill, or barrier, and gives
each timed FFMA `stall_count=1`, stored `yield_encoded=1` (the inverted encoding
for not yielding), and no read or write barrier.

The 15 repetitions at each occupancy were identical:

| warps per sub-core | minimum cycles | median cycles | maximum cycles |
| ---: | ---: | ---: | ---: |
| 1 | 73 | 73 | 73 |
| 2 | 115 | 120 | 120 |
| 4 | 212 | 227 | 233 |

The clock begins before the body has established a separately observable
steady front-end state. Its span grows with the number of competing warps
rather than exposing a depth-specific discontinuity. A separate NCU profile of
the four-warp point counted
1,436 `smsp__warps_issue_stalled_no_instruction` warp-cycles, 2,545
`smsp__warps_issue_stalled_not_selected` warp-cycles, and 1,226
`smsp__warps_issue_stalled_wait` warp-cycles over 1,104 executed instructions.
The first counter combines waiting to be selected for fetch with instruction
cache misses and does not expose instruction-buffer occupancy; the other two
show that scheduler selection and fixed-latency waits are also present in that
profiled kernel. These aggregate counters cannot assign the observed span to
an exact depth of two, three, or four entries.

Consequently the experiment does not justify changing the value based on Ada
evidence. Its provenance is `paper-quoted` because the paper states the numeric
assumption, not because this probe measured it. No workload timing or MAPE was
used. Source, binary, cubin, SASS, clock samples, and the NCU record are retained
under:

```
$HOME/nvarchsim-cache-results-20260820/ib-depth-20260822-agent/
```

## Instruction-supply capacity boundary

The original instruction-supply row left the RTX 4090 transition between its
33.1 KB and 66.3 KB footprints. Three points reuse the same independent-FFMA
body source and approximately 1024 calls, changing only the number of distinct
bodies in the cyclic walk. CUDA 12.6 emits 530 or 531 instructions per body as
recorded below:

| footprint | blocks | cycles | harness cycles/instruction | spread | repetitions |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 33.1 KB | 4 | 625639 | 1.151 | 0.0000 | 15/15 |
| 41.4 KB | 5 | 619729 | 1.144 | 0.0000 | 15/15 |
| 49.7 KB | 6 | 618436 | 1.142 | 0.0000 | 15/15 |
| 58.0 KB | 7 | 623103 | 1.148 | 0.0000 | 15/15 |
| 66.3 KB | 8 | 805706 | 1.482 | 0.0004 | 15/15 |

Every launch reached exactly one CTA per SM. The retained sm_89 SASS has
14/16/18 instructions between the clock reads in the new kernels and five,
six, or seven distinct `CALL.REL.NOINC` targets. Target spacing is 0x2130 bytes
for the five-block kernel and 0x2120 for the six- and seven-block kernels; the
existing eight-block endpoint also has 0x2120 spacing. CUDA 12.6 therefore
emitted 531 instructions per body in the first and 530 in the latter three.
The harness uses the row's common 531-instruction divisor, so it understates
the six-, seven- and eight-block values by 0.19%. Using the actual SASS counts
gives 1.144, 1.150 and 1.485 cycles per instruction respectively. The
0.334-cycle step between the last two remains discrete and the correction
cannot move the bracket.

The direct conclusion is that this sequential instruction stream remains at
its issue floor through 58.0 KB and leaves it by 66.3 KB, narrowing the
effective instruction-supply boundary to `(58.0, 66.3] KB`. The subsequent
AD102 footprint probe resolves the first and second capacity knees to roughly
64 KiB/SMSP and 128--144 KiB/SM. It still does not expose the physical index
hash or replacement policy. `config/sm_core.txt` therefore now uses the
capacity-consistent quoted organizations (L0 128 sets x 4 ways, L1I 128 sets x
8 ways), while all instruction-cache timing keys remain unchanged assumptions.
No simulator MAPE was consulted. (2026-10-19: the L0 organization is now an
assumed 32 sets x 16 ways at the same 64 KiB; see
`docs/validation/uniform-pipe-l0-geometry-rtx4090-20261019.md`.)

The source tree, binary, build logs, complete 15-repetition measurement record,
stdout, and 28 MB retained SASS listing are under:

```
$HOME/nvarchsim-cache-results-20260820/icache-capacity-boundary-20260821-agent-a/
```

## Instruction-cache line boundary

The build-only `microbench/icache_line_probe.cu` separates the line boundary
from the earlier capacity sweep. Every sample first calls all 13 two-instruction
slots so ptxas retains their layout, then walks 32 distinct approximately
8.3 KB instruction bodies. That approximately 265 KB footprint exceeds the
measured `(58.0, 66.3] KB` instruction-supply boundary before the sample warms
the target itself or one higher slot, then times one backward `CALL.REL.NOINC`.

The final CUDA 12.6 sm_89 SASS, not source order, establishes the measured
addresses. Each tiny slot is exactly `MOV; RET`, the timed target starts at
`0x700`, and the interval is `CS2R; CALL 0x700; CS2R`. The four kernels have
identical `0x42f80`-byte code sections and identical dynamic instruction
counts; only the preceding warm call target changes. The cubin ELF gives every
`.text.icache_line_*` section `Align=0x80`, so the section-relative target is
also on an absolute 128-byte boundary.

| point | warm PC | distance to target | candidate lines shared | cycles | repetitions |
| --- | ---: | ---: | --- | ---: | ---: |
| hot | `0x700` | 0 B | 32/64/128 B | 56 | 15/15 |
| plus_32 | `0x720` | 32 B | 64/128 B | 56 | 15/15 |
| plus_64 | `0x740` | 64 B | 128 B | 56 | 15/15 |
| plus_128 | `0x780` | 128 B | none | 70 | 15/15 |

Every point has zero spread. In particular, warming `0x740` makes the target
as fast as warming the target itself, while warming the next 128-byte block
does not. This directly identifies a 128-byte instruction fetch/tag block on
the RTX 4090 for the modeled line abstraction: 32 and 64 bytes are too small,
and a larger monolithic line would not step at `+128`. The numeric value was
already 128, so only `sm.icache.line_bytes.provenance` changes from `assumed`
to `ada-measured`. Sets, ways, hit latencies, miss latency, and stream-buffer
depth remain unmeasured. No workload result or MAPE selected the conclusion.

The source tree, build logs, binary, complete SASS, cubin ELF dump, stdout and
stderr are retained under:

```
$HOME/nvarchsim-cache-results-20260820/icache-line-granularity-20260821-agent-a/
```

## Instruction-cache level-latency limitation

A follow-up tried to separate a private instruction-cache hit from a hit in
the level shared by the four sub-cores. Eight warps first called the same 32
distinct approximately 8.3 KB bodies, a 265 KB walk beyond the measured
`(58.0, 66.3] KB` instruction-supply boundary. After all eight reached a CTA
barrier, warp 0 optionally called one tiny target. A second barrier then let
warp 0, warp 1 or warp 4 time a call to that target. A fourth point used slot
09 instead of slot 01 and assigned the warm call to warp 31; the 256-thread
CTA has only eight warps, so that predicate never executes.

CUDA 12.6 retained the 32 distinct body calls, both `BAR.SYNC` instructions,
and an identical timed instruction shape in all four sm_89 kernels: `CS2R`, a
return-PC `MOV`, `CALL.REL.NOINC`, the target's `MOV; RET`, then `CS2R`. The
same-warp, next-warp, warp-plus-four and nominally cold points all measured 56
cycles with zero spread in 15 repetitions.

That equality does not identify a cache hit latency. In the final SASS the
timed call is at `0x4d0` or `0x4f0` and its target is at `0x5b0` or `0x5d0`,
only 224 bytes ahead. The call sites occupy the block based at `0x480` and the
targets the block based at `0x580`, two 128-byte line indices later. That
placement does not construct an isolated cold target: forward sequential supply
can make the line available before the call. Its 56 cycles also do not reproduce
the earlier line probe's 70 cycles after warming `0x780` and jumping backward to
the target at `0x700`. The direction and preceding fetch state differ, so the
two results do not name the same cache path. The equality here cannot establish
a warp-to-sub-core map or separate the private L0, stream buffer and shared L1
paths. The available NCU `no_instruction` counter would aggregate the timed call
with the 265 KB eviction walk rather than isolate it, so no profile was collected
for this negative result.

The L0 way count currently has no independent documented source and is pending
replacement. The AD102 capacity evidence is now recorded separately in
`docs/validation/rtx4090-structural-baseline.md`; exact L0/L1I set mapping,
replacement and all hit/miss latencies remain open. No workload error was
consulted.

The attempted source, build logs, binary, complete SASS and all hardware output
are retained under:

```
$HOME/nvarchsim-cache-results-20260820/icache-level-latency-20260822-agent/
```

## Coalescing trace repair

The coalescing benchmark originally read a module-scope `__device__` array.
That address has no runtime allocation record, so all 262144 region lane
addresses were reported as unmapped and replay delivered zero of them. The
coalescer therefore received zero line requests for all three strides.

The row now uses the harness's existing runtime input allocation as the same
read-only, 16 KB working set. The final trace delivered 262144 lane addresses
at every point and produced the expected request counts:

```
point                accesses  lines requested  lines/access  hardware   model
coalescing_line01         8192             8192             1   47944.5   49161
coalescing_line08         8192            65536             8  146857.5  147977
coalescing_line32         8192           262144            32  541515.0  541193
```

No line size, port bandwidth, or memory latency changed. The final campaign,
using one binary for the hardware record and trace, measured, traced, and
replayed 69/69 points. Its per-point report is
`docs/validation/correlation-rtx4090.md`. MAPE changed from 57.86% before the
two trace repairs to 51.31% afterward as a downstream consequence; it was
neither the selection criterion nor an input to either repair.
