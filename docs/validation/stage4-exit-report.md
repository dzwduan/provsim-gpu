# Stage 4 exit measurement: one SM against 4090d, per mechanism

This is the report spec-00 section 10 gates. It states what the model reproduces
on the correlation target, what it does not, and where the difference goes. It is
produced from `tools/nvas-correlate`'s output over the acceptance set of
`docs/validation/measurements-sm89.md`; the tool's own file is the machine-readable
form and this document is the one that carries the reasoning.

Under DR-0003 no number here is a gate. What is gated is structural: this report
names every mechanism the model claims, every mechanism it declares unmodelled,
and every residual source, and it marks which mechanisms rest on DR-0009's
normative source and which rest on background. Sections 14, 15 and 12 are those
three obligations; sections 4 onwards are the measurement.

## 1. What a number in this report is

Every hardware figure is the difference of two in-kernel `clock64()` reads around
a region of one kernel, taken with one resident CTA, per DR-0006. Every model
figure is the engine cycle count of a replay of the same region of the same
kernel, sliced to the same two program counters. Neither is a kernel wall time,
neither is divided by an operation count before it is compared, and no figure in
this report is an average over a set except where it says so.

```
   microbench row .cu ──┬─> run on 4090d ──> two clock64() reads ──> hw interval
                        │                                              │
                        └─> run under tracer/nvbit ──> .nvtrc ─┐       │
                                                               │       │
                            nvas-sim (region.open_pc,          │       │
                            region.close_pc, config/*.txt) <───┘       │
                                     │                                 │
                                     └─> sim.cycles ─> nvas-correlate <┘
                                                              │
                                                              v
                                              per-mechanism table, distribution,
                                              Pearson r, MAPE, residual classes
```

The region is sliced in execution order and not in address order. A warp enters
the region at its first execution of `region.open_pc` and leaves it at its first
execution of `region.close_pc`; every row it executes in between is inside,
including rows whose program counter lies outside the two delimiters because the
compiler placed a called function's body after the second clock read. Slicing by
address window instead of by execution order is not a smaller error but a
different measurement: on `instruction_supply_32_blocks` it retained 2177 of the
545950 rows the hardware timed.

## 2. Conditions of the hardware measurement

```
target host         4090d (ada-d.example)
gpu                 NVIDIA GeForce RTX 4090 D
compute capability  8.9
clock behaviour     NOT LOCKED. nvidia-smi refused: the current user does not
                    have permission to change clocks for GPU 00000000:25:00.0
recorded at         2026-08-13T18:43:27
other part          a800 (NVIDIA A800-SXM4-80GB), compute capability 8.0, read
                    for the latency-provenance residual class only
points in the set   69, from 21 row kernels
points replayed     61
```

The clock lock failed for want of privilege in the container, and the figures are
published anyway because a `clock64()` interval is in SM clocks either way. What
the failed lock costs is stated rather than hidden: each row keeps 15 repetitions
and discards any whose achieved clock moved, and across the 69 points of this
record one repetition was discarded on that test, on `alu_latency_ffma`. The
recorded per-operation dispersion is what section 12's clock-behaviour class is
computed from, and it accounts for 19146.3 cycles of 7979751.0.

## 3. What is compared, and what is not

The comparison target is sm_89 only. `docs/validation/measurements-sm80.md` is
read for one purpose, the latency-provenance residual class of section 12, which
needs the same kernel's interval on the part the weaker-tagged parameters were
measured on. No figure in this report is an a800 figure.

## 4. Per-mechanism results

This is the result. One block per mechanism; the mechanism line is the row's own
statement of the single mechanism it isolates, and a point that does not isolate
one does not belong in the set. `tag` is the provenance of the parameter the
row's expected value rests on, so any point marked other than `ada-measured` is a
figure resting on a number not measured on this part; that marking is repeated
here at every point rather than collected in a footnote. `source` marks the
mechanism as resting on DR-0009's normative source, the MICRO 2025 core
dissection, or on background; section 14 gives the reason per mechanism.

### fixed-latency ALU latency — source: normative

a warp with one dependent chain and nothing else to issue starts its next
instruction only when the previous one has written back, so the interval between
two instructions of the same class is that class's issue-to-write-back latency.
spec-04 section 8.

```
point                          hw cycles  model cycles    rel err  tag
alu_latency_ffma                 67842.0       66257.0     -2.34%  paper-quoted
alu_latency_fadd                 67330.0       66255.0     -1.60%  paper-quoted
alu_latency_hadd2                67330.0       66255.0     -1.60%  paper-quoted
alu_latency_iadd3                34564.0       33489.0     -3.11%  assumed
```

### fixed-latency ALU throughput — source: normative

a pipe accepts one instruction every interval cycles, so a warp issuing
instructions of one class with no dependence between them is spaced by the pipe
and by nothing else. spec-04 section 8.

```
point                          hw cycles  model cycles    rel err  tag
alu_throughput_ffma              36369.0       35295.0     -2.95%  paper-quoted
alu_throughput_iadd3             36107.0       35103.0     -2.78%  paper-quoted
alu_throughput_mufu             268295.0      264410.0     -1.45%  assumed
```

### the asynchronous copy group counter — source: background

a warp tracks a bounded number of closed asynchronous copy groups and a wait
releases when at most its operand remain, so the operand decides how many copies
may be in flight and therefore what one copy costs. spec-05 section 5.

```
point                          hw cycles  model cycles    rel err  tag
async_group_wait0               112388.0      127438.0     13.39%  ampere-measured
async_group_wait1                58116.0       65998.0     13.56%  ampere-measured
async_group_wait3                30980.0       35296.0     13.93%  ampere-measured
async_group_wait7                23044.0       21494.0     -6.73%  assumed
```

### dependence through the barriers — source: normative

a variable-latency instruction carries no stall count, so its consumer waits on
the dependence counter the compiler assigned it, and a chain of loads whose
address is the previous load's returned value issues at the rate that counter is
released. spec-04 section 5.4 with spec-05 section 4.

```
point                          hw cycles  model cycles    rel err  tag
barrier_dependence_shared_32    196607.0      221390.0     12.61%  paper-quoted
barrier_dependence_global_64    294911.0      303311.0      2.85%  paper-quoted
```

### MMA and non-MMA co-issue — source: background

the tensor pipe and a fixed-latency pipe of the same sub-core both hold
instructions at once, so a non-matrix instruction issued while the tensor pipe is
busy costs the issue slot it takes and nothing more until those slots exceed the
matrix instruction's interval. spec-06 section 6.

```
point                          hw cycles  model cycles    rel err  tag
co_issue_ffma00                  65937.0       33263.0    -49.55%  ada-measured
co_issue_ffma04                  85462.0  not replayed         --  sass-derived
co_issue_ffma08                 118230.0  not replayed         --  sass-derived
```

### coalescing — source: normative

one warp-level global access is split into one request per line it touches, so
the cost of a load is the number of distinct lines its 32 lanes address once that
number exceeds the sub-core's own issue period. spec-05 section 3.

```
point                          hw cycles  model cycles    rel err  tag
coalescing_line01                47925.5  not replayed         --  paper-quoted
coalescing_line08               146881.0  not replayed         --  paper-quoted
coalescing_line32               541432.5  not replayed         --  paper-quoted
```

### the two constant L0 caches — source: background

the cache that serves a constant operand carried inside a fixed-latency
instruction is not the cache an LDC fills, so a line warmed through LDC and then
referenced as an immediate operand misses. spec-05 section 7.

```
point                          hw cycles  model cycles    rel err  tag
constant_l0_ldc_warm              2185.0        8779.0    301.78%  paper-quoted
constant_l0_imm_warm               511.0        8779.0   1618.00%  ada-measured
constant_l0_near                   128.0         859.0    571.09%  ada-measured
```

### the capacity of the two constant caches — source: background

a constant reference costs the referencing instruction's latency when the line is
in the L0 the immediate path reads, one miss penalty when it is only in the L1
constant cache, and both penalties when it is in neither. spec-05 section 7.

```
point                          hw cycles  model cycles    rel err  tag
constant_set_inside              26449.5       29135.0     10.15%  ada-measured
constant_set_edge24              27183.5       31247.0     14.95%  ada-measured
constant_set_edge32              27912.5       33359.0     19.51%  ada-measured
constant_set_between            422179.5      437327.0      3.59%  assumed
constant_set_outside           1125349.5     1165710.0      3.59%  assumed
```

### control-bit dependence — source: normative

the stall counter in the control bits is the producer latency minus the distance
the compiler scheduled, so a chain with more independent work in it issues at a
shorter cadence. spec-04 section 5.

```
point                          hw cycles  model cycles    rel err  tag
control_bits_chain1              67840.0       66255.0     -2.34%  sass-derived
control_bits_chain2              67591.0       66587.0     -1.49%  sass-derived
control_bits_chain3              67851.0       67009.0     -1.24%  sass-derived
control_bits_chain4              68886.0       68217.0     -0.97%  sass-derived
```

### divergence — source: normative structure, trace-supplied serialisation

a warp is one instruction stream, so lanes that take different paths execute
those paths one after another and every lane pays for the paths it is not on.
spec-04 section 10.

```
point                          hw cycles  model cycles    rel err  tag
divergence_way01                 35074.0       33489.0     -4.52%  ada-measured
divergence_way02                 67338.0       66263.0     -1.60%  ada-measured
divergence_way04                132876.0      131800.0     -0.81%  ada-measured
divergence_way08                275929.0      274142.0     -0.65%  ada-measured
```

### instruction supply — source: normative

a warp issues no faster than the front end delivers, so a body of independent
arithmetic whose static footprint outgrows a cache level costs the fill of that
level unless the stream buffer ahead of it covers the walk. spec-04 section 3.

```
point                          hw cycles  model cycles    rel err  tag
instruction_supply_1_block      658409.0      619752.0     -5.87%  paper-quoted
instruction_supply_4_blocks     625639.0      687800.0      9.94%  paper-quoted
instruction_supply_8_blocks     799405.0      814687.0      1.91%  paper-quoted
instruction_supply_12_blocks   1305459.5     1096816.0    -15.98%  paper-quoted
instruction_supply_16_blocks   1978878.5     1220366.0    -38.33%  paper-quoted
instruction_supply_32_blocks   2994296.0     1409369.0    -52.93%  paper-quoted
```

### matrix instruction interval source — source: background

a matrix instruction's initiation interval follows from its shape and from one
throughput rate per datatype and accumulate class, floored, rather than from the
opcode, so moving either term alone moves the interval by the amount that term
contributes. spec-06 section 5.

```
point                          hw cycles  model cycles    rel err  tag
interval_source_16816_f16       131099.0       65780.0    -49.82%  ada-measured
interval_source_1688_f32        131213.5       33301.0    -74.62%  ada-measured
```

### the cost of an asynchronous copy to the issuing warp — source: background

LDGSTS writes shared memory with no register destination, so it costs the issuing
warp an acceptance slot rather than its latency, and the latency is observable
only through a group wait. spec-05 section 5.

```
point                          hw cycles  model cycles    rel err  tag
ldgsts_latency                   58116.0       65998.0     13.56%  ampere-measured
ldgsts_interval                  17668.0       14582.0    -17.47%  ada-measured
```

### LDSM is a shared-memory access — source: background

LDSM reads its fragments through the shared memory bank array, so its cost is the
array's rate applied to the bytes the form moves and not a property of the tensor
unit. spec-05 section 6.

```
point                          hw cycles  model cycles    rel err  tag
ldsm_x1                          13328.0       14799.0     11.04%  ada-measured
ldsm_x2                          13820.0       14800.0      7.09%  ada-measured
ldsm_x4                          21980.0       14800.0    -32.67%  ada-measured
```

### mma initiation interval — source: background

the interval at which one warp can place HMMA.16816.F32 into its sub-core's
tensor pipe with no dependence between successive instructions. spec-06.

```
point                          hw cycles  model cycles    rel err  tag
mma_interval_16816_f32_w1       262277.5       65920.0    -74.87%  ada-measured
```

### register file bank conflict — source: normative

the two banks of the register file have one read port each, so the source
operands of one instruction that fall in the same bank are read one after another
and the instruction stream is spaced by the busiest bank. spec-04 section 7.

```
point                          hw cycles  model cycles    rel err  tag
rf_bank_one_register             35856.0       61740.0     72.19%  sass-derived
rf_bank_two_registers            35867.0       66670.0     85.88%  sass-derived
rf_bank_three_registers          48427.0       59289.0     22.43%  sass-derived
```

### register file cache — source: normative

the operand reuse structure in front of the banks holds the previous read of each
bank and operand position, so a source the compiler flagged as reused is
delivered without a port cycle and only the operands it does not cover reach the
file. spec-04 section 7.

```
point                          hw cycles  model cycles    rel err  tag
rf_cache_repeated                36110.0       35039.0     -2.97%  ada-measured
rf_cache_rotated                 48427.0       59289.0     22.43%  sass-derived
```

### shared memory bank conflict — source: background

shared memory is 32 banks of 4 bytes and a warp's access serialises into as many
phases as the largest group of lanes landing in one bank, so the cost of one load
is the conflict degree once it exceeds the sub-core's own issue period. spec-05
section 6.

```
point                          hw cycles  model cycles    rel err  tag
shared_bank_conflict_way01       70948.0       71661.0      1.00%  paper-quoted
shared_bank_conflict_way08      267812.0       71661.0    -73.24%  paper-quoted
shared_bank_conflict_way16      529956.0       71661.0    -86.48%  paper-quoted
shared_bank_conflict_way32     1054244.0       71661.0    -93.20%  paper-quoted
```

The four model figures are identical because the mechanism is unreachable from a
v1 container, not because the model computes a conflict-free result four times.
Section 16 states the evidence.

### the spin loop — source: normative mechanism, this project's policy

a warp waiting on another CTA's device-scope release polls until the store is
observable, so the iterations it runs are the wait divided by the period of its
poll loop and the period is the loop's own serial cost. spec-04 section 10.4.

```
point                          hw cycles  model cycles    rel err  tag
spinloop_wait_k32                 9683.5  not replayed         --  sass-derived
spinloop_wait_k128               36218.0  not replayed         --  sass-derived
spinloop_body_k128               46536.5  not replayed         --  sass-derived
```

### sub-core memory issue rate — source: normative

the sub-core sustains one memory instruction every four cycles through its own
address calculation, and the structures the four sub-cores share accept one
request every two cycles, so the period each sub-core sees depends on how many of
them are active. spec-04 section 9 with spec-05.

```
point                          hw cycles  model cycles    rel err  tag
subcore_memory_w1                70948.0       71661.0      1.00%  paper-quoted
subcore_memory_w2                71110.5      131321.0     84.67%  paper-quoted
subcore_memory_w3               103325.0      187709.0     81.67%  paper-quoted
subcore_memory_w4               134982.5      243440.0     80.35%  paper-quoted
```

### warp scheduling policy — source: normative

a sub-core issues one instruction per cycle from one of its eligible warps, so a
warp's own instruction rate is what one instruction occupies the sub-core for
multiplied by the number of warps competing for those slots, until that product
is shorter than the dependence it is waiting on. spec-04 section 4.

```
point                          hw cycles  model cycles    rel err  tag
warp_scheduling_w1               67917.0      225026.0    231.32%  ada-measured
warp_scheduling_w2               68503.0      445846.0    550.84%  ada-measured
warp_scheduling_w4              130943.0      875887.0    568.91%  sass-derived
warp_scheduling_w8              261001.5     1743649.0    568.06%  sass-derived
```

## 5. The three rows AC-3 rests on

Three rows of the acceptance set carry more than their own mechanism, because
each is the check on a claim the rest of the model is built on. They are named
here rather than left to be located in section 4.

Control-bit dependence. `control_bits_chain1` through `chain4` vary the number of
independent instructions the compiler could schedule between a producer and its
consumer, so the stall counter in the control bits changes and nothing else does.
This is the check on spec-04 section 5, which is the mechanism the whole model
depends on: without a hardware scoreboard, every dependence in this model is
resolved from those bits. The four points are within 2.34%, and the cadence
shortens in the direction and by the amount the control bits predict.

The spec-04 section 9 issue-rate table. `subcore_memory_w1` through `w4` add one
active sub-core at a time. The hardware reproduces the paper's table cell for
cell: 4.330, 4.340, 6.306 and 8.239 cycles per shared-memory load per warp
against the paper's 4, 4, 6 and 8. The model reproduces the first cell (4.374)
and misses the other three (8.016, 11.457, 14.858), so the table's distinctive
property, that a second active sub-core is free, is absent from the model.
Section 16 states what its own counters say about why.

The MMA interval sweep. `interval_source_16816_f16` and `interval_source_1688_f32`
move the shape and the datatype separately, and `mma_interval_16816_f32_w1`
measures the interval directly. This is the check on DR-0024's claim that the
interval follows from a per-datatype rate and the shape rather than from the
opcode. The model is short by 49.82%, 74.62% and 74.87%, all three in the same
direction.

## 6. Points the pipeline could not carry

A point that cannot be traced or cannot be replayed is a result of this exit
measurement and not an absence from it. All 69 points traced; 8 of them could not
be replayed. Each is here with the reason the run gave, and none is replaced by a
substitute kernel.

```
co_issue_ffma04           NVSUP-E-CONFIG-KEY-MISSING: the section 4 table has no
co_issue_ffma08           row for space 0, kind 0, width_log2 0
coalescing_line01
coalescing_line08
coalescing_line32

spinloop_wait_k32         NVSUP-E-CONFIG-KEY-MISSING: the section 4 table has no
spinloop_wait_k128        row for space 5, kind 4, width_log2 2
spinloop_body_k128
```

These are eight points but they are one gap, and an all-zero descriptor is
ambiguous between two faults that would mean very different things, so the gap is
identified here by name rather than left as eight diagnostics. The two candidates
are a section 4 table lacking a row for a descriptor the tracer legitimately
emits, which is a missing configuration row, and a tracer emitting a memory row
whose descriptor was never populated, which is a container defect and would mean
every point's trace-fidelity class in section 12 is understated.

It is the first. Both descriptors are populated deliberately and neither is a
default left in place.

The first five are `ULDC`. `tracer/host/opcode_table.cpp:125` classes it
`InstructionClass::Memory`, NVBit reports its space as `NONE` because it reads
the constant bank through the uniform datapath, and
`tracer/nvbit/static_pass.cu:387-389` then sets `access = AccessKind::None` and
`access_width_log2 = 0` on an explicit branch taken for exactly that case. The
row is Memory-class, so `src/model/sm_sub_core.cpp:18` routes it to the memory
queue and `LatencyTable::lookup` is asked for a row keyed on a space. It appears
inside these five regions and not the other sixteen because the compiler hoisted
it there: in `coalescing_line01` the region is [352, 1616) and the instruction is
`/*0630*/ ULDC.64 UR6, c[0x0][0x118]` at 1584, placed two instructions ahead of
the closing clock read.

The last three are `RED.E.ADD.STRONG.GPU` in generic space on a 32-bit operand,
which is space 5, kind 4, width_log2 2 — a fully populated descriptor produced by
the ordinary path. In `spinloop_wait_k32` the region is [928, 1456) and the
instruction is at 1296.

What both meet is a key space narrower than the descriptors reaching it.
`src/model/memory_latency.cpp:18-32` admits three spaces, three kinds and three
widths: global, shared and constant, where `Generic` and `Local` are folded onto
global; load, store and async_copy, with no row for `Atomic` or `Reduction`; and
32, 64 or 128 bits, with none for width_log2 0. The tracer's enums carry eight
spaces and six kinds. So `RED` fails on its kind alone, and `ULDC` fails on all
three fields at once, which is why its descriptor reads as zeros.

Neither is patched here. A new row in the section 4 table is a `plan-l3-memory`
parameter and it needs a measurement rather than a value; moving `ULDC` out of
`InstructionClass::Memory`, which is the other resolution and probably the right
one since the instruction reaches no memory structure the model has, is a
`plan-t-tracer` change. The eight points are reported as not replayed, the
mechanisms they isolate are unchecked against the model on this part, and
section 12's trace-fidelity class is not understated by them.

## 7. The corpus GEMM

`tracer/corpus/gemm.cu` is the one corpus program that is also a measurement. It
satisfies DR-0006's ground truth in the same way every microbench row does, by
reusing `microbench/harness.cuh` and `src/validate/` rather than a second copy of
that machinery: the interval is the difference of two in-kernel `clock64()` reads,
one resident CTA is forced by reserving more than half the SM's shared memory and
asserted at run time from `%smid`, the clock lock is attempted and its outcome
recorded, and the region's SASS is stored by the build that produced the binary
and read back through `validate::extract_sass_region`, which finds exactly two
`SR_CLOCKLO` reads and returns what lies between them.

```
region                  gemm_tile32, open_pc 768, close_pc 2320
region instructions     96 on sm_89, checked against the recorded count
shape                   1024 by 1024 by 1024, 32 by 32 tile, 1024 threads
operations              1024 multiply-accumulate per thread, 32 passes
co-residency            peak 1 CTA per SM, asserted at run time
numerical check         tile 0 against a host reference, maximum error 0.0
clock behaviour         not locked, driver refused for want of privilege
hardware interval       102897.3 cycles, median of 15 uninstrumented runs
model interval           89118.0 cycles
relative error           -13.39%
```

The instrumented run's own interval is 2.646e+07 cycles against 102897 for the
uninstrumented one, which is why the region declaration the container carries
names the field `run.interval_cycles` and states `run.instrumented`: the interval
a traced run measures is not a hardware figure and must not be read as one.

GEMM isolates no mechanism, and it is in this report for the opposite reason from
every row in section 4. It is the one point where the mechanisms are mixed in the
proportion a workload mixes them, and the -13.39% is therefore not attributable
to any one of them.

## 8. The distribution of per-kernel relative error

The per-kernel figures of section 4 are the result. This is their distribution,
which is the second thing about them.

```
points           61
minimum          -93.20%
lower quartile    -3.11%
median             1.00%
upper quartile    14.95%
maximum         1618.00%

within  1%        3 of 61
within  5%       22 of 61
within 10%       26 of 61
within 25%       39 of 61
within 50%       43 of 61
within 100%      54 of 61
beyond 100%       7 of 61
```

## 9. Correlation coefficient

Pearson r over the replayed points, model interval against hardware interval, in
cycles and undivided.

```
r                 0.7263 over 61 points
```

## 10. Mean absolute percentage error

Last, and never on its own.

```
MAPE             93.73% over 61 points
```

It is one number over a set whose points differ by four orders of magnitude in
interval length, so it weighs a 128-cycle row and a 1054244-cycle row equally and
says nothing about which mechanism moved. Two points of the constant-cache group,
whose intervals are 511 and 128 cycles, contribute more to it than the entire
shared-memory group.

## 11. Why no number here is placed beside MICRO 2025's 13.45%

The MICRO 2025 model reports 13.45% mean absolute percentage error on Ampere.
That figure and any figure in this report are not comparable, for three reasons
each of which is sufficient on its own.

They are different parts. Theirs is validated on Turing, Ampere and Blackwell;
this report's target is Ada, compute capability 8.9, which that paper does not
validate against.

They are different workloads. Theirs is a benchmark suite; section 4 above is a
set of single-mechanism microbenchmarks selected precisely because each isolates
one mechanism, which makes its error distribution wider by construction than a
suite whose kernels average many mechanisms together.

They are different trace pipelines. Theirs is its own; this one is the NVBit tool
of `tracer/nvbit/` writing the v1 container of spec-01, whose declared fidelity
limits are section 15's trace-fidelity row and section 16's shared-memory finding.

Section 10's number is therefore reported without a comparison rather than beside
one. For the record, the two places the requirement set quotes that figure give
different baselines for it: spec-04 section 1 quotes 13.45% against an Accel-Sim
baseline of 34.03% on an RTX A6000, and spec-07 section 8 quotes it against
29.38%. This report quotes neither baseline, because the comparison is not made.

## 12. Residual decomposition

The residual is the sum over the 61 replayed points of the absolute difference
between the model's interval and the hardware's, in cycles. The classes are
spec-07 section 5's closed list and nothing is added to it. Each class takes only
what its own evidence supports, capped by what is left of that point's own error.
The order in which they take is stated in `tools/nvas-correlate/correlate_run.cpp`
and it is the order in which the evidence bears on the point: clock behaviour and
address mapping are measured on the point itself, latency provenance is measured
on the same kernel on the other part, trace fidelity is a count of rows the region
executed and the container did not deliver converted at the issue floor of one per
cycle per warp, the declared-unmodelled rows have no derivable magnitude, and
`unattributed` is what is left. The check reconstructs the total by summing the
classes and by summing the per-point errors independently, and reports the drift
between the two.

```
class                                               cycles     share
latency provenance                                995573.4    12.48%
declared-unmodelled: spec-04 section 12                0.0     0.00%
declared-unmodelled: spec-05 section 12                0.0     0.00%
declared-unmodelled: spec-06 section 10                0.0     0.00%
address-mapping assumptions                            0.0     0.00%
trace fidelity                                     54084.0     0.68%
clock behaviour                                    19146.3     0.24%
unattributed                                     6910947.2    86.61%
                                          ----------------
sum of the classes                               7979751.0
residual, summed independently                   7979751.0
reconstruction drift                                  -0.0
```

`unattributed` is 86.61% of the residual, and the plain reading of that is the
one to take: this model does not account for most of its own error. The five
named classes together explain 13.39% of the difference between the model and the
hardware, and the remaining 6910947.2 cycles are a difference nobody here can
assign to a declared cause. That is a Stage 4 MVP result rather than a defect in
the decomposition, and what it is worth as a Stage 4 exit is not this report's to
decide.

Three quarters of `unattributed` is in two mechanism groups, warp scheduling and
sub-core memory issue rate, and section 16 states what is known about both,
including which of the model's own counters locate it. Nothing was moved out of
`unattributed` into a named class on the strength of that knowledge, and the class
was not shrunk. An amount that cannot be separated from the rest of a point's
error is not a measurement of the class it resembles, and a residual class
invented to absorb a specific discrepancy is forbidden: the list above is
spec-07 section 5's and it is closed.

The three declared-unmodelled rows are zero and are not empty. No row of the
acceptance set isolates a declared-unmodelled mechanism — a row that did would
fail AC-3, which requires each row to isolate one mechanism the model has — so
there is no point whose error is a measurement of one of those lists. Where such
a mechanism is reached by a row, its magnitude is not separable from the rest of
that row's error.

## 13. Address-mapping sensitivity

spec-07 section 5 attaches a procedure to this class: run the correlation twice
under two declared A1 hashes and report the delta. If the delta is comparable to
the residual, the hash is a first-order parameter and the model owes a
measurement rather than a declaration.

The procedure was run and it cannot be completed at Stage 4.
`config/run_sm89_stage4_a1packed.txt` selects `memory.a1.hash = packed_logical`
and all 69 replays under it fail identically:

```
NVSIM-E-FIDELITY-UNAVAILABLE: memory.a1.hash selects packed_logical, which needs
each allocation's base and length. spec-00 section 5.4 gives this layer an
allocation identifier and an offset and no allocation table, so the mapping
cannot be evaluated below this seam
```

```
points under both hashes   0 of 61 replayed
summed movement            0.0 cycles
residual                   7979751.0 cycles
outcome                    not measured, for the structural reason below
```

Zero of 69 under the second run file against 61 of 69 under the first has the
same shape a broken run file would have, and a hash choice changes which
addresses map where rather than whether a container can be replayed at all, so
the two were separated before this was reported. It is not a duplicate key:
`support::load_config` makes a key defined in two files an error naming both,
which is why the second run file replaces the base rather than augmenting it, and
`run_sm89_stage4_a1packed.txt` is otherwise selection for selection the same
file. Running one point by hand under each settles it directly — the same
container replays under the base run file and refuses under a1packed, and the
refusal arrives before any row is delivered, from `read_line_mapping` at
`src/model/memory_params.cpp:52-63`, which is parameter load. So the ablation is
refused by the model where it is asked for the mapping, and not by the container,
the region or the run file.

The reason it is refused is structural, and it is the seam rather than the model:
`packed_logical` places allocations end to end and therefore needs each
allocation's base and length, spec-00 section 5.4 gives this layer an allocation
identifier and an offset, and there is no allocation table below the memory seam
for the mapping to read. Measuring A1 sensitivity requires either an allocation
table on that seam or a second declared hash expressible in
allocation-and-offset terms. Neither is a Stage 4 change and neither is attempted
here.

What follows for this report is that the sensitivity is unmeasured and not zero.
The address-mapping class of section 12 is 0.0 cycles because no delta was
obtained, not because the assumption was shown to be free, and this report makes
no claim either way about whether A1 is a first-order parameter. The alternative
that would have produced a number — approximating `packed_logical` with the
mapping the coalescer already implements — would report a delta of zero for two
runs that were the same run, which is the one outcome that would make the
procedure say something false. The second hash was declared through a run file
rather than by editing `config/memory_structure.txt`, so no model parameter was
changed to obtain this outcome.

## 14. Every mechanism this model claims

spec-00 section 6.1 is the modelled side of DR-0003's structural gate, written
before the fact so that a report cannot satisfy the gate with a list assembled
after it. This is that list, with the row of the acceptance set that isolates each
mechanism and the source marking DR-0009 requires.

```
mechanism                          owner     isolated by            source
---------------------------------  --------  ---------------------  -----------
instruction supply                 04 s.3    instruction_supply_*   normative
warp scheduling, CGGTY             04 s.4    warp_scheduling_*      normative
control-bit dependences [MVP]      04 s.5    control_bits_*,        normative
                                             barrier_dependence_*
fixed-latency pipes and intervals  04 s.8    alu_latency_*,         normative
                                             alu_throughput_*
register file banking and the RFC  04 s.7    rf_bank_*, rf_cache_*  normative
divergence accounting [MVP]        04 s.10   divergence_way*        normative
                                                                    structure
spinloop partial execution [MVP]   04 s.10   spinloop_* (not        normative
                                             replayed)              mechanism
sub-core memory queue              04 s.9    subcore_memory_*       normative
coalescing and the PRT             05 s.3    coalescing_* (not      normative
                                             replayed)
L1 data cache and shared memory    05 s.6    shared_bank_*, ldsm_*  background
the two constant caches            05 s.7    constant_l0_*,         background
                                             constant_set_*
async copy and its group counter   05 s.5    async_group_*,         background
                                             ldgsts_*
L2 partitions and DRAM             05 s.8    none: declared         background
                                             unavailable, Stage 6
HMMA interval and latency [MVP]    06 s.5    mma_interval_*,        background
                                             interval_source_*
MMA and non-MMA co-issue           06 s.8    co_issue_* (not        background
                                             replayed)
tensor operand supply and reuse    06 s.6-7  interval_source_*      background
CTA allocation, grid scheduling    00 s.5.4  none: Stage 6, no      background
                                             spec owns the detail
```

The source column is not an opinion. `normative` means the owning spec is written
from DR-0009's normative source, "Dissecting and Modeling the Architecture of
Modern GPU Cores" (MICRO 2025), read directly: spec-04 section 1 states that of
itself and marks its exceptions, and spec-05 section 1 adopts the paper's
sub-core-to-shared boundary. `background` means it does not. The three
`background` markings in spec-06 are the paper's own doing: spec-06 section 1
records that DR-0009's source states only that it implements a variable-latency
model depending on operand types and sizes and publishes no tensor table, so
every tensor number here is this project's own silicon measurement, recorded in
`docs/evidence/evidence-mma-measured.md`. The memory rows marked `background`
rest on this project's microbenchmarks and on vendor documentation.

Two rows carry a split marking. Divergence accounting has normative structure —
a mask with fewer than 32 lanes set costs the same issue slot as a full mask, and
lane count reaches only coalescing — and its serialisation comes from the trace
rather than from either source, because the model holds no reconvergence stack.
Spinloop partial execution is a normative mechanism whose policy is this
project's construction: `OperandDrivenPolicy` ends a wait when the simulated
release is observed, and that is a decision spec-04 section 10.4 states rather
than one the paper supplies.

Four mechanisms in this list are unchecked against this model on this part,
because the rows that isolate them are among the eight of section 6: coalescing,
MMA and non-MMA co-issue, spinloop partial execution, and, at Stage 4, L2
partitions and DRAM, which is declared unavailable and belongs to Stage 6.

## 15. Every mechanism this model declares unmodelled

The three closed lists, quoted rather than paraphrased so that a residual can be
attributed to one of them rather than discovered as a surprise. Each has its own
row in section 12.

spec-04 section 12, the SM core:

```
no operand collector, because the hardware has none
no hardware scoreboard; dependences are resolved from control bits only, and a
  trace whose static instructions lack control bits is refused rather than
  simulated less accurately
no branch prediction and no fetch-directed prefetching
no separate modelling of the register file's write-port contention; the write
  port exists in the structure and is not contended for
no instruction cache coherence, no I-cache invalidation, no self-modifying code
the B registers are state and never a scarce resource, so a kernel whose
  divergence depth exceeds the hardware's reconvergence resources would behave
  differently on hardware and this model would not show it
no memory-consistency model; visibility is total at the simulated completion
  cycle and fences are charged without ordering anything
```

spec-05 section 12, the memory hierarchy:

```
no physical address translation, no TLB, no page walk; a workload whose
  performance is TLB-bound is outside this model's reach
no DRAM banks, rows or scheduling; bandwidth and latency only
no cache coherence between SMs beyond L2 inclusion, no L1 invalidation traffic,
  no modelling of CCTL beyond its issue cost
no memory-side compression, no L2 residency control, no modelling of .LTC128B
  or the eviction-policy modifiers; they are decoded and counted so a workload
  relying on them is identifiable, and they do not change timing
no sector-level tracking within a line; a 128-byte line is fetched whole
```

spec-06 section 10, the tensor pipe:

```
no internal datapath: no dot-product units, no multiply-then-accumulate stages,
  no per-threadgroup operand buffers, no shared B buffer
no operand-to-thread fragment map; the trace carries the registers the hardware
  used, so the mapping is already applied
no sparse MMA, no BMMA, no wgmma, no tensor memory
no numerics; the pipe produces timing, not values
```

Two of these are reached by rows in section 4 and their contribution cannot be
separated from the rest of those rows' error, which is why section 12's three
declared-unmodelled rows are zero: the absent write-port contention is reached by
`rf_bank_*`, and the absent memory-consistency model is reached by the spinloop
rows, which did not replay.

## 16. Findings kept rather than fitted

Each of these is a place the model and the hardware disagree. None of them was
closed by changing a parameter. No parameter file this dispatch does not own was
edited, and no parameter in any file was moved to reduce an error in this report.

The four sub-cores contend in the model for something they do not share on
silicon. This is the largest single error in the set and it is not the arbiter
policy the row's name suggests. The same dependent FFMA chain, run by one warp
and by four warps one per sub-core, costs the hardware the same interval and
costs the model 3.40 times more:

```
                              hardware   model     ratio to the 1-warp case
                                                   hardware      model
alu_latency_ffma, 1 warp       67842.0   66257.0      1.00        1.00
warp_scheduling_w1, 4 warps    67917.0  225026.0      1.001       3.40
```

spec-04 section 1 records the four-independent-sub-cores claim as confirmed on
silicon, 21 of 21 rows on both parts. The model does not reproduce it. Its own
counters put the wait in instruction delivery rather than in issue arbitration:
`sm.issue.blocked.buffer_empty` is 202 warp-cycles on the one-warp point and
256629 on the four-warp point, and `sm.issue.cycles_no_eligible_warp` reaches
6081255 of 6974596 sub-core-cycles, 87.2%, at `warp_scheduling_w8`. The model's
cost per issued row is flat across the sweep — 3.28, 3.25, 3.19, 3.18 cycles at
1, 2, 4 and 8 warps per sub-core — so each added warp costs a full serial share
rather than filling an idle slot. The same defect is what `subcore_memory_w2`
through `w4` measure at 80% to 85%: the model's per-row cost there is 3.82, 3.64
and 3.54 cycles, in the same band. Together these two groups are about three
quarters of the residual of section 12.

The shared-memory bank conflict mechanism is unreachable from a v1 container.
`shared_bank_conflict_way01`, `way08`, `way16` and `way32` all replay to exactly
71661 cycles while the hardware goes from 70948 to 1054244. The model computes
`shared_conflict_degree` from the per-lane addresses of the access, and
`delivery.lane_addresses_delivered` is 0 on every shared-memory row, so the degree
is never computed and every shared access is charged the conflict-free row of
spec-05 section 4. This is declared behaviour and not a defect: the tracer
captures lane addresses only for Global and Generic space, because a shared or
local address is in no allocation and spec-01 section 4.4 has no way to write one
down. The consequence is that spec-05 section 6's mechanism cannot be checked
against hardware through this container at all, and that `ldsm_x4`'s -32.67% has
the same cause. It is a trace-fidelity limit, but its magnitude cannot be derived
without assuming the conflict degree the container omits, so it stays in
`unattributed` rather than being placed in section 12's trace-fidelity class.

The instruction supply model is short by half at 32 blocks and correct at 8. The
sweep runs -5.87%, +9.94%, +1.91%, -15.98%, -38.33%, -52.93% as the static
footprint grows. The model's own fetch counters show the miss counts rising as
expected — 81 L1 misses at one block and 56416 at 32 — so the miss is detected
and the penalty is too small. Closing the 32-block point would take 28.1 more
cycles per L1 instruction miss. That number is stated here as the size of the gap
and was not applied: `sm.icache.l1.miss_latency` is 200 and carries the `assumed`
tag, and moving an assumed parameter to close the point it is measured against is
the fitted parameter this plan forbids as a hard rule.

The register file bank conflict rows are 22% to 86% high. `rf_bank_one_register`
and `rf_bank_two_registers` measure 35856 and 35867 on hardware and 61740 and
66670 in the model, so the model charges bank cycles the hardware does not pay.
The expected values these rows are compared against carry the `sass-derived` tag,
which DR-0024 demoted for the specific reason that a compiler's schedule is not a
bound on what the hardware sustains, and this is a second instance of that.

The two constant L0 caches produce the largest relative errors in the set and the
smallest absolute ones. `constant_l0_near` is 128 hardware cycles against 859 in
the model and `constant_l0_imm_warm` is 511 against 8779. Both rows are shorter
than a single miss penalty, so the model's constant-miss path is being entered
where the hardware's is not. Their contribution to the residual of section 12 is
9109 cycles of 7979751.

The tensor pipe is uniformly fast by a factor near two. `interval_source_16816_f16`
is -49.82%, `interval_source_1688_f32` is -74.62% and `mma_interval_16816_f32_w1`
is -74.87%. All three expected values are `ada-measured` and recorded in
`docs/evidence/evidence-mma-measured.md`, so this is not an Ampere figure carried
across a boundary; it is the model applying a measured rate to a shape and
arriving at less than the measurement. spec-06 section 5 owns the rate rule and
this report does not change it.

The measured spin period is 7.0 to 9.5 times the schedule the compiler was built
around, on both parts:

```
row                    part    measured period   expected period   ratio  tag
spinloop_wait_k32      4090d      282.365 cyc       40 cyc          7.06  ada
spinloop_wait_k128     4090d      279.042 cyc       40 cyc          6.98  ada
spinloop_body_k128     4090d      359.094 cyc      112 cyc          3.21  ada
spinloop_wait_k32      a800       379.102 cyc       40 cyc          9.48  ampere
spinloop_wait_k128     a800       378.076 cyc       40 cyc          9.45  ampere
spinloop_body_k128     a800       456.620 cyc      112 cyc          4.08  ampere
```

The expected column is `sass-derived`, the control-bit schedule summed along the
region, and it is what the model charges per poll iteration. The spin's duration
is not the problem: `config/run_sm89_stage4.txt` line 56 selects
`sm.spinloop.kind = operand_driven`, so the live path is `OperandDrivenPolicy`,
which ends the wait at `src/model/sm_spinloop.cpp:64` when `observe_release`
reports the store visible, and that ends it at the right time. What is wrong is
the work issued inside the window: at 7.0 to 9.4 times the rate, a window of the
right duration is filled with 7.0N to 9.4N iterations where the hardware ran N.

That has a sharp consequence rather than a diffuse one.
`sm.spinloop.extra_iteration_bound` is 1024, and it bounds iterations past the
traced count, so an extra count of 6.0N to 8.4N means a traced spin of more than
roughly 120 to 170 iterations does not produce a wrong number — it fails the run
outright with `NVSIM-E-SPINLOOP-UNRELEASED`. The three spin rows of this set are
below that and would not have hit it; a workload that waits longer would.

This is reported and not fixed. The period is a memory latency the model does not
have a class for, and adding one is a spec-05 section 4 scope change rather than
task14 work.

No Stage 4 correlation workload spins. All 61 replayed points report
`sm.spinloop.region_count = 0`, and so does the GEMM container. The only rows in
the set that spin are the three spinloop rows, and those are among the eight that
did not replay. The finding above therefore rests entirely on the hardware
measurement and on the model's declared per-iteration cost, and no figure in
sections 4 through 12 depends on it.

## 17. The Rodinia reduction

spec-00 section 10 names three validation sets and this report covers one and a
half of them: the microbenchmarks in full, and GEMM as a single point. Rodinia is
not in it.

That is a reduction against a stated user preference and it is recorded here
rather than in a footnote. Most Rodinia kernels cannot be reduced to a single
resident CTA, so DR-0006's ground truth — the difference of two `clock64()` reads
around a region with one CTA on the SM — does not apply to them. Correlating
against them would mean correlating against a different and weaker measurement,
whose limitations would then have to be restated wherever the figure appeared,
and it would put the model's CTA scheduler into a number that is meant to measure
one SM's timing. `plan-l4-validation` therefore makes Rodinia a Stage 6 set, and
Stage 6 is FUT-1. What the deferral costs is the workload-shaped behaviour that
no microbenchmark produces, which is the set against which a residual list would
normally be written; the residual list of section 12 is written against
microbenchmarks and GEMM instead, and its `unattributed` share should be read
with that in mind.

## 18. What rests on a parameter not measured on this part

The provenance census over the composed configuration, from the tags the
parameters carry rather than from a list kept beside them.

```
ada-measured            23 parameters
ampere-measured         28 parameters
assumed                 31 parameters
paper-quoted             8 parameters
sass-derived             1 parameter
```

Twenty-three of 91 parameters are measured on the correlation target. Sixty-eight
are not, and every point in section 4 states its own tag at the point it is
quoted. The largest single block of these is spec-05 section 4's latency table,
which is Ampere-measured in full; spec-05 section 14 names re-measuring it on
4090d as the highest-value outstanding item, and that judgement is unchanged by
this report.

The `sass-derived` tag carries no bound at all, per DR-0024, and two groups in
section 4 are compared against `sass-derived` expected values: the register file
bank conflict rows and two of the four warp scheduling rows. Their errors are
errors against a compiler's schedule, not against a hardware bound.

## 19. What this report does not contain

The Accel-Sim simulation-rate comparison of `plan-master` AC-6 is not here. The
tracing throughput half of AC-6 is not here. The trace-size figure of AC-6 is not
here either: GEMM's container would give one, but AC-6 requires it reported on an
irregular-access kernel first and a GEMM second, each with its numerator and its
denominator, and a GEMM-only figure is the one form that criterion forbids. The
whole of AC-6 is therefore left to the task that owns it rather than half-answered
here.

All four references above are `plan-master`'s numbering, where AC-6 is the Stage
5 exit and the rate comparison is one of its rows. The rate comparison read AC-5
before, which is its number in `plan-l4-validation` and not in the plan the rest
of this paragraph counts in — the sentence below it, which leaves the whole of
AC-6 to one task, is only true in `plan-master`'s. Both plans number these
criteria and neither numbering is wrong on its own, so the plan is named here
rather than the number changed silently.

No accuracy threshold and no speed threshold appears in this report as a pass
condition, per DR-0003. No parameter was fitted. Nothing in section 16 was closed
by moving a number.
