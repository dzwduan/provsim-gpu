# Stage 4 correlation: one region, two clocks

Produced by tools/nvas-correlate. Every hardware figure is the difference of two
in-kernel clock64() reads around a region, from $HOME/nvarchsim-align-results-20260820/measurements-rtx4090-final.md. Every
model figure is the engine cycle count of a replay of the same region of the same
container, sliced to the same two program counters, from $HOME/nvarchsim-align-results-20260820/campaign-rtx4090-final.
Neither is a kernel wall time and neither is divided before it is compared.

```
target host         ada-01-4090 (ada-01.example)
gpu                 NVIDIA GeForce RTX 4090
compute capability  8.9
clock behaviour     not locked: nvidia-smi refused (The current user does not have permission to change clocks for GPU 00000000:01:00.0.
Terminating early due to previous errors.)
recorded at         2026-08-20T03:42:45
other part          a800 (ampere.example) (NVIDIA A800-SXM4-80GB), read for the latency-provenance class only
points in the set   69
points replayed     69
```

## Per-mechanism results

One block per row of the acceptance set. The mechanism line is the row's own
statement of the single mechanism it isolates; a point that does not isolate one
does not belong in the set. `tag` is the provenance of the parameter the row's
expected value rests on, so a point marked anything but ada-measured is a figure
resting on a number not measured on this part.

### fixed-latency ALU latency

mechanism: a warp with one dependent chain and nothing else to issue starts its next instruction only when the previous one has written back, so the interval between two instructions of the same class is that class's issue-to-write-back latency
owning spec: spec-04 section 8

```
point                          hw cycles  model cycles    rel err  tag
alu_latency_ffma                 67842.0       66257.0     -2.34%  paper-quoted
alu_latency_fadd                 67330.0       66255.0     -1.60%  paper-quoted
alu_latency_hadd2                67330.0       66255.0     -1.60%  paper-quoted
alu_latency_iadd3                34564.0       33489.0     -3.11%  assumed
```

### fixed-latency ALU throughput

mechanism: a pipe accepts one instruction every interval cycles, so a warp issuing instructions of one class with no dependence between them is spaced by the pipe and by nothing else
owning spec: spec-04 section 8

```
point                          hw cycles  model cycles    rel err  tag
alu_throughput_ffma              36391.0       35295.0     -3.01%  paper-quoted
alu_throughput_iadd3             36107.0       35103.0     -2.78%  paper-quoted
alu_throughput_mufu             268296.0      264410.0     -1.45%  assumed
```

### the asynchronous copy group counter

mechanism: a warp tracks a bounded number of closed asynchronous copy groups and a wait releases when at most its operand remain, so the operand decides how many copies may be in flight and therefore what one copy costs
owning spec: spec-05 section 5

```
point                          hw cycles  model cycles    rel err  tag
async_group_wait0               112388.0      127438.0     13.39%  ampere-measured
async_group_wait1                58116.0       65998.0     13.56%  ampere-measured
async_group_wait3                30980.0       35296.0     13.93%  ampere-measured
async_group_wait7                23044.0       21494.0     -6.73%  assumed
```

### dependence through the barriers

mechanism: a variable-latency instruction carries no stall count, so its consumer waits on the dependence counter the compiler assigned it, and a chain of loads whose address is the previous load's returned value issues at the rate that counter is released
owning spec: spec-04 section 5.4 with spec-05 section 4

```
point                          hw cycles  model cycles    rel err  tag
barrier_dependence_shared_32      196607.0      221390.0     12.61%  paper-quoted
barrier_dependence_global_64      294911.0      303311.0      2.85%  paper-quoted
```

### MMA and non-MMA co-issue

mechanism: the tensor pipe and a fixed-latency pipe of the same sub-core both hold instructions at once, so a non-matrix instruction issued while the tensor pipe is busy costs the issue slot it takes and nothing more until those slots exceed the matrix instruction's interval
owning spec: spec-06 section 6

```
point                          hw cycles  model cycles    rel err  tag
co_issue_ffma00                  65937.0       65779.0     -0.24%  ada-measured
co_issue_ffma04                  85473.5       77532.0     -9.29%  sass-derived
co_issue_ffma08                 118301.5      114234.0     -3.44%  sass-derived
```

### coalescing

mechanism: one warp-level global access is split into one request per line it touches, so the cost of a load is the number of distinct lines its 32 lanes address once that number exceeds the sub-core's own issue period
owning spec: spec-05 section 3

```
point                          hw cycles  model cycles    rel err  tag
coalescing_line01                47944.5       49161.0      2.54%  paper-quoted
coalescing_line08               146857.5      147977.0      0.76%  paper-quoted
coalescing_line32               541515.0      541193.0     -0.06%  paper-quoted
```

### the two constant L0 caches

mechanism: the cache that serves a constant operand carried inside a fixed-latency instruction is not the cache an LDC fills, so a line warmed through LDC and then referenced as an immediate operand misses
owning spec: spec-05 section 7

```
point                          hw cycles  model cycles    rel err  tag
constant_l0_ldc_warm              2198.0        8779.0    299.41%  paper-quoted
constant_l0_imm_warm               515.0        8779.0   1604.66%  ada-measured
constant_l0_near                   128.0         859.0    571.09%  ada-measured
```

### the capacity of the two constant caches

mechanism: a constant reference costs the referencing instruction's latency when the line is in the L0 the immediate path reads, one miss penalty when it is only in the L1 constant cache, and both penalties when it is in neither
owning spec: spec-05 section 7

```
point                          hw cycles  model cycles    rel err  tag
constant_set_inside              26484.0       29135.0     10.01%  ada-measured
constant_set_edge24              27232.5       31247.0     14.74%  ada-measured
constant_set_edge32              27973.5       33359.0     19.25%  ada-measured
constant_set_between            423351.5      437327.0      3.30%  assumed
constant_set_outside           1129479.5     1165710.0      3.21%  assumed
```

### control-bit dependence

mechanism: the stall counter in the control bits is the producer latency minus the distance the compiler scheduled, so a chain with more independent work in it issues at a shorter cadence
owning spec: spec-04 section 5

```
point                          hw cycles  model cycles    rel err  tag
control_bits_chain1              67840.0       66255.0     -2.34%  sass-derived
control_bits_chain2              67591.0       66587.0     -1.49%  sass-derived
control_bits_chain3              67851.0       67009.0     -1.24%  sass-derived
control_bits_chain4              68941.5       68217.0     -1.05%  sass-derived
```

### divergence

mechanism: a warp is one instruction stream, so lanes that take different paths execute those paths one after another and every lane pays for the paths it is not on
owning spec: spec-04 section 10

```
point                          hw cycles  model cycles    rel err  tag
divergence_way01                 35074.0       33489.0     -4.52%  ada-measured
divergence_way02                 67338.0       66263.0     -1.60%  ada-measured
divergence_way04                132876.0      131800.0     -0.81%  ada-measured
divergence_way08                275929.0      274142.0     -0.65%  ada-measured
```

### instruction supply

mechanism: a warp issues no faster than the front end delivers, so a body of independent arithmetic whose static footprint outgrows a cache level costs the fill of that level unless the stream buffer ahead of it covers the walk
owning spec: spec-04 section 3

```
point                          hw cycles  model cycles    rel err  tag
instruction_supply_1_block      658409.0      619752.0     -5.87%  paper-quoted
instruction_supply_4_blocks      625639.0      687800.0      9.94%  paper-quoted
instruction_supply_8_blocks      805588.0      814687.0      1.13%  paper-quoted
instruction_supply_12_blocks     1315824.0     1096816.0    -16.64%  paper-quoted
instruction_supply_16_blocks     1991776.0     1220366.0    -38.73%  paper-quoted
instruction_supply_32_blocks     3032320.5     1409369.0    -53.52%  paper-quoted
```

### matrix instruction interval source

mechanism: a matrix instruction's initiation interval follows from its shape and from one throughput rate per datatype and accumulate class, floored, rather than from the opcode, so moving either term alone moves the interval by the amount that term contributes
owning spec: spec-06 section 5

```
point                          hw cycles  model cycles    rel err  tag
interval_source_16816_f16       131099.0      131319.0      0.17%  ada-measured
interval_source_1688_f32        131215.0      131461.0      0.19%  ada-measured
```

### the cost of an asynchronous copy to the issuing warp

mechanism: LDGSTS writes shared memory with no register destination, so it costs the issuing warp an acceptance slot rather than its latency, and the latency is observable only through a group wait
owning spec: spec-05 section 5

```
point                          hw cycles  model cycles    rel err  tag
ldgsts_latency                   58116.0       65998.0     13.56%  ampere-measured
ldgsts_interval                  17668.0       14582.0    -17.47%  ada-measured
```

### LDSM is a shared-memory access

mechanism: LDSM reads its fragments through the shared memory bank array, so its cost is the array's rate applied to the bytes the form moves and not a property of the tensor unit
owning spec: spec-05 section 6

```
point                          hw cycles  model cycles    rel err  tag
ldsm_x1                          13328.0       14799.0     11.04%  ada-measured
ldsm_x2                          13820.0       14800.0      7.09%  ada-measured
ldsm_x4                          21980.0       14800.0    -32.67%  ada-measured
```

### mma initiation interval

mechanism: the interval at which one warp can place HMMA.16816.F32 into its sub-core's tensor pipe with no dependence between successive instructions
owning spec: spec-06

```
point                          hw cycles  model cycles    rel err  tag
mma_interval_16816_f32_w1       262277.5      262478.0      0.08%  ada-measured
```

### register file bank conflict

mechanism: the two banks of the register file have one read port each, so the source operands of one instruction that fall in the same bank are read one after another and the instruction stream is spaced by the busiest bank
owning spec: spec-04 section 7

```
point                          hw cycles  model cycles    rel err  tag
rf_bank_one_register             35856.0       61740.0     72.19%  sass-derived
rf_bank_two_registers            35867.0       66670.0     85.88%  sass-derived
rf_bank_three_registers          48427.0       59289.0     22.43%  sass-derived
```

### register file cache

mechanism: the operand reuse structure in front of the banks holds the previous read of each bank and operand position, so a source the compiler flagged as reused is delivered without a port cycle and only the operands it does not cover reach the file
owning spec: spec-04 section 7

```
point                          hw cycles  model cycles    rel err  tag
rf_cache_repeated                36110.0       35039.0     -2.97%  ada-measured
rf_cache_rotated                 48427.0       59289.0     22.43%  sass-derived
```

### shared memory bank conflict

mechanism: shared memory is 32 banks of 4 bytes and a warp's access serialises into as many phases as the largest group of lanes landing in one bank, so the cost of one load is the conflict degree once it exceeds the sub-core's own issue period
owning spec: spec-05 section 6

```
point                          hw cycles  model cycles    rel err  tag
shared_bank_conflict_way01       70948.0       71661.0      1.00%  paper-quoted
shared_bank_conflict_way08      267812.0       71661.0    -73.24%  paper-quoted
shared_bank_conflict_way16      529956.0       71661.0    -86.48%  paper-quoted
shared_bank_conflict_way32     1054244.0       71661.0    -93.20%  paper-quoted
```

### the spin loop

mechanism: a warp waiting on another CTA's device-scope release polls until the store is observable, so the iterations it runs are the wait divided by the period of its poll loop and the period is the loop's own serial cost
owning spec: spec-04 section 10.4

```
point                          hw cycles  model cycles    rel err  tag
spinloop_wait_k32                 9949.0        2037.0    -79.53%  sass-derived
spinloop_wait_k128               37082.0        7125.0    -80.79%  sass-derived
spinloop_body_k128               47390.5       16922.0    -64.29%  sass-derived
```

### sub-core memory issue rate

mechanism: the sub-core sustains one memory instruction every four cycles through its own address calculation, and the structures the four sub-cores share accept one request every two cycles, so the period each sub-core sees depends on how many of them are active
owning spec: spec-04 section 9 with spec-05

```
point                          hw cycles  model cycles    rel err  tag
subcore_memory_w1                70948.0       71661.0      1.00%  paper-quoted
subcore_memory_w2                71102.0       71663.0      0.79%  paper-quoted
subcore_memory_w3               103331.0      103921.0      0.57%  paper-quoted
subcore_memory_w4               134992.0      136179.0      0.88%  paper-quoted
```

### warp scheduling policy

mechanism: a sub-core issues one instruction per cycle from one of its eligible warps, so a warp's own instruction rate is what one instruction occupies the sub-core for multiplied by the number of warps competing for those slots, until that product is shorter than the dependence it is waiting on
owning spec: spec-04 section 4

```
point                          hw cycles  model cycles    rel err  tag
warp_scheduling_w1               67926.0       66257.0     -2.46%  ada-measured
warp_scheduling_w2               68510.0       66773.0     -2.54%  ada-measured
warp_scheduling_w4              130941.0      133948.0      2.30%  sass-derived
warp_scheduling_w8              261000.5      267677.0      2.56%  sass-derived
```

## Points the pipeline could not carry

A point that cannot be traced or cannot be replayed is a result of the exit
measurement and not an absence from it. Each is here with the reason the run
gave, and none of them is replaced by a substitute kernel.

```
every point of the set replayed
```

## The distribution of per-kernel relative error

The per-kernel figures above are the result. This is their distribution, which is
the second thing about them, and the two aggregate figures below are the third and
the fourth. None of the four is a gate: DR-0003 makes the gate structural.

```
points           69
minimum          -93.20%
lower quartile   -3.01%
median           -0.06%
upper quartile   7.09%
maximum          1604.66%

within  1%       11 of 69
within  5%       37 of 69
within 10%       42 of 69
within 25%       55 of 69
within 50%       57 of 69
within 100%       66 of 69
beyond 100%      3 of 69
```

## Correlation coefficient

Pearson r over the replayed points, model interval against hardware interval, in
cycles and undivided.

```
r                0.8991 over 69 points
```

## Mean absolute percentage error

Last, and never on its own. It is one number over a set whose points differ by
four orders of magnitude in interval length, so it weighs a 4-cycle row and a
40000-cycle row equally and says nothing about which mechanism moved.

```
MAPE             51.31% over 69 points
```

## Residual decomposition

The residual is the sum over replayed points of the absolute difference between
the model's interval and the hardware's, in cycles. The classes are spec-07
section 5's closed list and nothing may be added to it. Each class takes only what
its own evidence supports, capped by what is left of the point's own error; the
order in which they take is stated in tools/nvas-correlate/correlate_run.cpp and it
is the order in which the evidence bears on the point. `unattributed` is the only
class that is a remainder, and its size is the measure of what is not understood.

```
class                                               cycles     share
latency provenance                                996043.2    21.10%
declared-unmodelled: spec-04 section 12                0.0     0.00%
declared-unmodelled: spec-05 section 12                0.0     0.00%
declared-unmodelled: spec-06 section 10                0.0     0.00%
address-mapping assumptions                            0.0     0.00%
trace fidelity                                     41470.6     0.88%
clock behaviour                                    13293.6     0.28%
unattributed                                     3670560.1    77.74%
                                          ----------------
sum of the classes                               4721367.5
residual, summed independently                   4721367.5
reconstruction drift                                   0.0
```

The three declared-unmodelled rows are zero and are not empty. No row of the
acceptance set isolates a declared-unmodelled mechanism -- a row that did would
fail AC-3, which requires each row to isolate one mechanism the model has -- so
there is no point whose error is a measurement of one of those lists. Where such a
mechanism is reached by a row, its magnitude is not separable from the rest of that
row's error, and an amount that cannot be separated stays in `unattributed` rather
than being placed in a named class.

## Address-mapping sensitivity

spec-07 section 5 attaches a procedure to this class: run the correlation twice
under two declared A1 hashes and report the delta. If the delta is comparable to
the residual, the hash is a first-order parameter and the model owes a measurement.

```
second hash not run; the procedure was not executed
```

## What the model rests on

The provenance census over the composed configuration. Every parameter carries its
tag beside it, so this counts the whole model rather than a list somebody kept.

```
ada-measured            25 parameters
ampere-measured         28 parameters
assumed                 31 parameters
paper-quoted             8 parameters
sass-derived             1 parameters
```
