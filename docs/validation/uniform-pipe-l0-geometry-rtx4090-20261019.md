# RTX 4090 uniform-pipe seat and L0 instruction-cache geometry

Status:

- E1 is done. ULDC and UMOV do not share UIADD3's seat. Whether ULDC and UMOV
  share a seat stays unresolved because of the E1 design limit. UIADD3 issues
  every 2 cycles.
- E2 is unresolved under the predeclared rules. Every candidate knee is a
  noisy point.

Everything above "Results" was written on 2026-10-19 at 15:55 CST (03:55 EDT
on ada-01), before any E1 or E2 timing run, except this status list and the
dated E2 design amendment. The rules were not edited after data existed.

## Setup

- Host ada-01, GPU0 = RTX 4090 `${GPU_UUID}`,
  pinned with `CUDA_VISIBLE_DEVICES` set to that UUID. CUDA 12.6.85 from
  `/usr/local/cuda`; sm_89 cubins launched through the Driver API.
- Workdir `$HOME/provsim-remeasure`. Build in `build/`:

      nvcc -cubin -arch=sm_89 -O3 -o uniform-seat-probe.cubin ../src/microbench/uniform_seat_probe.cu
      nvcc -cubin -arch=sm_89 -O3 -o icache-geometry-probe.cubin ../src/microbench/icache_geometry_probe.cu
      nvcc -O3 -arch=sm_89 -I../src/microbench -o region-cubin-launcher ../src/microbench/region_cubin_launcher.cu -lcuda

- `scripts/frontend-rewrite-campaign.py` writes the measured instructions over
  the POPC placeholders of each template. Before each launch it checks every
  rewritten address with cuobjdump. It records raw `clock64` cycles, which are
  SM cycles whether or not the launcher's clock-lock attempt succeeds. Each
  result records the lock outcome.
- Another agent runs CPU-only nvas-sim replays on the same host (up to 24
  concurrent jobs). They do not use the GPU, and the timed regions are counted
  in SM cycles on the device. Before each timing run, the run log records a
  check that GPU0 has no other compute process.

## What each experiment decides

E1. The simulator has one uniform-datapath pipe (`src/model/sm_pipes.cpp:16-23`).
UIADD3 and UPOPC are on it, and so are ULDC and UMOV. [Redacted 2026-10-19 after
the runs: one clause that cited a non-public source. The redaction does not
change what E1 measures or how it is decided.] The pipe's issue
interval is `sm.pipe.uniform.interval = 1`, which is assumed
(`config/sm_core.txt:268`). E1 measures:
(a) the issue interval of independent UIADD3, ULDC, and UMOV streams on their
own, and (b) whether ULDC or UMOV occupies the same execution seat as UIADD3.

E2. The L0 instruction cache is configured as 128 sets x 4 ways, and the L1i as
128 sets x 8 ways. All four values are `paper-quoted`. The 128-byte line is
`ada-measured` (`config/sm_core.txt:82-95`). E2 measures the L0 set span and
the L0 associativity directly.

## E1 design

Template `microbench/uniform_seat_probe.cu`: kernels `uniform_seat_{256,512,1024}`.
Each has exactly SLOTS POPC placeholders between two `CS2R SR_CLOCKLO`. The
rewrite fills the region with one of the following streams:

- singles: UIADD3, ULDC, UMOV, or NOP, with n = 256, 512, and 1024;
- pairs: alternating x, y for uiadd3+uldc, uiadd3+umov, and uldc+umov, with
  n = 256 and 512 of each kind (512 and 1024 slots).

Every instruction writes one of eight uniform registers, and each kind has its
own registers (UR16-23 for the first kind, UR24-31 for the second). No
instruction reads a register written in the region, so there is no RAW
dependence. Every control word is the one ptxas writes on its own
`ULDC UR4, c[0x0][0x160]`: stall 1, no barriers, no wait mask. Each launch uses
128 threads (four warps, one per sub-partition) and 4 passes, and records the
last pass. There are 7 repetitions, so each variant has 28 samples.

## E1 predeclared rules

Quantities. C(v, n) is the median cycles over the 28 samples.

- Single interval: `I_x = (C(x,1024) - C(x,256)) / 768` cycles per instruction.
  Taking the difference cancels the clock reads and region entry.
- Pair interval: `P_xy = (C(x+y,512) - C(x+y,256)) / 512` cycles per
  instruction, so one x,y pair costs `2 P_xy`.
- Noise: each slope is also computed for every (repetition, warp) pairing. A
  variant whose min-max range exceeds 0.25 cycles per instruction is reported
  as noisy, and every decision that uses it is unresolved. This includes
  disagreement between the four warps, so a seat shared across sub-partitions
  would surface here.

V1, the front-end control. I_nop must be at most 1.15. If it is not, the region
is bound by instruction supply rather than by an execution seat. E1 is then
reported invalid, and no interval or seat claim is made. The 256-to-512 and
512-to-1024 slopes of every single variant are reported as well.

R1, the alone interval. I_x is classified as the integer m when it lies within
m +/- 0.15. Otherwise it is reported as its measured value with no class.

R2, the design limit. A warp issues at most one instruction per cycle, so an x,y
pair costs at least 2 cycles whether or not x and y share a seat. The two
predictions per pair are:

- shared seat: `max(2, I_x + I_y)`;
- separate seats: `max(2, I_x, I_y)`.

A pair can decide the seat question only if these predictions differ by at
least 0.5 cycles. In particular, if I_uiadd3, I_uldc and I_umov are all
classified 1, both predictions equal 2 for every pair. E1 then cannot tell a
shared seat from separate seats, and the seat question stays unresolved. That
outcome is reported as "unresolved: E1 design limit (all alone intervals 1)".
It is not evidence for either the single uniform pipe or a separate pipe
[name redacted 2026-10-19: non-public source].

R3, the pair decision. This applies to a pair that passes R2. `2 P_xy` supports
a model when it lies within 0.25 cycles of that model's prediction. Anything
else, whether between the two predictions or outside both, is reported as
"neither model" with its value, and that pair's seat stays unresolved.

R4, the seat statement. uiadd3+uldc decides whether ULDC shares UIADD3's seat,
and uiadd3+umov decides the same for UMOV. uldc+umov decides whether ULDC and
UMOV share a seat [clause redacted 2026-10-19: non-public source]. No pair's
result is carried over to another pair.

Consequences, applied after the results and outside this step:

- Shared for both UIADD3 pairs: the single uniform pipe is measured correct for
  these opcodes.
- Separate: the single pipe over-serializes ULDC and UMOV against UDP ops, and
  the mapping needs a second pipe.
- Unresolved: nothing changes, and the ULDC/UMOV mapping keeps its tables-only
  justification.
- An I_uiadd3 classified 1 measures `sm.pipe.uniform.interval = 1` for UIADD3
  only. The generic row stays assumed for the rest of the uniform family, the
  same way the latency row does.

## E2 design

Template `microbench/icache_geometry_probe.cu`: one kernel whose loop body
holds 66048 POPC placeholders (1 MiB + 8 KiB of code), with its loop head at
0x80. The rewrite gives each pass this path:

1. the loop-counter IADD3 and ISETP, copied to the head line;
2. a BRA to the first of k blocks;
3. the k blocks, each a single BRA at the start of a 128-byte line, at
   `head + 0x1400 + j*S` for j = 0..k-1;
4. the loop tail, reached from the last block, followed by ptxas's own
   loop-back BRA.

Amendment, 04:10 EDT, after the first E2 run proved invalid and before any
valid E2 data existed: the head line now holds a NOP with an 11-cycle stall
ahead of the copied IADD3, ISETP and BRA. Without it, the copied IADD3 issued
two cycles after ptxas's counter reset at 0x70
(`IMAD.MOV.U32 R4, RZ, RZ, RZ`). The reset carries stall 2 because its
original consumer is 1 MiB away, so the IADD3 read the stale `R4 = passes`
and the loop left after one pass. The NOP stall is the longest SM89 accepts on
a NOP with ptxas's yield bit. It is the same in every pass and cancels in
D(S,k). The rules below are unchanged.

The blocks are visited even indices ascending, then odd indices descending, so
no two consecutive visits are address neighbours except at the turn. For every
modulus from 2 to 64 KiB, the script checks that the head, tail and loop-back
lines map to sets used by no block. The sweep covers S = 2, 4, 8, 16, 32 and
64 KiB and k = 1..16, using one warp. Each point runs at 64 and at 320 passes,
with 7 repetitions. Per-pass cycles are `(C320 - C64) / 256` per repetition,
which removes cold misses and loop entry.

## E2 predeclared rules

Quantities. T(S,k) is the median per-pass cycles over the 7 repetitions, and
`D(S,k) = T(S,k) - T(S,k-1)` for k = 2..16. The hit increment `h(S)` is the
minimum of D(S,k) over k.

- Jump: `D(S,k) - h(S) >= 8` cycles. At an LRU knee every line of the set
  misses, which adds at least 2 x the per-line miss penalty. The config assumes
  an L1i hit costs 20 cycles. Single-warp clock64 probes on this host repeat to
  the cycle (`config/sm_core.txt:308`: 15 of 15 identical).
- Noise: a jump counts only if the per-pass range (max - min over 7
  repetitions) is at most 4 cycles at both T(S,k-1) and T(S,k). Otherwise the
  point is reported as noisy, and any reading that depends on it is unresolved.
- Knee: `k*(S)` is the smallest k with a jump, or "none" if no k up to 16 has
  one.

Reading.

- Plateau: S_span is the smallest tested stride for which k*(S) has the same
  finite value at S_span and at every larger tested stride. A claim needs a
  plateau of at least two strides (S_span <= 32 KiB). If S_span is 2 KiB, only
  "set span <= 2 KiB" is claimed.
- L0 ways: `w0 = k*(S_span) - 1` when the knee is a cliff, meaning the D at the
  knee is about k* times the post-knee increments above h. A gradual rise
  (non-LRU replacement) makes w0 an upper bound, because no cache misses with
  w0 or fewer lines per set.
- L0 set span = S_span, and sets = S_span / 128. Capacity = `w0 * S_span`, which
  does not depend on the line size.
- Index check: for each tested S < S_span, let r = S_span / S. Plain modulo
  indexing predicts `k*(S) = r*w0 + 1` when that is at most 16, and "none"
  otherwise. Each such S must match within +/-1. A mismatch rejects plain modulo
  indexing. w0 and the capacity then still stand, and the set count is reported
  as unresolved.
- Attribution: the first jump at a stride is L0. Its per-line penalty is
  `m0 = (D(S,k*) - h) / k*`. If m0 >= 100 cycles, the first jump cannot be told
  apart from a miss beyond L1i, and the L0 attribution is reported as
  unresolved. A second jump at a larger k on the plateau strides is read as
  L1i with the same rules, as supporting evidence only.

Prediction from the current config (128 x 4 L0, 128 x 8 L1i, 128-byte line):

| S (KiB) | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|
| first knee k* | none | none | 9 | 5 | 5 | 5 |
| second knee | none | none | none | 9 | 9 | 9 |

This gives S_span = 16 KiB, w0 = 4, 128 sets and 64 KiB.

Consequences, applied after the results and outside this step:

- Match: `sm.icache.l0.sets` and `sm.icache.l0.ways` move from `paper-quoted`
  to `ada-measured`.
- Mismatch: the measured values replace them, and the affected workloads are
  re-run.
- Unresolved: nothing changes.

## Runs

From the workdir, with `CUDA_VISIBLE_DEVICES=${GPU_UUID}`:

    python3 src/scripts/frontend-rewrite-campaign.py seat --cubin build/uniform-seat-probe.cubin \
        --launcher build/region-cubin-launcher --output runs/seat-<stamp>
    python3 src/scripts/frontend-rewrite-campaign.py geometry --cubin build/icache-geometry-probe.cubin \
        --launcher build/region-cubin-launcher --output runs/geometry-<stamp>

## Results

### E1, run `runs/seat-20261019T035722` (03:57 EDT)

GPU0 check before the run: 0 % utilization, 4 MiB used, no compute process
(`gpu-check.txt`). Clock: "not locked: nvidia-smi refused (The current user
does not have permission to change clocks ...)", so the counts are unlocked SM
cycles. The run took 12 s. Two earlier attempts in the same minute stopped
before producing any sample. `runs/seat-20261019T0356` failed when the campaign
script imported the patch module. `runs/seat-20261019T035651` failed when the
script parsed the launcher's multi-line clock message. Both are fixed in
`scripts/frontend-rewrite-campaign.py` and `microbench/region_cubin_launcher.cu`.

Median cycles per region (28 samples each):

| Variant | n=256 | n=512 | n=1024 |
|---|---:|---:|---:|
| uiadd3 | 516 | 1028 | 2052 |
| uldc | 261 | 523 | 1035 |
| umov | 261 | 523 | 1035 |
| nop | 261 | 523 | 1035 |
| uiadd3+uldc | 523 | 1035 | |
| uiadd3+umov | 523 | 1035 | |
| uldc+umov | 523 | 1035 | |

Slopes in cycles per instruction. The per-(repetition, warp) range of every
variant is 0.0000, so no variant is noisy.

| Variant | Slope | 256 to 512 | 512 to 1024 |
|---|---:|---:|---:|
| I_uiadd3 | 2.0000 | 2.0000 | 2.0000 |
| I_uldc | 1.0078 | 1.0234 | 1.0000 |
| I_umov | 1.0078 | 1.0234 | 1.0000 |
| I_nop | 1.0078 | 1.0234 | 1.0000 |
| P_uiadd3+uldc | 1.0000 | | |
| P_uiadd3+umov | 1.0000 | | |
| P_uldc+umov | 1.0000 | | |

Applying the rules:

- V1 passes, with I_nop = 1.0078.
- R1 classifies UIADD3 as 2 and ULDC and UMOV as 1.
- R2: for uiadd3+uldc and uiadd3+umov, the shared prediction is 3.0078 and the
  separate prediction is 2.0000, so both pairs are decidable. For uldc+umov
  the predictions are 2.0156 and 2.0000, which is the design limit.
- R3: the measured per-pair cost is 2.0000 for both UIADD3 pairs. That supports
  separate seats, and is 1.0 cycle away from the shared prediction.

Result:

- ULDC does not occupy UIADD3's seat.
- UMOV does not occupy UIADD3's seat.
- Whether ULDC and UMOV share a seat is unresolved, because of the E1 design
  limit: both have alone interval 1.

Mixed with UIADD3, each fills the cycle UIADD3 leaves idle, and the pair runs
at the NOP rate.

Against the model:

- The single uniform pipe serializes ULDC and UMOV behind UIADD3, which this
  run contradicts. UPOPC was not measured here.
- The assumed `sm.pipe.uniform.interval = 1` is contradicted for UIADD3, which
  issues every 2 cycles.
- ULDC and UMOV issue every cycle. [A comparison with a non-public source was
  redacted 2026-10-19.]

No config or model change is made in this step.

### E2, invalid run `runs/geometry-20261019T035758` (03:58 EDT)

The run completed with exit 0 in 212 s, but every point read the same total
cycles at 64 and 320 passes. For example, S=16 KiB read 93 cycles at k=1 and
747 at k=8. Every per-pass slope was therefore 0.0, because the rewritten loop
ran exactly one pass, for the reason given in the E2 design amendment. The
unmodified template does scale: 1122843, 2245816 and 71870006 cycles at 1, 2
and 64 passes. The fixed rewrite was checked at S=16 KiB with passes 1 and 64
(`dev/e2fix`): 49.0 cycles per pass at k=1 and 59.0 at k=2, identical in both
repetitions. No reading is taken from this run.

### E2, run `runs/geometry-20261019T040558` (04:06 EDT)

GPU0 check before the run: 0 % utilization, 4 MiB used, no compute process.
The clock was not locked, for the same reason as in E1. The run took 233 s
with exit 0. The rule script is `dev/e2_rules.py`, run on
`geometry-summary.json`.

Median per-pass cycles T(S,k):

| S (KiB) | k=1..10 | 11 | 12 | 13 | 14 | 15 | 16 |
|---|---|---:|---:|---:|---:|---:|---:|
| 2 | 49 + 10(k-1) | 205.1 | 250.5 | 268.0 | 284.5 | 302.0 | 328.5 |
| 4 | 49 + 10(k-1) | 205.1 | 250.5 | 268.0 | 284.5 | 302.0 | 328.5 |
| 8 | 49 + 10(k-1) | 236.8 | 313.5 | 384.5 | 465.5 | 535.6 | 606.3 |
| 16 | 49 + 10(k-1) | 357.5 | 562.0 | 731.4 | 808.8 | 871.0 | 945.8 |
| 32 | 49 + 10(k-1) | 369.3 | 582.0 | 740.7 | 814.4 | 889.2 | 928.1 |
| 64 | 49 + 10(k-1) | 368.8 | 538.9 | 739.0 | 812.6 | 898.7 | 936.7 |

The per-pass range is at most 0.14 cycles at k = 1..10 at every stride. At
k = 11 it is 40.8, 40.8, 13.6, 38.1, 50.6 and 49.8 cycles for S = 2..64 KiB.

Applying the rules:

- h(S) = 10.0 at every stride.
- The first D(S,k) - h >= 8 is at k = 11 at every stride. The per-pass range
  at T(S,11) exceeds 4 cycles everywhere, so the noise rule rejects that jump.
  Every later jump candidate is also at a noisy point.
- So k*(S) is unresolved at every stride. There is no plateau, and no ways,
  set-span or capacity reading.
- E2 is unresolved, and per the consequences the config does not change.

Observations outside the predeclared rules, recorded for the next design:

1. No stride shows any jump up to k = 10, and the range there is zero. The
   configured 128 x 4 L0 with modulo indexing and 128-byte lines predicts a
   knee at k = 5 for S >= 16 KiB and at k = 9 for S = 8 KiB. Neither appears.
   Cycling five lines through four ways must miss at least once per pass under
   any replacement policy, and a single-warp BRA chain cannot hide a fetch
   miss. So that configuration does not describe this access pattern unless a
   miss costs zero cycles.
2. The first break is at k = 11 for every stride from 2 to 64 KiB. A pass then
   touches k + 2 = 13 lines (blocks, head line, tail line) and takes k + 2
   taken branches. A break that does not move with stride points at a
   structure of about 12 entries that is not indexed by address bits 11-15:
   either a fully associative line structure or a branch-target structure.
   E2 cannot tell these apart.
3. The cost after the break depends on stride. The median D - h after the
   break is 7.5 cycles at S <= 4 KiB, 61 at 8 KiB, and 65-76 at S >= 16 KiB,
   where the step at k = 11 is also larger (about 210-220 cycles). So the next
   level shows address-dependent conflicts from S = 8 KiB.
4. S = 2 KiB and S = 4 KiB give identical medians and ranges at every point.

## Applied to the model

Written on 2026-10-19 after both runs. The predeclared sections above are left
as written except for the dated redactions of clauses that cited a non-public
source; that source was the former basis of the ULDC/UMOV mapping, and the
model no longer uses it.

E1, in `config/sm_core.txt` and `src/model/sm_pipes.cpp`:

- `sm.pipe.uniform.interval` changes from 1 (`assumed`) to 2 (`ada-measured`).
  The interval key is per pipe and this run measures UIADD3 only. UPOPC, UIMAD,
  ULOP3, VOTEU and the other opcodes left on the uniform pipe take 2 without an
  interval measurement.
- ULDC and UMOV move to a new pipe, `uniform_move` (`ExecPipe::UniformMove`),
  with `sm.pipe.uniform_move.interval = 1` (`ada-measured`, from I_uldc and
  I_umov). Its latency is 4 (`assumed`), the former uniform fallback, so result
  timing does not change: ULDC keeps its measured 2-cycle row
  (`sm.latency.opcode_93`), and UMOV has no latency measurement.
- Both opcodes share the one new seat. Whether they share an issue resource on
  the hardware is unresolved (R2 design limit), and at interval 1 the choice
  does not change timing.
- The logical `pmu.pipe_uniform_instructions` and physical uniform buckets
  still count ULDC and UMOV. The split is an issue-seat change only.
- `config/sm_core_sm80.txt` gets the same pipe with interval 1 tagged
  `assumed`: the Ada result is carried over, and A800 is not measured.

E2, in `config/sm_core.txt`:

- E2 is unresolved under its predeclared rules: the only knee candidate,
  k = 11 at every stride, failed the noise rule. Per the consequences, E2
  itself changes nothing.
- Outside the rules, E2 contradicts 4 L0 ways: the former 128 x 4 L0 predicts
  a knee at k = 5 for strides of 16 KiB and above (and k = 9 at 8 KiB), and no
  stride shows a jump through k = 10.
- The change is made for a different reason. The former 128 sets x 4 ways was
  tagged `paper-quoted`, but the only source this repository documents for it
  is the frontend design note `nv_patent/spec/sm/sm_frontend.md`, and
  `config/sm_core.txt` itself says the geometry is not published for this part.
  It is replaced by an independently chosen 32 sets x 16 ways, tagged
  `assumed`. The 64 KiB capacity is the footprint knee and the 128-byte line is
  `ada-measured`. 16 ways is the smallest power of two at which a
  modulo-indexed 64 KiB L0 shows no miss through 10 blocks that share one set.
- The replacement is not an E2 measurement. E2 measured neither the ways nor
  the set count.
- The L1i organization (128 x 8, `paper-quoted`) has the same documented
  source and is not changed here.

Replay check (ada-01, `$HOME/provsim-e1e2`, nvas-sim built with
CUDA mode off, RTX 4090 composition, the eight head-oracle traces; reports in
`paper/draft/data/e1e2-candidate/`). Against the head-oracle reports, ignoring
host-time and census lines:

| Workload | MAPE before % | MAPE after % | Signed before % | Signed after % |
|---|---:|---:|---:|---:|
| rodinia-bfs | 10.967 | 10.967 | -3.567 | -3.567 |
| rodinia-hotspot | 5.581 | 5.536 | -5.560 | -5.520 |
| rodinia-lud | 5.150 | 5.150 | -2.513 | -2.513 |
| rodinia-nw | 9.175 | 9.175 | -9.174 | -9.174 |
| rodinia-pathfinder | 4.115 | 4.115 | -2.556 | -2.556 |
| parboil-sgemm | 0.366 | 0.366 | 0.366 | 0.366 |
| parboil-spmv | 8.544 | 8.544 | 8.539 | 8.539 |
| parboil-stencil | 8.331 | 8.331 | -7.354 | -7.354 |

Six reports are identical. rodinia-pathfinder differs only in two
issue-row-cache counters (`gpu.sm.issue_row_cache_misses`,
`gpu.sm.issue_slot_reclassifications`), with no cycle key changed.
rodinia-hotspot changes 487 keys: `gpu.sm.blocked_pipe_busy_warp_cycles` rises
from 5882222 to 5947799, which is the uniform interval of 2. The sensitivity
sweep's `l0w8` variant leaves that counter unchanged, while its `uni-int2`
variant gives 5953770. The provenance census changes from ada-measured 76,
paper-quoted 19, assumed 50 (191 hardware keys) to 78, 17, 52 (193).
