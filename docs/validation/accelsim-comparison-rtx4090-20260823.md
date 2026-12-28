# nvarchsim versus Accel-Sim on RTX 4090 workloads

Date: 2026-08-23

## Result

Both simulators ran serially on `ada-01` (`ada-01.example`, RTX 4090,
driver 565.57.01). nvarchsim is commit `ec373fe` plus the launch-window tracer
controls recorded in this worktree. Accel-Sim is framework commit `e6dae74` on
branch `local/sm89-active-fixes`, with its own NVBit 1.7.7 tracer and its built
trace-driven simulator. nvarchsim used its own NVBit 1.8 `nvtrc_trace.so` and v2
containers. The two simulators never shared a trace tool or trace file.

Hardware cycles are NCU `sm__cycles_elapsed.max`, with cache and clock control
disabled. Simulation time is `/usr/bin/time` wall time and excludes tracing and
post-processing. Total error is `(sum(sim cycles) - sum(hw cycles)) / sum(hw
cycles)`. MAPE is the mean absolute percentage error over matching dynamic
kernel launches.

| Workload | Kernels | HW cycles | nvarchsim cycles | nvarchsim error | nvarchsim MAPE | nvarchsim s | Accel-Sim cycles | Accel-Sim error | Accel-Sim MAPE | Accel-Sim s | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Rodinia BFS | 16 | 108,137 | 114,324 | +5.72% | 5.66% | 0.46 | 139,218 | +28.74% | 33.03% | 9.70 | 21.09x |
| Rodinia Hotspot | 7 | 90,314 | 84,419 | -6.53% | 6.33% | 2.80 | 98,318 | +8.86% | 10.62% | 20.14 | 7.19x |
| Rodinia LUD | 10 | 196,200 | 200,985 | +2.44% | 4.20% | 0.16 | 178,851 | -8.84% | 19.94% | 9.57 | 59.81x |
| Rodinia NW | 15 | 136,737 | 130,387 | -4.64% | 4.57% | 0.17 | 138,608 | +1.37% | 2.21% | 8.05 | 47.35x |
| Rodinia Pathfinder | 4 | 25,842 | 26,113 | +1.05% | 6.36% | 0.10 | 35,077 | +35.74% | 36.26% | 2.31 | 23.10x |
| GPT-2 124M BF16, first 2 kernels | 2 | 14,486 | 12,834 | -11.40% | 12.24% | 0.27 | 16,401 | +13.22% | 14.58% | 1.79 | 6.63x |
| BERT attention, 3 kernels | 3 | 136,987 | 236,427 | +72.59% | 37.43% | 46.50 | 400,364 | +192.26% | 124.55% | 322.26 | 6.93x |

Across these seven rows, total simulator wall time is 50.45 seconds for
nvarchsim and 373.82 seconds for Accel-Sim. The per-workload geometric-mean
speedup is 17.19x. The unweighted mean workload MAPE is 10.97% for nvarchsim and
34.46% for Accel-Sim. On the five unmodified Rodinia application workloads,
the MAPE figures are 5.42% and 20.41%.

## Optimization pass

The original BERT replay took 63.87 seconds. A CPU `perf` profile attributed
12.19% of samples to the binary-heap event queue and 16.03% to repeated warp
supply-state polling. The implementation was changed in the two places the
NVArchSim paper identifies as replaceable/event-driven boundaries:

| Stage | BERT seconds | Speedup from original | Simulated cycles |
|---|---:|---:|---:|
| Original `ec373fe` replay | 63.87 | 1.00x | 236,427 |
| Cycle-bucket event queue | 58.20 | 1.10x | 236,427 |
| Supply generation notifications | 50.60 | 1.26x | 236,427 |
| Dependence nonzero mask | 48.77 | 1.31x | 236,427 |
| Memory-queue fast path | 46.50 | 1.37x | 236,427 |

A confirming final replay took 46.50 seconds and produced the same total and
per-kernel cycles. The five Rodinia rows and GPT-2 were replayed again after
this change; all simulated cycles and MAPE values were unchanged.

The event queue now groups events by cycle and consumes same-cycle events in
insertion order, preserving the existing `(cycle, sequence)` contract without
heap comparisons between them. The replay supplier now scans for an empty warp
only after admission, a warp draining its buffered rows, or a CTA barrier
releasing an empty participant. This follows the paper's rule that a blocked
component retries only after another component signals a relevant transition.
Finally, full instruction-dependence tracking maintains a derived six-bit
nonzero mask so the common wait-mask test is one bitwise operation instead of a
six-counter search.

The engine queue test, SM dependence/issue/memory/spinloop/environment tests,
and full-GPU replay-driver test pass. Replaying all five Rodinia rows and GPT-2
produced exactly the same simulated cycles and MAPE as before the optimization.

## Workload scope

The five Rodinia programs, binaries, arguments and input files are exactly the
ones pinned by `config/accel_sim_workloads.json`. The hardware lane is the fixed
campaign at `campaign-dc37f80-v3-20260821`; both simulators produced their own
traces from those programs.

GPT-2 uses llm.c GPT-2 124M BF16, batch 1, sequence 64, the pinned official
checkpoint, and the fixed Tiny Shakespeare validation input. The comparison is
the first two dynamic kernels: embedding and layer normalization. The third
kernel is a cuBLAS `sm_80` cubin; nvarchsim containers carry one target and the
sm_89 tracer correctly refuses a mixed-sm_89/sm_80 process, so the window stops
before it.

BERT uses a native sm_89 encoder-attention workload with 12 heads, sequence 128
and head dimension 64. Its three kernels are QK attention scores, softmax and
attention context. The earlier cuBLAS DeepBench path was rejected for the same
mixed-architecture reason as GPT-2, so it is not silently included under a
BERT label.

## Limits and blockers

Accel-Sim has no published RTX 4090 configuration in this checkout. These runs
use its official `SM86_RTX3070` `gpgpusim.config` and `trace.config`; its local
branch accepts sm_89 traces, but the timing configuration remains RTX 3070.
Accel-Sim accuracy values are therefore a same-workload reference, not a
calibrated RTX 4090 claim. This especially matters for large grids.

The three Parboil manifest workloads were attempted but are not in the numeric
table. Accel-Sim's own tracer fails the unmodified SGEMM launch with `invalid
configuration argument`, and no prior matching trace exists. SpMV also failed
in its own tracer before post-processing. Reporting either simulator alone
would not be a comparison. nvarchsim does complete them: SGEMM 119.31s/13.07%
MAPE, SpMV 504.22s/1.24%, and Stencil 192.82s/6.51%.

BERT attention is the largest accuracy problem actually measured here:
nvarchsim MAPE is 37.43%, including a +87.94% first-kernel error, while
Accel-Sim MAPE is 124.55%. nvarchsim remains faster, but this row should not be
described as accurate.

Artifacts are under
`$HOME/nvarchsim-cache-results-20260822/accelsim-compare-ec373fe`.
