# BERT spinloop and quiescent-profile host performance

Status: two behavior-preserving host optimizations retained after profiling and
complete replay A/B on `ssh ada-01`. No simulator timing or architecture
parameter changed.

## Environment and subject

```text
host                 ada-01.example
CPU                  AMD EPYC 9654, 384 logical CPUs
GPU                  NVIDIA GeForce RTX 4090
driver               565.57.01
CUDA                 12.6.85
compiler             GCC 11.4.0
perf                 5.15.209
perf_event_paranoid  -1
```

The profile subject is the synchronized local worktree based on `5abd7f7` and
a fixed BERT trace copied from the interrupted ada-02 run. The trace had 156
launches, 107,805,706 dynamic warp instructions, zero missing allocation lane
addresses and no reader diagnostic. It was used only as fixed host-performance
input on ada-01; no ada-02 hardware result is combined with an ada-01 accuracy
campaign. The temporary trace file has since been removed; the perf captures
and the reported measurements remain under the artifact directory below.

Each profile sampled 20 seconds of the run stage at 99 Hz with
`cycles:u` and DWARF call graphs. All three captures report zero lost samples.
Artifacts are retained under:

```text
/tmp/nvarchsim-bert-perf-20260901
```

The pre-reboot p0 full-trace replay was sampled in place for 15 seconds at
99 Hz (`1,486` samples, zero lost samples). Its leading self-cycle consumers
were `SmPipeline::waits_for_supply` (`15.06%`), `SubCore::retire` (`14.32%`),
`SubCore::issue` (`11.67%`), `GpuReplayDriver::Impl::service_sm` (`9.07%`),
and `SubCore::memory` (`4.90%`). `spinloop` was `1.01%` and
`quiescent_profile` was `2.04%`. The p0 report was under `/tmp` and was lost
when the host rebooted; these percentages remain recorded as historical
evidence.

A separate 10-second `perf stat` window measured `3.16` instructions per
cycle, `0.03%` branch misses, `0.112%` cache misses, zero CPU migrations and
zero page faults. The bottleneck is therefore host-side instruction and state
bookkeeping in the single-threaded event loop. The supply-wait function's
annotated instructions spend most samples loading resident warp state and
testing masks; it is not waiting on trace I/O or host memory misses.

A second p0 capture after more than two hours reported the same stable shape:
`waits_for_supply` `15.97%`, `retire` `13.36%`, `issue` `10.74%`, `memory`
`7.85%`, and `MemoryPortArbiter::arbitrate` `3.90%` (1,486 samples, zero lost
samples). It did not indicate a phase-specific GPU kernel or a transient
startup cost.

The p1 binary with the supply-wait mask optimization was sampled for 15
seconds after the new replay started. `waits_for_supply` fell to `3.14%` and
its incremental `refresh_supply_wait_masks` path was `1.15%`; the leading
remaining consumers were `retire` `16.11%`, `issue` `11.67%`, `memory`
`10.50%`, `fetch` `5.15%`, and `release_drained` `4.42%` (1,485 samples, zero
lost samples). A separate 10-second counter window measured IPC `3.45`, cache
misses `0.121%`, front-end idle `0.03%`, zero migrations and zero page faults.
The p1 artifacts are under
`$HOME/nvarchsim-inference-results-20260901/bert-p1/bert-base-fp32-encoder/trace`.

## Profile results

The baseline profile identifies repeated spinloop and quiescent-state scans:

| Self cycles | Baseline | Spinloop mask | Quiescent initialization |
|---|---:|---:|---:|
| `SubCore::spinloop` | 12.35% | 17.34% | below 0.5% |
| `SpinloopTracker::shape` | 3.71% | below 0.5% | below 0.5% |
| `SmPipeline::quiescent_profile` | 9.07% | 17.29% | below 0.5% |
| `SubCore::QuiescentProfile` constructor | 3.46% | 8.94% | absent |

Percentages are profile-local. A later percentage can rise when earlier work is
removed and does not imply that the function became slower.

The retained spinloop change marks every stream front as shaped, including
non-spinloop rows, and maintains a candidate mask for only those warp slots
whose front has not been examined or whose ended stream must close an active
region. It replaces a full active-slot scan per sub-core tick without changing
loop decisions, drain/reissue counts or supplied depth.

The retained quiescent change checks immediate non-quiescent conditions before
initializing an output profile, removes duplicate array initialization and
writes each sub-core result directly into its final profile slot.

## Complete replay A/B

A fresh trace window generated on ada-01 with
`NVTRC_MAX_LAUNCHES=10` contains the first ten BERT launches, including the
large attention/spinloop launch:

```text
file bytes             77,652,980
dynamic warp rows       1,662,155
launches                       10
missing allocation lanes        0
reader diagnostic            none
```

Five alternating-order complete replay pairs compare the original binary with
the spinloop candidate:

| Binary | Mean wall | Change |
|---|---:|---:|
| Original | 6.158 s | baseline |
| Spinloop candidate | 6.108 s | -0.81% |

Five further alternating-order pairs compare the spinloop candidate with the
quiescent initialization candidate:

| Binary | Mean wall | Change |
|---|---:|---:|
| Spinloop candidate | 6.102 s | baseline |
| Quiescent candidate | 6.008 s | -1.54% |

Peak RSS remains approximately 416 MiB in every run. All paired reports are
byte-identical after excluding `sim.elapsed.*` and rate rows. Each reports:

```text
sim.cycles                  125443
gpu.rows_loaded             1662155
gpu.sm.instructions_issued  1662155
gpu.launches                10
sim.fault.identifier        none
```

The final source passes all 69 local portable tests and all 70 ada-01 tests,
including `microbench-ground-truth` on the RTX 4090. The changes are retained
because they remove measured redundant host work with exact simulated behavior;
the modest first10 wall-time reduction is not used to select any model value.
