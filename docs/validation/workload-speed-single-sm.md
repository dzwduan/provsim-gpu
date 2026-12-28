# Historical complete-workload single-SM simulation rate

Status: historical measurement on `de9339c`; this document is not a throughput
or accuracy claim for a later tree.

Simulator base commit: `de9339c`; the modeled-SM-count option is included in the
same working change as this report. The run used the current store-policy model
and the unchanged v2 traces from the `dc37f80` RTX 4090 campaign on `ada-01`.
No workload error or MAPE value was used to select a parameter or implementation
rule.

This predates the event-driven driver, bounded CTA-completion feedback, compact
indexed reader, and later SM/memory configuration changes now on `master`.
Consequently its cycle, time, and RSS columns describe only `de9339c` and cannot
validate the current implementation. The current tree has portable functional
coverage for the execution-scope option; a current throughput claim requires a
new run over the retained RTX 4090 traces.

This is a simulator-throughput measurement, not an accuracy comparison. Every
launch and CTA in each application trace is scheduled through one modeled SM by
the whole-workload driver:

```text
physical target SMs   128  (sim.target.sm_count)
modeled SMs             1  (sim.modeled_sm_count)
memory model     two_level
host threads             1
```

Only the private SM and L1 count is reduced. Shared L2 partitions, capacity,
queues, DRAM controllers, and DRAM bandwidth remain the configured whole-RTX
4090 resources. This is intentional for host-throughput measurement and makes
the resulting cycles ineligible for hardware-accuracy reporting.

`Run KIPS/MIPS` divides `gpu.rows_loaded` by
`sim.elapsed.run_seconds`. That timer starts after reader open and driver
configuration, so it measures the simulation core. `E2E KIPS` divides the same
dynamic warp-instruction count by `/usr/bin/time` elapsed seconds and therefore
also includes reader open, whole-trace CTA/warp metadata construction and report
writing. KIPS and MIPS use decimal 1,000 and 1,000,000 divisors. They count warp
instructions and are not multiplied by active lanes.

| Workload | Warp inst | CTAs | Sim cycles | Open s | Run s | Wall s | Run KIPS | Run MIPS | E2E KIPS | RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rodinia-bfs | 159986 | 128 | 248539 | 0.023845 | 0.519379 | 0.56 | 308.033 | 0.308033 | 285.689 | 35.70 |
| rodinia-hotspot | 1131246 | 448 | 2410924 | 0.137959 | 7.096223 | 7.28 | 159.415 | 0.159415 | 155.391 | 84.17 |
| rodinia-lud | 39936 | 24 | 195817 | 0.014822 | 0.097531 | 0.12 | 409.470 | 0.409470 | 332.800 | 33.54 |
| rodinia-nw | 42220 | 64 | 156372 | 0.013142 | 0.090597 | 0.12 | 466.020 | 0.466020 | 351.833 | 32.01 |
| rodinia-pathfinder | 28196 | 20 | 28379 | 0.006985 | 0.063933 | 0.08 | 441.024 | 0.441024 | 352.450 | 31.57 |
| parboil-sgemm | 49993152 | 528 | 23195120 | 17.116356 | 85.679492 | 104.99 | 583.490 | 0.583490 | 476.171 | 10972.75 |
| parboil-spmv | 64016500 | 229250 | 110744889 | 18.424173 | 270.027122 | 292.09 | 237.074 | 0.237074 | 219.167 | 9173.28 |
| parboil-stencil | 65396800 | 6400 | 34248584 | 17.984854 | 179.905388 | 200.55 | 363.507 | 0.363507 | 326.087 | 8883.34 |

The eight runs load 180,808,036 dynamic warp instructions in total. Their
simulation-core time sums to 543.479665 seconds, for an aggregate 332.686
warp-KIPS (0.332686 warp-MIPS); external wall time sums to 605.79 seconds, for
298.467 end-to-end warp-KIPS. Each single-SM row count exactly matches the
corresponding 128-SM replay over the same trace. All 236,862 CTAs were admitted
and completed, all reports state `sim.finished = 1` with no simulator fault,
and every captured stdout/stderr is empty. Each workload was measured once; the
table reports observations rather than run-to-run variance.

The retained reports, `/usr/bin/time` records and empty stdout/stderr files are
under
`$HOME/nvarchsim-cache-results-20260820/single-sm-complete-workloads-20260821-current/`
on `ada-01`.

The ordinary single-SM `ReplayDriver` is not used here. It is the Stage 4
single-CTA path: later CTAs are deliberately reported as
`delivery.rows_outside_resident_cta`. Complete application traces instead use
`GpuReplayDriver` with `--modeled-sm-count 1`, preserving indexed per-warp
supply, CTA resource admission, CTA barriers, shared L2/DRAM state and every
dynamic row while constructing only one SM pipeline and one private L1.
