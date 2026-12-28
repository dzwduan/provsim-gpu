# V2 validation-context performance

Status: retained after profiling, behavior comparison, and native replay.

## Scope

This slice removes diagnostic string construction from two successful paths:
compact V2 frame validation and full-GPU indexed trace supply. It also caches
the immutable static-table reference for one supplied chunk. It changes no
trace field, event order, simulator cycle, model statistic, configuration
value, or validation condition. A failed check retains its identifier and has
the deferred record or launch label prefixed to its existing detail.

No latency, capacity, bandwidth, mapping, scheduling, or queue parameter was
changed. Workload error and MAPE were not read by this work.

## Profile evidence

The fixed performance build used GCC 11.4, Release, IPO, and `-march=native` on
`4090` (`ada-02.example`). The baseline source was `72c9635`, the
reader-only candidate was `803f296`, and the final reader-plus-driver candidate
was `749c988`. Every performance build passed all 56 non-hardware tests. The
explicit LZ4/zstd prefix was `$HOME/.local/nvarchsim-deps/usr`.

The profiling build added `-pg`, disabled IPO, and changed nothing else. Its
complete 128-SM SpMV replay took 498.65 seconds. The flat profile reported:

| Function | Calls | Self time |
| --- | ---: | ---: |
| Diagnostic `record_reference` | 624,256,405 | 6.57 s |
| String-concatenation symbol | 560,240,682 | 1.19 s |
| Address-index `to_string` | 560,239,850 | 0.87 s |
| V2 decoded-frame validation | 5,354 | 4.43 s |
| Issue-slot classification | 364,899,468 | 16.53 s |
| Sub-core issue | 420,041,252 | 12.26 s |

The simulator report records 560,239,850 loaded lane addresses. That equals the
address-index conversion count; the shared concatenation symbol has 832 other
calls and is not presented as an exact address-label counter. The flat profile
also attributed 1,120,479,700 calls to lane validation through two optimized
call-graph arcs; that doubled attribution is not used here.

The profile identified the call volume, not a complete cost model. The listed
self times do not include all allocation and release work caused by the
temporary strings, and the profiling binary has `-pg` with IPO disabled. No
speedup is inferred from those rows; the native before/after runs decide
retention.

The first review then identified the same eager-label shape in full-GPU supply:
64,016,500 instruction validations and 560,239,850 lane-address validations on
SpMV. These labels are inline expressions rather than `record_reference` calls,
so they are not part of that profile row. The final candidate defers those
labels too.

The native baseline report records 105,010,313 SM ticks, 420,036,497 counted
sub-core issue cycles, and 364,899,468 issue-slot reclassifications. Gprof saw
420,041,252 calls to `SubCore::issue`; the extra 4,755 calls return while Control
is occupied, before the report's `issue_cycles_` counter is incremented.

The profile also motivated inspection of per-sub-core sleep while another
sub-core on the same SM remains runnable. That direction was not implemented:
the current profile does not independently own shared memory-port arbitration,
shared FP64-pipe changes, external admission/completion wakes, and interval
accounting at sub-core granularity. Adding those states was not justified by a
behavior-preserving local change.

## Native performance

All runs use the same fixed compressed V2 traces, the eight production RTX 4090
configuration files, `--reader v2 --full-gpu`, and 128 modeled SMs. Wall time is
from `/usr/bin/time`; run time is the report's `sim.elapsed.run_seconds`.

| Trace | Phase | Wall time | Run time |
| --- | --- | ---: | ---: |
| Hotspot | baseline | 1.96 s | 1.919043 s |
| Hotspot | reader-only | 1.81, 1.80 s | 1.773164, 1.756511 s |
| Hotspot | reader plus driver | 1.72, 1.71 s | 1.684205, 1.667147 s |
| SpMV | baseline | 310.23 s | 310.012752 s |
| SpMV | reader-only | 267.57, 270.12 s | 267.369260, 269.914423 s |
| SpMV | reader plus driver | 246.72, 248.39 s | 246.518064, 248.189852 s |

Final mean wall time is 1.715 seconds for Hotspot and 247.555 seconds for SpMV,
reductions of 12.50% and 20.20% from their adjacent single baselines. Deferring
the full-GPU labels reduces the reader-only means by another 4.99% and 7.92%.
There is only one initial baseline run, so these rows are observations rather
than a confidence interval. Peak RSS remains about 90 MiB for Hotspot and
681 MiB for final SpMV.

## Behavior comparison

At each phase, the adjacent Hotspot and SpMV reports are byte-identical after
removing only `sim.elapsed.*` and the derived `sim.rate.*` rows. SpMV retains 50
completed launches, 229,250 completed CTAs, 64,016,500 loaded warp
instructions, `sim.cycles = 1528043`, and no fault.

The final candidate also replayed all eight fixed workload traces. It is
byte-identical to the reader-only candidate outside elapsed and rate rows.
Against the documented `master@be2dfec` reports, every model and simulation row
is identical after additionally removing `sim.container`, the later
`sim.modeled_sm_count` identity row, and `trace.*` representation counters. The
last exclusion is the established canonical-to-compact V2 comparison rule in
`docs/validation/indexed-v2-lazy-reader.md`; it does not remove model behavior.

| Workload | Simulated cycles | Candidate wall |
| --- | ---: | ---: |
| rodinia-bfs | 104455 | 0.32 s |
| rodinia-hotspot | 83654 | 1.72, 1.71 s |
| rodinia-lud | 190905 | 0.11 s |
| rodinia-nw | 121661 | 0.12 s |
| rodinia-pathfinder | 24206 | 0.09 s |
| parboil-sgemm | 292652 | 95.00 s |
| parboil-spmv | 1528043 | 246.72, 248.39 s |
| parboil-stencil | 2974708 | 136.70 s |

Focused local tests passed `trace-semantic-validation`, `trace-v2-container`,
`trace-v2-fixtures`, `model-gpu-replay-driver`, and
`model-replay-access-mode`. Two compressed indexed fixtures reach the deferred
instruction and lane semantic error branches and require the complete file
offset detail. A fault-injecting reader reaches the full-GPU seam and requires
the complete launch detail. The complete native remote lane passed 56/56.

## Artifacts

The baseline, candidate, report diffs, timing files, and gprof outputs remain on
`4090` under:

```text
$HOME/nvarchsim-mvp-step3-results/
  baseline-hotspot/
  baseline-spmv-run1/
  candidate-hotspot-run1/
  candidate-hotspot-run2/
  candidate-spmv-run1/
  candidate-spmv-run2/
  candidate-fixed-suite/
  final-hotspot-run1/
  final-hotspot-run2/
  final-spmv-run1/
  final-spmv-run2/
  final-fixed-suite/
  gprof-hotspot/
  gprof-spmv/
```
