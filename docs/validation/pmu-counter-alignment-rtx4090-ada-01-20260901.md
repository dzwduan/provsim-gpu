# RTX 4090 PMU alignment on ada-01

Status: direct instruction and L1 traffic counters are closed for one
same-binary Hotspot trace. The run uses only SSH alias `ada-01`
(`ada-01.example`), device 0, an RTX 4090 (CC 8.9, 128 SMs), driver
`565.57.01`, CUDA `12.6.85`, and Nsight Compute `2024.3.2.0`.

The hardware command used `ncu --target-processes application-only
--cache-control none --clock-control none --csv` with the 39 metrics in
`scripts/workload_common.py`. NCU emitted its expected uncontrolled-cache and
unlocked-clock warnings; no profiler error occurred and the command exited
`0`. The executable, arguments, input directory, and trace are the same ones
recorded by the retained Rodinia Hotspot campaign.

The simulator replay used the current full-GPU composition:

```sh
build/tools/nvas-sim/nvas-sim \
  --config config/trace_reader.txt \
  --config config/target_rtx4090.txt \
  --config config/memory_structure.txt \
  --config config/memory_latency.txt \
  --config config/sm_core.txt \
  --config config/sm_replay.txt \
  --config config/tensor_pipe.txt \
  --config config/run_sm89_full_gpu.txt \
  --reader v2 --full-gpu \
  --report simulation.txt rodinia-hotspot.nvtrc
```

The report finished naturally with `sim.mode=full_gpu`,
`sim.modeled_sm_count=128`, `sim.finished=1`, and no simulator fault. The
compact local record is
[`pmu-counter-alignment-rtx4090-ada-01-20260901.txt`](pmu-counter-alignment-rtx4090-ada-01-20260901.txt).
The comparison tool is:

```sh
python3 scripts/pmu-compare.py \
  --simulation simulation.txt \
  --ncu ncu/kernels.json \
  --campaign campaign.json \
  --output pmu
```

The archived run uses the host label `ada-01`. New comparisons require a
recorded hostname, `gpu=NVIDIA GeForce RTX 4090`, CC `8.9` and `sm_count=128`.
Use a private lane with `target.hostname` to restrict collection to one host.
The NCU capture and simulator report both contain seven kernel launches; a
launch-count mismatch is a blocker.

## Closed counters

The values below are aggregate sums over seven Hotspot kernel launches. The
hardware values come from the fresh NCU capture at
`$HOME/nvarchsim-cache-results-20260820/campaign-dc37f80-v3-20260821/rodinia-hotspot/pmu-full3/hardware.csv`.
The simulator values come from the replay report generated with the current
checkout.

| Counter family | Hardware | Simulator | Result |
|---|---:|---:|---|
| warp instructions | 1,131,246 | 1,131,246 | 0% |
| global load instructions | 7,168 | 7,168 | 0% |
| global store instructions | 780 | 780 | 0% |
| global reduction instructions | 0 | 0 | 0% |
| shared load instructions | 80,994 | 80,994 | 0% |
| shared store instructions | 34,617 | 34,617 | 0% |
| shared atomic instructions | 0 | 0 | 0% |
| physical LSU instructions | 130,727 | 130,727 | 0% |
| physical ADU instructions | 48,128 | 48,128 | 0% |
| physical ALU instructions | 376,320 | 376,320 | 0% |
| physical FMA instructions | 174,621 | 174,621 | 0% |
| physical FP64 instructions | 147,941 | 147,941 | 0% |
| physical tensor instructions | 0 | 0 | 0% |
| physical XU instructions | 17,920 | 17,920 | 0% |
| global L1 sectors | 28,506 | 28,506 | 0% |

The physical-pipe counters are observational buckets. They are checked against
the NCU `smsp__inst_executed_pipe_*` counters, which the rows above match
exactly, and allow shared paths:
`IMAD` is counted on FMA, `FCHK` on XU, and `S2R` on both LSU and ADU. The
existing `pmu.pipe_*` fields remain logical simulator resource buckets and are
reported separately; they are not substituted into the physical comparison.

## Unclosed observations

Two NCU attribution differences are retained as diagnostics rather than model
errors:

| Counter | Hardware | Physical observation bucket | Difference | Interpretation |
|---|---:|---:|---:|---|
| `smsp__inst_executed_pipe_cbu.sum` | 55,877 | 131,653 | +135.612% | the trace contains 75,776 direct `BRA` rows; NCU's CBU counter does not attribute those rows |
| `smsp__inst_executed_pipe_uniform.sum` | 103,936 | 111,104 | +6.897% | the trace contains 7,168 `UIMAD` rows; this NCU metric does not attribute them |

The trace-derived counts are a classification audit, not fitted values. The
comparison output labels these rows `attribution-gap` and lists them separately
from the next-experiment priority order.

The aggregate L2 row is intentionally `scope-mismatch`: NCU reports
`lts__t_sectors_op_read.sum + lts__t_sectors_op_write.sum = 49,492`, while the
simulator's `memory.two_level.l2-sector-hits + l2-sector-misses = 28,506` covers
data-cache requests only. An NCU `lts__t_sectors_srcunit_l1_*` capture on this
driver returned zeros, so it cannot close the source boundary. The comparator
does not turn this difference into a cache parameter. DRAM bytes are also
scope-mismatched: the current capture reports zero, but the retained older
capture reported 2,176 bytes under the same unlocked-cache conditions, while
the simulator preloads trace memcpy sectors into L2.

Likewise, `smsp__warps_issue_stalled_lg_throttle.sum = 0` and the simulator's
memory-queue-full cycles are different attribution systems. Long/short
scoreboard counters are hardware-only because the simulator has no equivalent
counter. These rows remain visible in the JSON/Markdown report but do not enter
the direct priority list.

The current result therefore closes the PMU observation surface needed before
latency work. The next independent baseline task is to resolve the CBU/UIMAD
counter attribution and obtain an L2 source-isolated capture. No latency,
bandwidth, queue, cache, or scheduler parameter is changed from these errors,
and no parameter-fitting path exists in the comparator (`parameter_transfer` is
`false`).
