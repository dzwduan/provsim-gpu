# RTX 4090 structural baseline

Status: the sm_89 instruction-supply geometry has been updated from the former
capacity-inconsistent placeholder. No latency value was changed in this slice.

The only hardware lane considered here is `ada-01` (`ada-01.example`),
device 0 of four GeForce RTX 4090 (AD102) cards, driver `565.57.01`, CUDA
`12.6.85`, and Nsight Compute `2024.3.2.0`. Results are labeled with this
device and toolchain; no other SSH lane is used.

## Structural evidence

The device probe is in an external repository at
`$HOME/nv_patent/spec/sm/tests/rtx4060/rtx4090_structural_probe.cu`.
That repository also holds the original output at
`$HOME/nv_patent/spec/sm/tests/rtx4060/rtx4090_structural_probe.ada-01.txt`.
The source and report were added to `nv_patent` before this configuration
change, as the cross-repository evidence owner.

The device-0 query returned exit code `0` and reported:

| Resource | Value | Source |
|---|---:|---|
| compute capability | 8.9 | `cudaGetDeviceProperties` |
| SM count | 128 | `cudaGetDeviceProperties` |
| warp width | 32 | `cudaGetDeviceProperties` |
| resident threads / SM | 1536 | `cudaGetDeviceProperties` |
| resident warps / SM | 48 | queried values, exact division |
| resident CTAs / SM | 24 | `cudaDevAttrMaxBlocksPerMultiprocessor` |
| registers / SM | 65536 32-bit registers | `cudaGetDeviceProperties` |
| shared memory / SM | 102400 bytes | `cudaGetDeviceProperties` |
| opt-in shared memory / block | 101376 bytes | `cudaGetDeviceProperties` |
| reserved shared memory / block | 1024 bytes | `cudaGetDeviceProperties` |
| L2 capacity | 75497472 bytes | `cudaGetDeviceProperties` |
| memory interface | 384 bits | `cudaGetDeviceProperties` |

The retained AD102 structural probes add these per-SMSP/per-SM observations:

| Structure | Baseline | Evidence boundary |
|---|---|---|
| RF banks | 2 / SMSP | `rf_bank2` physical-register classification; deliberate three-same-bank penalty remains unmeasured |
| LSU/LG admission | 5 retained independent global-load instructions / SMSP | patched-SASS `lsu_frontend`; not a PRT count |
| MIO/shared admission | 7 retained conflict-free shared instructions / SMSP | patched-SASS `lsu_frontend`; shared aggregation is separate |
| L0 instruction supply | approximately 64 KiB / SMSP | AD102 footprint knee: no 32 KiB knee, first knee at 64 KiB |
| L1 instruction supply | approximately 128 KiB / SM | AD102 footprint knee: second knee at 128--144 KiB |
| shared-memory banks | 32 x 4-byte banks | shared-bank probe and Ada organization |
| data line / sector | 128-byte line / 32-byte sector | cache-line and NCU traffic probes |
| global store policy | write-through + write-allocate | AD102 NCU: cold store miss allocates a readable L1 sector; four store sectors are forwarded to L2 |
| L2 slices | 36 LTS instances | device attributes and capacity; slice identity/hash unresolved |
| DRAM controller domains | 12 | Ada publication; detailed wiring unresolved |
| constant L0 | 32 lines x 64 bytes | constant-cache capacity/line probe |
| data L1 organization | 32 sets, up to 32 ways; effective ways follow carveout | structural hypothesis from the frontend specification; physical set hash and replacement are unresolved |
| translation topology | two LTP uTLBs/TPC plus one RGG uTLB/GPC | driver-source structure is recorded in `nv_patent`; capacity, page selection, and timing are not modeled |

The instruction-cache set/way organization used by the frontend spec is
`L0 = 128 sets x 4 ways` and `L1I = 128 sets x 8 ways`. The capacity knees are
direct AD102 evidence; the exact index/replacement organization is a quoted
design organization and remains a separate experiment. This distinction is
recorded in the parameter provenance instead of treating a capacity knee as a
set-map measurement.

The ada-01 LSU rerun on 2026-09-01 exited `0` and retained the five-instruction
front-end absorption and multiwarp shared-segment transition. Its compact
record is maintained in
`$HOME/nv_patent/spec/sm/tests/rtx4060/lsu_frontend.ada-01.20260901.txt`.

The PMU-first comparison is maintained in
[`pmu-counter-alignment-rtx4090-ada-01-20260901.md`](pmu-counter-alignment-rtx4090-ada-01-20260901.md).
It closes the direct instruction/L1 traffic surface before any latency
alignment. Physical pipe observations and logical simulator buckets are kept
separate; NCU attribution and L2 source gaps remain explicitly unresolved.

## Configuration change

`config/sm_core.txt` now contains:

```text
sm.icache.l0.sets = 128
sm.icache.l0.ways = 4
sm.icache.l1.sets = 128
sm.icache.l1.ways = 8
memory.l1.sets = 32
memory.l1.associativity = 32
```

The four instruction-cache geometry values are tagged `paper-quoted`;
`memory.l1.sets` and `memory.l1.associativity` are tagged `assumed` because
the direct probe rejects the former four-set selector but does not identify the
replacement array. `sm.icache.line_bytes`
remains `ada-measured`. `sm.icache.l0.hit_latency`,
`sm.icache.l1.hit_latency`, and `sm.icache.l1.miss_latency` are unchanged and
remain latency assumptions for the next slice. Data-L1 mapping/replacement,
PRT, L1 MSHR, translation, and L2 hash are unchanged.

## Verification

The following local tests were run after the configuration edit and exited `0`:

```text
build/tests/model/model_sm_issue_test config/sm_core.txt config/tensor_pipe.txt build/tests/model/scratch/sm
build/tests/model/model_sm_memory_test config/sm_core.txt config/tensor_pipe.txt build/tests/model/scratch/sm
build/tests/model/model_sm_spinloop_test config/sm_core.txt config/tensor_pipe.txt build/tests/model/scratch/sm
build/tests/model/model_sm_environment_test config tests/fixtures/probe
build/tests/model/model_gpu_task_engine_test config/target_rtx4090.txt config/target_rtx5090.txt
build/tests/model/model_memory_params_test config/memory_structure.txt build/tests/model/memory-scratch
build/tests/model/model_memory_environment_test config/target_rtx4090.txt config/memory_structure.txt config/memory_latency.txt build/tests/model/memory-scratch
build/tests/model/model_gpu_replay_driver_test config build/tests/model/scratch
```

The remote probe command was:

```sh
ssh ada-01 'CUDA_VISIBLE_DEVICES=0 \
  ~/nvarchsim-4090-align/rtx4090-structural-probe-v1 0'
```

It exited `0` on 2026-09-01. An independent agent rerun is not available in
this session; this is a single-agent verification record and must be rerun
before a release-level claim.

Two existing ada-01 sm_89 v2 traces were also replayed with the refreshed
configuration and exited `0`:

```text
build/tools/nvas-sim/nvas-sim --config config/trace_reader.txt --config config/target_rtx4090.txt --config config/memory_structure.txt --config config/memory_latency.txt --config config/sm_core.txt --config config/sm_replay.txt --config config/tensor_pipe.txt --config config/run_sm89_full_gpu.txt --config config/run_model_workloads.txt --reader v2 --full-gpu \
  --report temp/gemm-1cta-full-structural.txt temp/gemm-1cta-ada-01.nvtrc
build/tools/nvas-sim/nvas-sim --config config/trace_reader.txt --config config/target_rtx4090.txt --config config/memory_structure.txt --config config/memory_latency.txt --config config/sm_core.txt --config config/sm_replay.txt --config config/tensor_pipe.txt --config config/run_sm89_full_gpu.txt --config config/run_model_workloads.txt --reader v2 --full-gpu \
  --report temp/irregular-r1-full-structural.txt temp/irregular-r1-ada-01.nvtrc
```

Both traces were accepted by `nvtrc-inspect` as target `sm_89`; the full
command includes the existing `run_model_workloads.txt` overlay for its
ATOMS.ADD row. This checks the changed cache geometry through real launch,
CTA, memory, and report paths without using the resulting cycle counts to
select a parameter.

## Still open

The structural baseline does not close exact L0/L1 set hashing or replacement,
IBuffer depth, data-L1 mapping, L2 slice identity, PRT/MSHR capacities, or
translation topology. The patched PRT cubin experiment ran on the same card but
was rejected: `smsp__warps_issue_stalled_lg_throttle` stayed zero at both 64 and
65 accesses, so it supplies no capacity value. These items remain explicit
open assumptions and are not selected from workload MAPE.
