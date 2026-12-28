# SM80 multi-workload performance on A800

Status: performance-only trace and replay campaign complete. Architecture
accuracy is not claimed and no workload result selected a model parameter.

## Environment

- Host: `ssh a800`, NVIDIA A800-SXM4-80GB, compute capability 8.0, 108 SMs.
- Driver: 570.133.20. CUDA: 12.8.93. NVBit: 1.8.
- Source: the current MVP integration worktree with the SM80 tracer build and
  target-specific configuration added by this campaign.
- Persistent source and build:
  `/mnt/workspace/nvarchsim-a800-20260827` and its `build-sm80` directory.
- Runtime artifacts: `/mnt/workspace/nvarchsim-a800-speed-20260828`.

The host root filesystem reported active ext4 errors. Source and final results
therefore use the NFS workspace, while timed trace and replay files were first
written to `/dev/shm` so filesystem damage and NFS write latency did not enter
the measured wall times.

## Method

Every workload ran sequentially on device 0 through three separate processes:
native execution, NVBit trace collection, and full-GPU replay. Trace collection
used V2 stage 5 and `NVTRC_BLOCK_PARTITION=instruction`. Replay composed:

```text
trace_reader_sm80.txt
target_a800.txt
memory_structure.txt
memory_latency.txt
sm_core_sm80.txt
sm_replay.txt
tensor_pipe.txt
run_sm80_smoke.txt
```

GEMM and spinloop additionally composed the existing
`run_whole_kernel_atomic.txt`, whose atomic row is tagged assumed. BERT-base
also composed `run_model_workloads.txt` for its shared atomic row. Its final
throughput replay used the separate `run_sm80_traced_count.txt` selection after
the operand-driven run exceeded the campaign timeout. Native wall time includes
CUDA process and context startup and is not a kernel-only latency measurement.

| Workload | Fixed arguments | Native wall (s) | Trace wall (s) | Trace size (MiB) | Warp instructions | Replay run (s) | Replay rate (warp-inst/s) | Sim cycles |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vector add | 1,048,576 elements, 4 repeats | 0.78 | 3.49 | 5.52 | 2,097,152 | 4.185 | 501,152 | 33,260 |
| Divergent | 262,144 elements, 4 repeats | 0.71 | 5.21 | 1.62 | 6,848,512 | 16.812 | 407,356 | 28,830 |
| Irregular gather | 262,144 elements, 8 hops, 4 repeats | 0.65 | 4.97 | 26.20 | 2,555,904 | 11.184 | 228,529 | 309,994 |
| Spinloop | work 64 | 0.65 | 0.92 | 0.01 | 111 | 0.001 | 88,755 | 1,500 |
| BERT attention corpus | 12 heads, sequence 128, head size 64 | 0.47 | 9.08 | 0.93 | 3,078,144 | 13.949 | 220,667 | 272,610 |
| CIFAR ResNet-20 | batch 1, FP32, 49 launches | 0.65 | 14.49 | 0.81 | 7,956,525 | 16.103 | 494,115 | 262,762 |
| Tiled FP32 GEMM | n=1024, 108 CTAs, 32 tiles | 3.83 | 25.13 | 0.20 | 9,909,756 | 55.440 | 178,746 | 94,371 |
| BERT-base forward | 109,482,240 params, sequence 128 | 10.42 | 163.11 | 82.51 | 123,863,783 | 252.088 | 491,352 | 2,479,941 |

All eight native runs and traces completed. All eight final replays reported
`sim.finished = 1` and `sim.fault.identifier = none`. Across the campaign,
156,309,887 warp instructions replayed in 369.762 seconds, an aggregate rate
of about 422,731 warp instructions per second. Trace collection took 226.40
seconds and produced 117.80 MiB of containers. Peak per-workload RSS was
31,452,656 KiB for tracing and 1,554,992 KiB for replay.

## Configuration correction

The first divergent, irregular, and BERT replays exposed a shared configuration
error: the A800 task engine admitted 64 resident warps per SM while the SM89
core file allocated only 48 pipeline slots. The failure occurred after exactly
1,296 CTAs, or 108 SMs times 12 four-warp CTAs. The final runs use the separate
`sm_core_sm80.txt`, where the CUDA-reported 64-warp capacity is target-measured.
Timing values not independently established on A800 remain unchanged and any
Ada-only provenance is downgraded to assumed. No workload timing or error was
used in that correction.

The cycle totals above describe that retained campaign configuration. The
current `sm_core_sm80.txt` subsequently replaced its copied Ada execution rows
with A800 FMA/ALU measurements from `docs/validation/measurements-sm80.md`; the
rows that have no independent source are listed as pending replacement in
`docs/evidence/evidence-sm80-cuda-machine-table.md`. That
change was not selected from these workload totals, and the table above is not
presented as a rerun under the newer parameters.

The first BERT-base operand-driven replay was stopped after 1,237.59 seconds
without a report. Its complete trace contains 4,192,384 instructions inside a
declared spinloop region. The reported BERT-base speed uses the explicit
`replay_traced_count` throughput selection and is not presented as an
operand-driven timing result.

## Interpretation limits

This campaign measures tracer and simulator host throughput for fixed SM80
workloads. It does not provide A800 cycle MAPE, kernel-only native time, or an
Accel-Sim speedup because matching hardware-counter and Accel-Sim runs were not
collected. The reported simulated cycles must not be used as an SM80 accuracy
claim until the assumed timing rows are independently measured.
