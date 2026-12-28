# SM120 trace and replay bring-up on RTX 5090

Status: execution bring-up complete on `ssh 5090`; architecture correlation is
not claimed.

## Scope

This work proves that a target other than Ada can be traced, stored, decoded and
replayed without borrowing Ada control decoding or tensor throughput. It adds a
target identity spanning cubin inspection, producer validation, V1/V2 storage,
reader validation and the modeled resource selection.

The current container contract remains target-homogeneous. A process that loads
mixed-target modules still stops rather than decoding one architecture as
another. That limitation matters for complete GPT-2 and BERT executions using
precompiled CUDA libraries and remains open in [the design notes](../architecture/nvas-ref.md) section 2.

## Implemented target boundaries

- CUDA ELF ABI 7 and 8 flags are decoded into an SM version before tracing.
- Target ID 1 selects the `sm_89` control decoder; target ID 2 selects an
  independent `sm_120` decoder. Producer and reader extraction implementations
  remain separate and are compared exhaustively over the encoded control
  region in tests.
- V1 and V2 containers publish their target. `nvas-sim` rejects a mismatch
  between the trace target and `target.compute_capability`.
- Opcode extensions, constant-memory latency overlays, tensor implementations,
  occupancy resources, shared-memory carveout tiers and corresponding L1 tiers
  are selected through the target rather than fixed Ada constants.
- The SM120 tensor target currently implements no timing forms. An observed
  HMMA row is reported as unsupported instead of receiving the SM89 issue rate.

The RTX 5090 resource file records CUDA runtime properties measured on device 0
and the compute-major-12 occupancy constants exposed by CUDA 13.3. The assumed
two-SM TPC grouping and one-cycle kernel activation are stated in the config.
They exist only to make the smoke path executable and were not selected against
application error.

## Remote evidence

The tracer was built with CUDA 13.3 and NVBit 1.8 for `sm_120`. All rows below
finished without a simulator fault using `config/target_rtx5090.txt`,
`config/trace_reader_sm120.txt` and the fixed-latency smoke memory model.
The CUDA build's applicable simulator/tracer tests pass.
`microbench-ground-truth` is registered but reports skipped at runtime because
its manifests contain only independently established SM80 and SM89 region
counts and expected values; SM89 values are not reused as SM120 evidence.

| Trace | Launches | Warp instructions | Warps | CTAs | Lane addresses | Sim cycles | Run time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Minimal smoke | 1 | 6 | 1 | 1 | 0 | 524 | below 1 ms |
| Vector add | 1 | 2,560 | 128 | 32 | 12,288 | 735 | 0.011 s |
| BERT attention corpus | 3 | 3,151,872 | 15,360 | 4,608 | 52,194,816 | 182,542 | 58.735 s |
| BERT attention corpus, stage 5 | 3 | 3,151,872 | 15,360 | 4,608 | 52,194,816 | 182,542 | 55.120 s |
| HMMA smoke | 1 | 17 | 1 | 1 | 1 | 561 | below 1 ms |

The HMMA replay reports `gpu.sm.tensor_rows_unsupported = 1`, which is the
intended result until an SM120 tensor mechanism has independent evidence.

## Trace compression and host cost

The uncompressed BERT trace is 722,055,566 bytes, or 229.09 bytes per dynamic
warp instruction. Stage 5 produces 892,754 bytes, or 0.28 bytes per instruction,
with a 0.7204 stride hit rate. The two replay reports have identical simulated
cycles and architecture statistics after excluding paths and elapsed/rate rows.

| BERT container | Open | Run | Wall | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Uncompressed | 5.425 s | 58.735 s | 64.53 s | 2,120,208 KiB |
| Stage 5 | 2.131 s | 55.120 s | 57.60 s | 1,538,764 KiB |

This corpus is a hand-written performance probe, not a production BERT forward.
The table measures trace/replay throughput only. There is no hardware-cycle
reference here, so no speedup-over-hardware or simulation-error number is
reported and none of these results may select a timing parameter.

## Evidence location

Trace containers, SASS, tracer summaries, size reports, replay reports and
`time -v` summaries are retained at:

```
/x2robot_v2/share/test/nvarchsim/sm120-20260824
```

## Remaining work

- Measure Blackwell launch activation, memory hierarchy, pipeline and tensor
  mechanisms before making an RTX 5090 accuracy claim.
- Provide target-qualified L1/interconnect/DRAM configuration before using the
  two-level memory model; the current smoke run deliberately uses fixed latency.
- Resolve mixed-target production processes and trace complete GPT-2 and BERT
  forwards without omitting library kernels.
- Run the full regression and the independent Claude review before merging this
  implementation.

## Current-branch performance rerun, 2026-08-27

This section is performance-only evidence from commit `5a1c693`. It does not
supersede the scope above and makes no SM120 timing-accuracy claim.

Environment:

```text
SSH alias       5090
GPU             NVIDIA GeForce RTX 5090
compute         12.0
driver          595.45.04
CUDA            13.3.33
NVBit           /opt/nvbit-1.8
configured SMs  170
```

The current branch rebuilt `nvtrc_trace.so`, `nvtrc_count_sm120.so`, the
sm_120 vector corpus, and `nvas-sim`. The hardware-sm120 NVBit test passed in
1.19 seconds. A larger vector run used 1,048,576 elements and 16 launches:

| Metric | Value |
|---|---:|
| Trace wall time | 46.51 s |
| Trace peak RSS | 3,559,524 KiB |
| Dynamic warp instructions | 10,485,760 |
| Warps | 524,288 |
| Lane addresses | 50,331,648 |
| Unmapped lane addresses | 0 |
| Container bytes | 23,143,733 |
| Replay wall time | 169.61 s |
| Replay run time | 168.660235 s |
| Replay peak RSS | 146,432 KiB |
| Replay throughput | 62,170.9 warp instructions/s |
| Simulated cycles | 133,952 |
| Launches / CTAs | 16 / 131,072 |
| Unsupported tensor rows | 0 |
| Simulator fault | none |

This is a functional fixed-latency SM120 replay. The workload has no tensor
instructions and the figures measure tracer and simulator host performance,
not RTX 5090 cycle accuracy.

The current-branch `bert_attention` trace did not pass the same strict path:
after 26.15 seconds the encoder rejected a lane address covering offset 1024 in
an allocation whose recorded length was zero. No container was accepted. The
older retained SM120 BERT trace also fails current reader validation at that
record, so it is not current-branch performance evidence. Production BERT or
GPT-2 performance experiments on 5090 require fixing allocation capture and,
for tensor workloads, implementing or explicitly excluding unsupported SM120
tensor forms.
