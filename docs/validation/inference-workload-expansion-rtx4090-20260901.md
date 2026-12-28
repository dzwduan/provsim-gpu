# Scenario-balanced inference workload expansion

This snapshot covers the September 2026 RTX 4090 campaign on `ada-01`.
GPT-2, ResNet-20, dynamic MoE and paged attention had completed when the
report was written. The BERT run was still in progress and is excluded
from these results.

## Method

The workload categories are informed by the Accel-Sim 2.0 evaluation, but the
simulator design and change policy remain those of the HPCA 2021 NVArchSim
paper. In particular:

- traces carry SASS execution, dependencies and addresses, not target timing;
- the simulator remains single-threaded and event-driven;
- component fidelity increases only after independent hardware evidence shows
  that a missing mechanism affects a supported workload;
- workload MAPE is report-only and never selects a latency, capacity,
  bandwidth, mapping, queue or scheduling parameter.

`config/inference_workloads.json` currently defines five cases across five
scenarios: GPT-2 prefill-forward, BERT encoder inference, ResNet-20 vision
inference, variable-work dynamic MoE decode, and growing-KV paged-attention
decode. The last two are explicitly native performance fixtures rather than
complete production models.

The primary aggregate is scenario macro MAPE. Each scenario first averages its
complete workload cases, and the final row gives every scenario equal weight.
Kernel and launch counts do not weight this value. Launch-weighted MAPE remains
a secondary diagnostic, so a suite containing many repeated kernel instances
cannot dominate the primary conclusion.
Native mechanism fixtures retain their own scenario rows but are excluded from
the `All scenarios` application aggregate.

## Environment

```text
host                 ada-01.example (`ada-01`)
gpu                  NVIDIA GeForce RTX 4090
compute capability   8.9
SMs                  128
driver               565.57.01
CUDA                 12.6.85
Nsight Compute       2024.3.2.0
Nsight Systems       2024.5.1.113-245134619542v0
NVBit                1.8
```

The synchronized source tree is based on `5abd7f7` with the local workload
expansion diff and is recorded as dirty in each campaign. It is test evidence,
not a clean-commit publication result. CMake used the existing LZ4/zstd prefix
on `ada-01`. The CUDA/NVBit build and all 70 tests on the remote lane passed;
the local portable suite is 69/69.

The official Accel-Sim application archive passed gzip validation, expanded to
6.4 GiB under
`$HOME/modern-gpu-simulator-micro-2025/nv_trace/gpu-app-collection/data_dirs`,
and contains every input required by the existing eight-workload manifest.

## Completed results

Nsys, NCU and replay launch counts agree for every completed case. Each replay
completed every CTA and reports no simulator fault, unknown shared conflict or
unsupported tensor row. The two diagnostic fixtures are retained as separate
scenario rows and are excluded from the application aggregate.

| Case | Scenario | Launches | HW cycles | Sim cycles | Signed error | Launch MAPE | Replay wall | Trace |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| GPT-2 124M BF16 prefill | decoder-only inference | 196 | 2,108,221 | 2,475,481 | +17.42% | 15.90% | 367.030 s | 116.81 MiB |
| ResNet-20 FP32 forward | vision inference | 49 | 749,306 | 733,689 | -2.08% | 7.77% | 14.750 s | 0.81 MiB |
| Dynamic MoE FP32 decode (fixture) | mixture-of-experts inference | 180 | 2,940,551 | 2,917,705 | -0.78% | 3.35% | 12.000 s | 0.16 MiB |
| Paged attention FP32 decode (fixture) | attention inference | 128 | 953,478 | 902,456 | -5.35% | 5.66% | 1.110 s | 0.19 MiB |

The GPT-2, ResNet-20, dynamic MoE and paged-attention values above were
observed before the host reboot; their `/tmp` campaign directories were
removed by that reboot and are not currently artifact-backed. They remain
historical observations only; no simulator parameter changed in response.

## BERT in progress

BERT hardware collection and trace generation completed on `ada-01`. The new
trace records 156 launches, 107,817,214 dynamic warp instructions and
130,201,806 bytes. The full-GPU replay is running as an unbounded foreground
child of the campaign; no `timeout` wrapper or termination deadline is used.
Until it exits naturally, no BERT cycle, MAPE or wall-time value is inferred
from partial files.

The workload is `BertModel(BertConfig())` from Transformers 5.15.1, using
PyTorch `2.13.0+cu126`, Python 3.10.12, FP32, batch size 1, sequence length
128, seed 20260827 and `torch.set_float32_matmul_precision("high")`. The
model has 109,482,240 parameters. The tracer uses `nvtrc-v2` schema 4 with
`NVTRC_BLOCK_PARTITION=instruction`; the recorded trace has 61,577 warps,
9,553,798 memory records and 285,069,935 lane addresses, with no allocation
address outside the observed mappings.

The replay binary is the synchronized tree's
`$HOME/nvarchsim-benchmark-expansion-20260901/build/tools/nvas-sim/nvas-sim`,
recorded at 1,545,880 bytes with source identity `5abd7f7` plus the dirty
worktree changes. It includes the supply-wait mask optimization validated by
the remote 70-test build.

The p1 artifacts are retained under
`$HOME/nvarchsim-inference-results-20260901/bert-p1`. The host
reboot at 05:42 removed the earlier `/tmp` p0 trace and process; that run has no
completion result and is not used as a substitute.

An earlier `bert-p0` replay was stopped manually after an incorrectly chosen
one-hour observation limit. That was an operator control error, not a simulator
exit or a workload failure. Its obsolete trace has been removed; the current
run is not subject to that limit.
