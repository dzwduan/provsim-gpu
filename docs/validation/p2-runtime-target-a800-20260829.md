# P2 runtime and target contracts

The replay path now separates runtime ordering from CTA placement with
`RuntimeDependencyGraph`. Same-stream launches receive a predecessor edge and
are admitted in stream order. A trace with multiple streams is rejected when it
does not carry event dependency records; the driver does not silently turn
independent CUDA streams into API-order serialization. The current V2 schema
does not yet encode event-record/wait records, so this is an explicit
`NVSIM-E-FIDELITY-UNAVAILABLE` boundary.

The graph has a cycle check and reports stream count, cross-stream edge count,
and the number of event records actually encoded (currently zero) in full-GPU
replay reports. A single-stream A800 trace reports one stream, zero cross-stream
edges and zero dependency records. The multi-stream rejection and graph
readiness rules are covered by `model-runtime-dependency-graph` and
`model-gpu-replay-driver` tests.

Target identity is a machine-checkable tuple:

```text
trace_arch / device_sku / timing_model / fidelity_tier
```

The A800 configuration is `sm_80 / a800 / a800_sm80_functional_v1 / bringup`.
The RTX 4090 configuration is `sm_89 / rtx4090 / ada_rtx4090_v1 / correlated`.
The RTX 5090 configuration is `sm_120 / rtx5090 / blackwell_sm120_bringup_v1 /
bringup`. A correlated tier is rejected unless its timing model names the same
SKU. Per-function targets already carried by V2 schema 4 are checked against
the modeled target; unsupported mixed cubin targets fail before replay.

The existing V2 per-function target field is sufficient for the current mixed
target extension. Static function canonical order is `(name, target_id)`, so
same-name functions from different cubins can coexist and retain independent
decoder selection. A separate `module_id`/cubin table is deferred until a fresh
mixed-target producer trace requires module-level identity beyond that key.
