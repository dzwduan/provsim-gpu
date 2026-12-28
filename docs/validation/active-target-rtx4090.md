# RTX 4090 hardware record, September 2026

Status: `ada-01` target identity, structural baseline, and PMU collection
verified on 2026-09-01. Complete application inputs and a new full workload
campaign remain separate work.

This record uses the pseudonym `ada-01` for the collection host.

```text
host                 ada-01.example
device 0             NVIDIA GeForce RTX 4090
compute capability   8.9
driver               565.57.01
CUDA compiler        12.6.85
Nsight Compute       2024.3.2
NVBit                not used for the structural/PMU run
```

The ada-01 device query reports 128 SMs. The retained structural probes and
the expanded NCU PMU run both exited `0`; their evidence is recorded in
`docs/validation/rtx4090-structural-baseline.md` and
`docs/validation/pmu-counter-alignment-rtx4090-ada-01-20260901.md`.
See [the running guide](../running.md) for selecting a local or remote host.

The previous `4090`/`ada-02.example` acceptance record is historical. It
is retained below and in the `provenance/gpu-host-4090-*` files; its host is not
used for current measurements.

### Former `4090` lane record (historical)

The following paragraphs describe the 2026-08-26 `4090` lane and are retained
for provenance only.

The `driver` field in the historical `measurements-rtx4090.md`,
`measurements-sm89.md`, and `measurements-sm80.md` files came from
`cudaDriverGetVersion` and denotes CUDA driver API compatibility. The active
record corrects that field to the NVIDIA package driver reported by
`nvidia-smi`; the CUDA toolkit remains a separate field.

The system CUDA 13.3 compatibility build also compiled both NVBit tools and
passed the 56 non-hardware tests. Its hardware test was rejected because it
generated 32 instructions inside `spinloop_wait_k32`; the CUDA 12.6 acceptance
manifest records 39. The harness stopped with:

```text
NVSIM-E-REGION-INSTRUCTIONS-CHANGED: spinloop_wait_k32 on sm_89 holds 32
instructions between its two clock reads; the manifest records 39
```

The seven-instruction difference is in the producer's one-time release path;
the manifest already records the same 32-instruction outcome for a previous
CUDA 12.8 build. Every numeric row printed before the CUDA 13.3 failure belongs
to a rejected run and is not admitted as evidence. The manifest is not changed
to accept a different region, and no model parameter is changed from this
output.

A clean detached `gpu-app-collection` worktree at manifest commit
`1d6922b811d98d4e5907d041edf647cd9d94ce5c` is available under
`$HOME/nvarchsim-inputs/gpu-app-collection`. The official 2.4 GiB data
archive download was terminated after transferring at about 7 KiB/s; the
partial file is retained for resumable transfer. Complete application campaigns
remain blocked until the exact official inputs are present. No substitute data
is used.

Neither remaining input nor baseline blocker authorizes workload fitting. MAPE
remains an output and cannot select latency, capacity, bandwidth, mapping,
scheduler order, or queue depth.

The active Accel-Sim framework checkout is currently modified and unbuilt. It
is inventory only, not an active comparison baseline.
`docs/accel-sim-inventory.txt` records its exact revision and dirty state.
Existing Accel-Sim comparisons from earlier hosts remain historical until an
independent trace and simulator run is completed on `ada-01`.
