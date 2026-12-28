# Evidence: indexed region replay and active shared access

Status: run on 4090D, with the working tree based on commit `9e1d004`.
Scope: the replay path used by the Stage 4 region campaign, and shared-memory
       accesses whose lane addresses are intentionally absent from the trace.
Device: `ada-d.example`, eight visible NVIDIA GeForce RTX 4090 D
        devices, compute capability 8.9.
Toolkit: CUDA 12.8, GCC 11.4.0.
Date: 2026-08-20.

---

## 1. Profiling permission

Nsight Compute 2025.1.1 connected to the application but returned
`ERR_NVGPUCTRPERM`. The container user is `root`, so this is the host's GPU
performance-counter policy, not a missing CUDA execution permission. A minimal
`sm_89` kernel compiled, launched, synchronized and copied back successfully.
No PMU value is used below.

## 2. Lookahead reproduction

The old sequential region filter made the result depend on
`replay.supply.rows_ahead`. The same `warp_scheduling_w1` container produced:

```
rows_ahead       simulated cycles
512              242768
2048             225026
8192             159436
32768             87300
131072            66257
```

The hardware and model parameters were unchanged. This was a replay-supply
artifact: the sequential filter had read one warp's run and left later warps
without rows to fetch.

The region filter now preserves the inner v2 reader's indexed access. It seeks
each warp, discards that warp's prologue through the opening clock read, emits
rows until the closing read, and drains its tail without making the caller hold
the other warps.

On the same 4090D build and the same container:

```
rows_ahead       simulated cycles  cycles_at_budget  warps_sought
1                       66257                 0             4
2048                    66257                 0             4
131072                  66257                 0             4
```

The all-69-point campaign produced 69/69 trace successes and 69/69 replay
successes. A second all-69-point pass with `rows_ahead = 1` matched every
default-budget cycle count.

## 3. Active shared access without lane addresses

`tracer/nvbit/static_pass.cu` does not capture shared or local virtual addresses:
the trace has no allocation identity with which to encode them. Before this
change, an active shared instruction with `lane_count = 0` took the
zero-line direct-completion path in `SingleClientEnvironment::submit`, so it
never occupied the existing 128-byte / 64-byte-per-cycle shared port.

`MemoryAccess` now carries the executed-lane mask. An active address-less shared
access is represented as one request to the existing memory model; a
predicated-off access remains a zero-line completion. No latency or bandwidth
parameter changed.

The focused model test uses the shipped shared-port structure and the recorded
4/4/6/8 cycle issue table for one through four active sub-cores. It passes on
the development host and on 4090D.

The 4090D region results are:

```
point                 hardware cycles  model cycles  relative error
subcore_memory_w1          70948.0          71661       1.00%
subcore_memory_w2          71110.5          71663       0.78%
subcore_memory_w3         103325.0         103921       0.58%
subcore_memory_w4         134982.5         136179       0.89%
```

For these four v2 containers, `delivery.lane_addresses_delivered = 0` while
`memory.accesses` and `memory.line-requests` equal the number of dynamic shared
loads. The port is therefore being exercised by the execution mask, not by
invented lane addresses or a fitted conflict degree.

The same campaign reports the warp-scheduling points at `-2.44%`, `-2.53%`,
`+2.29%` and `+2.56%`; the previous 231% to 569% errors were the lookahead
artifact above.

## 4. Regression checks

```
local: 47/47 CTest tests passed
4090D: 47/47 non-hardware CTest tests passed
4090D: 69/69 trace and replay points passed
shell: bash -n microbench/trace-campaign.sh microbench/rate-comparison.sh
```

MAPE is reported only as a downstream observation. It was not used to select a
resource, choose a bound, or accept either repair.
