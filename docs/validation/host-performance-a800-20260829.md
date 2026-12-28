# A800 host performance and parity

This is the A800-side replay record for a distinct fresh trace (r3). It does
not read the earlier RTX 4090 trace set. The split-path CPU record using the
later r2 trace is in `a800-trace-4090-cpu-20260829.md`.

```text
temp/a800-p1-b-host-r3/gemm.nvtrc
```

The workload is the tiled GEMM corpus with `n=1024`, 128 CTAs and one launch.
The shared-memory/L2/DRAM structure is selected by
`config/memory_structure_a800.txt`; its unmeasured values are explicit
`assumed` bring-up values and were not selected from workload error.

| Build | Cycles | Dynamic rows | Wall seconds | Peak RSS KiB |
|---|---:|---:|---:|---:|
| portable C++ | 1,671,278 | 11,744,896 | 59.11 | 218,648 |
| IPO + native host | 1,671,278 | 11,744,896 | 55.47 | 217,880 |

The shared hierarchy was reached in both runs: `l1-sector-hits=9216`,
`l2-sector-misses=28700`, `dram-bytes=896`, and
`atomic-serialized=127`. The simulator-owned attribution reports 30,712 bytes
of static trace payload, 69,086,844 bytes peak decode storage, 98,480 bytes of
replay topology, and 287 pending events at the peak. These are a lower bound on
simulator-owned payload, not a replacement for process RSS.

`scripts/behavior-fingerprint.py` compares every report key except elapsed/rate
observations and the container path. The portable/native fingerprints are
identical when invoked with `--allow-toolchain-identity-change` because the two
builds intentionally have different toolchain identities. The composed config
identity remains mandatory and is still compared. Metadata is compared
explicitly; a SHA-256 of the complete deterministic counter set is the fast
parity gate, so equal hashes avoid a second full counter walk.

The native executable used for the trace-side slowdown measurement took 3.33 s
and 120,208 KiB RSS; the NVBit traced producer took 28.98 s and 9,480,328 KiB
RSS. The resulting trace contains 11,744,896 dynamic warp instructions and
243,708 stored bytes, or 0.021 bytes per dynamic instruction. Simulator replay
throughput in the native run was 211,774.8 rows/s (not pure
reader drain rate). Pure reader drain and random-warp seek were not measured in
this stage and are reported as unavailable.

The r3 trace has `atomic-serialized=127`; the r2 trace in the split-path record
has `atomic-serialized=129`. They are independent fresh captures and the raw
reports differ in other deterministic scheduler and retry counters as well
(for example, `gpu.scheduler.sm_tick_events` is 12,516,390 in r3 versus
12,516,387 in r2, and `memory.two_level.mshr-retry-batches` is 1,064 versus
1,065). The counter is therefore scoped to its own trace; neither value is a
baseline for the other. Within each trace, portable/native fingerprints match
exactly.

The per-partition atomic queue is a host-only data-structure change. It keeps a
FIFO deque per `(L2 partition, line)` and therefore preserves same-line
serialization and all simulated cycles/statistics while avoiding one global
ordered map for unrelated partitions.
