# Bitmask warp and SM scheduling

Status: behavior-equivalent host optimization complete.

The sub-core already maintained `issue_eligible_mask_`, but the issue path
expanded that mask into two vectors, passed warp identifiers through the
virtual arbiter, and then searched the vectors again for the selected local
slot. The arbiter now consumes the local-slot mask directly:

```text
issue_eligible_mask
  -> CGGTY: last slot if set, otherwise highest set slot
  -> LRR: first set slot above last, otherwise lowest set slot
  -> selected local warp slot
```

Hardware warp identifiers remain ordered by local slot within each sub-core:
`identifier = local_slot * 4 + subcore`. Selecting by local-slot order therefore
preserves the previous identifier order, including slot reuse. A constant-cache
miss removes only the rejected bit before the arbiter selects again.

The full-GPU driver's sorted `active_sms` and `runnable_sms` vectors are also
replaced by dynamically sized word masks. Set/clear no longer performs a
`lower_bound`, insertion, erase, or compaction. Set-bit iteration still starts
at `cycle % sm_count`, visits increasing SM ids, and wraps to zero, preserving
the existing deterministic service order. Dynamic sizing covers both the
128-SM RTX 4090 configuration and targets with more than 128 SMs.

## Validation

The synced source built successfully with GCC 11.4 and CUDA 12.6 on `ada-01`.
All 54 non-hardware tests passed there. The configured CUDA build lane could
not complete its NVBit target requirement because `/opt/nvbit/v1.8` did not
contain `core/nvbit.h`; this is an environment limitation after the simulator,
tests, CUDA corpus, and microbench targets had compiled.

The fixed producer-v3 SGEMM trace was replayed on `ada-01`. The new raw report
is under:

```text
$HOME/nvarchsim-cache-results-20260825/
  p2-bitmask-scheduler/parboil-sgemm/
```

The campaign wrapper requires a Git worktree, while the remote validation
workspace is an rsync snapshot that deliberately excludes `.git`. The exact
simulator command recorded by the preceding campaign was therefore run
directly, retaining `simulation.txt`, stdout, stderr, and `/usr/bin/time`
output. No hardware workload or trace was recollected.

| Metric | P1.3 due queues | P2.1 bitmask scheduler |
|---|---:|---:|
| simulated cycles | 250386 | 250386 |
| issue candidate materializations | 71358601 | 0 |
| process seconds | 163.82 | 160.35 |
| peak RSS KiB | 6202768 | 6202932 |

A line-by-line report comparison is empty after removing only elapsed/rate
fields and `gpu.sm.issue_candidate_materializations`. Every simulation,
scheduler, cache, memory, launch, and other host-work statistic is identical.
The single-run wall-time difference is recorded but is not a general speedup
claim.
