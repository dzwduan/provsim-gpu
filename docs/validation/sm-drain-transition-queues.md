# SM drain candidates and due-transition queues

Status: complete for the single-threaded SM pipeline.

The previous end-of-tick path visited every resident warp and searched the
sub-core control slot, in-flight vector, memory queue, outstanding count, and
completion vector before it could release one warp. Quiescence lookup and
retirement also revisited every future in-flight/completion record.

The retained state is transition-driven:

```text
instruction issue            pending_instructions[warp]++
fixed/variable writeback     pending_instructions[warp]--
fetch / issue / stream end   mark drain candidate
writeback                    mark drain candidate

end of SM tick
  drain candidate bits
    -> exited && stream empty && buffer empty && pending == 0
      -> release warp

execution records
  read_end cycle -> source-read bucket
  write_back cycle -> writeback bucket

memory completions
  due cycle -> completion bucket
```

The execution and completion maps hold vectors per due cycle. Records taken
from all buckets at or before the current cycle are sorted by their original
insertion sequence before processing. This preserves source-read/writeback
ordering and the rule that a variable-latency writeback colliding with a fixed
writeback moves to the next cycle. The next local execution transition is the
minimum map key and requires no record scan.

The report adds host-work counters:

```text
gpu.sm.resident_warp_visits
gpu.sm.inflight_records_visited
gpu.sm.completion_records_visited
gpu.sm.inflight_max_size
gpu.sm.completion_max_size
```

## Validation

The local AppleClang core lane and the `ada-01` GCC 11.4/CUDA 12.6/NVBit lane
pass all 54 portable tests. Focused issue, memory, spinloop, access-mode, and
full-GPU golden tests also pass.

The fixed producer-v3 SGEMM trace was replayed twice on the final P1.2 state:

| Version | Result root | Sim cycles | Process s | In-flight visits | Completion visits |
|---|---|---:|---:|---:|---:|
| drain candidates, vector retire | `p1-sm-drain-profile` | 250386 | 166.25 | 185563316 | 36453976 |
| due queues | `p1-sm-due-queues` | 250386 | 163.82 | 77852544 | 25107564 |

Both roots are under
`$HOME/nvarchsim-cache-results-20260825/`. In-flight visits fell by
about 58% and completion visits by about 31%. Maximum aggregate per-SM
sub-core sizes were unchanged at 1,536 and 1,817. Resident drain-candidate
visits were 85,368,789.

A line-by-line comparison is empty after removing only container path,
elapsed/rate, and the five host-work counters. All existing simulation,
scheduler, cache, and memory statistics are identical. The one-run wall-time
change is small and is not treated as a general speedup claim.
