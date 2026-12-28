# Event-driven framework, Phase 3C4

Status: interval accounting for issue blocker classes implemented and measured.

## Mechanism

Phase 3C3 maintains exact counts of slots in each sole-blocker class. Phase 3C4
stops emitting those eight class counts through `SmStats::add()` on every issue
cycle.

Each sub-core records the number of consecutive issue calls for which its class
counts are unchanged. It flushes `class_count * run_length` when:

- a dirty slot is about to be reclassified;
- an occupied Control stage creates a cycle on which issue accounting does not
  run;
- a slot retires;
- the owning driver explicitly finalizes the run or fault.

The run length counts actual calls to the issue-accounting path, not elapsed
simulated cycles. Phase 3B skipped intervals therefore remain accounted only by
their explicit wait profile and cannot be double-counted by a later flush.

No architecture state, scheduler choice or model parameter changes.

## Ordering

Dirty transitions in retire, memory and Control happen before issue. The old
class run is flushed before those dirty bits are reclassified for the current
cycle, then the new run includes the current issue call. Pipe use, issue pop and
decode happen after current classification and dirty the following cycle.

Constant-cache miss and no-eligible behavior remain live per cycle because they
depend on arbitration after cached eligible bits are materialized, not only on
the class-count snapshot.

## Validation

The exact full-GPU golden and SM issue, memory and spinloop tests pass. The
statistics getter is a read-only snapshot; drivers finalize pending issue runs
at normal completion and on fault before a report is emitted. Direct pipeline
callers that stop at an intermediate cycle can call
`SmPipeline::finalize_statistics()` when they need a committed snapshot.

Two compressed SM120 BERT runs preserve `sim.cycles = 182542` and every
architecture and scheduler/cache diagnostic after excluding path and elapsed/
rate rows.

| Version | Open | Run | Wall | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Retained pre-Phase3 result | 2.131 s | 55.120 s | 57.60 s | 1,538,764 KiB |
| Phase 3C3 mean | 1.786 s | 43.560 s | 45.68 s | 1,540,156 KiB |
| Phase 3C4 run 1 | 2.260 s | 40.662 s | 43.34 s | 1,528,264 KiB |
| Phase 3C4 run 2 | 2.109 s | 43.860 s | 46.33 s | 1,533,584 KiB |

Phase 3C4 mean run time is 42.261 seconds, 3.0% below Phase 3C3 and 23.3% below
the retained pre-Phase3 result. The architecture result and Phase 3C3 dirty/
candidate counts are unchanged.

## Next

The remaining 112 million issue calls still check dirty/recheck masks and the
eligible mask. Further work needs a new explicit mechanism counter or profiling
on a permitted host; no architecture timing parameter follows from this host
runtime result.
