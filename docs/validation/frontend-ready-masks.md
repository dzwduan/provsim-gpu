# Front-end fetch/decode ready masks

Status: implemented, behavior-preserving and measured on the retained SM120
BERT trace.

## Baseline mechanism count

An instrumented Phase 3C4 replay counted the slot visits made by the original
front-end scans:

```
fetch slot checks  = 1,321,701,862
decode slot checks = 1,324,405,086
```

The instrumentation affected only diagnostics and was not used as a runtime
baseline. Phase 3C4's two uninstrumented runs remain the comparison.

## Implementation

Each sub-core owns fixed masks for fetch candidates, decode-ready rows and
decode-pending rows. Selection checks the last-issued slot first and otherwise
chooses the highest local bit, reproducing the original ascending scan's
last-candidate rule.

- Trace supply updates the fetch bit when it appends to a warp stream.
- Fetch moves one row from stream to fetched, reserves buffer occupancy and
  publishes the fetched row's ready cycle.
- Pending decode rows move to the ready mask when the earliest timestamp is
  reached.
- Decode moves the ready front row to the decoded buffer.
- Issue frees one buffer entry and updates fetch readiness.
- Warp admission/retirement initializes or clears every front-end bit.
- A trace with spinloop regions conservatively rebuilds its at-most-12-bit fetch
  mask after the spinloop shaping stage, the owner of stream insertion/removal.

A fetch in cycle N remains invisible to decode in N because decode runs first.
A decode in N remains invisible to issue in N for the same reverse-stage reason.
No additional top-level event or architecture parameter is introduced.

## Focused validation

The full-GPU exact golden, SM issue and SM spinloop tests pass. These cover
supply, fetch/decode/issue order, slot reuse and spinloop stream reshaping.

## Large-trace result

Two runs of the retained compressed SM120 BERT trace preserve
`sim.cycles = 182542` and every pre-existing architecture and scheduler/cache
diagnostic after excluding path, elapsed/rate and the new front-end diagnostic
names.

```
fetch candidate materializations  = 3,151,872
decode candidate materializations = 3,151,872
```

Each equals the dynamic warp-instruction count. The prior 2.646 billion slot
checks are replaced by 6.304 million selected candidates, a 99.76% reduction in
front-end slot visits.

| Version | Open | Run | Wall | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Retained pre-Phase3 result | 2.131 s | 55.120 s | 57.60 s | 1,538,764 KiB |
| Phase 3C4 mean | 2.185 s | 42.261 s | 44.84 s | 1,530,924 KiB |
| Ready masks run 1 | 1.917 s | 25.413 s | 27.65 s | 1,537,264 KiB |
| Ready masks run 2 | 2.272 s | 25.865 s | 28.50 s | 1,538,360 KiB |

Mean run time is 25.639 seconds, 39.3% below Phase 3C4 and 53.5% below the
retained pre-Phase3 result. This is host-work reduction only; no accuracy claim
or parameter selection follows from it.
