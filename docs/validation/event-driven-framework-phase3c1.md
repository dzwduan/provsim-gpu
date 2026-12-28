# Event-driven framework, rejected Phase 3C1 experiment

Status: behavior-correct implementation measured and removed because it
regressed the large-trace host runtime.

## Experiment

The experiment partitioned each sub-core's active warp slots into decoded,
dynamic-empty and stable-empty groups. Stable empty buffers were represented by
one count and no longer called the full per-warp eligibility classifier each
cycle. Decode, issue, admission and retirement maintained sorted slot vectors;
decoded rows and dynamic timer/barrier states retained the original classifier.

The focused full-GPU test preserved exact simulated cycles, dispatch behavior,
no-eligible cycles and 1,060,052 buffer-empty warp-cycles. Claude found no
supported-use high or medium correctness issue.

## Large-trace result

The retained compressed SM120 BERT trace was replayed twice on `ssh 5090`.
Both reports preserve `sim.cycles = 182542` and are byte-identical to the
pre-experiment report after path, elapsed/rate and scheduler diagnostic rows are
removed.

| Run | Open | Run | Wall | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Pre-experiment retained result | 2.131 s | 55.120 s | 57.60 s | 1,538,764 KiB |
| Phase 3C1 first | 2.847 s | 63.274 s | 66.51 s | 1,529,500 KiB |
| Phase 3C1 second | 2.132 s | 60.504 s | 63.00 s | 1,535,704 KiB |

The second run exported the mechanism counts:

```
full eligibility classifications = 642,553,305
stable empty warp-cycles batched  =   3,876,998
buffer-empty warp-cycles total    =   3,880,890
```

Only about 0.6% of full classifications were removed. Maintaining sorted slot
sets on 3,151,872 dynamic instructions cost more than that saving, and run time
regressed 9.8% even in the run whose open time matched the retained baseline.

## Decision

The classification cache and its diagnostics were removed. Phase 3A/3B local
wakes remain: they skipped 3,447 SM-cycles on this trace and changed no
architecture result.

The next scheduler design must target the 642 million row-dependent
classifications directly, using state generations or waiter ownership. It must
not add per-instruction ordered-set maintenance merely to optimize the 3.9
million empty-buffer cases.

`perf` was not available for the remote kernel (`6.8.0-100`) and the host sets
`perf_event_paranoid=4`; the experiment did not change that shared-host policy
or substitute another heavy profiler.
