# Wake publication coalescing validation

Status: implemented, reviewed and retained.

## Mechanism

`schedule_local_wake()` still writes the per-SM generation and local min-heap,
but no longer publishes a top-level engine event while the GPU owner callback
is still servicing other SMs. At callback exit, `schedule_next()` publishes one
minimum candidate:

- `now + 1` for any runnable SM;
- the earliest valid local wake;
- kernel activation readiness; or
- the next dispatch attempt.

External completion wake publication is unchanged. It may legitimately
supersede a later queued event because the engine has no cancellation operation.

## Focused validation and review

`model-gpu-replay-driver` passes its exact full-GPU golden, including simulated
cycles, launch completion, local-wake skips and the wake-generation invariant.

Kimi reviewed only this driver diff after the test. It confirmed that
`schedule_local_wake()` has one callback-local call site, that every normal
callback exit publishes the heap minimum, that `now + 1` dominates retained
local wakes, and that dispatch, finish, fault and external completion ordering
are unchanged. It reported no High or Medium finding and returned `MERGEABLE`.

## Retained SM120 BERT result

Two Release runs preserve `sim.cycles = 182542` and every non-elapsed result
except the two diagnostics the mechanism is intended to change. Against the
quiescent-SM endpoint:

| Host mechanism | Before | Coalesced | Change |
| --- | ---: | ---: | ---: |
| Accepted tick events | 173,892 | 173,892 | 0 |
| Wake events | 541,655 | 174,175 | -67.8% |
| Stale wake events | 367,763 | 283 | -99.9% |
| SM tick events | 8,718,487 | 8,718,487 | 0 |
| SM wait cycles skipped | 19,354,301 | 19,354,301 | 0 |
| Issue calls | 34,872,141 | 34,872,141 | 0 |

The two coalesced reports are identical after excluding elapsed/rate rows.
Against the pre-change report, excluding elapsed/rate plus `wake_events` and
`stale_wake_events` produces a zero diff.

| Version | Open | Run | Wall | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Coalesced run 1 | 1.917 s | 16.153 s | 18.48 s | 1,535,312 KiB |
| Coalesced run 2 | 1.930 s | 16.481 s | 18.81 s | 1,537,784 KiB |
| Adjacent `ecfc0f0` baseline | 2.219 s | 16.465 s | 19.08 s | 1,527,344 KiB |

The earlier quiescent-SM pair averaged 14.902 seconds, but the adjacent
pre-change binary later ran at 16.465 seconds. The nearest coalesced run is
16.481 seconds, a 0.1% difference. The host load moved between batches; the
paired evidence supports a runtime-neutral result, not another speedup claim.
The change is retained because it removes 367,480 engine events without
changing accepted work and does not regress in the paired window.

## Evidence

```
/x2robot_v2/share/test/nvarchsim/sm120-20260824/performance/
  sm120-bert-stage5-wake-coalesce/
  sm120-bert-stage5-wake-coalesce-run2/
  sm120-bert-stage5-quiescent-paired-base/
```

The remaining 283 stale events arise when an external notification advances an
already published later event. That is the required ordering path, not a
measured bottleneck to remove.
