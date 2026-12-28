# Quiescent SM wake validation

Status: implemented, reviewed and retained.

## Mechanism

The Phase 3B memory-only wait profile is now a general quiescent-SM profile.
After a normal tick, maintained issue and front-end masks reject sleep when
Control, issue, decode or fetch can advance at the next cycle. Otherwise the
profile publishes the minimum of:

- issue timer or pipe rechecks;
- pending instruction-fetch readiness;
- address-calculation transitions;
- execution source-read and write-back transitions; and
- deterministic memory-port admission.

External completion, PRT, CTA barrier and admission notifications retain their
existing ownership. A profile whose local wake is the next cycle stays runnable
instead of entering and leaving the wake heap without omitting work.

Each sub-core snapshots its sole-blocker class counts and tensor-pipe subset.
The driver restores those statistics over `[quiescent_from, wake)` before trace
supply or a wake-cycle tick can mutate the live state. Phase 3C4's live run
length continues to count only calls that actually reached `issue()`.

SpinloopTracker maintains the number of resident warps currently inside a
region. An active region conservatively keeps its sub-core runnable; static
region metadata alone does not disable the earlier memory-only sleeps.

## Focused validation

The following focused tests pass:

- `model-gpu-replay-driver`, including exact simulated-cycle, blocker-count,
  PRT, request-port, address, execution and warp-timer cases;
- `model-sm-issue`; and
- `model-sm-spinloop`.

Kimi independently reviewed the uncommitted batch after those tests. It traced
the N+1 decision, wake generations, trace refill, interval accounting,
spinloop/CTA/retirement state and reported no High or Medium finding with a
`MERGEABLE` verdict.

## Retained SM120 BERT result

Two Release replays on `ssh 5090` use the retained compressed SM120 BERT trace.
Both preserve `sim.cycles = 182542`, all issued/decode/fetch counts, all
architecture blocker/cache/memory rows and every other non-elapsed result.
After excluding host scheduler diagnostics, `issue_cycles`, front-end mechanism
counter names and `issue_slot_reclassifications`, the reports have zero diff
against the ready-mask endpoint.

`issue_slot_reclassifications` rises from 23,189,761 to 23,190,101. The 340
additional visits are two per configured SM: the generalized profile first
normalizes dirty classes that the former `supplied_depth == 0` special case
could sleep without classifying. They change no architecture counter.

| Version | Open | Run | Wall | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Ready masks run 1 | 1.917 s | 25.413 s | 27.65 s | 1,537,264 KiB |
| Ready masks run 2 | 2.272 s | 25.865 s | 28.50 s | 1,538,360 KiB |
| Quiescent wake run 1 | 1.789 s | 13.839 s | 15.92 s | 1,533,356 KiB |
| Quiescent wake run 2 | 2.009 s | 15.965 s | 18.35 s | 1,529,460 KiB |

Mean run time is 14.902 seconds, 41.9% below the 25.639-second ready-mask
endpoint and 73.0% below the retained pre-Phase3 55.120-second result.

| Host mechanism | Ready masks | Quiescent wake | Change |
| --- | ---: | ---: | ---: |
| SM tick events | 28,069,341 | 8,718,487 | -68.9% |
| Issue calls | 112,275,557 | 34,872,141 | -68.9% |
| SM wait cycles skipped | 3,447 | 19,354,301 | +19,350,854 |
| Wait cycles with supplied rows | - | 19,351,317 | new |
| Top-level tick events | 182,538 | 173,892 | -4.7% |
| Wake events | 182,819 | 541,655 | +196.3% |
| Stale wake events | 281 | 367,763 | +367,482 |

The retained mechanism therefore removes most per-SM cycle work while exposing
the next host-side target: generation-cancelled local wakes produce many stale
top-level events. Consolidating those events must preserve the same minimum
wake and notification order; it cannot change an architecture timing value.

## Evidence

The complete reports, stdout/stderr and `/usr/bin/time` summaries are retained
under:

```
/x2robot_v2/share/test/nvarchsim/sm120-20260824/performance/
  sm120-bert-stage5-quiescent/
  sm120-bert-stage5-quiescent-run2/
```

This trace remains a host-performance probe without a Blackwell hardware-cycle
reference. The result supports behavior preservation and simulator throughput,
not an SM120 accuracy or speedup-over-hardware claim.
