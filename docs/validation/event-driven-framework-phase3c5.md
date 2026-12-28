# Event-driven framework, rejected Phase 3C5 experiment

Status: behavior-correct no-eligible interval accounting measured and removed.

Phase 3C5 added `issue.cycles_no_eligible_warp` to the Phase 3C4 class-count run
instead of incrementing it on each of 108,551,907 no-eligible issue calls.
Activation, deactivation, Control bubbles and stats reads flushed the run at the
same boundaries as blocker class counts.

The focused tests and both remote BERT reports preserved every architecture and
scheduler/cache diagnostic. Runtime did not improve:

| Version | Run 1 | Run 2 | Mean |
| --- | ---: | ---: | ---: |
| Phase 3C4 | 40.662 s | 43.860 s | 42.261 s |
| Phase 3C5 | 42.612 s | 44.289 s | 43.450 s |

The 2.8% mean regression shows that this single counter call is not the next
host bottleneck under the current build. The change was removed; Phase 3C4
remains the retained implementation.
