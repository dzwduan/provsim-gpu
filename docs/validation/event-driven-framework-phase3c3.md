# Event-driven framework, Phase 3C3

Status: fixed-bitmask dirty scheduler implemented; focused and large-trace
validation complete.

## Mechanism

Phase 3C3 consumes the Phase 3C2 cached row state without maintaining an
ordered container on every instruction transition.

Each sub-core uses one bit per local warp slot for:

- dirty issue state;
- active and eligible slots;
- users of each local execution pipe;
- users of the shared double-precision pipe;
- users of each memory-queue domain.

One fixed per-slot class records eligible, multiple blockers or the exact sole
blocker. Class counts advance the existing per-warp block statistics once per
issue cycle. Only dirty bits are reclassified. When eligible bits exist, walking
them in increasing local-slot order materializes the same sorted identifiers
the original arbiter received.

No hash, fingerprint or per-instruction ordered set is used.

## Dirty ownership

- Decode and issue dirty a changed buffer front.
- Control, source-read and write-back dirty the owning warp's dependence state.
- Async open, close and completion dirty the owning warp.
- Local pipe issue dirties that pipe's user mask; pipe-busy classes recheck at
  the exact `next_free` cycle.
- Memory queue push/source-release dirties that domain's users.
- CTA barrier arrival/release dirties participants through a slot hook bound by
  the owning sub-core.
- Shared double-precision users are conservatively dirtied each runnable issue
  cycle, avoiding a cross-sub-core waiter registry for a rare row.

The existing constant-cache lookup remains after arbitration and is not folded
into a cached class.

## Counter preservation

The early memory-queue-full shape retains its historical direct attribution,
including its priority over simultaneous warp timers. Multiple-blocker classes
increment no sole-blocker counter. Tensor pipe blocked cycles remain a subset of
sole pipe-busy cycles only.

An occupied Control stage still returns before issue classification or counter
accounting. No-eligible increments once when active bits are non-zero and the
eligible mask is empty.

## Focused validation

The full-GPU exact golden and the PRT, request-port, address, execution and DADD
timer cases pass. The existing SM issue, memory and spinloop tests also pass;
these cover CTA barrier transitions, queue/dependence/async behavior and
spinloop stream reshaping. No other test suite was run for this slice.

## Large-trace result

Two runs of the retained compressed SM120 BERT trace on `ssh 5090` preserve
`sim.cycles = 182542` and every architecture statistic after excluding path,
elapsed/rate and scheduler/cache diagnostics.

| Version | Open | Run | Wall | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Retained pre-Phase3 result | 2.131 s | 55.120 s | 57.60 s | 1,538,764 KiB |
| Phase 3C3 run 1 | 1.769 s | 43.313 s | 45.41 s | 1,540,408 KiB |
| Phase 3C3 run 2 | 1.803 s | 43.807 s | 45.94 s | 1,539,904 KiB |

Mean run time is 43.560 seconds, a 21.0% reduction from the retained result.

```
issue cycles                       = 112,275,557
slot reclassifications             =  23,189,761
eligible candidate materialization =   9,414,000
row cache hits / misses            = 1,692,298 / 21,328,894
```

The original path performed about 642.6 million full row classifications on
this trace. Phase 3C3 removes 96.4% of those slot visits; the remaining row-cache
hits occur when another outer blocker or shared-resource transition dirties a
slot without changing its row-dependent state.

## Next

Profile support is unavailable on the remote kernel, so the next optimization
must start from a new explicit mechanism counter or a host where `perf` is
permitted. Do not infer a new architecture parameter from the runtime result.
