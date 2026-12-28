# Event-driven framework, Phase 3C2

Status: row-dependent generation cache implemented; behavior preserved; cache
alone is performance-neutral and is retained as the input to Phase 3C3.

## Mechanism

Each sub-core keeps fixed per-slot storage for the row-dependent half of issue
classification:

- dependence wait mask and DEPBAR threshold;
- async-copy group wait;
- execution-pipe availability;
- memory-queue capacity.

The cache key is explicit state, not a fingerprint: buffer-front/dependence/
async generation, memory-queue generation and the selected pipe generation.
A cached pipe-busy result additionally expires at that pipe's exact
`next_free` cycle.

Buffer/timer/CTA-barrier checks and all sole-blocker accounting remain live each
cycle. The constant-cache lookup remains after arbitration and is never cached
across scheduler choices.

State owners invalidate only the affected slot on decode, issue, Control,
source-read, write-back and async-group transitions. Pipe occupancy and memory
queue depth publish generations directly, so another row cannot reuse a result
computed against an older shared resource state.

## Focused validation

The full-GPU focused test preserves every existing exact golden, including
simulated cycles, dispatch behavior, no-eligible cycles and buffer-empty
warp-cycles. It also covers PRT, request-port, address, execution and isolated
DADD timer local wakes.

## Large-trace result

The retained compressed SM120 BERT trace on `ssh 5090` preserves
`sim.cycles = 182542` and every architecture statistic after excluding path,
elapsed/rate, scheduler and cache diagnostics.

```
row-state cache hits   = 620,444,085
row-state cache misses =  22,011,663
hit rate               = 96.6%
```

| Version | Open | Run | Wall | Peak RSS |
| --- | ---: | ---: | ---: | ---: |
| Retained pre-Phase3 result | 2.131 s | 55.120 s | 57.60 s | 1,538,764 KiB |
| Phase 3C2 | 2.078 s | 55.801 s | 58.25 s | 1,538,584 KiB |

The cache alone is performance-neutral within this single shared-host sample.
It proves that only 3.4% of row-dependent states need recomputation, but the
sub-core still walks and accounts every resident warp every runnable cycle.

## Next

Phase 3C3 turns cached classes into fixed-size bitmasks and sole-blocker class
counts. Dirty slots are reclassified from the Phase 3C2 cache; blocked slots are
not visited each cycle. The eligible scratch remains sorted by walking set bits,
and no per-instruction ordered container is maintained.
