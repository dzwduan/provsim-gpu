# Front-end ready-mask design

Status: implemented; see `docs/validation/frontend-ready-masks.md`.

## Current cost

Every runnable sub-core calls `decode()` and `fetch()` once per SM tick. Each
stage walks local warp slots until it finds the last-issued warp or the youngest
eligible warp. Phase 3C removed blocked-warp issue classification scans, but the
two front-end scans still revisit unchanged inactive, empty, full or not-yet-
ready slots.

## Invariants

- Selection remains last-issued first, otherwise the highest local slot
  identifier.
- A row fetched in cycle N cannot decode in N because decode runs before fetch.
- A row decoded in cycle N cannot issue in N because issue runs before decode.
- Buffer occupancy includes fetched and decoded rows; fetch may reserve an
  entry before the fetched row is ready.
- Spinloop shaping owns stream changes and must publish them to fetch readiness.
- No ordered set is maintained per instruction. One bit per local slot is the
  complete candidate representation.

## Masks

Each sub-core owns fixed masks:

```
fetch_candidate     active && stream nonempty && buffer_occupancy < depth
decode_ready        active && fetched nonempty && fetched.front.ready <= now
decode_pending      active && fetched nonempty && fetched.front.ready > now
```

The candidate selection over a mask is:

1. use the bit whose slot identifier equals `last_issued_`, when present;
2. otherwise use the highest set bit.

This is exactly the result of the current ascending scan that overwrites
`chosen` until its last candidate.

## State ownership

| Transition | Masks dirtied |
| --- | --- |
| warp admission/retirement | all masks for that slot |
| trace supply appends stream | fetch |
| spinloop shapes/drains/reissues stream | fetch |
| fetch moves stream -> fetched | fetch and decode |
| fetched ready cycle arrives | decode |
| decode moves fetched -> buffer | decode; fetch occupancy is unchanged |
| issue pops buffer | fetch occupancy |

The fetched-ready timestamp is deterministic. The sub-core tracks the minimum
pending ready cycle; when `now` reaches it, due slots move from the pending mask
to the ready mask before decode selection. No top-level event is added while the
SM is already runnable; when the whole SM can otherwise sleep, the existing
Phase 3B local-wake contract already sees fetched/buffer occupancy and remains
conservative.

## Measurement

Before replacing the scans, temporary counters record fetch and decode slot
checks on the retained compressed BERT trace. The retained implementation
reports selected candidate materializations under separate diagnostic names.
Architecture cycles and all pre-existing statistics must be identical; only
elapsed and the new diagnostics may differ.
