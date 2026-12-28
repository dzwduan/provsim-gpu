# Indexed V2 lazy reader and compact replay topology

Status: complete for indexed V2 replay.

The implementation keeps an on-disk container mapped read-only, parses the
static section, global-event prologue, frame headers, and sorted warp index at
open, and decodes a frame only when an admitted CTA first seeks a warp in that
frame, or when single-SM indexed replay reaches that warp.

```text
open
  mapped container
    +-- static tables
    +-- launch/memcpy prologue
    +-- frame directory (stored offsets and warp ranges)
    `-- sorted warp index (canonical offsets)

CTA admission
  compact CTA warp range
    -> live cursor slot
      -> decoded-frame cache
        -> per-warp supply

single-SM indexed replay
  global-event range
    -> current warp cursor
      -> decoded-frame cache
```

Frame payload validation now occurs on the first access to that frame. Header,
section, prologue, frame-directory, and index geometry are still validated at
open. A decoded frame is checked against its index ranges, warp keys, record
counts, static rows, launch semantics, and address semantics before it is
published to a cursor. A successful complete indexed replay visits every warp
and therefore validates every frame.

The decoded-frame cache retains all frames referenced by live cursors. Inactive
frames use an LRU bounded to eight frames and approximately 128 MiB of decoded
representation, while
retaining at least the most recent frame when a single frame exceeds that byte
budget. Warp cursors come from a live slot pool and are released when their
stream ends. Retained topology uses one global warp runtime array and a
`warp_first/warp_count` range per CTA; no per-CTA warp vector or CTA lookup map
remains. Single-SM indexed supply reads the global envelope directly and seeks
only its current warp, so it does not pin or predecode the whole container.
Index-null V2 containers retain the existing sequential whole-image inverse
path because they expose no random-access index.

Indexed cached frames no longer retain canonical lane-address elements. Their
record byte stream keeps each record header and fixed payload in canonical
order. An address-bearing instruction refers to the next descriptor in a
parallel descriptor stream:

```text
compact frame
  records
    ContextSelect: header + payload
    Instruction:   header + 28-byte fixed payload
    Operand:       header + complete payload

  address descriptors
    affine:     lane mask + allocation + first offset + ordinal stride
    relative32: lane mask + allocation + base + index into uint32 deltas
    explicit:   lane[] + reserved[] + allocation[] + offset[]
```

Both masked representations require strictly ascending lanes, a single
allocation and zero reserved bytes. Constant strides use the affine form.
For irregular offsets spanning at most `UINT32_MAX` bytes, the indexed reader
stores each lane's distance from the minimum 64-bit offset in four bytes.
A 32-lane irregular record then takes 152 bytes including the descriptor,
down from 408 bytes with explicit addresses. The disk format is unchanged.

Larger irregular spans, mixed allocations and invalid lane or reserved fields
retain the explicit representation. This preserves the original diagnostics
and validation order. The historical measurements below predate relative32.

This representation is not universally smaller. On the supported 64-bit host
ABI, an affine address descriptor occupies 24 bytes. Replacing `n` canonical
12-byte address elements therefore changes the semantic byte count by
`24 - 12n`: a one-address record grows by 12 bytes, two addresses break even,
and only records with at least three addresses shrink. The explicit form keeps
12 bytes per address in its four arrays and adds the same 24-byte descriptor,
so it is 24 bytes larger than the canonical elements for that record. The
fallback exists for exact semantics, not compression.

Each warp index entry acquires both a compact record range and an address
descriptor range when its frame is first validated. `WarpCursor` carries one
position in each range. `next()` and `next_in_warp()` expand addresses directly
into the caller-owned `EventBatch`; no returned event points into cached frame
storage. The container format, writer output, `TraceReader` interface,
index-null whole-image inverse, V1 reader, and byte-exact `stage_inverse()` path
are unchanged.

With a null generic compressor and no decomposed/transformed substreams, compact
decode reads the canonical record payload directly from the mapped container;
it does not first copy a canonical frame. A compressor-only frame must still be
decompressed to a transient canonical body before compaction. The reader keeps
`trace.canonical_bytes_materialized` at zero after that decode and includes the
transient body in `trace.peak_canonical_bytes_materialized`. Decomposed or
transformed frames decode directly from their substreams into the compact
representation.

## Validation

The local AppleClang core lane and the `ada-01` GCC 11.4/CUDA 12.6/NVBit lane
both pass all 54 portable tests. The stage-selection sweep, V2 rejection
fixtures, V1/V2 access-mode equivalence test, and full-GPU golden totals pass.
The full-GPU fixture also requires zero decoded frames and zero live cursors
after configure, non-zero lazy decode during the run, and zero live cursors at
completion. A 12-warp/12-frame single-SM fixture requires exactly 12 frame
decodes and a transient cache peak of at most nine frames. An indexed payload
corruption fixture requires open to succeed, first access to fail with the
semantic diagnostic, and reader status to remain failed.

The fixed producer-v3 campaign was replayed without recollecting hardware or
traces. P0 reports are under
`$HOME/nvarchsim-cache-results-20260825/p0-e665e77-fixture`.
Final P1 reports are under `p1-lazy-reader-sgemm-byte-cache` for SGEMM and
`p1-lazy-reader-final` for SpMV.

| Workload | Version | Open s | Run s | Process s | Peak RSS MiB | Sim cycles |
|---|---|---:|---:|---:|---:|---:|
| SGEMM | P0 | 47.056017 | 111.104981 | 161.45 | 10972.65 | 250386 |
| SGEMM | lazy | 0.000525 | 144.627166 | 144.73 | 6057.98 | 250386 |
| SpMV | P0 | 66.341554 | 352.322277 | 423.69 | 9173.30 | 1379559 |
| SpMV | lazy | 0.026771 | 408.114260 | 408.33 | 725.89 | 1379559 |

Lazy decode remains part of run time: it was moved out of open, not subtracted
from the process. Total process time decreased by about 10.4% for SGEMM and
3.6% for SpMV in these single runs. Peak RSS decreased by about 44.8% and
92.1%, respectively.

| Metric | SGEMM | SpMV |
|---|---:|---:|
| stored bytes | 164128 | 145215718 |
| frames decoded | 33 | 3840 |
| frame-cache hits | 783519 | 1364610 |
| peak decoded frames | 33 | 44 |
| peak canonical bytes | 5749539840 | 105046602 |
| final cached canonical bytes | 174228480 | 12810240 |
| peak live warp cursors | 2112 | 2553 |
| final live warp cursors | 0 | 0 |
| retained topology bytes | 165296 | 53745288 |

For both workloads, a line-by-line comparison against the P0 simulation report
is empty after removing only `sim.container`, `sim.elapsed.*`, `sim.rate.*`, and
the newly added `trace.*` host-performance fields. All existing non-elapsed
simulation and model statistics are identical.

## Compact lane-address cache validation

The compact representation was validated at `fcf282c` on `4090` with GCC 11.4
and the user-local LZ4/zstd prefix at
`$HOME/.local/nvarchsim-deps/usr`. Before the later causality test was
added, the portable, performance, PGO-generate, and PGO-use lanes each passed
all 54 tests. Focused ASan+UBSan runs
pass the V2 container, V2 fixtures, and full-GPU replay-driver tests. The V2
stage sweep includes legal non-affine and mixed-allocation address lists. It
also requires zero canonical materialization for the direct null-compressor
path and a non-zero transient canonical peak for compressor-only frames. The
indexed fixtures require out-of-range lane and non-zero address-reserved-byte
diagnostics to remain deferred and unchanged.

The fixed producer-v3 traces were not recollected. The baseline is
`master@be2dfec` under
`$HOME/nvarchsim-cache-results-20260826/cwd-feedback-xfast-pgo`;
the first compact reports are under
`$HOME/nvarchsim-cache-results-20260826/v2-compact-lane-addresses-pgo`.
The final-source SGEMM report is under
`$HOME/nvarchsim-cache-results-20260826/v2-compact-final-pgo`.
Each PGO build uses a newly generated profile from its own source and the same
fixed 54-test training corpus present at `fcf282c`. The integrated `601679f`
performance lane passes the current 55-test suite; the merge changes no V2 or
model source from the reviewed compact branch.

SGEMM, SpMV, and BFS all state stage selections `D=1, T=15, C=2, index=1`.
They decode from transformed substreams and cannot enter either revised
`pieces_exist=false` path. Removing the internal shape field also leaves the
64-bit `CompactAddressShape` size at eight bytes. The final-source SGEMM rerun
has an empty `trace.*` diff against the first compact run. A final-source BFS
performance rerun has an empty diff over every non-elapsed field, including all
`trace.*` fields. SpMV was not rerun because both changes that could affect its
reported bytes are excluded by these same facts.

| Workload | PGO version | Run s | Process s | Peak RSS KiB | Sim cycles |
|---|---|---:|---:|---:|---:|
| SGEMM | canonical cache | 133.018358 | 133.12 | 6207808 | 292652 |
| SGEMM | compact cache | 130.025485 | 130.14 | 2558416 | 292652 |
| SpMV | canonical cache | 299.604722 | 299.81 | 729988 | 1528043 |
| SpMV | compact cache | 305.262874 | 305.47 | 698872 | 1528043 |
| BFS | canonical cache | 0.293585 | 0.33 | 67032 | 104455 |
| BFS | compact cache | 0.296763 | 0.33 | 67320 | 104455 |

These are single sequential runs, so they do not support a general runtime
claim. SGEMM process time decreased by 2.2%, SpMV increased by 1.9%, and BFS is
below the useful timing scale. SGEMM peak RSS decreased by 58.8%, from about
5.92 GiB to 2.44 GiB. SpMV peak RSS decreased by 4.3%; BFS changed by less than
0.5%. BFS is also the counterexample to a general compact-byte reduction: its
peak compact semantic bytes are 4,448,748 versus 4,363,500 canonical bytes, an
increase of 2.0%, because its narrow address lists do not amortize descriptors.

| Metric | SGEMM before | SGEMM compact | SpMV before | SpMV compact | BFS before | BFS compact |
|---|---:|---:|---:|---:|---:|---:|
| final canonical bytes | 174228480 | 0 | 10872954 | 0 | 860868 | 0 |
| peak canonical bytes | 5749539840 | 0 | 109175736 | 0 | 4363500 | 0 |
| final compact bytes | 0 | 113092608 | 0 | 5767974 | 0 | 691632 |
| peak compact bytes | 0 | 1866028032 | 0 | 57258048 | 0 | 4448748 |
| frames decoded | 33 | 33 | 5354 | 5354 | 32 | 32 |
| frame-cache hits | 783519 | 783519 | 1363096 | 1363096 | 5883 | 5883 |
| peak decoded frames | 33 | 33 | 43 | 43 | 9 | 9 |

The canonical and compact byte counters above sum retained vector element
sizes, not allocator capacity or unrelated simulator state. Process RSS is the
end-to-end measurement and need not move in the same proportion; the BFS rows
show both compact semantic growth and effectively flat process RSS.

For all three workloads, a line-by-line comparison is empty after removing only
`sim.container`, `sim.elapsed.*`, `sim.rate.*`, and `trace.*` host-performance
fields. Cycles, completion state, faults, launch placement, scheduler, SM,
cache, memory, DRAM, and all other model statistics are identical. SGEMM still
pins 33 frames, but those frames now retain 1.74 GiB of compact semantic data
instead of 5.35 GiB of canonical record bytes. Frame ownership no longer makes
canonical lane-address expansion a retained-memory requirement.
