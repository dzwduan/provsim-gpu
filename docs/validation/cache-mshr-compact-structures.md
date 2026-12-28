# Compact cache and MSHR host structures

Status: implementation and behavior-equivalence validation complete.

## Profile basis

A full fixed producer-v3 SpMV replay was sampled before this change on
`ada-01` with GCC 11.4, `-O3 -g -fno-omit-frame-pointer`, and a 99 Hz
userspace CPU-cycle profile. The simulation retained 1,379,559 cycles. Perf
captured 46,394 samples with zero lost samples under:

```text
$HOME/nvarchsim-cache-results-20260825/
  p2-cache-profile-spmv/
```

The flat profile established that the structures were material host hotspots:

| Symbol or operation | Self samples |
|---|---:|
| `std::_Rb_tree_increment` | 6.86% |
| `TwoLevelMemoryState::Impl::finish_fill` | 6.55% |
| `TwoLevelMemoryState::Impl::start_l1_miss` | 6.44% |
| cache `unordered_map<LineKey, way>::find` | 4.42% |
| `std::_Rb_tree_rebalance_for_erase` | 0.78% |
| `std::_Rb_tree_insert_and_rebalance` | 0.39% |

Annotated `finish_fill` samples concentrated in the two full-way victim scans
performed by `eviction_for()` and `fill()`. Annotated `start_l1_miss` samples
also concentrated in the pending-fill tree lookup. `TimedSlots::next_admission`
was not a measurable flat hotspot and was deliberately left unchanged.

## Retained implementation

`SectorArray` now keeps exact MRU/LRU links per set:

```text
set state
  head -> most recently touched way
  tail -> least recently touched way
  free_count -> next initial way is free_count - 1
```

Hit, resident-line lookup, and fill move the selected way to the head. A full
set evicts the tail. Before a set becomes full, `free_count - 1` preserves the
old scan's highest-numbered-invalid-way choice. Dirty/clean operations still do
not touch replacement state. The existing global line-key index remains in
place for resident lookup.

Pending fills now use one fixed-capacity slab per cache node. A power-of-two
bucket array points to slot-local collision links; free slots and active slots
are compact index vectors. No pending-fill tree node is allocated, looked up,
incremented, or rebalanced. Retry snapshot collection visits the dense active
slot list and still sorts every waiter by the existing unique enqueue sequence,
so slab placement and swap-removal order do not enter simulation behavior.

## Validation

All implementation tests run through `ssh 4090` on
`ada-02.example`. LZ4 and zstd development packages are installed without
root access under `$HOME/.local/nvarchsim-deps/usr` and selected through
`CMAKE_PREFIX_PATH`.

- At `e22942c`, the GCC 11.4 Release core lane passed its 54/54 tests.
- AddressSanitizer and UndefinedBehaviorSanitizer: the full two-level memory
  environment test passes with leak detection and halt-on-error enabled.
- The existing MSHR=1 fixture submits four distinct lines and checks completion,
  retry progress, requeue accounting, batching, and slot reuse.
- A new two-way, one-set L2 fixture makes B dirty, touches A, then installs C.
  It requires one dirty writeback, a subsequent C hit, and a B miss. This locks
  the externally visible exact-LRU order across the data-structure change.

After `ada-01` recovered, the immutable SpMV, SGEMM, and Stencil containers and
their preceding reports were copied to `4090`. Exact source/target byte counts
were checked; hardware and traces were not recollected.

The P2.1 reviewed snapshot and P2.2 reviewed snapshot were both built as
portable Release binaries on the same `4090` host. Their sequential fixed SpMV
replays are under:

```text
$HOME/nvarchsim-cache-results-20260825/
  p2-bitmask-core/parboil-spmv/
  p2-cache-only-core/parboil-spmv/
```

| Version | Sim cycles | Process s | Peak RSS KiB |
|---|---:|---:|---:|
| P2.1 bitmask scheduler | 1379559 | 415.33 | 737144 |
| P2.2 compact cache/MSHR | 1379559 | 364.28 | 740196 |

P2.2 reduced this SpMV process time by about 12.3%. A line-by-line report
comparison is empty after removing only container path, elapsed/rate, and the
host-work counters introduced by earlier P1/P2 steps. All cache, MSHR retry,
memory, scheduler, launch, and simulation statistics are identical. RSS did
not improve and no memory reduction is claimed.

The final PGO-use replay is under `p2-final-pgo`. SpMV retains 1,379,559 cycles
and all prior statistics; Stencil retains 2,976,889 cycles and all prior
statistics. Stencil has zero MSHR retry activity, so it independently exercises
cache replacement without the SpMV retry pressure.
