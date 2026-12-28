# A800 SM80 translation microarchitecture

Status: A800 uTLB state and statistics are implemented for explicitly known
2 MiB page classes. Downstream translation and page-walk timing remain ideal.
No parameter was selected from workload error or fitted to a curve.

## Evidence layers

The implementation separates structure, causal controls, and target-specific
measurements:

```text
NVIDIA UVM source / local driver headers
  -> two LTP uTLBs per Ampere TPC
  -> GMMU-owned invalidate, replay, acknowledgement and page-table level

fresh ada-01 PMU control
  -> sparse translation penalty has identical LDG/L1/L2/DRAM data traffic

fresh A800 VMM campaigns
  -> 2 MiB mapping granularity
  -> 16-entry near translation reach
  -> replacement is recency-sensitive, not FIFO
  -> same-SM CTAs share state; consecutive SM ids do not
```

The local `~/nv_patent` material supplies the architectural boundary: TLB
entries cache `{ASID, VA} -> PA`, while page walkers, PTE caches and downstream
TLBs remain GMMU responsibilities. Its numeric uTLB and page-walk values are
explicitly marked inferred and were not imported.

## A800 reach campaign

The target probe maps one physical 2 MiB allocation through sparse VMM aliases,
so dense and sparse chains visit the same physical 128-byte lines in the same
order. Each reported sample alternates dense/sparse order and uses paired
differences. Three seeds and three independent processes per seed produced nine
runs:

```text
/root/nvarchsim-a800-p1p2-current/temp/a800-p1-a3-translation-r4
```

At 1 through 16 aliases, the paired delta remains around zero. Points 17--22
and 24--2048 are positive in every process. Point 23 contains one process-level
outlier and is retained rather than removed. This campaign identifies the near
reach boundary but does not name the downstream unit or service latency.

## PMU causal control

Because the A800 host's profiler resource is occupied by an external collector,
fresh PMU controls were collected on `ssh ada-01` from a newly compiled copy
of the same source. No old trace or PMU result was read. Direct `clock64` runs
and NCU runs are separate because NCU kernel replay perturbs direct cycles.

```text
$HOME/nvarchsim-pmu-fresh-20260828
temp/ada-01-pmu-fresh-20260829/report/pmu-analysis.json
```

The PMU report covers dense/sparse pairs at 16, 17 and 128 aliases. All six
cases execute matching memory-instruction counts, have zero L1 hits, zero L2
misses and zero DRAM read bytes. Direct pairs show deltas of -0.002, +16.671
and +9.999 cycles respectively. The PMU result is a causal traffic control; it
does not transfer a 4090 capacity or latency into the A800 model.

## Replacement and sharing domain

The policy probe runs a dependent 64-page flush, primes 15 or 16 translations,
optionally refreshes one translation, inserts one more, and times a declared
target. The held-out A800 matrix is retained at:

```text
/root/nvarchsim-a800-p1p2-current/temp/a800-p1-a3-microarchitecture-r2
```

The hit-control p90 is 266 cycles and the miss-control p10 is 271 cycles, with
no overlap. With 16 pages plus one insertion, p0 misses while p1, p2 and p7
hit. Refreshing p0 preserves p0 and moves the miss to p1. Refreshing p7 keeps
p7 while p0 remains the victim. These counterexamples reject FIFO and establish
recency sensitivity. They do not uniquely identify true LRU, tree-PLRU or an
implementation-specific recency approximation.

The topology probe uses paired cold/warm measurements inside each probe CTA.
It validates one or two resident CTAs on every SM from `%smid`. Same-SM
cross-CTA prime state is inherited: the central 80 percent of `warm-cold` is
-13 through -8 cycles. For consecutive physical SM ids the corresponding
interval is -2 through +2 cycles and includes zero. This establishes separate
near state for consecutive SM ids; it does not infer their TPC or GPC identity.

## Implemented model

`TranslationState` is owned by `GpuReplayDriver` and is bound to every per-SM
memory front end. It contains one independent 16-entry view per modeled SM and
is evaluated after line
coalescing and before L1 state is touched. For explicitly known 2 MiB pages it
records lookup, hit, miss, fill and eviction statistics. Unknown page classes
are counted and bypass timing. Other known page classes fail configuration
because this campaign does not cover them.

The producer-to-replay proof is the fresh A800 VMM trace
`temp/a800-p1-a3-vmm-r1/vmm-page.nvtrc`. `nvtrc-inspect` reports one device
allocation with one `2mib` page-class row. Replaying that same container with
`config/run_sm80_translation.txt` completes at 1083 cycles with two uTLB
lookups, one miss and one hit; the ideal control also completes at 1083 cycles
and reports two ideal bypasses. The cycle equality is expected because the
current downstream/page-walk owner is ideal; the translation statistics still
prove that the known page metadata reached the model.

The deterministic replacement is named `recency_stack_assumption` in
`run_sm80_translation.txt`. It is the minimal policy consistent with the refresh
counterexamples, not a hardware fact. A miss fills immediately from an ideal
downstream owner and changes no cycle. Consequently reports keep:

```text
gpu.translation.timing = ideal
gpu.translation.utlb = utlb_2mib
```

No page-walk latency, walk bandwidth, GPC topology, invalidate latency, fault
service or mixed-page replacement is implemented. Those require independent
experiments; workload MAPE is not an input.
