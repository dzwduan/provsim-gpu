# Multi-target architecture boundary

Status: design contract for SM80, SM89, SM120 and later targets.

## Problem

Three different identities have previously been called a target:

| Layer | Identity | Example | Owns |
| --- | --- | --- | --- |
| Trace architecture | SASS encoding target | `sm_80`, `sm_89`, `sm_120` | control-word decode, opcode spelling, container target ID |
| GPU device | physical SKU | RTX 4090, RTX 5090 | SM count, occupancy resources, carveout modes, placement evidence |
| Timing model | mechanisms qualified for that device/architecture | Ada two-level memory, SM120 bring-up | pipeline rates, latencies, cache/interconnect/DRAM behavior |

A trace architecture is not a product SKU. Two cards with the same compute
capability share a decoder but may have different SM counts, cache geometry,
bandwidth and placement. Conversely, a process can execute a forward-compatible
cubin whose SASS target differs from the installed card. The tracer therefore
reads the cubin image, never the device name, to select a decoder.

## Data flow

```
cubin ELF e_flags
    -> trace architecture registry
    -> producer-side control/opcode decode
    -> StaticTables.target_id
    -> V1/V2 header
    -> reader-side control validation
    -> TraceReader::statics().target_id
                                      \
target_<sku>.txt -> device resources -> replay target match
timing configs   -> mechanisms       /
```

The arrows are one-way. In particular, the writer does not accept a second
target argument: the static table it serializes is the only source of the
container target. Replay may not infer the model target from the trace, because
that would silently select one SKU's resources for another SKU.

## Invariants

1. A container target ID names one trace architecture, not one card model.
2. A container is target-homogeneous. Seeing a second module architecture stops
   capture until the schema has a per-module target and ordering contract.
3. Producer and reader control decoders are independent implementations. Their
   agreement is checked; neither calls the other.
4. The trace architecture registry binds target ID, SM version, printable name
   and reader decoder in one entry. Registering a name without a decoder is not
   a supported intermediate state.
5. Static tables own target identity from construction through serialization.
   V1 and V2 writers cannot override it.
6. Replay compares `StaticTables.target_id` with the configured device compute
   capability before constructing an SM or memory model.
7. Targetless replay exists only for historical SM89 region reports created
   before target files were introduced. It is not a fallback for SM120 or later.
8. Timing values are selected by independently measured mechanisms and carry
   provenance. Workload error never selects a latency, rate, capacity, mapping
   or queue depth.
9. A bring-up path may prove trace and replay execution with assumed timing, but
   it cannot be reported as architecture correlation. Unsupported tensor forms
   remain counted as unsupported rather than borrowing another target's rate.

## Adding a card

For a new SKU using an already registered trace architecture:

- add one `config/target_<sku>.txt` with device-query and occupancy evidence;
- add the SKU's carveout and matching L1-capacity tiers when the two-level model
  is supported;
- add or select independently justified timing mechanisms for that SKU;
- run a target-match replay and the workload campaign appropriate to the
  claimed fidelity.

No control decoder, container target ID or opcode numbering changes. This is
the normal path for supporting different cards without duplicating ISA logic.

## Adding an architecture

For a new SASS architecture:

- allocate a stable container target ID and add one registry descriptor;
- add independent producer and reader control decoders backed by real cubin
  words;
- teach cubin ELF parsing only if that toolkit uses a new documented layout;
- add target-specific opcode spellings without renumbering existing IDs;
- register tensor forms only after their taxonomy and rates are established;
- add a reader config accepting the new target and a device resource config;
- add target-qualified timing rows or keep the run explicitly at bring-up
  fidelity.

The minimum proof is one native cubin through tracer, container, reader and
replay, plus a mismatch rejection against another modeled architecture. A full
workload or an exhaustive regression is not required for every registry edit.

## Build target

`NVARCHSIM_TRACER_SM_VERSION` selects the architecture of NVBit's injected
device code and the single-target tracer corpus. It does not override a traced
module's ELF target. Measurement binaries are a separate concern: the current
`microbench-ground-truth` manifests contain native SM80 and SM89 regions only,
so the registered test reports skipped on an SM120 device. It becomes an SM120
measurement only after native SM120 region counts and independently justified
expected values exist.

## V1 reader

V1 is retained because V1 containers are a published project input and the
existing hardware campaigns still consume them. It must preserve target
identity when a V1 file is read and rewritten. New compression and indexed
access work remains V2-only; V1 does not receive feature emulation or a generic
migration framework.

## Current boundary

SM120 currently satisfies trace/replay bring-up: native CUDA 13.3 cubins are
decoded, V1/V2 target identity round-trips, RTX 5090 resources are selected and
SM120/SM89 mismatches are refused. Blackwell two-level memory, pipeline and
tensor timing are not correlated. Mixed-target production GPT-2/BERT processes
also remain open because the current container is target-homogeneous.
