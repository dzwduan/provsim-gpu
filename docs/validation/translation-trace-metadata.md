# Translation trace metadata

Status: schema, producer metadata and A800 2 MiB uTLB state support;
downstream translation timing remains ideal.

## Allocation-row contract

The v2 allocation row keeps the existing 32-byte geometry. Bytes 24 and 25,
which v1 reserves, now carry:

- the observed mapping kind: unknown, ordinary device allocation, managed
  allocation, or module global;
- the explicitly sourced GPU page class: unknown, 4 KiB, 64 KiB, 2 MiB, or
  512 MiB.

Bytes 26 through 31 remain reserved and must be zero. Existing v2 containers
already contain zero in all eight bytes and therefore decode without ambiguity
as unknown/unknown. The v1 reader continues to require all eight bytes to be
zero, so v1 has not silently acquired a field its schema does not carry. The
container schema number remains 2; the NVBit producer version advances from 3
to 4 because its v2 allocation rows observably change.

## Producer observability

Successful `cuMemAlloc_v2` and `cuMemAllocManaged` callbacks identify the
mapping kind and range. Successful `cuModuleGetGlobal_v2` calls identify a
module-global range; repeated queries are deduplicated and a successful module
unload closes the recorded lifetime. A module global never queried through that
API is not invented from SASS or ELF state.

None of those three APIs reports the GPU PTE size selected for its range.
Consequently the producer records their page class as unknown. In particular,
`cudaMalloc` normally reaches the tracer through `cuMemAlloc_v2`, but pointer
alignment, requested length, and the driver's virtual range are not treated as
page-size evidence. A future VMM capture may set a known class only when its
mapping source identifies the physical allocation granularity.

## Consumers

The v2 reader publishes both fields in `AllocationRow`. The v1 reader publishes
unknown/unknown. Conformance compares the fields, while producer-v4 hardware
campaigns form only v2-null versus v2-full pairs because a v1 static table
cannot carry the metadata.

`nvtrc-inspect`, `nvas-size`, and the full-GPU replay report count mapping kinds
and page classes. The full-GPU report also emits
`gpu.translation.timing = ideal` and the active uTLB state kind. With the
A800 two-level target, allocations that explicitly declare a 2 MiB page class
update one 16-entry per-SM uTLB view and emit lookup/hit/miss/fill/eviction
counters. Unknown page classes remain explicit timing bypasses; another known
page class is rejected because it has no target evidence. Downstream TLB,
page-walk latency/bandwidth, faults and invalidation timing remain unmodeled.
