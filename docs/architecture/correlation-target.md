# Hardware correlation target

ProvSim compares simulated execution against the NVIDIA GeForce RTX 4090
with compute capability 8.9 and 128 SMs. The [target configuration](../../config/target_rtx4090.txt)
records physical resources. The [application lane](../../config/lanes/rtx4090-sm89.json)
selects device 0 and lists the files used for replay.

## Matching a machine

The campaign runner checks the GPU name and compute capability with
`nvidia-smi` and verifies the SM count with `deviceQuery`. It records the
observed hostname, device, driver and GPU identity. A private copy of a lane
may set `target.hostname` to require a particular host and `target.ssh_alias`
to label it. The distributed lanes work without a configured SSH alias.

Full-device comparisons require all 128 SMs. A reduced SM count is useful for
testing simulator throughput. Results from the 114-SM RTX 4090 D can support
only the per-SM observations identified in those records. Whole-device cycles
and placement depend on the device configuration.

## Historical records

The [September 2026 collection](../validation/active-target-rtx4090.md) uses
the pseudonym `ada-01`. Earlier records labeled `4090` refer to
`ada-02.example`. Their recorded toolchains and experiment dates distinguish
the measurements. The [Accel-Sim inventory](../accel-sim-inventory.txt)
describes a separate historical checkout.

Changing the modeled target requires a resource record and independent
hardware evidence. Application MAPE is a validation result. It cannot select
latencies, capacities, bandwidth, mappings, scheduling rules or queue depths.
