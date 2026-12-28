# RTX 4090 pending request table capacity probe

Status: **ineligible on hardware**. The source-built CUDA 12.6 kernels remain
rejected by the retained-SASS gate; an explicitly extracted and stall-patched
sm_89 cubin was then run on ada-01, but it did not produce the required
capacity transition. `memory.prt.entries = 64` remains assumed.

## Question and instrument

The model allocates one PRT entry for each accepted warp memory instruction and
holds it until every line belonging to that instruction returns. SGEMM and SpMV
reach the configured bound, but their wait counts and application errors do not
identify the hardware capacity.

`microbench/prt_capacity_probe.cu` places one 640-thread, 20-warp CTA on one SM.
The warps are balanced across the four SMSPs. The first three one-line waves
therefore submit 60 accesses, five per SMSP per wave; the fourth submits the
runtime remainder from zero through eight. Every lane in a warp names the same
line, so each active warp instruction remains one request and one sector.

Each full gap requests four result-dependent integer additions. Optimized ptxas
folded the original 12 additions into one and moved it after all four loads.
Two attempted source-level address WAR chains were also split by register
renaming. A smaller straight-line inline-PTX region still compiles its four LDGs
adjacently and removes all three gap chains under CUDA 12.6 O3.

Target-only `ptxas -O0` retains the requested four LDGs and three four-IADD
chains without local-memory traffic. It is nevertheless not equivalent: every
gap IADD carries encoded `stall_count=15`. Five warps per SMSP cannot hide that
spacing as the intended four-cycle gap. The gate therefore rejects both builds:
O3 for absent chains and O0 for control stalls above four. No compiler flag,
barrier, binary patch, or alternate instruction shape is substituted. The
straight-line candidate remains buildable so a future compiler result can be
checked against the same requirement.

The two entries have the same source shape:

- `prt_capacity_l1` serially warms and then bursts `.ca` loads. It is the L1-hit
  control for front-queue pressure.
- `prt_capacity_l2` serially warms and then bursts `.cg` loads. Every measured
  access must be an L2 hit, so L1 MSHR capacity cannot explain its boundary.

The points around 64 use three complete 20-access waves plus four accesses for
64, then add one access for 65. Results below and above the boundary are
retained to reject a transition that started earlier.

## Build-only command

After the branch has been copied to `ada-01` and configured with CUDA 12.6,
only rebuild the retained listing:

```sh
cmake --build build-4090 --target prt-capacity-probe
```

`scripts/prt-capacity-campaign.py` must not be run while `inspect_sass` reports
either missing chains or excessive gap control stalls. If a later CUDA build
passes, the runner still inspects the listing before launch and stops before a
kernel on any SASS failure. It retains source, binary, listing, NCU version,
commands, direct output, separate stdout/stderr, raw CSV, `campaign.json`, and
`report.md`; no checksum is produced.

## Eligibility rule

A 64-entry conclusion is eligible only when all of these observations hold:

1. Between exactly two clock reads, both sm_89 kernels retain four measured LDG
   sites and three consecutive four-IADD register dependency chains. The whole
   kernel has no local-memory traffic and every LDG retains the required
   `STRONG.SM` or `STRONG.GPU` scope.
2. Every gap IADD has a retained control encoding and `stall_count <= 4`. The
   measured region has no backward branch, and its first-to-last-LDG static span
   times five warps per SMSP is at most 240 issue slots. Opcode count alone
   cannot qualify a long or conservatively scheduled O0 region. The 240 limit
   retains about 50 cycles of build-time margin below the directly measured
   roughly 290--296-cycle dependent `.cg` L2 endpoint documented in
   [the L2 latency evidence](../evidence/evidence-rtx4090-full-gpu.md#l2-hit-latency-decomposition);
   it is a reject-only precondition, not evidence for a capacity.
3. Every point has 15 direct samples and 15 NCU launches of one 640-thread
   CTA. NCU counts exactly two one-line load requests per requested access: one
   serial warm request and one measured request.
4. The `.ca` control has the expected L1-hit/miss and LTS traffic and reports
   zero `smsp__warps_issue_stalled_lg_throttle` at every point. A nonzero value
   means the already measured LG queue, rather than PRT, constrained the probe.
5. The `.cg` path has the expected LTS traffic, and DRAM reads cover no more
   than its serial warm requests. This makes every measured request an L2 hit
   and removes L1 MSHR and DRAM latency from the candidate boundary.
6. The named LG-throttle counter is zero in all repetitions through 64 and
   positive in all repetitions at 65. An earlier, gradual, or non-repeatable
   transition is not evidence for 64.

Timing is supplemental. A timing knee with no qualified named-throttle
transition is explicitly reported as ineligible. The exploratory patched-cubin
run on ada-01 reported zero named LG throttle at both 64 and 65 accesses and a
decreasing direct cycle value, so it is a negative result rather than a
capacity measurement. The campaign never edits the simulator value. A later
source/toolchain result must pass the same retained-SASS gate and the named
counter transition before provenance or configuration changes.
