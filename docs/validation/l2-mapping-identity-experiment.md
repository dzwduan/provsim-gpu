# RTX 4090 L2 instance-identity experiment

Status: implemented; NCU 2024.3.2 preflight found no LTS instance vector.

This is the direct follow-up to the pairwise L2 mapping experiment recorded in
`docs/evidence/evidence-rtx4090-full-gpu.md`.  The earlier experiment can tell
whether two requests share an LTS instance, but its per-instance maximum cannot
name that instance.  This experiment requests NCU's metric instance values for
one request at a time.

## Controlled matrix

`microbench/l2_mapping_identity_probe.cu` creates four independent 2 MiB CUDA
VMM backings.  The first three are fixed as training backings and the fourth is
reserved before collection as held out.  Each backing uses two anchor lines.
Every profiled launch contains one active thread and one `ld.global.cg.u32`.

Two changes are made independently:

- A physical-offset row XORs one of the fourteen 128-byte line bits within the
  2 MiB backing.  The held-out backing also contains five multi-bit masks that
  are not used to infer the candidate.
- A logical-alias row maps the same VMM backing at a virtual address whose next
  eight line bits differ.  Its backing line is unchanged.  One multi-bit alias
  is included as a control.

The build retains the sm_89 SASS.  The campaign refuses a listing unless
`l2_slice_identity` contains exactly one `LDG.E.STRONG.GPU` and one result
store.  It also refuses a launch whose aggregate
`lts__t_requests_srcunit_tex_op_read.sum` is not one.

## Collection and report

After building the target, run:

```bash
python3 scripts/l2-mapping-campaign.py run \
  --binary BUILD/microbench/l2-mapping-identity-probe \
  --sass BUILD/microbench/l2-mapping-identity-probe.sass \
  --ncu /usr/local/cuda/bin/ncu \
  --output ARTIFACT_DIRECTORY
```

The runner is target-specific: device 0 must report `NVIDIA GeForce RTX 4090`
and compute capability 8.9.  It retains the source, runner, binary, SASS, NCU
report and raw CSV, probe matrix, target metadata, normalized cases, JSON
analysis, and Markdown summary.

NCU is asked for `--page raw --print-metric-instances values`. NCU 2024.3.2
rejects the details-only `--print-metric-name` option on that page, so the raw
command does not pass it and the parser accepts both raw wide rows and newer
long-form metric rows. A selected instance is eligible only when every launch
exports 36 values. Aggregate-only output is now a hard campaign failure rather
than an identity result.

The 2024.3.2 target was preflighted with one profiled launch. Raw, details,
base-metric, `--disable-extra-suffixes`, and a custom section with
`ShowInstances: 1` all returned only avg/max/min/sum aggregates. The exported
report's Python interface independently reported `num_instances() == 0` for all
four forms. Consequently the full 202-launch campaign remains ineligible on
this profiler version; no aggregate is substituted for an LTS identity. The
failed `e56d40e` artifact remains retained as an invalid command capture.

The production runner repeats that one-launch preflight before the full matrix.
It requires exactly one metric row, aggregate request count one, and a 36-entry
one-hot instance vector. A failure is retained under `preflight/` and in
`campaign.json`; the runner does not start the full 202-launch NCU collection.

## Candidate and eligibility boundary

For each physical-offset bit, the analysis accepts an XOR contribution only if
the same relative instance delta holds at every training base.  If any bit is
inconsistent, the entire candidate is rejected; otherwise it predicts all
single- and multi-bit physical rows on the preselected held-out backing.  No
application timing or replay error is an input.

Even a perfect held-out result is only a page-relative candidate.  It uses the
measured anchor instance, while producer-v3 retains neither the physical page
base nor that absolute instance.  Therefore this experiment alone never marks a
simulator mapping change eligible.  A failed held-out prediction or unavailable
instance identity leaves `allocation_xor_line` declared as the existing
known-inconsistent placeholder.
