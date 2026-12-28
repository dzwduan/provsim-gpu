# RTX 4090 exact-base uniform fallback probe

Status: CUDA 12.6 compile-time code-generation attempt complete; no timing
result is eligible. The generic uniform interval `1` and latency `4` remain
assumed, and no opcode timing entry changes.

The first RTX 4090 build used one runtime `passes` argument. CUDA 12.6 partially
unrolled it, leaving dependency targets on the regular pipe and producing 40 or
120 static sites in retained throughput entries. The result correctly qualified
zero entries and ran no timing or NCU points.

The repaired source instantiates separate 64, 128, and 192-pass kernels and
forces one eight-site loop body. A compile-only CUDA 12.6 sm_89 build retains all
48 symbols with no spills or barriers. Its per-symbol target counts are:

| Form | Dependency sites | Throughput sites |
|---|---:|---:|
| S2UR | 0 | 3 |
| UIMAD | 0 | 8 |
| UISETP | 0 | 0 |
| ULEA | 0 | 8 |
| ULOP3 | 0 | 24 |
| UMOV | 0 | 0 |
| USEL | 0 | 0 |
| USHF | 0 | 8 |

Thus the compile-time repair excludes the runtime partial-unroll as the cause of
the remaining failures, but it does not produce an exact measurement pair.
Every dependency form still lacks its requested uniform spelling. The retained
throughput forms still change the non-target consumer from regular `POPC` to
uniform `UPOPC`; S2UR and ULOP3 additionally miss the exact-eight count. The
unchanged gate therefore keeps all entries ineligible, and no timing run is
justified from this binary.

## Fixed prediction and matrix

`microbench/uniform_fallback_scope.json` is the prediction record fixed before
hardware collection. It names the eight dynamically reached fallback bases:

| Form | Base opcode | Predicted latency | Predicted interval |
|---|---:|---:|---:|
| S2UR | 80 | 4 | 1 |
| UIMAD | 91 | 4 | 1 |
| UISETP | 92 | 4 | 1 |
| ULEA | 94 | 4 | 1 |
| ULOP3 | 95 | 4 | 1 |
| UMOV | 96 | 4 | 1 |
| USEL | 100 | 4 | 1 |
| USHF | 101 | 4 | 1 |

These values are the current assumed fallback, not fitted results. Pass counts
64 and 128 determine a target-minus-control slope. Pass count 192 is held out
and must be predicted by that slope within the declared four-cycle observation
tolerance. A result may disagree with the prior prediction and still be a valid
measurement.

`microbench/uniform_fallback_probe.cu` supplies separate compile-time 64, 128,
and 192-pass dependency and throughput kernels for each form. Their loop bodies
are not partially unrolled and contain eight straight-line target sites.
The control path carries the UPOPC baseline and any helper operations required
to consume a target result; common salt/shift operands are computed and fenced
before the first clock. The target path must differ by exactly eight copies of
the named base opcode. S2UR and UISETP are producer forms, so their dependency
entries are repeated target-to-consumer RAW pairs rather than impossible
target-to-itself chains. UMOV remains directly in the carried value chain.

The C++ expressions are requests to ptxas, not evidence. In particular, ptxas
may decline to emit S2UR, ULEA, or UMOV from a source-level candidate. That
entry is then reported ineligible and skipped; no neighbouring opcode or
generic fallback substitutes for it.

## Serialized hardware command

After this branch is copied to `ada-01` and configured with CUDA 12.6, run the
target and campaign alone:

```sh
cmake --build build-4090 --target uniform-fallback-probe
python3 scripts/uniform-fallback-campaign.py \
  --probe build-4090/microbench/uniform-fallback-probe \
  --sass build-4090/microbench/uniform-fallback-probe.sass \
  --source microbench/uniform_fallback_probe.cu \
  --scope microbench/uniform_fallback_scope.json \
  --ncu /usr/local/cuda/bin/ncu \
  --output $HOME/nvarchsim-cache-results-20260823/uniform-fallback-20260823-root
```

The runner retains the source, prediction scope, exact binary and sm_89 SASS,
NCU version, direct output, separate stdout/stderr, raw NCU CSV, exact commands,
`campaign.json`, and `report.md`. It uses only repository code and CUDA tools;
no external measurement framework is imported.

## Qualification and scope

Each of the 16 form/style entries qualifies independently. Within one entry,
all three compile-time pass symbols must independently satisfy rules 1 and 2
below and must retain the same exact target opcode spelling:

1. Four clock reads delimit one control and one target region. The target region
   adds exactly eight instances of its declared base opcode.
2. After removing those eight instances, the control and target regions have
   identical counts for every other SASS opcode spelling. Neither region may
   contain a memory instruction.
3. All three pass points retain 15 direct samples and 15 one-thread NCU
   launches. NCU instruction counts must increase with pass count.
4. The 64/128 slope must meet the predeclared repetition-spread bound and
   predict every 192-pass held-out sample within the predeclared tolerance.
5. Dependency and throughput entries must retain the same extra SASS spelling.
   The dependency slope must also lie within 0.02 cycle/op of an integer because
   the simulator's exact-opcode latency is integer-valued.

An NCU invocation is invalid if it exits nonzero or if its captured stdout,
stderr, or CSV contains `==ERROR==` or
`Failed to open/create lock directory`, even when the process exits zero.

Only a base satisfying both entries is listed as an exact-base candidate. A
failed form does not block another form. No result is promoted to a suffix or
base opcode it did not retain, and `pipe_wide_override_eligible` is always
false. The report does not edit `config/sm_core.txt`; any later timing change
requires a retained eligible hardware report and a separate reviewed commit.
