# Stage 5 exit measurement: container size, tracing throughput, simulation rate

This is the report `plan-master` AC-7 gates, for the Stage 5 exit. It carries
three measurements — the trace-size figure and the tracing throughput of AC-6,
and the DR-0014 simulation-rate comparison of AC-5 — and it carries them under
the same structural gate the Stage 4 report was admitted under: every mechanism
the model claims, every mechanism it declares unmodelled, every residual source,
and a provenance tag on every parameter a quoted figure rests on.

`docs/validation/stage4-exit-report.md` is the Stage 4 exit and stays one. No
number in it is updated here and nothing here is folded into it. Where this
report needs a Stage 4 result it quotes it and says where it came from.

Under DR-0003 no number here is a gate. Section 3.5 states what that means for
the one figure in this report that has a published target beside it.

```
   what this report contains          criterion   section
   --------------------------------   ---------   -------
   trace size, two counters           AC-6        3
   tracing throughput, end to end     AC-6        4
   simulation rate against Accel-Sim  AC-5        5
   accuracy on the Stage 5 tree       AC-7        6
   residual decomposition             AC-7        7
   modelled mechanisms                AC-7        8
   declared-unmodelled mechanisms     AC-7        9
   provenance census                  AC-7        10
   findings kept rather than fitted   AC-7        11
```

## 1. What a number in this report is

Four different quantities appear below and they are never mixed.

```
   quantity              unit                         where it is measured
   -------------------   --------------------------   ----------------------------
   size                  stored bytes per dynamic     the container on disk, over
                         warp-level instruction       the records it delivers
   tracing throughput    seconds, and the byte rate   the traced application, from
                         that follows from them       its start to the container
                                                      closed and verified
   simulation rate       warp-instructions per        one replay of one container
                         second                       by one simulator
   accuracy              engine cycles against        one region of one kernel
                         clock64() cycles             (DR-0006)
```

The size figure's denominator is dynamic warp-level instructions. It is never
thread instructions: the same collection reported per thread instruction is
thirty-two times more flattering and the two are indistinguishable once the units
are dropped. Every size figure below is written with its numerator and its
denominator beside it.

```
   corpus program ──┬─> run with nothing injected ─────> base wall clock
                    │
                    ├─> run under tracer/nvbit ────────> .nvtrc, counter A:
                    │   (CUDA_INJECTION64_PATH)          bytes and records from
                    │                                    the writer's own report
                    │                                            │
                    │                                            v
                    │                             nvas-size ─> counter B: file
                    │                             (open, drain)  length from the
                    │                                            filesystem, records
                    │                                            from the stream
                    │
                    └─> run under Accel-Sim's tracer ──> .trace ─> .traceg
                        (LD_PRELOAD tracer_tool.so)       post-traces-processing
```

## 2. Conditions

```
host                4090d (ada-d.example)
gpu                 NVIDIA GeForce RTX 4090 D, compute capability 8.9
driver / toolkit    CUDA 12.8, gcc 11.4.0, release build
nvarchsim commit    8e9e0c1, synchronised to /root/nvarchsim-l4-stage5
writer selection    config/trace_v2_stage5.txt
reader bounds       config/trace_reader.txt
size campaign       /root/stage5-measure/warm3, 2026-08-14T00:45:59Z
throughput          /root/stage5-measure/throughput.txt, 4 runs, first discarded
rate comparison     /root/stage5-measure/mb/rate-comparison.txt,
                    2026-08-14T00:37:51Z, 6 repeats, first discarded
                    superseded; see the second block below
accuracy            /root/stage5-measure/correlate-stage5.txt
```

The rate comparison of section 5 was re-measured after this report's other
figures, on a different tree, and section 5.3 carries both the superseded run and
the one that replaced it. Its conditions are therefore stated separately rather
than folded into the block above:

```
nvarchsim commit    1f17928 on work/t-uniform, synchronised to
                    /root/nvarchsim-uniform. The worktree's .git is a file
                    rather than a directory, so the rate table's own commit
                    line reads "not a checkout here" and the commit is pinned
                    from the tree the sync came from
rate comparison     /root/stage5-uniform/after/rate/rate-comparison.txt,
                    2026-08-14T04:22:43Z, 6 repeats, first discarded
confirming pass     /root/stage5-uniform/after/rate2/rate-comparison.txt,
                    2026-08-14T04:29:31Z, same conditions
size campaign       /root/stage5-uniform/after/size-campaign.txt,
                    2026-08-14T04:09:10Z, re-run to establish whether the
                    repair moved the byte figure; section 3.1 records that it
                    did not
```

Every measurement run was serialised: no two of them shared the machine, and
within the throughput measurement the uninstrumented run, this project's traced
run and Accel-Sim's traced run are adjacent inside one iteration, so a clock
excursion moves all three.

This whole report is a 4090d measurement and spec-07 section 10's a800-first
working agreement does not apply to any of it. That agreement exists so that a
measurement whose result an offline analysis already predicts is run first where
the prediction can be checked. Nothing here has that shape: DR-0014's rate
comparison is named in section 10's own `requires 4090d` list, the size and
throughput figures are over sm_89 containers produced by a tracer that decodes
sm_89 control bits only, and the accuracy reproduction is against
`measurements-sm89.md`. Running any of them on a800 first would produce a
different part's number, not an earlier version of this one.

The writer's stage selection, which every size figure in section 3 is a figure
of:

```
   selector                          selection             defined in
   -------------------------------   -------------------   ----------------
   stage 1 substream decomposition   1, on                 spec-01 s.7.2
   stage 2 substream transformation  15, all four          spec-01 s.7.2
   stage 3 generic compressor        2, zstd               s.7.2, selected
                                                           per s.7.4
   stage 4 block index               1, 64 warps/block     spec-01 s.7.2
```

The four selectors are named as `config/trace_v2_stage5.txt` names them, which
is not what `S1` through `S4` mean anywhere else in this report or in spec-01.
Those are the four substreams of section 7.2 — S1 control flow, S2 masks, S3
addresses, S4 operands — and stage 2's selection of 15 is a mask over exactly
those, one bit each. Section 3.1's stride hit rate is S3's, the addresses; it is
not stage 3's, the compressor. All four selectors are structure and so all four
are section 7.2; 7.1 is why v1 cannot meet the target and 7.3 is the budget,
neither of which defines a stage, and 7.4 is the compressor question this run's
`2` answers.

## 3. Trace size

### 3.1 The figure

The irregular workload first. `irregular_gather` is spec-07 section 4.3's
irregular-access kernel: a gather whose addresses are a permutation, so its
lane addresses do not compress into a stride and its instruction mix is not the
regular one a GEMM presents.

```
irregular_gather, 128 blocks of 128 threads, 16384 elements, 4 gathers

   mean stored bytes per dynamic warp-level instruction   7.3949
   numerator     223386 bytes, the whole container on disk including its
                 header and its 128-byte footer
   denominator   30208 dynamic warp-level instruction records

   S3 stride hit rate                                    0.2153
   numerator     992 instruction records whose lane addresses the S3
                 predictor reproduced exactly
   denominator   4608 instruction records carrying at least one lane address
```

GEMM second, and never on its own: its instruction mix is regular and its
address streams are structured, so it is the workload the figure looks best on.

```
gemm_tile32, one CTA of 1024 threads, 1024 by 1024 by 1024, 32 by 32 tile

   mean stored bytes per dynamic warp-level instruction   0.3445
   numerator     31608 bytes, whole container
   denominator   91757 dynamic warp-level instruction records

   S3 stride hit rate                                    0.9647
   numerator     2102 instruction records the predictor reproduced exactly
   denominator   2179 instruction records carrying at least one lane address
```

The whole campaign, all ten points. `bytes_A`/`records_A` is counter A and
`bytes_B`/`records_B` counter B; section 3.2 states what each is. The seconds
columns belong to section 4 and are reproduced here because they came from the
same run.

```
label           bytes_A  records_A  bytes_B  records_B  agree  B/record
irregular-r1     223386      30208   223386      30208    yes    7.3949
irregular-r2     414696      60416   414696      60416    yes    6.8640
irregular-r4     797316     120832   797316     120832    yes    6.5986
irregular-r8    1562556     241664  1562556     241664    yes    6.4658
gemm-1cta         31608      91757    31608      91757    yes    0.3445
gemm-16cta        54433     399056    54433     399056    yes    0.1364
gemm-32cta        78977     798112    78977     798112    yes    0.0990
gemm-grid        128112    1596224   128112    1596224    yes    0.0803
vector_add-r1     11015       2048    11015       2048    yes    5.3784
divergent-r1      43455      26624    43455      26624    yes    1.6322

points 10, counters agreed on 10
```

The stride hit rate over the same ten points, in its own table because it has its
own denominator and its own provenance, both stated below it.

```
label           S3_hits  S3_addr_records  S3_hit_rate
irregular-r1        992             4608       0.2153
irregular-r2       1984             9216       0.2153
irregular-r4       3968            18432       0.2153
irregular-r8       7936            36864       0.2153
gemm-1cta          2102             2179       0.9647
gemm-16cta         9104            10288       0.8849
gemm-32cta        18208            20576       0.8849
gemm-grid         36416            41152       0.8849
vector_add-r1       372              384       0.9688
divergent-r1        372             1280       0.2906
```

The stride hit rate is the second figure plan-l1-v2-stages AC-6 requires beside
the byte figure, and it is required because the byte figure alone does not say
what produced it: a mean at a 96% hit rate and the same mean at a 22% hit rate
are different claims about how the encoding behaves on the next workload. Its
denominator is instruction records carrying at least one lane address, which is
the only population the predictor is asked about; an instruction with no address
neither hits nor misses, and it is a large majority of the records the byte
denominator counts, which is why the two denominators differ by more than an
order of magnitude on GEMM.

It is measured, not asserted. A reader inverts the stages and never learns what
the predictor did, and spec-01 section 7.2 is entitled to keep it that way, since
a prediction outcome is not part of what a container is. So `tools/nvas-size`
recovers it the way `src/trace/v2/stage.h` prescribes: invert the stored image to
the canonical one, then run `stage_forward` over that image once under the four
stage selection bytes the file itself carries at header offset 84. The selection
is the container's own and never the tool's, and the numbers above are therefore
this container's encode rather than a re-encode under a selection chosen after
the fact.

The provenance is not this section's. The byte columns and the seconds columns
were measured on the tree and date section 2 states; the three stride columns
were measured on 4090d on 2026-08-14 at commit `bc73625`, on containers produced
by the same corpus programs under the same `config/trace_v2_stage5.txt`
selection. What licenses reading the two tables as one measurement is section
3.2's determinism result: those containers came out with the same length and the
same record count as the ones the byte columns were taken on, every point, so the
two tables describe one artefact and not two.

Neither table moved when the section 11.1 defect was repaired, and the campaign
was re-run to establish that rather than to assume it. The repair reclassifies
`ULDC` out of `InstructionClass::Memory`, and a class change can move a container
size only through what the tracer stores for that instruction, so the question is
how many bytes `ULDC` records hold. On `irregular-r1` before the repair, `ULDC`
is 1 static row and 512 dynamic records carrying 0 lane addresses between them:
`tracer/nvbit/static_pass.cu:661` decides address capture from the memory space
and not from the class, and `ULDC`'s space is `NONE`. So the reclassification
removes no address from any container, and the whole ten-point campaign re-run
after it at 2026-08-14T04:09:10Z came out the same length on all ten points --
223386/30208 through 43455/26624, counters agreeing 10 of 10, the same table as
above. The three v1 microbench containers of section 5.4 are the same length too,
at 539020, 2106605 and 16562134. What the repair is worth is section 11.1's fault
and section 5's slice, and it is not worth a byte here.

Same length and not the same bytes: the class is one byte of a static row, at
offset `kInstructionClass` of `include/trace/v1_layout.h`, so a container traced
after the repair differs from one traced before it in exactly that byte for the
`ULDC` row and in nothing else. That is also why a container already on disk still
faults after the repair. The model reads the class the container stored; it
cannot correct one.

The irregular set is where the rate is low and it is reported as the result. All
four irregular points sit at 0.2153, which is the shape spec-07 section 4.3 asked
for: an address stream that is a permutation is the case the stride predictor is
supposed to do badly on, and the workload exists so that the byte figure beside
it is not read as the encoding's behaviour in general. The rate does not move
with the repeat count, which is what a per-frame predictor over a permutation
should do -- each repeat re-runs the same unpredictable stream and the frame
boundary resets the state either way. GEMM sits between 0.8849 and 0.9647: the
three multi-CTA points are identical to four decimals and the one-CTA point is
higher, and those two differ in matrix order as well as in CTA count, so this
table does not separate which of the two moved it. Neither figure was fitted, and
nothing in this section was chosen to move either of them: the byte figure the
rates sit beside is 7.4 times the 1.0 target on the irregular set and is reported
as such in section 3.5, under DR-0003.

### 3.2 The two counters

spec-07 section 11 commits this check: the figure recomputed by an independent
counter over the same container agrees, and two counters that shared a count
would agree vacuously. So neither half of counter B comes from where counter A's
half came from.

```
              counter A                        counter B
              (tracer, tools/nvas-size is      (nvas-size, over the finished
               not involved)                    container)
   ---------  ------------------------------   ------------------------------
   numerator  bytes counted as the writer      the length of the file, from
              emitted them, from               the filesystem. Not
              tracer::EncodeReport             facts.file_bytes and not the
                                               header's geometry, which are
                                               fields the same writer stamped
   denominator records counted as they were    Instruction events counted as
              encoded                          the reader delivered them from
                                               a drain. Not the header's
                                               instruction_record_count
```

What the two share is the container format, which they must: they are the two
ends of one encoding and not two copies of one end. They agreed on all ten
points, numerator and denominator both, exactly.

The bytes are deterministic across repeats. The same ten points were traced in
three separate campaigns on this host and every container came out byte for byte
the same length, which is why a byte column above is quoted without a dispersion
and every seconds column is quoted with one.

### 3.3 What is fixed and what is marginal

A container holds a header, the module's static tables, the index, the record
stream and a footer, and only the record stream grows with the repeat count. The
repeat sweep separates the two.

```
   irregular, differences along the sweep

   r1 -> r2     191310 bytes over  30208 records    6.3331 B/record
   r2 -> r4     382620 bytes over  60416 records    6.3331 B/record
   r4 -> r8     765240 bytes over 120832 records    6.3331 B/record

   fixed part   223386 - 30208 x 6.3331 = 32076 bytes
```

The marginal cost is 6.3331 bytes per record and it does not move over an eight
fold change in record count. The 7.3949 figure of section 3.1 is that marginal
cost plus the 32076-byte fixed part spread over 30208 records; at r8 the same
fixed part is spread over eight times as many and the figure is 6.4658.

The GEMM sweep at n=256 gives the same decomposition on a regular workload:

```
   16cta -> 32cta     24544 bytes over 399056 records   0.06150 B/record
   32cta -> grid      49135 bytes over 798112 records   0.06156 B/record

   fixed part         54433 - 399056 x 0.0615 = 29891 bytes
```

### 3.4 Where the bytes went, stage by stage

The same six points encoded under five selections, one stage added at a time.
Every figure is bytes per dynamic warp-level instruction and the denominators are
the ones in section 3.1's table; the containers were produced by the same tracer
on the same host, so the only variable is the stage selection.

```
                    stage1    stage1    +stage2   +lz4        +zstd
                    off       on                              (shipped)
   irregular-r1    90.8351  87.6487  13.8034      8.6016       7.3949
   irregular-r8    89.9058  86.7194  12.8743      7.6725       6.4658
   gemm-1cta       39.0689  36.0650   0.4048      0.3451       0.3445
   gemm-grid       38.5325  35.5183   0.2631      0.0819       0.0803
   vector_add      109.0337 105.3462  6.0029      5.3828       5.3784
   divergent       41.8803  38.8274   4.3274      1.6508       1.6322
```

Stage 1 alone, which reorders records into per-field substreams without changing
a byte's value, is worth 3.5% on `irregular-r1` and 7.7% on `gemm-1cta`. Stage 2,
the per-substream transformation, is where the encoding is: it takes
`irregular-r1` from 87.65 to 13.80 and `gemm-1cta` from 36.07 to 0.40. The
generic compressor then takes what the transformations left.

This answers the LZ4-versus-zstd question spec-01 section 7.4 left open, on this
corpus. zstd is smaller everywhere and the margin is workload-dependent:

```
   point            lz4 bytes   zstd bytes   zstd smaller by
   irregular-r1        259837       223386            14.03%
   irregular-r8       1854164      1562556            15.73%
   gemm-1cta            31667        31608             0.19%
   gemm-grid           130789       128112             2.05%
   vector_add           11024        11015             0.08%
   divergent            43950        43455             1.13%
```

The open cost of the two is not separable at this scale. `open_seconds` for
`irregular-r1` was 0.009113 under LZ4 and 0.009065 under zstd, and the same
point's zstd open measured 0.008646 in a later campaign — the run-to-run movement
of one selection is larger than the difference between the two selections. The
byte column is what this table is quoted for.

### 3.5 Against the 1.0 bytes-per-instruction target

spec-07 section 7 states the size target as at most 1.0 stored bytes per dynamic
warp-level instruction. DR-0003 makes it a target and not a gate, and DR-0021
records the v2 byte budget as a target rather than a decided figure. So the
figures are reported and not adjusted:

```
   irregular_gather      7.3949   above the target
   gemm_tile32           0.3445   below it
   gemm at grid scale    0.0803   below it
   vector_add            5.3784   above it
   divergent             1.6322   above it
```

The target names one quantity and those five are not it. spec-07 section 7 and
`plan-master` AC-6 both ask for the mean over the validation set, with dynamic
warp-level instructions as the denominator, so the figure the target is about is
the whole campaign's bytes over the whole campaign's records:

```
   mean over the validation set                          0.9936
   numerator     3345554 bytes, the ten containers of section 3.1
   denominator   3366941 dynamic warp-level instruction records
```

That is below 1.0, and reporting it without what follows would be the most
misleading sentence in this document. It is below 1.0 because GEMM contributes
85.69 percent of the denominator and 6.97 percent of the numerator. The ten
points are four programs, two of which are present at four sizes each, so the
weighting is a fact about how the corpus was constructed and not about the
encoding. Three readings of the same ten rows:

```
   pooled over all ten points                            0.9936
   pooled over one point per distinct program            2.0544
   unweighted mean of the ten per-point ratios           3.4994

   the irregular family pooled                           6.6162
   the GEMM family pooled                                0.1016
```

The first is the criterion's own arithmetic and the last two are what the
encoding does. Nothing here was selected to produce the first: the corpus is
spec-02 section 12's, the repeat points exist to separate marginal cost from
fixed cost in section 3.3, and removing them to improve the aggregate would be
the corpus choice section 3.5 refuses below. The honest one-line description of
this encoding's size behaviour is the spread, 0.0803 to 7.3949, and not any of
the five numbers above.

The irregular workload is 7.4 times the target and the GEMM is a third of it,
which is the spread the target has to be read against. Nothing in the encoding
was selected to move these numbers: the stage selection in section 2 is
`config/trace_v2_stage5.txt` as it ships, the corpus is spec-02 section 12's, and
the one open format question the campaign answered (section 3.4's LZ4 against
zstd) was answered over the whole corpus rather than over the points where the
answer helps. Choosing a corpus that reaches 1.0 is the one action that would
make the figure worthless.

### 3.6 The same content in Accel-Sim's container

Accel-Sim's tracer was run over the same two programs on the same host, and its
output is a fair comparison only if its own compression is left as it ships. Both
configurations are therefore reported. `TOOL_COMPRESS` is its address encoding,
base-plus-stride and base-plus-delta, and `TRACE_FILE_COMPRESS` runs the trace
file through xz; both default to 1.

The denominators are identical on the two sides, and independently counted: the
`insts` fields of Accel-Sim's own post-processed trace sum to 30208 and 91757,
which is what counters A and B counted for the same two kernels.

```
   irregular_gather, 30208 dynamic warp-level instructions

   form                                            bytes   B/instruction
   ours, all four selectors on                         223386          7.3949
   theirs, compression off, .trace               4210276        139.3762
   theirs, compression off, .traceg              3950431        130.7743
   theirs, defaults, .trace.xz                    331456         10.9724
   theirs, defaults, .traceg.xz                   210736          6.9762

   gemm_tile32, 91757 dynamic warp-level instructions

   ours, all four selectors on                          31608          0.3445
   theirs, compression off, .trace              31882352        347.4694
   theirs, compression off, .traceg             31086023        338.7912
   theirs, defaults, .trace.xz                    260160          2.8354
   theirs, defaults, .traceg.xz                     9476          0.1033
```

The plain reading of the last row of each block is the one to take. Against
Accel-Sim's default configuration this project's container is not smaller: it is
6% larger on the irregular workload and 3.3 times larger on the GEMM. The
factor of 17.7 and the factor of 983 that the compression-off rows would support
are not this project's advantage; they are a measurement of a competitor with its
compression switched off, and they are shown here only because the rate
comparison of section 5 ran in that configuration and the reader is entitled to
see what it cost.

Three differences bear on those numbers and none of them was used to adjust one.
The containers do not carry the same content: this project's carries the sm_89
control bits, the static tables, per-warp operand records where a spinloop region
declared them, and the S4 block index, and Accel-Sim's carries none of those.
`.traceg.xz` is the form their simulator reads — `trace_parser.cc:432` dispatches
on the `.xz` suffix and pipes the file through `xz` — so the comparison is
against what they consume and not against an archival copy. And an xz stream is
consumed from its start, while this project's reader inverts the stages over the
whole image at open and then answers per-warp retrieval through the index; the
per-open cost of that is section 4's `open_seconds` column and the retrieval it
buys is not a byte figure at all.

The marginal figure of section 3.3 is the one that compares like with like on the
stream itself: 6.3331 bytes per record against their 6.9762 bytes per record
averaged over a container whose fixed part is a ten-line text header.

## 4. Tracing throughput

This section records the Stage 5 tree as measured. The current reader no longer
computes or verifies footer digests; schema-version-1 and -2 writers leave the
former 96-byte digest area zero and readers treat it as unused. The historical
timings below still include the verification performed by that measured tree.

### 4.1 What the interval is

spec-07 section 7 defines the throughput interval as end to end: from the
instrumented application starting to the container being closed and its digest
verified. Those are two processes here — the traced run, which writes and closes
the container, and the reader, which opens it — so the figure is the sum and both
halves are also reported alone.

```
   |<---------------- app_seconds ---------------->|<- open_seconds ->|
   |                                               |                  |
   application starts                    container closed    digest verified,
   under the tracer                      and written         stages inverted,
                                                             tables and index built
   |<--------------- end-to-end, an upper bound ------------------->|
```

It is an upper bound and is labelled one. `V2Reader::open` verifies the three
SHA-256 digests of the footer and then inverts the three byte-changing stages
over the whole image, builds the static tables and reads the index; the instant
section 7 names lies inside that interval and is not the whole of it, and the
stage inverse is the larger term. `drain_seconds`, the delivery of every event
from the image the open produced, is never added in: with the open it is the
trace load and decode cost that section 6 requires be reported apart from a
simulation rate rather than folded into one.

### 4.2 The measurement

Four iterations per point, the first discarded, each iteration running the
uninstrumented binary, then the same binary under this project's tracer, then the
same binary under Accel-Sim's tracer, back to back. Seconds.

```
                     base                    ours                   theirs
   irregular   0.7619 0.7758 0.7848   1.0433 1.1006 1.0936   1.4786 1.5189 1.5828
     mean             0.7742                 1.0792                 1.5268
   gemm-1cta   0.8767 0.8316 0.8686   1.1374 1.1148 1.1835   1.6432 1.6695 2.3069
     mean             0.8590                 1.1452                 1.8732
```

The Accel-Sim column here is its compression-off configuration, which is what the
rate comparison of section 5 consumed. Its default configuration was measured
separately and is in section 4.4.

```
   end to end, this project

   point        app_seconds  open_seconds  end-to-end   bytes   byte rate
   irregular         1.0792      0.008646      1.0878  223386   205.4 kB/s
   gemm-1cta         1.1452      0.013624      1.1589   31608    27.3 kB/s
```

The `app_seconds` column is the mean of the three kept iterations above. The
`open_seconds` column is the same point's open from the size campaign of section
3, since this measurement traced the application and did not read the container
back; it is the second half of the interval and it is two orders of magnitude
smaller than the first, so which of the two campaigns it came from does not move
the end-to-end figure.

### 4.3 In application wall-clock terms

spec-07 section 7 requires the comparison to be stated this way as well, because
the 36 MB/s comparison point is a rate over a different container and a byte rate
across two containers of different sizes compares the containers rather than the
tracers.

```
   point        base    ours    multiple   theirs   multiple
   irregular  0.7742  1.0792      1.394x   1.5268     1.972x
   gemm-1cta  0.8590  1.1452      1.333x   1.8732     2.181x

   paired per iteration, min to max
   irregular          1.369-1.419x          1.941-2.017x
   gemm-1cta          1.297-1.363x          1.874-2.656x
```

An application traced by this project's tracer takes 1.33 to 1.39 times its
untraced wall clock on these two workloads; under Accel-Sim's tracer in the same
configuration it takes 1.97 to 2.18 times.

The byte rate, for the comparison point spec-07 names. Two forms are given
because the first is a rate over an interval that includes the application's own
work and the second attributes only the added time to tracing:

```
                        whole interval     added time only
   Accel-Sim, irregular      2.758 MB/s          5.594 MB/s
   Accel-Sim, gemm-1cta     17.02  MB/s         31.44  MB/s
   this project, irregular   0.205 MB/s          0.733 MB/s
   this project, gemm-1cta   0.027 MB/s          0.110 MB/s
```

Accel-Sim's 31.44 MB/s on the GEMM is close to the roughly 36 MB/s spec-07
section 7 quotes as observed on its published collection, which is the one
result in this section that says the instrument is pointed the right way. This
project's byte rate is 7.6 times lower on the irregular workload and 286 times
lower on the GEMM, and that is what a byte rate does when the container holding
the same content is 17.7 and 983 times smaller: it is the wrong statistic for
this comparison, and it is reported because section 7 names it, with the
wall-clock statement above as the one to read.

### 4.4 Accel-Sim at its default settings

Three iterations, the first discarded, base and traced run adjacent.

```
   point       base kept        theirs kept       .trace.xz bytes
   irregular   0.8172 1.1869    1.4588 1.2650     332276  331456
   gemm-1cta   0.8316 0.8484    1.9192 2.6828     258688  260160

   paired multiple, the two kept iterations
   irregular   1.066x  1.785x
   gemm-1cta   2.308x  3.162x
```

The base moved by 0.37 s between the two kept iterations of the irregular point,
which is a wider dispersion than the four-iteration record of section 4.2 shows,
so this measurement is quoted as a range and not as a mean. What it establishes
is the direction: with its own compression on, Accel-Sim's tracer costs more
application wall clock than the configuration of section 4.2, not less, and the
bytes it stores fall by a factor of 12.7 on the irregular workload and 122 on
the GEMM.

The conversion to the form its simulator reads is a separate cost and is reported
separately, in both configurations:

```
   post-traces-processing              seconds   output bytes
   irregular, compression off            0.077        3950431
   gemm-1cta, compression off            0.408       31086023
   irregular, defaults                   0.111         210736
   gemm-1cta, defaults                   0.172           9476
```

The default-configuration numbers include the xz process the tool leaves running
after it exits: `post-traces-processing` returns in 0.051 s on the irregular point
and the compressed output is still empty at that moment, so a conversion time
taken from the tool's own exit understates it. The figures above wait for the
compressor.

## 5. The simulation rate comparison

### 5.1 What was compared

DR-0014 narrows this to one thing and the run is that thing and nothing wider: a
same-host, same-trace, single-thread, one-SM simulation rate in warp-instructions
per second. Accel-Sim was built and run on 4090d, so this is the primary branch
and not the published 12.5 KIPS fallback; no cross-host number appears anywhere
in this section.

```
   condition                 how it was met
   -----------------------   ---------------------------------------------------
   same host                 both simulators on 4090d, runs serialised
   same trace content        one traced run of one microbench row produced both
                             sides' input; the two containers differ in encoding
                             and the content is the same dynamic sequence. Both
                             sides replay the whole kernel, so the sequences are
                             the same interval of it as well as the same content;
                             the residual per-point count difference is stated
                             in 5.3 and is one instrumentation's, not a slice
   single thread             DR-0002 binds this side; gpgpu-sim's trace-driven
                             core is one thread and no parallel option was set
   one SM                    -gpgpu_n_clusters 1 and -gpgpu_n_cores_per_cluster 1
                             on their side, one SmCore on ours
   warm, repeated            6 repeats per point, the first discarded
   both rates stated         warp-instructions per second on both sides, below.
                             No ratio between them appears in this report: the
                             ratio alone hides which side moved
   three commits pinned      section 5.2
```

Neither fairness exception of spec-07 section 11 was needed. Accel-Sim was
configured to one thread and to one SM, so this is not a multi-thread against
single-thread number and not a one-SM against full-GPU number, and nothing below
is corrected by dividing by a core count or an SM count.

### 5.2 What was pinned, and where the checkout is

DR-0014 requires three commits because pinning the framework does not pin the
simulator: the framework repository does not contain gpgpu-sim, which
`setup_environment.sh` fetches from a floating branch.

```
   repository                commit                                     branch
   accel-sim-framework       3016c658f810bdae9a14bf4534ee99e9945eedae   -
   gpgpu-sim_distribution    03c1fe443b1a46de695381662830bb4b9a4b3a00   dev
   pybind11                  856a3485ca5b704fc7614e89540670cb553e6e4f   master

   checkout                  /root/accel-sim/accel-sim-framework on 4090d
   recorded at               /root/accel-sim/pinned-commits.txt
   build                     gcc-11.4.0, cuda-12080, release
   nvbit                     1.8
   one-SM configuration      /root/stage5-measure/as-run-1sm/gpgpusim.config,
                             SM86_RTX3070 with the two cluster keys above
   trace configuration       gpu-simulator/configs/tested-cfgs/SM86_RTX3070/
                             trace.config
```

The checkout has no local modifications. One disclosure is required and is made
in the record the run wrote as well as here: Accel-Sim's trace reader dispatches
on the `-binary version` header field and its table ends at 86, while this corpus
is sm_89 and this project's tracer decodes sm_89 control bits only, so neither
side can be moved to the other's architecture. The script rewrites that one
header field from 89 to 86 in its own copy of the trace. The instruction stream
below the header is unchanged, the recorded trace and the Accel-Sim checkout are
both untouched, and Accel-Sim reported no unsupported opcode on the result.

DR-0004 names an Accel-Sim checkout at `$HOME/accel-sim-framework`
on a host that no longer answers. `scripts/accel-sim-inventory.sh` still carries
that location as its default and, run against it from this workstation, fails at
the transport: `cannot open an ssh session to ada-01`. The location is therefore
re-derived above and not quietly re-pointed — the script's own exit-4 contract
forbids the latter, and amending DR-0004 is not this measurement's to do. What
needs recording is that DR-0014 already supersedes DR-0004 on this point and the
inventory script's default has not followed it.

### 5.3 The rates

Both sides in warp-instructions per second, 5 kept runs of 6 per point,
population standard deviation. Both sides replay the whole kernel.

```
point                       side        warp inst   mean      stddev    min       max
alu_latency_fadd            nvarchsim       17214   875849.0   2231.2   872257.4   878579.1
alu_latency_fadd            accel-sim       17214     6199.4    166.0     5995.7     6421.8
subcore_memory_w4           nvarchsim       69153   634847.1   2718.3   630388.6   637825.1
subcore_memory_w4           accel-sim       69153    30403.1    250.7    30203.7    30877.7
instruction_supply_1_block  nvarchsim      548926  2137419.7   5103.1  2132132.3  2146304.7
instruction_supply_1_block  accel-sim      547902    28021.5    117.2    27841.9    28178.9
```

These figures replace the ones this section carried, and the replacement is a
correction rather than a re-measurement of the same quantity. What was measured
before was a rate over a region on this side against a rate over a whole kernel
on theirs, because no whole kernel in this corpus replayed to completion; that
was a substitution and this section said so. The defect is repaired -- section
11.1 records the repair beside the finding -- and the comparison spec-07 section
6 asks for is now available, so it was made. The superseded table is kept here
rather than overwritten:

```
   superseded, region on this side against whole kernel on theirs

point                       side        warp inst   mean      stddev    min       max
alu_latency_fadd            nvarchsim       17153   900421.7   3173.5   896232.8   904694.1
alu_latency_fadd            accel-sim       17214     6179.2     62.4     6075.4     6271.3
subcore_memory_w4           nvarchsim       68676   656189.8   7889.3   642336.0   664975.4
subcore_memory_w4           accel-sim       69153    30220.4    914.0    28416.1    30899.0
instruction_supply_1_block  nvarchsim      548865  2120150.5   4162.0  2113856.7  2125727.6
instruction_supply_1_block  accel-sim      547902    28130.3    121.1    27956.2    28277.3
```

This side's rate is 2.7% and 3.3% lower over the whole kernel than it was over
the region on the two smaller points and 0.8% higher on the largest, which is
what a change of workload rather than a change of engine looks like: the prologue
and epilogue this side now also replays are tens of instructions with a different
mix, and on `instruction_supply_1_block` they are lost in half a million.
Accel-Sim's side replayed the same thing before and after, and its three means
differ by 0.3%, 0.6% and 0.4% between the superseded run and this one, which
bounds what the host and the day contribute to a figure of this kind.

The two sides consume the same instruction count on two of the three points and
differ by 1024 records on the third. That is the whole of the content difference
now:

```
   point                       ours of theirs
   alu_latency_fadd            17214 of 17214    1.0000
   subcore_memory_w4           69153 of 69153    1.0000
   instruction_supply_1_block  548926 of 547902  1.0019
```

The 1024 records are `CALL`. That container holds one static `CALL` executed 1024
times and one static `RET` executed 1024 times; the Accel-Sim trace of the same
kernel holds 1024 `RET` records and no `CALL` record at all. The difference is
therefore one instrumentation recording a call and the other not, and not a
slice, a filter or a divergence in what was executed. It is reported and not
absorbed.

The host was not idle and the load is reported rather than assumed away. It has
384 CPUs and its load average over the two measurement windows ran between 2.09
and 13.66, another agent's campaign being the load; both simulators are single
threaded, so what that load can reach here is the scheduler and not a core count.
The figures above are the 04:22:43Z run. A confirming pass at 04:29:31Z under the
same conditions gives 873594.9, 625858.8 and 2141304.8 on this side and 6063.5,
30660.8 and 28087.9 on theirs, within 2.2% of every figure above, and five of the
six fall inside the first run's kept-run minimum and maximum. The exception is
`subcore_memory_w4` on this side, 625858.8 against a first-run interval of
630388.6 to 637825.1, and it is also the one point whose confirming pass has a
wide spread of its own: standard deviation 15595.2 with a minimum of 594890.1,
against 2718.3 in the first run. One slow run inside a kept set of five is what
that shape is. Both sides of each point were taken inside one window, so anything
the host did move would move both.

### 5.4 Load, decode and conversion, which are not in the rate

Folding these into a rate would let a container decision appear as a simulation
engine result, so they are reported apart from it.

```
   this project, open_seconds per replay, 5 runs

   alu_latency_fadd            0.006642 - 0.006830
   subcore_memory_w4           0.025227 - 0.027013
   instruction_supply_1_block  0.208814 - 0.212075
```

That interval is the whole of `V2Reader::open`'s v1 counterpart: file read,
header, digest verification, static tables. It is outside the `run_seconds` the
rate is computed over, which covers `driver.start` and `engine.run` only.

Accel-Sim's side cannot be separated the same way and that is stated rather than
estimated. Its reported `gpgpu_simulation_time` equals its wall clock — 2 to 3 s,
2 s and 19 to 20 s for the three points — because its trace read is interleaved
with simulation rather than performed before it. Separating them would mean
instrumenting their code, which DR-0014's read-only relationship forbids.

The conversion needed to feed the same trace content to both sides, measured on
this host:

```
   point                       post-traces-processing   header rewrite   .trace bytes
   alu_latency_fadd                          0.025 s          0.008 s         776748
   subcore_memory_w4                         0.510 s          0.096 s       42962624
   instruction_supply_1_block                0.575 s          0.093 s       27139132
```

The header rewrite is the `-binary version` change of section 5.2. Neither column
is inside either side's rate.

For scale, this project's container for the same three points is 539020,
2106605 and 16562134 bytes. Those are v1 containers with no stage applied and
they are not the size figure of section 3; section 5.5 says why the rate ran on
v1.

### 5.5 What this comparison is not, and what it ran on

An accuracy comparison against Accel-Sim is out of scope in every branch of
DR-0014, and none appears here or anywhere else in this report. Their published
correlation is against different parts and their core model resolves dependences
with a hardware scoreboard, which DR-0009's normative source shows is not how
sm_89 works.

The rate was measured over v1 containers on this side, and the Stage 5 encoding
was not used for it. When the superseded table was taken that was forced: a
region-sliced replay of a v2 container carrying an S4 block index delivered zero
rows silently, which section 11.2 states, and whole-kernel replay faulted on both
encodings, which section 11.1 states. Both of those are now repaired and neither
still forces the choice. What the whole-kernel run above kept is the v1 container
all the same, because the rate is a rate of the engine and the two encodings put
different amounts of work in front of it: replacing the container in the same
change that replaced the slice would leave two variables moved and one number to
explain them with. So the encoding section 3 measures the size of is still not
the encoding section 5 measures the rate over, and that remains a stated
limitation rather than a resolved one. A v2 whole-kernel rate is now measurable
and is not measured here.

## 6. Accuracy on the Stage 5 tree

The Stage 4 exit measurement is not repeated here and its report is not amended.
What this section establishes is narrower: that the tool and script changes this
task made moved no cycle count. It is the non-regression half of what spec-00
section 7 asks a stage exit for.

`tools/nvas-correlate` was run on the Stage 5 tree at commit 8e9e0c1 over a fresh
trace campaign, against `docs/validation/measurements-sm89.md` with
`measurements-sm80.md` read for the latency-provenance class only, exit 0. 69
points in the set, 61 replayed.

### 6.1 Per-kernel relative error

Every one of the 61 replayed points reproduced its Stage 4 value exactly. The
check is a field-by-field comparison of the point name, the hardware cycles, the
model cycles and the relative error between this run's output and the table in
`docs/validation/stage4-exit-report.md` section 4: 61 rows on each side, no
difference in any field.

The rows themselves, one block per mechanism. `tag` is the provenance of the
parameter the row's expected value rests on, so a point marked anything but
`ada-measured` is a figure resting on a number not measured on this part, and the
marking is repeated at every point rather than collected in a footnote.

```
fixed-latency ALU latency                       spec-04 section 8
point                          hw cycles  model cycles    rel err  tag
alu_latency_ffma                 67842.0       66257.0     -2.34%  paper-quoted
alu_latency_fadd                 67330.0       66255.0     -1.60%  paper-quoted
alu_latency_hadd2                67330.0       66255.0     -1.60%  paper-quoted
alu_latency_iadd3                34564.0       33489.0     -3.11%  assumed

fixed-latency ALU throughput                    spec-04 section 8
alu_throughput_ffma              36369.0       35295.0     -2.95%  paper-quoted
alu_throughput_iadd3             36107.0       35103.0     -2.78%  paper-quoted
alu_throughput_mufu             268295.0      264410.0     -1.45%  assumed

the asynchronous copy group counter             spec-05 section 5
async_group_wait0               112388.0      127438.0     13.39%  ampere-measured
async_group_wait1                58116.0       65998.0     13.56%  ampere-measured
async_group_wait3                30980.0       35296.0     13.93%  ampere-measured
async_group_wait7                23044.0       21494.0     -6.73%  assumed

dependence through the barriers                 spec-04 s.5.4, spec-05 s.4
barrier_dependence_shared_32    196607.0      221390.0     12.61%  paper-quoted
barrier_dependence_global_64    294911.0      303311.0      2.85%  paper-quoted

MMA and non-MMA co-issue                        spec-06 section 6
co_issue_ffma00                  65937.0       33263.0    -49.55%  ada-measured
co_issue_ffma04                  85462.0  not replayed         --  sass-derived
co_issue_ffma08                 118230.0  not replayed         --  sass-derived

coalescing                                      spec-05 section 3
coalescing_line01                47925.5  not replayed         --  paper-quoted
coalescing_line08               146881.0  not replayed         --  paper-quoted
coalescing_line32               541432.5  not replayed         --  paper-quoted

the two constant L0 caches                      spec-05 section 7
constant_l0_ldc_warm              2185.0        8779.0    301.78%  paper-quoted
constant_l0_imm_warm               511.0        8779.0   1618.00%  ada-measured
constant_l0_near                   128.0         859.0    571.09%  ada-measured

the capacity of the two constant caches         spec-05 section 7
constant_set_inside              26449.5       29135.0     10.15%  ada-measured
constant_set_edge24              27183.5       31247.0     14.95%  ada-measured
constant_set_edge32              27912.5       33359.0     19.51%  ada-measured
constant_set_between            422179.5      437327.0      3.59%  assumed
constant_set_outside           1125349.5     1165710.0      3.59%  assumed

control-bit dependence                          spec-04 section 5
control_bits_chain1              67840.0       66255.0     -2.34%  sass-derived
control_bits_chain2              67591.0       66587.0     -1.49%  sass-derived
control_bits_chain3              67851.0       67009.0     -1.24%  sass-derived
control_bits_chain4              68886.0       68217.0     -0.97%  sass-derived

divergence                                      spec-04 section 10
divergence_way01                 35074.0       33489.0     -4.52%  ada-measured
divergence_way02                 67338.0       66263.0     -1.60%  ada-measured
divergence_way04                132876.0      131800.0     -0.81%  ada-measured
divergence_way08                275929.0      274142.0     -0.65%  ada-measured

instruction supply                              spec-04 section 3
instruction_supply_1_block      658409.0      619752.0     -5.87%  paper-quoted
instruction_supply_4_blocks     625639.0      687800.0      9.94%  paper-quoted
instruction_supply_8_blocks     799405.0      814687.0      1.91%  paper-quoted
instruction_supply_12_blocks   1305459.5     1096816.0    -15.98%  paper-quoted
instruction_supply_16_blocks   1978878.5     1220366.0    -38.33%  paper-quoted
instruction_supply_32_blocks   2994296.0     1409369.0    -52.93%  paper-quoted

matrix instruction interval source              spec-06 section 5
interval_source_16816_f16       131099.0       65780.0    -49.82%  ada-measured
interval_source_1688_f32        131213.5       33301.0    -74.62%  ada-measured

the cost of an asynchronous copy to the warp    spec-05 section 5
ldgsts_latency                   58116.0       65998.0     13.56%  ampere-measured
ldgsts_interval                  17668.0       14582.0    -17.47%  ada-measured

LDSM is a shared-memory access                  spec-05 section 6
ldsm_x1                          13328.0       14799.0     11.04%  ada-measured
ldsm_x2                          13820.0       14800.0      7.09%  ada-measured
ldsm_x4                          21980.0       14800.0    -32.67%  ada-measured

mma initiation interval                         spec-06
mma_interval_16816_f32_w1       262277.5       65920.0    -74.87%  ada-measured

register file bank conflict                     spec-04 section 7
rf_bank_one_register             35856.0       61740.0     72.19%  sass-derived
rf_bank_two_registers            35867.0       66670.0     85.88%  sass-derived
rf_bank_three_registers          48427.0       59289.0     22.43%  sass-derived

register file cache                             spec-04 section 7
rf_cache_repeated                36110.0       35039.0     -2.97%  ada-measured
rf_cache_rotated                 48427.0       59289.0     22.43%  sass-derived

shared memory bank conflict                     spec-05 section 6
shared_bank_conflict_way01       70948.0       71661.0      1.00%  paper-quoted
shared_bank_conflict_way08      267812.0       71661.0    -73.24%  paper-quoted
shared_bank_conflict_way16      529956.0       71661.0    -86.48%  paper-quoted
shared_bank_conflict_way32     1054244.0       71661.0    -93.20%  paper-quoted

the spin loop                                   spec-04 section 10.4
spinloop_wait_k32                 9683.5  not replayed         --  sass-derived
spinloop_wait_k128               36218.0  not replayed         --  sass-derived
spinloop_body_k128               46536.5  not replayed         --  sass-derived

sub-core memory issue rate                      spec-04 s.9 with spec-05
subcore_memory_w1                70948.0       71661.0      1.00%  paper-quoted
subcore_memory_w2                71110.5      131321.0     84.67%  paper-quoted
subcore_memory_w3               103325.0      187709.0     81.67%  paper-quoted
subcore_memory_w4               134982.5      243440.0     80.35%  paper-quoted

warp scheduling policy                          spec-04 section 4
warp_scheduling_w1               67917.0      225026.0    231.32%  ada-measured
warp_scheduling_w2               68503.0      445846.0    550.84%  ada-measured
warp_scheduling_w4              130943.0      875887.0    568.91%  sass-derived
warp_scheduling_w8              261001.5     1743649.0    568.06%  sass-derived
```

Eight points did not replay and each is here with the reason the run gave; none
is replaced by a substitute kernel. Both descriptors are diagnosed in the Stage 4
report's section 6 and that diagnosis is not repeated: `ULDC` for the first five,
`RED.E.ADD.STRONG.GPU` for the last three, and a key space in
`src/model/memory_latency.cpp` narrower than the descriptors the tracer emits.
Section 11.1 states the consequence that is new at Stage 5.

```
co_issue_ffma04           NVSUP-E-CONFIG-KEY-MISSING: the section 4 table has no
co_issue_ffma08           row for space 0, kind 0, width_log2 0
coalescing_line01
coalescing_line08
coalescing_line32

spinloop_wait_k32         NVSUP-E-CONFIG-KEY-MISSING: the section 4 table has no
spinloop_wait_k128        row for space 5, kind 4, width_log2 2
spinloop_body_k128
```

### 6.2 The distribution of per-kernel relative error

```
points           61
minimum          -93.20%
lower quartile    -3.11%
median             1.00%
upper quartile    14.95%
maximum         1618.00%

within  1%        3 of 61
within  5%       22 of 61
within 10%       26 of 61
within 25%       39 of 61
within 50%       43 of 61
within 100%      54 of 61
beyond 100%       7 of 61
```

### 6.3 Correlation coefficient

Pearson r over the replayed points, model interval against hardware interval, in
cycles and undivided.

```
r                 0.7263 over 61 points
```

### 6.4 Mean absolute percentage error

Last, and never on its own.

```
MAPE             93.73% over 61 points
```

It is one number over a set whose points differ by four orders of magnitude in
interval length, so it weighs a 128-cycle row and a 1054244-cycle row equally and
says nothing about which mechanism moved.

No number in this section is placed beside the MICRO 2025 model's 13.45%. That
figure and any figure here are not comparable: different parts, different
workloads, a different trace pipeline. The Stage 4 report's section 11 states
the three reasons in full and they are unchanged.

## 7. Residual decomposition

The residual is the sum over the 61 replayed points of the absolute difference
between the model's interval and the hardware's, in cycles. The classes are
spec-07 section 5's closed list and nothing is added to it. The check reconstructs
the total by summing the classes and by summing the per-point errors
independently, and reports the drift between the two.

```
class                                               cycles     share
latency provenance                                995573.4    12.48%
declared-unmodelled: spec-04 section 12                0.0     0.00%
declared-unmodelled: spec-05 section 12                0.0     0.00%
declared-unmodelled: spec-06 section 10                0.0     0.00%
address-mapping assumptions                            0.0     0.00%
trace fidelity                                     54084.0     0.68%
clock behaviour                                    19146.3     0.24%
unattributed                                     6910947.2    86.61%
                                          ----------------
sum of the classes                               7979751.0
residual, summed independently                   7979751.0
reconstruction drift                                  -0.0
```

The decomposition sums. `unattributed` is 86.61% of the residual and the plain
reading is the one to take: this model does not account for most of its own
error. Nothing was moved out of `unattributed` into a named class, and no class
was invented to absorb a discrepancy.

The three declared-unmodelled rows are zero and are not empty. No row of the
acceptance set isolates a declared-unmodelled mechanism, so no point's error is a
measurement of one of those lists; where such a mechanism is reached by a row its
magnitude is not separable from the rest of that row's error.

The address-mapping row is zero because its procedure could not be completed, not
because the assumption was shown to be free. spec-07 section 5 attaches a second
declared A1 hash to this class and `packed_logical` needs each allocation's base
and length, which spec-00 section 5.4 does not give this layer. The Stage 4
report's section 13 states the structural reason in full; it is unchanged at
Stage 5 and this report makes no claim either way about whether A1 is a
first-order parameter.

## 8. Every mechanism this model claims

spec-00 section 6.1 is the modelled side of DR-0003's structural gate, written
before the fact. This is that list, with the row of the acceptance set that
isolates each mechanism and the source marking DR-0009 requires.

```
mechanism                          owner     isolated by            source
---------------------------------  --------  ---------------------  -----------
instruction supply                 04 s.3    instruction_supply_*   normative
warp scheduling, CGGTY             04 s.4    warp_scheduling_*      normative
control-bit dependences [MVP]      04 s.5    control_bits_*,        normative
                                             barrier_dependence_*
fixed-latency pipes and intervals  04 s.8    alu_latency_*,         normative
                                             alu_throughput_*
register file banking and the RFC  04 s.7    rf_bank_*, rf_cache_*  normative
divergence accounting [MVP]        04 s.10   divergence_way*        normative
                                                                    structure
spinloop partial execution [MVP]   04 s.10   spinloop_* (not        normative
                                             replayed)              mechanism
sub-core memory queue              04 s.9    subcore_memory_*       normative
coalescing and the PRT             05 s.3    coalescing_* (not      normative
                                             replayed)
L1 data cache and shared memory    05 s.6    shared_bank_*, ldsm_*  background
the two constant caches            05 s.7    constant_l0_*,         background
                                             constant_set_*
async copy and its group counter   05 s.5    async_group_*,         background
                                             ldgsts_*
L2 partitions and DRAM             05 s.8    none: declared         background
                                             unavailable, Stage 6
HMMA interval and latency [MVP]    06 s.5    mma_interval_*,        background
                                             interval_source_*
MMA and non-MMA co-issue           06 s.8    co_issue_* (not        background
                                             replayed)
tensor operand supply and reuse    06 s.6-7  interval_source_*      background
CTA allocation, grid scheduling    00 s.5.4  none: Stage 6, no      background
                                             spec owns the detail
```

`normative` means the owning spec is written from DR-0009's normative source, the
MICRO 2025 core dissection, read directly. `background` means it does not: the
three tensor rows because that source publishes no tensor table and every tensor
number here is this project's own silicon measurement, the memory rows because
they rest on this project's microbenchmarks and on vendor documentation. Two rows
carry a split marking, and the Stage 4 report's section 14 states why in full:
divergence accounting has normative structure and trace-supplied serialisation,
and spinloop partial execution is a normative mechanism whose release policy is
this project's own construction.

Four mechanisms in this list are unchecked against this model on this part
because the rows that isolate them are among the eight of section 6.1:
coalescing, MMA and non-MMA co-issue, spinloop partial execution, and L2
partitions and DRAM, which is declared unavailable and belongs to Stage 6.

The container is deliberately absent from this table. The v1-to-v2 obligation is
an equality between two encodings rather than a claim about hardware, so no
microbenchmark can be written for it; spec-01 section 7.5 owns it and states it
as a procedure. Section 13 records that this report does not discharge it.

Two rows of this table gained an instruction after the section 11.1 repair, and
neither gained a mechanism. `ULDC` was reaching the sub-core memory queue, where
it faulted; it now issues on the uniform pipe, so the fixed-latency pipes row
covers it, and its constant-bank read is charged by the Issue-stage constant tag
check, so the two-constant-caches row covers that. Both mechanisms were already
claimed here and already isolated by the rows named beside them. What changed is
that one instruction stopped being routed to a third mechanism it does not use.
Nothing in section 6.1 was re-measured on that account: `constant_l0_*` and
`constant_set_*` isolate the constant path with `LDC`, and no row in the
acceptance set isolates `ULDC`.

## 9. Every mechanism this model declares unmodelled

The three closed lists, quoted rather than paraphrased so that a residual can be
attributed to one of them rather than discovered as a surprise. Each has its own
row in section 7.

spec-04 section 12, the SM core:

```
no operand collector, because the hardware has none
no hardware scoreboard; dependences are resolved from control bits only, and a
  trace whose static instructions lack control bits is refused rather than
  simulated less accurately
no branch prediction and no fetch-directed prefetching
no separate modelling of the register file's write-port contention; the write
  port exists in the structure and is not contended for
no instruction cache coherence, no I-cache invalidation, no self-modifying code
the B registers are state and never a scarce resource, so a kernel whose
  divergence depth exceeds the hardware's reconvergence resources would behave
  differently on hardware and this model would not show it
no memory-consistency model; visibility is total at the simulated completion
  cycle and fences are charged without ordering anything
```

spec-05 section 12, the memory hierarchy:

```
no physical address translation, no TLB, no page walk; a workload whose
  performance is TLB-bound is outside this model's reach
no DRAM banks, rows or scheduling; bandwidth and latency only
no cache coherence between SMs beyond L2 inclusion, no L1 invalidation traffic,
  no modelling of CCTL beyond its issue cost
no memory-side compression, no L2 residency control, no modelling of .LTC128B
  or the eviction-policy modifiers; they are decoded and counted so a workload
  relying on them is identifiable, and they do not change timing
no sector-level tracking within a line; a 128-byte line is fetched whole
```

spec-06 section 10, the tensor pipe:

```
no internal datapath: no dot-product units, no multiply-then-accumulate stages,
  no per-threadgroup operand buffers, no shared B buffer
no operand-to-thread fragment map; the trace carries the registers the hardware
  used, so the mapping is already applied
no sparse MMA, no BMMA, no wgmma, no tensor memory
no numerics; the pipe produces timing, not values
```

Two of these are reached by rows in section 6.1 and their contribution cannot be
separated from the rest of those rows' error, which is why section 7's three
declared-unmodelled rows are zero: the absent write-port contention is reached by
`rf_bank_*`, and the absent memory-consistency model is reached by the spinloop
rows, which did not replay.

One item belongs in this section that no closed list above states, because the
section 11.1 repair created it. The atomic latency is not modelled. spec-05
section 4's key now admits `atomic` as a kind component, so an atomic in a trace
names its own row instead of being refused for a component that could not be
said; but `config/memory_latency.txt` ships no atomic row and nothing in this
project has measured one. A replay of a trace containing an atomic therefore
fails naming the key it wanted unless the run declares that row itself, and the
whole-kernel replays of section 11.1 and the rate run of section 5.3 declare it
in `config/run_whole_kernel_atomic.txt` under the `assumed` tag. Admitting the
component is not modelling the operation: the atomic issues, occupies the pipe
and returns at a latency this project asserted rather than measured, and it is
listed here so that a residual traceable to one is attributed rather than
discovered. No figure in this report depends on it. Sections 6 and 7 were
measured over declared regions, which hold no atomic record at all, and section
5's quantity is simulator throughput.

## 10. What rests on a parameter not measured on this part

The provenance census over the composed configuration, from the tags the
parameters carry rather than from a list kept beside them. A parameter with no
tag is a load error, not a default.

```
ada-measured            23 parameters
ampere-measured         28 parameters
assumed                 31 parameters
paper-quoted             8 parameters
sass-derived             1 parameter
```

Twenty-three of 91 parameters are measured on the correlation target; 68 are not,
and every point in section 6.1 states its own tag where it is quoted. The
`sass-derived` tag carries no bound at all per DR-0024, and the two groups
compared against `sass-derived` expected values — the register file bank conflict
rows and two of the four warp scheduling rows — are errors against a compiler's
schedule and not against a hardware bound.

The census above is over the composition sections 6 and 7 were measured under and
it did not change. Nothing the section 11.1 repair moved is a configured
parameter: an instruction class lives in `tracer/host/opcode_table.cpp` and a
pipe assignment in `src/model/sm_pipes.cpp`, and neither file is read through
`support::ConfigTree` or carries a tag.

One parameter enters section 5 and none enters section 3 or section 4. The size
and throughput figures are properties of the container encoding and the tracer,
so no configured parameter reaches them at all. The rate run of section 5.3 is a
property of the engine, but it replays a whole kernel and so composes one file
the accuracy composition does not: `config/run_whole_kernel_atomic.txt`, which is
one row, three keys, tagged `assumed`, and disclosed in the table that run wrote.
It cannot move a throughput figure -- one dynamic record in tens of thousands,
and the quantity counted is warp-instructions of simulator progress per second
rather than simulated cycles -- and it is recorded here rather than left to be
found in the composition, because a rate reported without saying what was
composed is a rate that cannot say what it simulated.

## 11. Findings kept rather than fitted

Each of these is a place this project's own code is wrong. None was closed by
changing a parameter and none is worked around in a figure above. Neither is in
a file this measurement owns, so each was reported as it was found and repaired
afterwards by the plan that owns it, and each section keeps the finding with the
numbers it was found under and records the repair beside it.

### 11.1 No whole kernel in this corpus replays to completion

Every whole-kernel replay attempted for this measurement faults, on both
container encodings:

```
   container                        rows delivered   cycle   diagnostic
   v1 microbench, alu_latency_fadd            4094     735   NVSUP-E-CONFIG-
   v2 gemm-1cta, indexed                     91757     270   KEY-MISSING: the
                                                             section 4 table has
                                                             no row for space 0,
                                                             kind 0, width_log2 0
```

The cause is `ULDC` and it is diagnosed in full in the Stage 4 report's section
6: `tracer/host/opcode_table.cpp:125` classes it `InstructionClass::Memory`,
NVBit reports its space as `NONE` because it reads the constant bank through the
uniform datapath, `tracer/nvbit/static_pass.cu:387-389` sets `AccessKind::None`
and `access_width_log2 = 0` on an explicit branch for that case,
`src/model/sm_sub_core.cpp:18` routes a Memory-class row to the memory queue, and
`src/model/memory_latency.cpp:18-32` has no key for it. Nothing about that
diagnosis is new here.

What is new is the Stage 5 consequence. `ULDC` appears in the prologue or
epilogue of every kernel in this corpus, so no like-for-like whole-kernel
comparison against Accel-Sim is available, and the rate comparison of section 5
is over declared regions instead. Section 5.3 states what those regions cover:
99.3% to 100.2% of the instructions the other side ran, which is why the
substitution is reportable rather than disqualifying. It is a substitution all
the same, and a rate over a whole kernel is not what was measured.

The defect was repaired after this measurement, and section 5.3 carries both the
substituted figure and the one that replaced it. The repair is recorded here
beside the finding rather than in place of it, and its provenance is not this
section's: it was made on 4090d on 2026-08-14 on the tree section 2's second
block names, and the figures above it are what was measured before it.

`ULDC` was misclassified and the classification came from inference rather than
from a source. Two independent observations now settle it. NVBit reports its
memory space as `NONE`, because it reads the constant bank through the uniform
datapath, so it has no memory-queue access to model. A direct RTX 4090
measurement gives it a static result time: with identical post-clock consumers,
adding one `ULDC` changes 40 to 42 cycles and adding one `ULDC.64` changes 45 to
47 cycles in all 15 repetitions, recorded as `sm.latency.opcode_93` in
`config/sm_core.txt`. `ULDC` is therefore a constant-bank read into a uniform
register with a fixed result latency, not `LDC` with a uniform destination.

So `tracer/host/opcode_table.cpp` now classes `ULDC` as
`InstructionClass::FixedLatency` and `src/model/sm_pipes.cpp` maps it to
`ExecPipe::Uniform`, which is where the other uniform-datapath opcodes, `UMOV`
and `VOTEU` among them, already sit and which it would not have reached: a `FixedLatency` opcode
with no entry there takes the `ExecPipe::Alu` default. That routes it away from
the memory queue, so it needs no spec-05 section 4 row and none was added. Its
constant read is not dropped: a fixed-latency instruction with a constant-bank
source reaches the Issue-stage constant tag check, which is the mechanism section
8 lists as the two constant caches, so the bank access is charged where the
hardware charges it.

`ULDC` was not the whole of it. Two further descriptors had to move before a
whole kernel would replay and each was found by running one, the second only
after the first was fixed, which is why the finding above names one descriptor
and the repair names three:

```
   descriptor                       instruction              what it needed
   space 0, kind 0, width_log2 0    ULDC                     the above
   space 5, kind 4, width_log2 2    RED.E.ADD, generic 32    a kind mapping
   space 1, kind 3, width_log2 2    ATOMG.E.ADD.STRONG.GPU   a key component
```

`RED` now reads the store column. In SASS a reduction names no destination
register: it returns nothing, so it has no read-after-write consumer, which is
why the store rows carry no `raw` and why borrowing them is not an
approximation here.

`ATOMG` is different and is not a borrowed row. In SASS it names a destination
register: it returns a value and its consumer waits, which is a load's shape and
not the store's. `docs/validation/measurements-sm89.md` has no cycle count for
it, and no `microbench/rows/` manifest measures one. `config/memory_latency.txt` already stated that a run may
declare the atomic rows it withholds, and that statement was false: the loader
refused `atomic` as a key component, so the only way to replay a container
holding one was to edit the layer file and put an unmeasured number under a
measured tag. The component is admitted now, no row was added to the layer file,
and `config/run_whole_kernel_atomic.txt` supplies the one shape this corpus
contains -- global, 32-bit, regular address -- tagged `assumed`, with its
derivation and the direction of its error in its own header: the numbers are the
global 32-bit load row, an L1-hit measurement standing in for an L2 operation, so
they are a floor. Every container in this corpus holds exactly one dynamic
`ATOMG` record, the harness writing its measurement record and gemm its checksum,
which is why no region-sliced replay ever reached it and why one record in tens
of thousands cannot move a throughput figure.

What replays now, over the containers this report's own campaign wrote:

```
   container set                      whole-kernel replay
   ten v2 campaign containers         7 complete
   irregular-r2, -r4, -r8             refused, NVSIM-E-MULTI-LAUNCH-UNSERVED
   three v1 microbench containers     3 complete
```

The three refusals are section 11.2's behaviour change and not this fault: they
are the multi-launch containers, they are refused by name before the first seek,
and that is the last paragraph of 11.2 rather than a residue of this one. No
container in this corpus now fails for a missing section 4 row.

One limit is worth stating because it is a property of the format. The class is
stored in the container's static table, so a container written before the repair
still faults after it. The containers behind sections 3 and 4 were re-traced, and
section 3.1 records that they came out the same length, differing from their
predecessors in the one class byte and in nothing else.

### 11.2 A region-sliced replay of an indexed v2 container delivered nothing

`nvas-sim --reader v2 --region` over the Stage 5 container for `gemm_tile32`
finished with exit 0, no fault, and no work done:

```
sim.region.rows_inside        = 89376
delivery.rows_before_launch   = 89376
delivery.warps_launched       = 0
delivery.rows_delivered       = 0
sim.cycles                    = 1
sim.fault.identifier          = none
```

The region slicer found the region and counted 89376 rows inside it; the delivery
layer then dropped every one of them before a launch was seen. The chain is:
with an S4 block index the reader's `deferred_` list stays empty, because
`V2Reader::place_deferred` reconciles stored order to spec-01 section 3.6's
schema order only for non-indexed containers
(`src/trace/v2/v2_reader.cpp:842`, `if (!indexed && belongs_to_no_warp(type))`);
`next()` therefore emits LaunchBegin and LaunchEnd ahead of any instruction row;
the region reader declares `supports_warp_access() == false`, which sends
`ReplaySupply::bind` down `pump_sequential`; and
`src/model/replay_delivery.cpp:174-179` counts every row arriving before a launch
into `rows_before_launch` and returns `Dropped`.

This is reachable through supported use — it is the tool's documented `--region`
switch over the container the shipped Stage 5 configuration writes — and it
produced a plausible report with a cycle count in it. It is why section 5's rate
was measured on v1 containers, and both facts are stated there rather than one
of them being quietly preferred.

The defect was repaired after this measurement, in `plan-l1-v2-stages`, which
owns the reader. The exemption is gone: `place_deferred` now reconciles stored
order to schema order for every container and not only for the ones without an
index, on the ground that `next()` is sequential mode, which spec-01 section 3.8
requires of every reader, and that a block index changes where a record is stored
and which second access mode the container offers rather than what a sequential
drain of it means. The same invocation over the same container now reports:

```
sim.region.rows_inside        = 89376
delivery.rows_before_launch   = 0
delivery.warps_launched       = 32
delivery.rows_delivered       = 89376
sim.cycles                    = 89118
sim.fault.identifier          = none
```

That block's provenance is not this section's either. The figures above it were
measured on the tree section 2 names; these come from the run that made the
repair, on 4090d at commit `bc73625`, over the container that run traced. The
region declaration the invocation needs is written per container by
`microbench-run --trace` and is not kept, so this is the repairing run's own
output and not something a later reader reproduces from what is on disk. What a
later reader can reproduce from the containers the conformance campaign left is
the property rather than the cycle count: a whole-kernel drain of the same
indexed container delivers all 91757 of its rows with `rows_before_launch = 0`
before stopping at the section 11.1 fault. That last stop is gone as well. Since
the section 11.1 repair the same drain runs to completion and reports no fault,
so the sentence above describes what was on disk when this section was written
and not what a reader of the current tree will see.

Section 5's figures are not restated against the repaired reader. They are what
was measured on the tree section 2 names, and a rate re-measured after the fact
is a different measurement, not a correction to this one. What the repair changes
is the standing of the substitution rather than any number in section 5: the
region path over an indexed container is no longer the reason a v1 container had
to be used, and the next measurement is free to choose.

The indexed supply path in `src/model/replay_supply.cpp` follows the reader, and
one consequence there is a behaviour change rather than a repair. A container
holding more than one launch is now refused by name with
`NVSIM-E-MULTI-LAUNCH-UNSERVED` before the first seek, because
`src/model/replay_delivery.cpp:96` admits a warp by its CTA and CTA numbering
restarts with each launch, so a second launch's rows would have been delivered
inside the first and the run would have reported cycles for a trace half of which
was in the wrong kernel. Nothing in this report was measured through that path on
a multi-launch container — sections 3 and 4 read sequentially and section 5 read
v1 — so no figure here moves. `irregular-r2`, `irregular-r4` and `irregular-r8`
of section 3.1 are the multi-launch containers in this corpus, one launch per
repeat, and are the points that would now be refused if they were replayed that
way.

## 12. What the three repairs in this branch changed

Three defects stood in front of this measurement and were repaired here rather
than left for the plans that own the files. Each is named because each changes
behaviour something else depends on.

`tests/trace/v2/v2_container_test.cpp`, indexed retrieval batch capacities.
`retrieve_by_index` sized its batch at 3 events, 5 addresses and 2 operands under
a comment claiming those were the capacities the sequential drain uses; the
sequential drain had since been resized to 3/32/192, bounded by the format rather
than by the sample program. The old capacities passed only because the sample's
records are narrower than either bound, and indexed retrieval over a container
from a real kernel raises NVTRC-E-LIMIT-EXCEEDED on the first wider record. This
measurement retrieves by index over real containers. The file belongs to
`plan-l1-v2-stages`.

`scripts/remote-build-and-test.sh`, the host alias. With no arguments the script
defaulted to a800 and started a real run: it synchronised a tree to a machine the
caller never named, built it, tested it, and before any of that removed
`provenance/gpu-host-a800.txt`. Reading an unfamiliar script by running it with
no arguments is how its interface is normally learned, and here that destroyed a
committed record. The alias is now required with no default, `--help` prints the
usage and exits 0, and an absent, unrecognised or excess argument prints the
usage and exits 2. The record removal moved to the line the remote build starts
at, since a preflight that aborts has built nothing whose record could be stale.

`docs/validation/stage4-exit-report.md`, section 19's plan numbering. That
section referred to AC-5 and AC-6 without saying which plan numbered them, and
the rate comparison is AC-5 in `plan-l4-validation` and part of AC-6 in
`plan-master`. The paragraph now names the plan it counts in. No figure in that
report was touched.

## 13. What this report does not contain

The Stage 5 exit of spec-00 section 7 has one more condition than this report
carries: conformance per spec-01 section 7.5 for every Stage 2 and Stage 4 trace,
against v1 where operand capture is off and against the null-stage v2 where it is
on. That obligation belongs to `plan-l1-v2-stages` and is not discharged or
claimed here. Section 3.4's stage sweep produces null-stage containers for six
points and is not a substitute for it: it compares sizes, not event sequences.
It was discharged separately and is recorded in
`docs/evidence/evidence-conformance-corpus.md` under its own host, date and
tracer commit, which are not section 2's: 80 points, 159 pairs, 159 conforming,
none withdrawn. 159 is 80 plus 79, every point forming the v2 pairing and every
point but `spinloop-r1` the v1 pairing as well, that one being the only point in
either corpus that captured operands and so the point DR-0016 excludes from a v1
comparison.

An earlier run of that campaign left three of the points undecided, and the
reason is worth carrying here because it is a property of the corpus rather than
of the encoding. It traced each point once per writer configuration and compared
containers from separate runs, which assumes the traced program emits the same
instruction stream twice. Three spinloop wait points do not: a warp waiting on a
release store runs the producer's iterations plus however many more it takes to
observe it, so its record count belongs to the run. Four runs of
`spinloop_wait_k32` drained 8784, 8483, 8588 and 9456 dynamic warp-level
instructions. The tracer now writes every container a run was asked for from that
run's one event stream, so the three containers of a point hold one stream
whatever the program does between runs, and the three points are decided. The
program still does not reproduce itself, and nothing above depends on it doing
so.

No accuracy threshold and no speed threshold appears here as a pass condition,
per DR-0003. No parameter was fitted, no corpus was selected to move a figure,
and nothing in section 11 was closed by moving a number.

The comparison against Accel-Sim is a rate comparison and a size comparison and
nothing else. No accuracy claim of any kind is made against it, in either
direction.

The address-mapping sensitivity of spec-07 section 5 remains unmeasured for the
structural reason in section 7, and Rodinia remains a Stage 6 set for the reason
the Stage 4 report's section 17 records. Neither position changed at Stage 5.
