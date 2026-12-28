# Evidence: spec-01 section 7.5 conformance over the traced corpus

Status: run on silicon, over containers a tracer produced from real kernels.
Scope: 80 points -- the 11 corpus programs of spec-02 section 12 that the size
       campaign measures, and the 69 microbench points of spec-07 section 4
       derived from every manifest in `microbench/rows`.
Instrument: `tests/trace/conformance_corpus.cpp`, driven by
       `microbench/conformance-campaign.sh`. Raw output: the campaign's own
       table, `<output-dir>/conformance-campaign.txt`.
Device: `4090d` NVIDIA GeForce RTX 4090 D, cc 8.9.
Feeds: plan-l1-v2-stages AC-5, spec-01 section 7.5, spec-07 section 3.

---

## 1. What was decided

plan-l1-v2-stages AC-5 requires the section 7.5 procedure over every container
produced in Stage 2 and every container used in Stage 4, in two pairings: v1
against v2 with operand capture off, and null-stage v2 against the shipped
stage selection with capture on. Capture is not a setting -- a run captures
operands when the static clause of spec-02 section 7 declared a region in the
program it traced and that region's release set was found -- so the campaign
reads the pairing off the run rather than choosing it, by counting the
SpinloopOperand events the v2 container holds.

The v1 pair is not formed for a point whose container holds such an event.
DR-0016 makes that record invalid in a v1 container and the encoder drops it
there, so the v1 side would be missing exactly those events by construction.
AC-5 rules out comparing that pair and excusing the difference, so it is not
compared, and the table says so for each point it was not formed for. One point
in the corpus is in that position, `spinloop-r1`, and it is the only pairing this
campaign leaves unformed.

Each point is traced once, and that one run writes all three containers: the v1,
the null-stage v2 and the shipped-selection v2. The tracer's encode stage builds
the run's event stream once and writes every output from it, so the three
containers of a point hold one instruction stream by construction and what
differs between them is the encoding alone. Section 3 records what this replaced
and why the replacement was necessary.

The procedure itself is the same code the registered `trace-v2-container`
subject runs over containers it builds from the sample program. What this
campaign adds is the corpus: containers a GPU produced from real kernels, which
no build tree holds and no host without a GPU can make.

## 2. The result

```
host            ada-d.example (4090d)
date            2026-08-14T04:07:44Z
tracer commit   e0e1bb3, stated by the caller: the GPU host holds a
                synchronised tree and not a repository
reader bounds   config/trace_reader.txt
null selection  config/trace_v2_writer.txt      the Stage 4 selection
full selection  config/trace_v2_stage5.txt      the shipped selection

points                                          80
points that could not be traced                  0
pairs formed                                   159
pairs conforming                               159
```

159 is 80 plus 79: every point forms the v2 pairing, and every point but
`spinloop-r1` forms the v1 pairing as well.

The Stage 2 corpus, eleven points. Ten of them are the points and the arguments
`microbench/trace-size-campaign.sh` measures, so the containers decided here are
the containers that figure was taken on. The eleventh is `spinloop-r1`, which the
size campaign does not measure and this one does: it is the only point in either
corpus that captures operands, so it is the only point AC-5's capture-on pairing
can be discharged on, and a size figure is not what it is here for.

```
label            operand_events  v2null_vs_v2full  v1_vs_v2full
irregular-r1                  0          conforms      conforms
irregular-r2                  0          conforms      conforms
irregular-r4                  0          conforms      conforms
irregular-r8                  0          conforms      conforms
gemm-1cta                     0          conforms      conforms
gemm-16cta                    0          conforms      conforms
gemm-32cta                    0          conforms      conforms
gemm-grid                     0          conforms      conforms
vector_add-r1                 0          conforms      conforms
divergent-r1                  0          conforms      conforms
spinloop-r1                   6          conforms      not-formed-capture-on
```

`spinloop-r1` is the one point in either corpus that captured operands, and it
is the point AC-5's capture-on pairing exists for: its two v2 sides carry the
six SpinloopOperand events and conform, and its v1 side is not compared.

The Stage 4 points are the 69 launch points of the manifests in
`microbench/rows`, derived from those files rather than listed, so a row added
to the acceptance set is covered without the campaign being edited. All 69
conform on both pairings, including the three of section 3.

## 3. The three points an earlier procedure could not decide

An earlier form of this campaign traced each point three times, once per writer
configuration, and compared containers from separate runs. Both pairings then
carried an assumption the procedure does not make: that the traced program emits
the same instruction stream twice. `microbench/rows/spinloop.manifest` says three
points do not, and they do not. A waiting warp runs the producer's K iterations
plus however many more it takes to observe the release store, so its record count
is a property of the run:

```
spinloop_wait_k32, one point, four runs

    8784 dynamic warp-level instructions   13370 lane addresses
    9456                                   16442
    8483                                   11994
    8588                                   12474
```

The first two are the direct measurement taken when this was found; the last two
are the two campaign runs of 2026-08-14, which still differ. So the finding
stands and is not repaired by anything below: the loop is a timing instrument and
its iteration count is what it measures.

Two containers holding two different streams decide nothing about an encoding.
The earlier campaign could only detect that case, not avoid it: a point whose
pair differed was traced once more under the full selection and compared against
its own first full-selection container, and if that pair differed too its pairs
were withdrawn from the count and the point was recorded not-reproducible rather
than counted as a conformance failure. That is the honest reading of the evidence
it had, and it left `spinloop.spinloop_wait_k32`, `spinloop.spinloop_wait_k128`
and `spinloop.spinloop_body_k128` undecided, so AC-5's "every Stage 2 and Stage 4
trace" was met for 77 points of 80.

The campaign now traces each point once and that run writes all three containers.
The encode stage builds the run's event stream once and writes every output from
it, so the three containers hold one stream whatever the program does between
runs, and the withdrawal, the extra run and the not-reproducible verdict are all
gone. The three points are decided, and they conform on both pairings. The run of
`spinloop_wait_k32` recorded above at 8588 instructions wrote 428795 v1 bytes,
428987 null-stage v2 bytes and 21926 full-selection v2 bytes over that one figure
of 8588; under the earlier procedure those three numbers would each have had a
different denominator.

## 4. Reproduction

```
   scripts/remote-build-and-test.sh 4090d nvarchsim-dual

   NVARCHSIM_REMOTE_HOST=4090d NVARCHSIM_REMOTE_WORKDIR=/root/nvarchsim-dual \
       scripts/remote.sh exec 'cd /root/nvarchsim-dual && \
           export PATH=$PATH:/usr/local/cuda/bin && \
           NVARCHSIM_TRACER_COMMIT=<commit> \
           ./microbench/conformance-campaign.sh build build/conformance-dual \
               config/trace_reader.txt'
```

The campaign exits non-zero if it formed no pair, if any pair differed, or if
any point could not be traced; the run recorded above exited 0.
`NVARCHSIM_TRACER_COMMIT` is read only because the GPU host holds a synchronised
tree and not a repository, and the table records which of the two sources the
commit came from. The output directory is under `build/` because the workspace is
synchronised with `rsync --delete` and `build/` is what that synchronisation
excludes; a campaign written anywhere else in the workspace is deleted by the
next sync.
