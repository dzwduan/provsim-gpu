# RTX 4090 CTA completion feedback experiment

Status: collected and qualified on the RTX 4090 under CUDA 12.6; arbitration
among several ready credits and post-retirement same-cycle CWD ordering remain
open.

## Question and scope

The earlier CTA mapping matrix observes complete CTA-to-SM arrays, but it does
not control the completion that makes a later CTA admissible. This experiment
asks two narrower questions without using workload cycles or simulator error:

1. When exactly one resident CTA is allowed to exit, does the next CTA enter
   that CTA's SM?
2. When the exits inside a batch are deliberately reordered against the command
   that released them, does the later CTA SM sequence follow command position or
   the reordered exits?

The second question is a control, not a stronger ordering result. Its rank delay
is 150,000 to 200,000 SM cycles, which is far longer than CTA teardown and
dispatch, so a batch still keeps at most one slot free at a time. It therefore
shows that placement moves with the last instrumented exit event rather than with
command position. It does not present CWD with several ready credits at once and
says nothing about arbitration among them.

The completion ticket is written by the CTA leader immediately before the final
stamp publication and CTA exit barrier. No CUDA instruction can record a
timestamp after the CTA has retired and returned its slot to CWD. The experiment
therefore does not claim an exact post-retirement tie-break.

## Protocol

The probe runs one ordinary kernel launch. Dynamic shared memory realizes the
requested empty-SM resident capacity. Entry tickets identify the first resident
wave without assuming a CTA-id permutation.

```text
all first-wave CTAs enter and hold
  -> ticket 0 waits for S*C ready CTAs, then fences to acquire their entries
  -> ticket 0 publishes one or more release commands
  -> selected CTAs stamp SMID, globaltimer, and completion ticket
  -> selected CTAs cross their exit barrier
  -> later CTAs stamp entry ticket, SMID, and globaltimer
  -> ticket 0 waits for the same number of later entries
  -> repeat, then release the remaining CTAs
```

Ticket 0 reads the ticket-to-CTA table through a volatile pointer after that
fence, and stops the release schedule with a reported fault code rather than
indexing with a value outside the grid. The fault path still publishes `finish`,
so every held CTA can reach its exit barrier.

Sequential points release one CTA and wait for one later entry. Batched points
release two or four CTAs together. Earlier command ranks receive longer
`clock64()` delays, which reverses their completion-ticket order. Every run
checks that the first `S*C` tickets place exactly `C` CTAs on each of the 128
SMs. Entry and exit SMIDs must agree for every CTA.

## Declared matrix

Every point releases 32 first-wave CTAs and runs five times.

| Point | Split | Capacity | Batch | Rank delay | Qualified observation |
|---|---|---:|---:|---:|---:|
| c1-sequential-spread | training | 1 | 1 | 0 | 160/160 later CTAs |
| c1-paired-alternating | training | 1 | 2 | 200,000 cycles | 80/80 batches |
| c2-paired-spread | training | 2 | 2 | 200,000 cycles | 80/80 batches |
| c2-sequential-descending | heldout | 2 | 1 | 0 | 160/160 later CTAs |
| c4-sequential-alternating | heldout | 4 | 1 | 0 | 160/160 later CTAs |
| c4-quad-spread | heldout | 4 | 4 | 150,000 cycles | 40/40 batches |

The occupancy API selected 50,304, 33,152, and 19,584 dynamic shared-memory
bytes for capacities 1, 2, and 4. These produce first resident waves of 128,
256, and 512 CTAs respectively.

The split labels record which points were declared before collection. Both
splits observe the same relation under the same single-free-slot condition, so
the held-out points broaden the hardware conditions rather than test a fitted
rule. No parameter is selected from either split.

## SASS gate

The retained CUDA 12.6 / PTX ISA 8.5 listing passes the campaign's structural
and ordering gate:

```text
CTAID.X reads             1
TID.X reads               1
entry/exit SMID reads     2
globaltimer reads         3
clock64 reads             2
ADD atomics               3
EXCH atomics              2
CTA barriers              2
GPU publication fences    5
local-memory spills       0
```

Each count equals the number of static sites in the source: three globaltimer
reads for entry, command and exit; two exchanges for release and finish; and
five fences for entry publication, the ticket-table acquire, the command
publication, the finish publication, and the exit publication. The release loop
is not unrolled in this listing, so the gate reads one instance of each
loop-carried instruction.

The gate requires entry ticket before entry SMID and timer, ready publication
before the first barrier, and all release exchanges before the exit SMID,
timer, completion ticket, final publication fence, and exit barrier.

`tests/fixtures/validate/cta_completion_feedback_cuda12_6.sass` is a trimmed
excerpt that keeps only the instructions this gate reads, so the gate can be
tested on a host without a GPU. It is not the retained listing above; that
listing is stored with the campaign artifact.

## Result

All 30 processes returned zero and every stderr file is empty; the campaign
checks both and records the byte count of each stderr file in its manifest. The
analysis records `stderr_clean: true`. Every structural measurement gate passes,
no run reports a probe fault, and all six declared matrix points are classified
as measured.

Sequential points match the unique released SM for 480 of 480 later CTAs, 160 of
160 on training and 320 of 320 on held-out capacities. This directly establishes
that later-wave placement consumes completion-created SM capacity rather than a
fixed suffix.

All 200 batched observations complete in an order that differs from their
command order, and all 200 follower SM sequences follow the instrumented exits:
160 batches on training and 40 on held-out. Of the 480 follower positions in
those batches, 2 are also consistent with the original command rank. Those two
are coincidences rather than an alternative explanation: at capacity 2 and 4 two
targets of one batch can be resident on the same SM, and the command-rank
pairing then names the same SM as the completion pairing without predicting
anything the completion pairing does not. The analyzer reports this count and
does not gate on it, because a coincidence must not be able to fail a campaign.
Because the rank delay keeps at most one slot free at a time, these points are a
command-order control: they remove command position as the placement source
without observing arbitration among several ready credits.

Target exit and follower entry globaltimer samples are classified separately
from placement matching, because they are the weaker observation: the target
stamp is read before the completion ticket, the publication fence, the exit
barrier, and retirement. Of the 480 sequential positions, 330 are strictly
earlier, 150 are equal at the globaltimer sampling resolution, and 0 are
reversed; of the 480 batched positions, 321 are strictly earlier, 159 are equal,
and 0 are reversed. The equal samples carry no ordering information and are
reported as inconclusive rather than as strict evidence. No sample contradicts
the relation, which is the only timing property the qualification uses.

The result supports the simulator's release-feedback direction for the
single-free-slot case. It does not establish the exact balanced first-wave
quota, the simulator's head-of-line blocking choice, FIFO arbitration among
several ready credits, or a post-retirement same-cycle order. Those remain
declared policy rather than measured Ada behavior.

## Retained artifacts

The result was collected on `ada-01` (`ada-01.example`), device 0, under
CUDA 12.6. The campaign validates the device as an RTX 4090 at compute
capability 8.9 before it runs, and its manifest records the device name, driver
version, and full `nvcc --version` output. Source, binary, SASS, compiler
version, campaign manifest, five raw CSV and stderr files per point, and
JSON/Markdown analyses are under:

```text
$HOME/nvarchsim-evidence-20260826/
  cta-completion-feedback-cu126-v5/
```

The earlier `cta-completion-feedback-cu126-v4/` artifact is retained unchanged.
It was collected before the ticket-table acquire fence, the fault path, and the
timer-resolution classification, and its schema-1 analysis is superseded by the
v5 result above.

The complete remote `cuda-build` lane also built the NVBit trace and count
targets and passed all 55 non-hardware tests, including this campaign's host
test. The suite's one additional `hardware-sm89` test is excluded by that lane.
Its published build record is `provenance/gpu-host-ada-01-cuda-build.txt`.

The analyzer is evidence-only and made no simulator or configuration change.
