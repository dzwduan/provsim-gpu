# ProvSim documentation

[English quick start](../README.md) · [中文快速入门](../README.zh-CN.md) · [Contributing](../CONTRIBUTING.md)

## Running ProvSim

| Task | Start here |
| --- | --- |
| Replay a synthetic trace on a CPU | [Quick start](../README.md#quick-start) |
| Build the CUDA tracer, collect a workload or replay a campaign | [Running experiments](running.md) |
| Reproduce a specific BERT encoder trace | [BERT reproduction bundle](../reproduce/bert-trace/README.md) |
| Select a target and configuration files | [Lane manifests](../config/lanes/) and [target identity](architecture/multi-target-boundary.md) |
| Compare portable, native and PGO builds | [Host performance builds](validation/host-performance-builds.md) |

## How the simulator works

```text
CUDA workload  ->  NVBit tracer  ->  .nvtrc
                                        |
                                  trace reader
                                        |
target and timing configuration  ->  GPU replay driver
                                        |
                                 SMs and memory
                                        |
                               simulation report
```

The [full-GPU design](architecture/rtx4090-full-gpu.md) describes how the task
engine dispatches thread blocks and how SMs share L2 and DRAM. The
[event scheduling contract](architecture/event-driven-transition-contract.md)
specifies when components may advance time. [Design notes](architecture/nvas-ref.md)
record the implementation priorities after the initial full-GPU baseline.

| Component | Implementation | What to look for |
| --- | --- | --- |
| Trace | [src/trace](../src/trace/) | Container checks, architecture decoding, indexed v2 reader and writer |
| Event engine | [src/engine](../src/engine/) | Queues and simulation time |
| GPU model | [src/model](../src/model/) | Launch scheduling, warp issue, memory hierarchy and tensor pipelines |
| Parameter sources | [include/support/parameter_provenance.h](../include/support/parameter_provenance.h) | Allowed tags and their meaning |
| Validation | [src/validate](../src/validate/) | Hardware comparisons and trace size reports |

## Reading the evidence

[Target selection](architecture/correlation-target.md) explains the scope of
the 128-SM RTX 4090 results. Start with the [structural baseline](validation/rtx4090-structural-baseline.md),
then consult [configuration evidence](evidence/evidence-rtx4090-config.md),
[GPU measurements](evidence/evidence-rtx4090-full-gpu.md) and
[assumption coverage](validation/assumption-coverage-rtx4090.md).

The [application comparison](validation/workload-summary-rtx4090.md),
[PMU comparison](validation/pmu-counter-alignment-rtx4090-ada-01-20260901.md)
and [inference study](validation/inference-workload-expansion-rtx4090-20260901.md)
describe specific revisions and experiments. The [A800 results](validation/sm80-workload-speed-a800-20260828.md)
and [RTX 5090 results](validation/sm120-bringup-rtx5090.md) document narrower
experiments. Read each result with its recorded build, device and workload.

Historical reports and [build records](../provenance/) use pseudonyms for
machines, `$HOME` for personal directories and `GPU_UUID` for a private device
identifier. Names such as `ada-01` and `ada-02.example` distinguish experiments.
They are placeholders. Dated paths refer to the original experiment layout.
Raw captures, external research notes (including `nv_patent`), internal planning
documents and paper PDFs are outside this distribution.
