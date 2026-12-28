# ProvSim

English · [简体中文](README.zh-CN.md)

ProvSim (Provenance-aware GPU Simulator) is a single-threaded, trace-driven
GPU performance simulator. It replays
NVIDIA SASS instructions on a CPU to estimate kernel cycles and examine warp
scheduling, instruction dependencies, cache traffic and memory stalls. Each
hardware parameter carries a source tag so you can distinguish measurements
from assumptions in a run.

**You can build, test and replay the example without CUDA or a GPU.** Collecting
new traces requires an NVIDIA GPU, CUDA and NVBit.

## Performance and accuracy

In the August 23, 2026 benchmark, ProvSim achieved a **geometric mean speedup
of about 17×** over Accel-Sim across five Rodinia applications and selected
kernels from GPT-2 and BERT. Speedup ranged from 6.63× for the first two
GPT-2 kernels to 59.81× for Rodinia LUD.

Both simulators ran one at a time on the same host, each using its own traces.
Times measure replay wall time and exclude trace collection and post-processing.
Speedup is Accel-Sim time divided by ProvSim time.

| Workload | ProvSim (s) | Accel-Sim (s) | Speedup | ProvSim MAPE | Accel-Sim MAPE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rodinia BFS | 0.46 | 9.70 | 21.09× | 5.66% | 33.03% |
| Rodinia Hotspot | 2.80 | 20.14 | 7.19× | 6.33% | 10.62% |
| Rodinia LUD | 0.16 | 9.57 | 59.81× | 4.20% | 19.94% |
| Rodinia NW | 0.17 | 8.05 | 47.35× | 4.57% | 2.21% |
| Rodinia Pathfinder | 0.10 | 2.31 | 23.10× | 6.36% | 36.26% |
| GPT-2 124M BF16 (first 2 kernels) | 0.27 | 1.79 | 6.63× | 12.24% | 14.58% |
| BERT attention (3 kernels) | 46.50 | 322.26 | 6.93× | 37.43% | 124.55% |

MAPE is the mean absolute percentage error in simulated cycles per kernel
launch against RTX 4090 measurements. **Accel-Sim used its RTX 3070 timing
configuration** with local support for `sm_89` traces. This limits the accuracy
comparison because the two simulators modeled different GPUs.

These results cover historical builds of ProvSim (then `nvarchsim`, based on
`ec373fe`) and Accel-Sim (based on `e6dae74`). See the
[benchmark report](docs/validation/accelsim-comparison-rtx4090-20260823.md)
and [per-workload data](docs/validation/accelsim-comparison-rtx4090-20260823.csv)
for the test setup and workload coverage.

## Quick start

Run the commands from the repository root. The core requires a C++17 compiler,
CMake 3.22+, Python 3.9+, Bash, and the LZ4 and zstd development libraries.

On Ubuntu 22.04 or newer, install the dependencies with apt.

```sh
sudo apt-get update
sudo apt-get install -y build-essential cmake python3 liblz4-dev libzstd-dev
```

On macOS, install the Xcode Command Line Tools and use Homebrew for the remaining dependencies.

```sh
brew install cmake python lz4 zstd
```

Build a Release configuration and run the portable tests.

```sh
scripts/build-and-test.sh core build
```

The script disables CUDA, writes the build record to `build/provenance.txt` and
runs CTest. The `model-gpu-replay-driver` test generates a synthetic `sm_89` trace
with two kernel launches. Run that test again with
`ctest --test-dir build -R '^model-gpu-replay-driver$' --output-on-failure`
to regenerate the file.

## Inspect and replay the example

The inspector prints the trace architecture and allocation metadata. The
simulator reads the configuration files in order and models all 128 SMs of the
RTX 4090.

```sh
trace=build/tests/model/scratch/replay/full-gpu-pages.nvtrc
build/tools/nvtrc-inspect/nvtrc-inspect \
  --reader v2 --config config/trace_reader.txt "$trace"

build/tools/nvas-sim/nvas-sim \
  --reader v2 --full-gpu \
  --config config/trace_reader.txt \
  --config config/target_rtx4090.txt \
  --config config/memory_structure.txt \
  --config config/memory_latency.txt \
  --config config/sm_core.txt \
  --config config/sm_replay.txt \
  --config config/tensor_pipe.txt \
  --config config/run_sm89_full_gpu.txt \
  --report build/simulation.txt \
  --provenance-list build/parameters.tsv "$trace"

grep -E '^(sim\.finished|sim\.fault\.identifier|gpu\.ctas|gpu\.launches) =' build/simulation.txt
```

The last command should show that both launches and their 131 thread blocks
(CTAs) were replayed without a fault.

```text
sim.finished = 1
sim.fault.identifier = none
gpu.ctas = 131
gpu.launches = 2
```

Look at `gpu.launch_0.cycles` in `build/simulation.txt` for the first kernel's
simulated cycles. `build/parameters.tsv` lists the key, value, source tag and
file location of each hardware parameter. The synthetic example checks the
replay path. For measurements on real hardware, see the
[RTX 4090 workload report](docs/validation/workload-summary-rtx4090.md).

## Supported targets

| GPU | Trace architecture | Scope |
| --- | --- | --- |
| GeForce RTX 4090 | `sm_89` | Primary hardware comparison target, 128 SMs |
| A800 | `sm_80` | Functional replay and simulator throughput experiments |
| GeForce RTX 5090 | `sm_120` | Trace, decode and replay compatibility checks |

A trace must contain a single architecture matching the selected configuration.
Timing accuracy on A800 and RTX 5090 remains unvalidated. `--full-gpu` schedules
every launch and CTA. Adding `--modeled-sm-count 1` limits execution to one
modeled SM for throughput experiments. Those cycles are excluded from accuracy
reports.

## Workloads and development

List the application and inference cases locally. External programs, input
datasets and model weights are separate downloads.

```sh
python3 scripts/workload-campaign.py list
python3 scripts/inference-campaign.py list
```

- [Build and collect traces](docs/running.md) covers CUDA, NVBit, target selection, workload runs and remote builds.
- [Reproduce the BERT trace](reproduce/bert-trace/README.md) describes the fixed inference environment.
- [Documentation index](docs/README.md) links the architecture, measurement evidence and dated validation reports.
- [Contributing](CONTRIBUTING.md) covers local checks and parameter provenance.

The C++ libraries live in `include/` and `src/`. See `tools/` for command-line
programs, `config/` for model and workload definitions, `tracer/` and
`microbench/` for CUDA code, and `tests/` for portable fixtures. Commands,
environment variables and C++ identifiers retain the original `nvas-`,
`NVARCHSIM_` and `nvarchsim` names for compatibility.

## References and license

ProvSim independently implements ideas from these publications.

- [Need for Speed: Experiences Building a Trustworthy System-Level GPU Simulator](https://research.nvidia.com/publication/2021-02_need-speed-experiences-building-trustworthy-system-level-gpu-simulator) (HPCA 2021)
- [Dissecting and Modeling the Architecture of Modern GPU Cores](https://doi.org/10.1145/3725843.3756041) (MICRO 2025)

ProvSim is licensed under [Apache-2.0](LICENSE). External tools, publications
and datasets retain their respective licenses.
