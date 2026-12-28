# Running experiments

[Quick start](../README.md) · [Documentation index](README.md)

Run commands from the repository root. The CPU build can replay existing
traces. Use a Linux GPU host to collect new ones. The examples below use the
128-SM RTX 4090 and CUDA 12.6. Replace paths with your local installation.

## Build options

For a manual CPU build, use a separate build directory.

```sh
cmake -S . -B build-core -DCMAKE_BUILD_TYPE=Release -DNVARCHSIM_CUDA_MODE=OFF
cmake --build build-core --parallel
ctest --test-dir build-core --output-on-failure
```

CMake's `AUTO` mode detects `nvcc`. Use `OFF` to omit CUDA targets or `ON` to
require the toolkit. Set `CMAKE_PREFIX_PATH` if CMake cannot find both the
headers and libraries for LZ4 and zstd.

The build script writes the toolchain, revision and test results under the
build directory. Use `scripts/build-and-test.sh --help` to see the available
options. The `performance` build enables native tuning and interprocedural
optimization. The two GCC profile-guided builds share one build directory.

```sh
scripts/build-and-test.sh performance build-performance
scripts/build-and-test.sh pgo-generate build-pgo
scripts/build-and-test.sh pgo-use build-pgo
```

### CUDA and NVBit

For the tracer, install an appropriate CUDA toolkit, a compatible host compiler
and NVBit 1.8. Set the NVBit path to the directory containing `core/nvbit.h`.
Ensure `nvcc`, `cuobjdump`, `nvdisasm` and `bin2c` are available.

```sh
export PATH="/usr/local/cuda-12.6/bin:$PATH"
export NVARCHSIM_NVBIT_PATH=/opt/nvbit-1.8
scripts/build-and-test.sh cuda-build build-cuda
```

This compiles `nvtrc_trace.so` and `nvtrc_count.so` and runs the host tests.
Use `hardware-sm89` to add the RTX 4090 microbenchmarks. The `hardware-sm120`
compatibility test requires CUDA 12.8 or newer and an RTX 5090.

For A800, select SM80 when compiling the tracer and corpus. Make sure the
toolkit selected on `PATH` matches the installation used for the workload.

```sh
cmake -S . -B build-sm80 -DCMAKE_BUILD_TYPE=Release \
  -DNVARCHSIM_CUDA_MODE=ON -DNVARCHSIM_TRACER_SM_VERSION=80 \
  -DNVARCHSIM_NVBIT_PATH="$NVARCHSIM_NVBIT_PATH"
cmake --build build-sm80 --parallel
```

## Select a workload and target

A workload manifest specifies programs, arguments and inputs. A lane file
specifies the GPU, default CUDA version and ordered simulator configuration.
Pass `--manifest` and `--lane` **before** the action. Options such as
`--workload`, `--cuda-root` and `--cuda-version` follow it.

| Target | Application lane | Inference lane |
| --- | --- | --- |
| RTX 4090 | [sm_89](../config/lanes/rtx4090-sm89.json) | [sm_89 inference](../config/lanes/rtx4090-sm89-inference.json) |
| A800 | [sm_80](../config/lanes/a800-sm80.json) | [sm_80 inference](../config/lanes/a800-sm80-inference.json) |

The A800 lanes use fixed-latency memory. For RTX 5090 compatibility work,
see [SM120 bring-up](validation/sm120-bringup-rtx5090.md). Use one trace
architecture per container. A mixed-target process or a target mismatch will
stop tracing or replay.

Hardware runs need a Git checkout, `nvidia-smi`, an executable CUDA
`deviceQuery`, Nsight Systems (`nsys` on `PATH`), Nsight Compute (`ncu` in the
toolkit's `bin` directory), access to the requested GPU counters and GNU
`/usr/bin/time`. The default toolkit root is `/usr/local/cuda-<version>`.
If `deviceQuery` is outside `extras/demo_suite` under that root, set
`NVARCHSIM_DEVICE_QUERY` to its absolute path. A private lane can pin
`target.hostname`. All lanes check the GPU name, compute capability and SM
count and record the actual host.

### Inference

Start with the local ResNet-20 workload. It uses deterministic generated inputs
and parameters. These commands compile the workload, check its assets and
native CUDA image, then run the profiles, trace and replay.

```sh
lane=config/lanes/rtx4090-sm89-inference.json
case_id=resnet20-cifar10-fp32-forward
python3 scripts/inference-campaign.py --lane "$lane" prepare --workload "$case_id"
python3 scripts/inference-campaign.py --lane "$lane" check --workload "$case_id"
python3 scripts/inference-campaign.py --lane "$lane" run --workload "$case_id" \
  --build-dir build-cuda --output output/resnet20
```

Use a new output directory for each run. Look for `campaign.json`,
`workload-summary.csv`, `scenario-summary.csv` and `workload-summary.md`.
The primary aggregate gives equal weight to each application scenario after
averaging the workload cases within it. Native paged-attention and dynamic
MoE fixtures have separate rows and are excluded from that aggregate.

The [inference manifest](../config/inference_workloads.json) also contains
two workloads with external dependencies.

- **BERT** uses the Python interpreter that runs the campaign. Set
  `NVARCHSIM_PYTHON` to choose a different executable. The optional
  `NVARCHSIM_TRANSFORMERS_SITE_PACKAGES` adds a Transformers installation to
  the import path. See the [BERT guide](../reproduce/bert-trace/README.md)
  for the recorded package versions and the standalone trace procedure.
- **GPT-2** requires `NVARCHSIM_LLMC_ROOT` pointing to a clean `llm.c`
  checkout. Match the manifest's commit, native binary, checkpoint and
  Tiny Shakespeare file sizes. The runner checks these local files before
  collecting a trace.

### Rodinia and Parboil

The [application manifest](../config/accel_sim_workloads.json) pins five
Rodinia programs and three Parboil programs. Prepare the specified
`gpu-app-collection` revision and its official inputs. Keep the checkout
clean and build native binaries under `bin/<cuda-version>/release/`.
The data root contains the `cuda/` subtree referenced by `data_subdir`.

```sh
apps=/path/to/gpu-app-collection
data=/path/to/data_dirs
lane=config/lanes/rtx4090-sm89.json
python3 scripts/workload-campaign.py --lane "$lane" check \
  --checkout "$apps" --data-root "$data" --workload rodinia-hotspot
python3 scripts/workload-campaign.py --lane "$lane" run \
  --checkout "$apps" --data-root "$data" --workload rodinia-hotspot \
  --build-dir build-cuda --output output/hotspot
```

Repeat `--workload` to select multiple cases or omit it for the full manifest.
The runner records hardware time with Nsys, cycles and counters with NCU,
then collects a separate NVBit trace for replay. NCU cache and clock control
are disabled. Keep the trace and both profiler outputs with `campaign.json`.

## Replay and compare

To evaluate a new CPU build against the same collected inputs, keep the
artifact paths recorded in the campaign accessible. Use GNU `time` on Linux.

```sh
python3 scripts/workload-replay.py \
  --campaign output/hotspot/campaign.json --workload rodinia-hotspot \
  --build-dir build --output output/hotspot-replay

python3 scripts/pmu-compare.py \
  --simulation output/hotspot-replay/rodinia-hotspot/simulation.txt \
  --ncu output/hotspot/rodinia-hotspot/ncu/kernels.json \
  --campaign output/hotspot/campaign.json --output output/hotspot-pmu
```

The replay command records the simulator executable, revision, command, wall
time and peak memory. The summary flags incomplete launches, missing CTA
completions and unsupported instruction counts. The PMU comparison requires a
128-SM RTX 4090 and reports counter differences separately by scope. Use
those differences to plan independent measurements. Never fit configuration
parameters to application error.

For a comparison with a separate Accel-Sim run, pass
`--accel-sim-baseline baseline.json` to `workload-replay.py`. The report writer
requires an independent `traceg` tool and artifact, a wall time and one cycle
count per launch. The following schema example uses illustrative values.

```json
{
  "schema_version": 1,
  "tracer": {
    "name": "accel-sim",
    "path": "/opt/accel-sim/util/tracer_nvbit/tracer_tool/tracer_tool.so",
    "format": "traceg"
  },
  "workloads": [{
    "id": "example-workload",
    "trace_artifact": "/results/example-workload/traces/kernelslist.g",
    "simulator_seconds": 217.4,
    "launches": [{"index": 0, "simulated_cycles": 12345}]
  }]
}
```

`simulator-comparison.csv` reports Accel-Sim wall time divided by ProvSim
wall time. The overall speedup is the geometric mean across workloads.
Overall MAPE in this comparison is launch-weighted.

## Remote helpers

All SSH destinations are explicit. Set `NVARCHSIM_REMOTE_HOST` to your SSH
alias and optionally set `NVARCHSIM_REMOTE_WORKDIR` to an existing directory
on the remote host. The default is the remote login directory.

```sh
export NVARCHSIM_REMOTE_HOST=my-gpu-host
scripts/remote.sh up
scripts/remote.sh exec 'nvidia-smi -L'
scripts/remote.sh down
```

The helper also supports `status`, `script`, `push`, `pull` and the background
job commands `bg`, `log` and `wait`. A wait timeout ends local polling and
leaves the job running. For an Accel-Sim checkout inventory, supply its
absolute remote path with `scripts/accel-sim-inventory.sh --checkout /path/to/accel-sim`.

**Use a dedicated remote workspace.** The remote build script synchronizes
the clean Git revision with `rsync --delete`, which removes extra files in the
destination. It writes returned build records to local `output/provenance/`.
Use the same workspace for both PGO steps.

```sh
NVARCHSIM_CUDA_BIN_DIR=/usr/local/cuda-12.6/bin \
NVARCHSIM_NVBIT_PATH=/opt/nvbit-1.8 \
  scripts/remote-build-and-test.sh my-gpu-host cuda-build provsim-cuda-build
```

Use `NVARCHSIM_REMOTE_CMAKE_PREFIX_PATH`, `NVARCHSIM_REMOTE_CXX_COMPILER`
and `NVARCHSIM_REMOTE_PGO_DIR` to override remote paths. Review build records
and reports for private machine information before sharing them.
