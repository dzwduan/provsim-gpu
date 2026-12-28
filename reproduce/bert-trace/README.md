# BERT-base trace reproduction bundle

This bundle contains the code to collect the BERT-base FP32 encoder trace
used in ProvSim's RTX 4090 inference campaign. It generates the input tokens
and initial model parameters deterministically. No checkpoint is required.

## Fixed workload

```text
model                 BertModel(BertConfig())
parameters            109,482,240
batch size            1
sequence length       128
precision             FP32
seed                  20260827
expected launches     156
trace target          sm_89
trace format          indexed v2 schema 4, stage 5
```

Exact launch and trace reproduction requires the environment recorded in
`manifest.json`: Python 3.10, PyTorch 2.13.0+cu126, Transformers 5.15.1, CUDA
12.6.85, NVBit 1.8, and an NVIDIA compute-capability 8.9 GPU. A different
library build may select different vendor kernels even when the Python model is
unchanged.

## System prerequisites

- Linux x86-64 with an NVIDIA compute-capability 8.9 GPU
- NVIDIA driver compatible with CUDA 12.6
- CUDA toolkit 12.6 with `nvcc`, `nvdisasm`, `cuobjdump` and `bin2c`
- CMake 3.22 or newer and a C++17 compiler
- LZ4 and zstd development headers and libraries
- NVBit 1.8 extracted locally
- Python 3.10 with the exact PyTorch and Transformers versions above

NVBit and Python wheels are external dependencies and are not redistributed in
this ZIP.

## Build

Set the NVBit directory. Set `CMAKE_PREFIX_PATH` as well when LZ4/zstd are in a
non-system prefix.

```sh
export NVARCHSIM_NVBIT_PATH=/opt/nvbit-1.8
export CMAKE_PREFIX_PATH=/path/to/lz4-zstd/prefix  # omit for system packages

reproduce/bert-trace/build-tracer.sh
```

The build produces `build-bert-trace/nvtrc_trace.so` and
`build-bert-trace/tools/nvas-size/nvas-size`.

## Check and collect

If Transformers is installed outside the selected Python environment, point to
its site-packages directory explicitly.

```sh
export NVARCHSIM_PYTHON=/path/to/python
export NVARCHSIM_TRANSFORMERS_SITE_PACKAGES=/path/to/site-packages  # optional

"${NVARCHSIM_PYTHON}" reproduce/bert-trace/inspect-environment.py
reproduce/bert-trace/collect.sh output/bert-base-fp32.nvtrc
reproduce/bert-trace/verify.sh output/bert-base-fp32.nvtrc
```

`collect.sh` refuses to overwrite an existing trace. It writes an adjacent
`.environment.txt` record containing the toolchain, Python packages, GPU and
driver observed by that run. `verify.sh` requires 156 launches, zero missing
allocation lane addresses, and no reader diagnostic.

The trace may be large while it is being generated. The temporary spool lives
beside the requested output and is removed after a successful encode.
