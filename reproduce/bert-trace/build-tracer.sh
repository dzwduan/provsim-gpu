#!/usr/bin/env bash

set -o errexit
set -o nounset
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BUILD_DIR="${1:-${REPO_ROOT}/build-bert-trace}"
NVBIT_PATH="${NVARCHSIM_NVBIT_PATH:-}"

if [ -z "${NVBIT_PATH}" ]; then
    echo "build-tracer: NVARCHSIM_NVBIT_PATH is required" >&2
    exit 2
fi
if [ ! -f "${NVBIT_PATH}/core/nvbit.h" ]; then
    echo "build-tracer: ${NVBIT_PATH}/core/nvbit.h is absent" >&2
    exit 2
fi
command -v cmake >/dev/null 2>&1 || {
    echo "build-tracer: cmake is not on PATH" >&2
    exit 2
}
command -v nvcc >/dev/null 2>&1 || {
    echo "build-tracer: nvcc is not on PATH" >&2
    exit 2
}
command -v nvdisasm >/dev/null 2>&1 || {
    echo "build-tracer: nvdisasm is not on PATH" >&2
    exit 2
}

cmake -S "${REPO_ROOT}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DNVARCHSIM_CUDA_MODE=ON \
    -DNVARCHSIM_NVBIT_PATH="${NVBIT_PATH}" \
    -DNVARCHSIM_TRACER_SM_VERSION=89
cmake --build "${BUILD_DIR}" --parallel --target nvtrc_trace nvas-size

test -f "${BUILD_DIR}/nvtrc_trace.so"
test -x "${BUILD_DIR}/tools/nvas-size/nvas-size"
echo "tracer=${BUILD_DIR}/nvtrc_trace.so"
echo "size_tool=${BUILD_DIR}/tools/nvas-size/nvas-size"
