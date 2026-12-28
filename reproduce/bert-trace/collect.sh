#!/usr/bin/env bash

set -o errexit
set -o nounset
set -o pipefail

usage() {
    echo "usage: $0 <output.nvtrc> [build-dir]" >&2
}

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    usage
    exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OUTPUT="$1"
BUILD_DIR="${2:-${REPO_ROOT}/build-bert-trace}"
PYTHON="${NVARCHSIM_PYTHON:-python3}"
TRACER="${BUILD_DIR}/nvtrc_trace.so"
WRITER_CONFIG="${REPO_ROOT}/config/trace_v2_stage5.txt"
WORKLOAD="${REPO_ROOT}/workloads/bert_base_forward.py"
ENVIRONMENT_RECORD="${OUTPUT}.environment.txt"

if [ -e "${OUTPUT}" ] || [ -e "${OUTPUT}.spool" ]; then
    echo "collect: output or spool already exists: ${OUTPUT}" >&2
    exit 2
fi
if [ ! -f "${TRACER}" ]; then
    echo "collect: tracer is absent: ${TRACER}" >&2
    exit 2
fi
if [ ! -f "${WRITER_CONFIG}" ]; then
    echo "collect: writer config is absent: ${WRITER_CONFIG}" >&2
    exit 2
fi
command -v "${PYTHON}" >/dev/null 2>&1 || {
    echo "collect: Python is not executable: ${PYTHON}" >&2
    exit 2
}
command -v nvdisasm >/dev/null 2>&1 || {
    echo "collect: nvdisasm is not on PATH" >&2
    exit 2
}

mkdir -p "$(dirname "${OUTPUT}")"
"${PYTHON}" "${SCRIPT_DIR}/inspect-environment.py" \
    > "${ENVIRONMENT_RECORD}"

export CUDA_INJECTION64_PATH="${TRACER}"
export NVTRC_OUT="${OUTPUT}"
export NVTRC_SPOOL="${OUTPUT}.spool"
export NVTRC_V2_CONFIG="${WRITER_CONFIG}"
export NVTRC_BLOCK_PARTITION=instruction

"${PYTHON}" "${WORKLOAD}"
test -s "${OUTPUT}"
echo "trace=${OUTPUT}"
echo "environment=${ENVIRONMENT_RECORD}"
