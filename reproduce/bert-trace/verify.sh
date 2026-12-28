#!/usr/bin/env bash

set -o errexit
set -o nounset
set -o pipefail

usage() {
    echo "usage: $0 <trace.nvtrc> [build-dir]" >&2
}

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    usage
    exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
TRACE="$1"
BUILD_DIR="${2:-${REPO_ROOT}/build-bert-trace}"
SIZE_TOOL="${BUILD_DIR}/tools/nvas-size/nvas-size"

if [ ! -s "${TRACE}" ]; then
    echo "verify: trace is absent or empty: ${TRACE}" >&2
    exit 2
fi
if [ ! -x "${SIZE_TOOL}" ]; then
    echo "verify: size tool is absent: ${SIZE_TOOL}" >&2
    exit 2
fi

REPORT="$(${SIZE_TOOL} --config "${REPO_ROOT}/config/trace_reader.txt" \
    --reader v2 "${TRACE}")"
printf '%s\n' "${REPORT}"

printf '%s\n' "${REPORT}" | grep -qx 'launches: 156'
printf '%s\n' "${REPORT}" | grep -qx 'missing_allocation_lane_addresses: 0'
printf '%s\n' "${REPORT}" | grep -qx 'diagnostic: none'
echo "verification=passed"
