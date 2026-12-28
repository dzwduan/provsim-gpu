#!/usr/bin/env bash
# Synchronize the tree, run one explicit GPU lane, and publish its provenance.

set -o nounset
set -o pipefail

usage() {
    cat <<'USAGE'
usage: scripts/remote-build-and-test.sh <ssh-host> <lane> [remote-workspace]

  <lane>  performance | pgo-generate | pgo-use | cuda-build | hardware-sm89 | hardware-sm120
  Use a dedicated remote workspace. rsync --delete removes extra files there.
USAGE
}

environment_failure() {
    echo "environment failure: $1" >&2
    exit 3
}

if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then
    usage
    exit 0
fi
if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
    usage >&2
    exit 2
fi

SSH_HOST="$1"
LANE="$2"
case "${LANE}" in
    performance|pgo-generate|pgo-use|cuda-build|hardware-sm89|hardware-sm120) ;;
    *)
        echo "error: unsupported remote lane '${LANE}'" >&2
        usage >&2
        exit 2
        ;;
esac

if [ "$#" -eq 3 ]; then
    REMOTE_WORKSPACE="$3"
elif [ "${LANE}" = "pgo-generate" ] || [ "${LANE}" = "pgo-use" ]; then
    REMOTE_WORKSPACE="nvarchsim-remote-pgo"
else
    REMOTE_WORKSPACE="nvarchsim-remote-${LANE}"
fi
if [[ -z "$SSH_HOST" || "$SSH_HOST" == -* || "$SSH_HOST" == */* ||
      ! "$REMOTE_WORKSPACE" =~ ^[a-zA-Z0-9_./-]+$ || "$REMOTE_WORKSPACE" == -* ||
      "/$REMOTE_WORKSPACE/" == */../* || ! "$REMOTE_WORKSPACE" =~ [a-zA-Z0-9_-] ]]; then
    echo "error: supply an SSH host and a dedicated remote workspace" >&2
    exit 2
fi
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CUDA_BIN_DIR="${NVARCHSIM_CUDA_BIN_DIR:-/usr/local/cuda/bin}"
NVBIT_PATH="${NVARCHSIM_NVBIT_PATH:-/opt/nvbit/v1.8}"
REMOTE_CMAKE_PREFIX_PATH="${NVARCHSIM_REMOTE_CMAKE_PREFIX_PATH:-}"
REMOTE_CXX_COMPILER="${NVARCHSIM_REMOTE_CXX_COMPILER:-}"
REMOTE_PGO_DIR="${NVARCHSIM_REMOTE_PGO_DIR:-}"
SSH_OPTIONS=(-o BatchMode=yes -o ConnectTimeout=20)
RESULT_DIR="${REPO_ROOT}/output/provenance"
PROVENANCE_FILE="${RESULT_DIR}/gpu-host-${SSH_HOST}-${LANE}.txt"

SOURCE_COMMIT="$(git -C "${REPO_ROOT}" rev-parse HEAD 2>/dev/null)" \
    || environment_failure "the local source tree cannot name its commit"
SOURCE_STATUS="$(git -C "${REPO_ROOT}" status --porcelain)" \
    || environment_failure "the local source tree status cannot be read"
if [ -n "${SOURCE_STATUS}" ]; then
    environment_failure "the local source tree is dirty; a remote provenance record would not identify the synchronized bytes"
fi

for tool in ssh rsync tar; do
    command -v "${tool}" >/dev/null 2>&1 \
        || environment_failure "${tool} is not on PATH locally"
done

# Sync only the files from the recorded revision. Ignored local files (such
# as keys, virtual environments and trace outputs) must stay on this host.
STAGING="$(mktemp -d)" || environment_failure "cannot create source staging directory"
trap 'rm -rf "${STAGING}"' EXIT
git -C "${REPO_ROOT}" archive "${SOURCE_COMMIT}" | tar -xf - -C "${STAGING}" \
    || environment_failure "cannot export source revision"

echo "==> reaching ${SSH_HOST}"
ssh "${SSH_OPTIONS[@]}" "${SSH_HOST}" true >/dev/null 2>&1 \
    || environment_failure "cannot open an ssh session to ${SSH_HOST}"
ssh "${SSH_OPTIONS[@]}" "${SSH_HOST}" "mkdir -p ${REMOTE_WORKSPACE}" >/dev/null 2>&1 \
    || environment_failure "cannot create ${REMOTE_WORKSPACE} on ${SSH_HOST}"

echo "==> syncing tree to ${SSH_HOST}:${REMOTE_WORKSPACE}"
rsync -az --delete \
    --exclude '.git' \
    --exclude-from="${REPO_ROOT}/.gitignore" \
    -e "ssh ${SSH_OPTIONS[*]}" \
    "${STAGING}/" "${SSH_HOST}:${REMOTE_WORKSPACE}/" \
    || environment_failure "rsync to ${SSH_HOST} failed"

echo "==> remote ${LANE}"
ssh "${SSH_OPTIONS[@]}" "${SSH_HOST}" \
    "export PATH=${CUDA_BIN_DIR}:\$PATH; \
     export NVARCHSIM_NVBIT_PATH=${NVBIT_PATH}; \
     export NVARCHSIM_SOURCE_COMMIT=${SOURCE_COMMIT}; \
     export NVARCHSIM_SOURCE_DIRTY=clean; \
     if [ -n \"${REMOTE_CMAKE_PREFIX_PATH}\" ]; then \
       export CMAKE_PREFIX_PATH=\"${REMOTE_CMAKE_PREFIX_PATH}\"; \
     fi; \
     if [ -n \"${REMOTE_CXX_COMPILER}\" ]; then \
       export NVARCHSIM_CXX_COMPILER=\"${REMOTE_CXX_COMPILER}\"; \
     fi; \
     if [ -n \"${REMOTE_PGO_DIR}\" ]; then \
       export NVARCHSIM_PGO_DIR=\"${REMOTE_PGO_DIR}\"; \
     fi; \
     cd ${REMOTE_WORKSPACE} && bash scripts/build-and-test.sh ${LANE} build"
REMOTE_STATUS=$?

case "${REMOTE_STATUS}" in
    255) environment_failure "the ssh session carrying the remote build was lost" ;;
    3) environment_failure "the remote lane reported a missing tool on ${SSH_HOST}" ;;
    2) environment_failure "the remote lane rejected its own arguments" ;;
esac

if [ "${REMOTE_STATUS}" -ne 0 ]; then
    echo "error: ${LANE} failed on ${SSH_HOST}; local provenance remains unchanged and describes its recorded source run" >&2
    exit 1
fi

mkdir -p "${RESULT_DIR}" || environment_failure "cannot create ${RESULT_DIR}"
echo "==> saving provenance"
rsync -az -e "ssh ${SSH_OPTIONS[*]}" \
    "${SSH_HOST}:${REMOTE_WORKSPACE}/build/provenance.txt" \
    "${PROVENANCE_FILE}" \
    || environment_failure "the clean remote lane produced no provenance record"

if [ "${LANE}" = "hardware-sm89" ]; then
    echo "==> publishing RTX 4090 measurements"
    rsync -az -e "ssh ${SSH_OPTIONS[*]}" \
        "${SSH_HOST}:${REMOTE_WORKSPACE}/build/microbench/measurements.md" \
        "${RESULT_DIR}/measurements-${SSH_HOST}-rtx4090.md" \
        || environment_failure "the clean hardware-sm89 lane produced no measurement record"
fi

record_field() { sed -n "s/^$1: //p" "${PROVENANCE_FILE}" | head -1; }
echo "==> ${LANE} clean on $(record_field host-identity) \
($(record_field compiler-identity) $(record_field compiler-version))"
echo "==> record at ${PROVENANCE_FILE}"
