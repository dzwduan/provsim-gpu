#!/usr/bin/env bash
# Configure, build, and test one explicit validation lane.
#
# Usage: scripts/build-and-test.sh <lane> [build-dir]
#   core              portable C++ build and all host tests
#   performance       native C++ build with IPO and all host tests
#   pgo-generate      instrumented performance build; host tests are the corpus
#   pgo-use           consume the pgo-generate data in the same build directory
#   cuda-build        CUDA/NVBit compile plus all host tests
#   hardware-sm89     cuda-build plus RTX 4090 ground truth
#   hardware-sm120    cuda-build plus the RTX 5090 CUDA/NVBit runtime smoke test

set -o nounset
set -o pipefail

usage() {
    echo "usage: $0 <core|performance|pgo-generate|pgo-use|cuda-build|hardware-sm89|hardware-sm120> [build-dir]" >&2
}

if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then
    usage
    exit 0
fi
if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    usage
    exit 2
fi

LANE="$1"
BUILD_DIR="${2:-build}"
ENABLE_IPO="OFF"
PGO_GENERATE="OFF"
PGO_USE="OFF"
NATIVE_HOST="OFF"
case "${LANE}" in
    core)
        MACHINE_ROLE="development-host"
        CUDA_MODE="OFF"
        SM120_COMPAT="OFF"
        ;;
    performance)
        MACHINE_ROLE="fixed-performance-host"
        CUDA_MODE="OFF"
        SM120_COMPAT="OFF"
        ENABLE_IPO="ON"
        NATIVE_HOST="ON"
        ;;
    pgo-generate)
        MACHINE_ROLE="fixed-performance-host"
        CUDA_MODE="OFF"
        SM120_COMPAT="OFF"
        ENABLE_IPO="ON"
        PGO_GENERATE="ON"
        NATIVE_HOST="ON"
        ;;
    pgo-use)
        MACHINE_ROLE="fixed-performance-host"
        CUDA_MODE="OFF"
        SM120_COMPAT="OFF"
        ENABLE_IPO="ON"
        PGO_USE="ON"
        NATIVE_HOST="ON"
        ;;
    cuda-build|hardware-sm89)
        MACHINE_ROLE="remote-gpu-host"
        CUDA_MODE="ON"
        SM120_COMPAT="OFF"
        ;;
    hardware-sm120)
        MACHINE_ROLE="remote-gpu-host"
        CUDA_MODE="ON"
        SM120_COMPAT="ON"
        ;;
    *)
        echo "error: unrecognised test lane '${LANE}'" >&2
        usage
        exit 2
        ;;
esac

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}" || exit 1

if ! command -v cmake >/dev/null 2>&1; then
    echo "environment failure: cmake is not on PATH on $(hostname)" >&2
    exit 3
fi

PROVENANCE_FILE="${BUILD_DIR}/provenance.txt"
if [ "${BUILD_DIR#/}" != "${BUILD_DIR}" ]; then
    BUILD_DIR_ABSOLUTE="${BUILD_DIR}"
else
    BUILD_DIR_ABSOLUTE="${REPO_ROOT}/${BUILD_DIR}"
fi
rm -f "${PROVENANCE_FILE}"
CMAKE_VERSION="$(cmake --version | head -1 | awk '{print $3}')"
NVBIT_PATH="${NVARCHSIM_NVBIT_PATH:-/opt/nvbit/v1.8}"
SOURCE_COMMIT="${NVARCHSIM_SOURCE_COMMIT:-}"
SOURCE_DIRTY="${NVARCHSIM_SOURCE_DIRTY:-}"
if [ -z "${SOURCE_COMMIT}" ] && command -v git >/dev/null 2>&1 &&
   git -C "${REPO_ROOT}" rev-parse HEAD >/dev/null 2>&1; then
    SOURCE_COMMIT="$(git -C "${REPO_ROOT}" rev-parse HEAD)"
    if [ -n "$(git -C "${REPO_ROOT}" status --porcelain)" ]; then
        SOURCE_DIRTY="modified"
    else
        SOURCE_DIRTY="clean"
    fi
fi
SOURCE_COMMIT="${SOURCE_COMMIT:-unavailable}"
SOURCE_DIRTY="${SOURCE_DIRTY:-unknown}"

CONFIGURE_ARGUMENTS=(
    -DCMAKE_BUILD_TYPE=Release
    -DNVARCHSIM_CUDA_MODE="${CUDA_MODE}"
    -DNVARCHSIM_ENABLE_SM120_COMPAT="${SM120_COMPAT}"
    -DNVARCHSIM_ENABLE_IPO="${ENABLE_IPO}"
    -DNVARCHSIM_PGO_GENERATE="${PGO_GENERATE}"
    -DNVARCHSIM_PGO_USE="${PGO_USE}"
    -DNVARCHSIM_NATIVE_HOST="${NATIVE_HOST}"
)
if [ "${PGO_GENERATE}" = "ON" ] || [ "${PGO_USE}" = "ON" ]; then
    if [ "${BUILD_DIR#/}" != "${BUILD_DIR}" ]; then
        DEFAULT_PGO_DIR="${BUILD_DIR}/pgo-data"
    else
        DEFAULT_PGO_DIR="${REPO_ROOT}/${BUILD_DIR}/pgo-data"
    fi
    REQUESTED_PGO_DIR="${NVARCHSIM_PGO_DIR:-${DEFAULT_PGO_DIR}}"
    if [ "${REQUESTED_PGO_DIR#/}" != "${REQUESTED_PGO_DIR}" ]; then
        PGO_DIR="${REQUESTED_PGO_DIR}"
    else
        PGO_DIR="${REPO_ROOT}/${REQUESTED_PGO_DIR}"
    fi
    CONFIGURE_ARGUMENTS+=(-DNVARCHSIM_PGO_DIR="${PGO_DIR}")
fi
if [ "${CUDA_MODE}" = "ON" ]; then
    CONFIGURE_ARGUMENTS+=(-DNVARCHSIM_NVBIT_PATH="${NVBIT_PATH}")
fi

IMPOSED_COMPILER="${NVARCHSIM_CXX_COMPILER:-}"
if [ -n "${IMPOSED_COMPILER}" ]; then
    CACHE_FILE="${BUILD_DIR}/CMakeCache.txt"
    if [ -f "${CACHE_FILE}" ]; then
        CACHED_COMPILER="$(sed -n 's/^CMAKE_CXX_COMPILER:[^=]*=//p' "${CACHE_FILE}" | head -1)"
        if [ "${CACHED_COMPILER}" != "${IMPOSED_COMPILER}" ]; then
            echo "==> discarding a cache built by \"${CACHED_COMPILER}\", not \"${IMPOSED_COMPILER}\""
            rm -rf "${CACHE_FILE}" "${BUILD_DIR}/CMakeFiles"
        fi
    fi
    CONFIGURE_ARGUMENTS+=(-DCMAKE_CXX_COMPILER="${IMPOSED_COMPILER}")
fi

echo "==> configure ${LANE}"
cmake -S . -B "${BUILD_DIR}" "${CONFIGURE_ARGUMENTS[@]}"
CONFIGURE_STATUS=$?
if [ "${CONFIGURE_STATUS}" -ne 0 ]; then
    echo "error: configure failed for ${LANE}" >&2
    exit 1
fi

echo "==> build ${LANE}"
cmake --build "${BUILD_DIR}" --parallel
BUILD_STATUS=$?

if [ "${BUILD_STATUS}" -eq 0 ] && [ "${CUDA_MODE}" = "ON" ]; then
    REQUIRED_TARGETS=(nvtrc_trace nvtrc_count)
    if [ "${LANE}" = "hardware-sm120" ]; then
        REQUIRED_TARGETS+=(nvtrc_count_sm120 nvtrc_corpus_vector_add_sm120)
    fi
    echo "==> require CUDA/NVBit targets: ${REQUIRED_TARGETS[*]}"
    cmake --build "${BUILD_DIR}" --parallel --target "${REQUIRED_TARGETS[@]}"
    BUILD_STATUS=$?
fi

TEST_STATUS=1
CORE_TEST_STATUS=1
CORE_JUNIT="${BUILD_DIR_ABSOLUTE}/core-tests.junit.xml"
if [ "${BUILD_STATUS}" -eq 0 ]; then
    echo "==> test core"
    ctest --test-dir "${BUILD_DIR}" -LE "hardware-sm89|hardware-sm120" \
        --output-on-failure --output-junit "${CORE_JUNIT}"
    CORE_TEST_STATUS=$?
    TEST_STATUS=${CORE_TEST_STATUS}
fi

PGO_PROFILE_FILES=0
if [ "${TEST_STATUS}" -eq 0 ] && [ "${PGO_GENERATE}" = "ON" ]; then
    PGO_PROFILE_FILES="$(find "${PGO_DIR}" -type f -name '*.gcda' | wc -l | tr -d ' ')"
    if [ "${PGO_PROFILE_FILES}" -eq 0 ]; then
        echo "error: pgo-generate completed without writing profile data under ${PGO_DIR}" >&2
        TEST_STATUS=1
    fi
elif [ "${PGO_USE}" = "ON" ]; then
    PGO_PROFILE_FILES="$(find "${PGO_DIR}" -type f -name '*.gcda' | wc -l | tr -d ' ')"
fi

HARDWARE_TEST_STATUS="not-run"
HARDWARE_JUNIT="${BUILD_DIR_ABSOLUTE}/hardware-tests.junit.xml"
HARDWARE_SM89_RECORD="${BUILD_DIR}/microbench/measurements.md"
if [ "${TEST_STATUS}" -eq 0 ] && [ "${LANE}" = "hardware-sm89" ]; then
    rm -f "${HARDWARE_SM89_RECORD}"
    echo "==> test hardware-sm89"
    ctest --test-dir "${BUILD_DIR}" -L "^hardware-sm89$" --output-on-failure \
        --output-junit "${HARDWARE_JUNIT}"
    HARDWARE_TEST_STATUS=$?
    TEST_STATUS=${HARDWARE_TEST_STATUS}
elif [ "${TEST_STATUS}" -eq 0 ] && [ "${LANE}" = "hardware-sm120" ]; then
    echo "==> test hardware-sm120"
    ctest --test-dir "${BUILD_DIR}" -L "^hardware-sm120$" --output-on-failure \
        --output-junit "${HARDWARE_JUNIT}"
    HARDWARE_TEST_STATUS=$?
    TEST_STATUS=${HARDWARE_TEST_STATUS}
fi

CORE_TEST_COUNT="$(ctest --test-dir "${BUILD_DIR}" -N -LE "hardware-sm89|hardware-sm120" |
    sed -n 's/^Total Tests: //p' | tail -1)"
HARDWARE_TEST_COUNT=0
if [ "${LANE}" = "hardware-sm89" ]; then
    HARDWARE_TEST_COUNT="$(ctest --test-dir "${BUILD_DIR}" -N -L '^hardware-sm89$' |
        sed -n 's/^Total Tests: //p' | tail -1)"
elif [ "${LANE}" = "hardware-sm120" ]; then
    HARDWARE_TEST_COUNT="$(ctest --test-dir "${BUILD_DIR}" -N -L '^hardware-sm120$' |
        sed -n 's/^Total Tests: //p' | tail -1)"
fi
CORE_TEST_COUNT="${CORE_TEST_COUNT:-0}"
HARDWARE_TEST_COUNT="${HARDWARE_TEST_COUNT:-0}"

junit_field() {
    local path="$1"
    local name="$2"
    sed -n "s/^[[:space:]]*${name}=\"\([0-9][0-9]*\)\".*/\1/p" "${path}" |
        head -1
}
junit_counts() {
    local path="$1"
    if [ ! -f "${path}" ]; then
        echo "0 0 0"
        return
    fi
    local tests failures skipped disabled passed
    tests="$(junit_field "${path}" tests)"
    failures="$(junit_field "${path}" failures)"
    skipped="$(junit_field "${path}" skipped)"
    disabled="$(junit_field "${path}" disabled)"
    tests="${tests:-0}"
    failures="${failures:-0}"
    skipped="${skipped:-0}"
    disabled="${disabled:-0}"
    passed=$((tests - failures - skipped - disabled))
    echo "${passed} ${skipped} ${failures}"
}
read -r CORE_TEST_PASSED CORE_TEST_SKIPPED CORE_TEST_FAILED <<< \
    "$(junit_counts "${CORE_JUNIT}")"
read -r HARDWARE_TEST_PASSED HARDWARE_TEST_SKIPPED HARDWARE_TEST_FAILED <<< \
    "$(junit_counts "${HARDWARE_JUNIT}")"

if [ "${LANE}" = "hardware-sm89" ] || [ "${LANE}" = "hardware-sm120" ]; then
    if [ "${HARDWARE_TEST_COUNT}" -eq 0 ] ||
       [ "${HARDWARE_TEST_PASSED}" -ne "${HARDWARE_TEST_COUNT}" ] ||
       [ "${HARDWARE_TEST_SKIPPED}" -ne 0 ] || [ "${HARDWARE_TEST_FAILED}" -ne 0 ]; then
        echo "error: ${LANE} did not pass every registered hardware test" >&2
        TEST_STATUS=1
    fi
fi
if [ "${LANE}" = "hardware-sm89" ] && [ ! -f "${HARDWARE_SM89_RECORD}" ]; then
    echo "error: hardware-sm89 produced no current measurement record" >&2
    TEST_STATUS=1
fi

CUDA_COMPILER="none"
CUDA_COMPILER_VERSION="none"
CUDA_CACHE="${BUILD_DIR}/CMakeCache.txt"
if [ "${CUDA_MODE}" = "ON" ] && [ -f "${CUDA_CACHE}" ]; then
    CUDA_COMPILER="$(sed -n 's/^CMAKE_CUDA_COMPILER:FILEPATH=//p' "${CUDA_CACHE}" | head -1)"
    [ -n "${CUDA_COMPILER}" ] || CUDA_COMPILER="none"
    if [ "${CUDA_COMPILER}" != "none" ]; then
        CUDA_COMPILER_VERSION="$("${CUDA_COMPILER}" --version |
            sed -n 's/.* V\([0-9][0-9.]*\)$/\1/p' | tail -1)"
        if [ -z "${CUDA_COMPILER_VERSION}" ]; then
            CUDA_COMPILER_VERSION="$("${CUDA_COMPILER}" --version |
                sed -n 's/.*release \([^,]*\).*/\1/p' | tail -1)"
        fi
        CUDA_COMPILER_VERSION="${CUDA_COMPILER_VERSION:-unreported}"
    fi
fi

GPU_NAME="not-observed"
GPU_COMPUTE_CAPABILITY="not-observed"
GPU_DRIVER="not-observed"
GPU_SM_COUNT="not-observed"
if [ "${LANE}" = "hardware-sm89" ] || [ "${LANE}" = "hardware-sm120" ]; then
    GPU_ROW="$(nvidia-smi --id=0 --query-gpu=name,compute_cap,driver_version \
        --format=csv,noheader 2>/dev/null | head -1 || true)"
    if [ -n "${GPU_ROW}" ]; then
        IFS=',' read -r GPU_NAME GPU_COMPUTE_CAPABILITY GPU_DRIVER <<< "${GPU_ROW}"
        GPU_NAME="${GPU_NAME# }"
        GPU_COMPUTE_CAPABILITY="${GPU_COMPUTE_CAPABILITY# }"
        GPU_DRIVER="${GPU_DRIVER# }"
    fi
    CUDA_ROOT="$(cd "$(dirname "${CUDA_COMPILER}")/.." && pwd)"
    DEVICE_QUERY="${CUDA_ROOT}/extras/demo_suite/deviceQuery"
    if [ -x "${DEVICE_QUERY}" ]; then
        GPU_SM_COUNT="$(CUDA_VISIBLE_DEVICES=0 "${DEVICE_QUERY}" 2>/dev/null |
            sed -n 's/^  (\([0-9][0-9]*\)) Multiprocessors.*/\1/p' | head -1)"
        GPU_SM_COUNT="${GPU_SM_COUNT:-unreported}"
    fi
fi

IDENTITY_FILE="${BUILD_DIR}/toolchain-identity.txt"
if [ ! -f "${IDENTITY_FILE}" ]; then
    echo "environment failure: configure succeeded but ${IDENTITY_FILE} is absent" >&2
    exit 3
fi
identity_field() {
    local value
    value="$(sed -n "s/^$1: //p" "${IDENTITY_FILE}" | head -1)"
    printf '%s' "${value}"
}
COMPILER_IDENTITY="$(identity_field compiler-identity)"
COMPILER_VERSION="$(identity_field compiler-version)"
COMPILER_PATH="$(identity_field compiler-path)"
HOST_IPO="$(identity_field host-ipo)"
HOST_NATIVE="$(identity_field host-native)"
HOST_NATIVE_OPTION="$(identity_field host-native-option)"
HOST_PGO_MODE="$(identity_field host-pgo-mode)"
HOST_PGO_DIRECTORY="$(identity_field host-pgo-directory)"
HOST_PGO_OPTIONS="$(identity_field host-pgo-options)"
if [ -z "${COMPILER_IDENTITY}" ] || [ -z "${COMPILER_VERSION}" ] ||
   [ -z "${COMPILER_PATH}" ] || [ -z "${HOST_IPO}" ] ||
   [ -z "${HOST_NATIVE}" ] || [ -z "${HOST_NATIVE_OPTION}" ] ||
   [ -z "${HOST_PGO_MODE}" ] || [ -z "${HOST_PGO_DIRECTORY}" ] ||
   [ -z "${HOST_PGO_OPTIONS}" ]; then
    echo "environment failure: ${IDENTITY_FILE} does not identify its compiler" >&2
    exit 3
fi

mkdir -p "${BUILD_DIR}"
{
    echo "# Build and test result written by scripts/build-and-test.sh."
    echo "machine-role: ${MACHINE_ROLE}"
    echo "test-lane: ${LANE}"
    echo "source-commit: ${SOURCE_COMMIT}"
    echo "source-dirty: ${SOURCE_DIRTY}"
    echo "host-identity: $(hostname)"
    echo "operating-system: $(uname -s) $(uname -r) $(uname -m)"
    echo "compiler-identity: ${COMPILER_IDENTITY}"
    echo "compiler-version: ${COMPILER_VERSION}"
    echo "compiler-path: ${COMPILER_PATH}"
    echo "cmake-version: ${CMAKE_VERSION}"
    echo "build-type: Release"
    echo "host-ipo: ${HOST_IPO}"
    echo "host-native: ${HOST_NATIVE}"
    echo "host-native-option: ${HOST_NATIVE_OPTION}"
    echo "host-pgo-mode: ${HOST_PGO_MODE}"
    echo "host-pgo-directory: ${HOST_PGO_DIRECTORY}"
    echo "host-pgo-options: ${HOST_PGO_OPTIONS}"
    echo "host-pgo-profile-files: ${PGO_PROFILE_FILES}"
    echo "cuda-compiler: ${CUDA_COMPILER}"
    echo "cuda-version: ${CUDA_COMPILER_VERSION}"
    echo "nvbit-path: $([ "${CUDA_MODE}" = "ON" ] && printf '%s' "${NVBIT_PATH}" || printf 'none')"
    echo "gpu-name: ${GPU_NAME}"
    echo "gpu-compute-capability: ${GPU_COMPUTE_CAPABILITY}"
    echo "gpu-driver: ${GPU_DRIVER}"
    echo "gpu-sm-count: ${GPU_SM_COUNT}"
    echo "core-test-count: ${CORE_TEST_COUNT}"
    echo "core-test-passed: ${CORE_TEST_PASSED}"
    echo "core-test-skipped: ${CORE_TEST_SKIPPED}"
    echo "core-test-failed: ${CORE_TEST_FAILED}"
    echo "core-test-status: ${CORE_TEST_STATUS}"
    echo "hardware-test-count: ${HARDWARE_TEST_COUNT}"
    echo "hardware-test-passed: ${HARDWARE_TEST_PASSED}"
    echo "hardware-test-skipped: ${HARDWARE_TEST_SKIPPED}"
    echo "hardware-test-failed: ${HARDWARE_TEST_FAILED}"
    echo "hardware-test-status: ${HARDWARE_TEST_STATUS}"
    echo "recorded-at: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "configure-status: ${CONFIGURE_STATUS}"
    echo "build-status: ${BUILD_STATUS}"
    echo "test-status: ${TEST_STATUS}"
} > "${PROVENANCE_FILE}"
echo "==> wrote ${PROVENANCE_FILE}"

if [ "${BUILD_STATUS}" -ne 0 ] || [ "${TEST_STATUS}" -ne 0 ]; then
    echo "error: lane=${LANE} configure=${CONFIGURE_STATUS} build=${BUILD_STATUS} test=${TEST_STATUS}" >&2
    exit 1
fi
exit 0
