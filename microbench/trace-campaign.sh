#!/usr/bin/env bash
# Trace every point of every row once and replay each container.
#
# This is the input side of the Stage 4 exit measurement. For each point of
# each manifest in microbench/rows it does exactly two things:
#
#     microbench-run --trace  ->  <point>.nvtrc     the indexed v2 instruction stream
#                             ->  <point>.hw.txt    what the hardware charged
#     nvas-sim --region       ->  <point>.sim.txt   what the model charges
#
# The point list is derived from the manifests rather than written here, so a
# row added to the acceptance set of spec-07 section 4 is traced without this
# script being edited, and a row that is dropped cannot linger in it.
#
# Nothing here decides whether a number is good. A point that fails to trace or
# fails to replay leaves its reason in campaign.txt and the run continues: which
# rows could not be carried through the pipeline is a result of the exit
# measurement, and a script that stopped on the first one would report the first
# reason instead of all of them.
#
# Usage: microbench/trace-campaign.sh <build-dir> <output-dir> <config>...
#   <config>  the configuration files in composition order, handed to nvas-sim

set -o nounset
set -o pipefail

if [ "$#" -lt 3 ]; then
    echo "usage: $0 <build-dir> <output-dir> <config>..." >&2
    exit 2
fi

BUILD="$1"
OUT="$2"
shift 2

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}" || exit 1

CONFIG_ARGS=()
for config in "$@"; do
    [ -f "${config}" ] || { echo "error: no configuration file at ${config}" >&2; exit 2; }
    CONFIG_ARGS+=(--config "${config}")
done

MICROBENCH="${BUILD}/microbench/microbench-run"
LISTING="${BUILD}/microbench/microbench-run.sass"
INJECTION="${BUILD}/nvtrc_trace.so"
SIM="${BUILD}/tools/nvas-sim/nvas-sim"
ROWS="${SCRIPT_DIR}/rows"
SETTINGS="${REPO_ROOT}/config/microbench.txt"
WRITER_CONFIG="${REPO_ROOT}/config/trace_v2_writer.txt"

for required in "${MICROBENCH}" "${LISTING}" "${INJECTION}" "${SIM}" "${SETTINGS}" \
                "${WRITER_CONFIG}"; do
    [ -e "${required}" ] || { echo "error: ${required} is not in ${BUILD}" >&2; exit 3; }
done

# NVBit resolves nvdisasm from PATH at load time and reports its absence on the
# traced process's standard output, where it reads as a message from the harness
# rather than from the injection. Checked here, once, so that a PATH without the
# CUDA binaries stops the campaign instead of failing all of it identically.
command -v nvdisasm >/dev/null 2>&1 \
    || { echo "error: nvdisasm is not on PATH; NVBit resolves it at load time and every" >&2
         echo "point would fail identically. Put the CUDA binaries on PATH." >&2
         exit 3; }

mkdir -p "${OUT}" || exit 3
CAMPAIGN="${OUT}/campaign.txt"
: > "${CAMPAIGN}"

# The point list, from the manifests. One line per point: entry, symbol.
POINTS="$(awk '
    /^row\.entry = / { entry = $3 }
    /^launch\.points = / {
        line = $0
        sub(/^launch\.points = /, "", line)
        n = split(line, symbols, ",")
        for (i = 1; i <= n; ++i) {
            gsub(/^[ \t]+|[ \t]+$/, "", symbols[i])
            print entry, symbols[i]
        }
    }
' "${ROWS}"/*.manifest)"

TOTAL=0
TRACED=0
REPLAYED=0

while read -r entry symbol; do
    [ -n "${symbol}" ] || continue
    TOTAL=$((TOTAL + 1))
    stem="${OUT}/${entry}.${symbol}"

    # One container per process, which is what the tool enforces, so one
    # invocation per point. The spool is left where the container goes rather
    # than in the working directory: a run interrupted partway leaves it beside
    # the container it was writing.
    if CUDA_INJECTION64_PATH="${REPO_ROOT}/${INJECTION}" \
       NVTRC_OUT="${stem}.nvtrc" \
       NVTRC_SPOOL="${stem}.spool" \
       NVTRC_V2_CONFIG="${WRITER_CONFIG}" \
       "${MICROBENCH}" --manifests "${ROWS}" --sass "${LISTING}" --config "${SETTINGS}" \
                       --trace "${entry}:${symbol}" --trace-report "${stem}.hw.txt" \
                       > "${stem}.trace.log" 2>&1; then
        TRACED=$((TRACED + 1))
    else
        echo "${entry} ${symbol} trace-failed $(grep -m1 -i 'error\|NVSIM-E\|NVTRC-E' \
            "${stem}.trace.log" | tr -d '\n')" >> "${CAMPAIGN}"
        continue
    fi

    if [ ! -s "${stem}.nvtrc" ]; then
        echo "${entry} ${symbol} no-container the trace run exited 0 and wrote no container" \
            >> "${CAMPAIGN}"
        continue
    fi

    # The region declaration is the trace report the run above just wrote: it
    # names the function and the two byte offsets the measured region lies
    # between, so the replay charges for the same instructions the clock64()
    # difference did.
    if "${SIM}" "${CONFIG_ARGS[@]}" --reader v2 --region "${stem}.hw.txt" \
                --report "${stem}.sim.txt" "${stem}.nvtrc" > "${stem}.sim.log" 2>&1; then
        REPLAYED=$((REPLAYED + 1))
        echo "${entry} ${symbol} ok" >> "${CAMPAIGN}"
    else
        # The reason comes from the report and not from the log. A driver fault
        # is a value the run publishes, so the report holds it whatever the tool
        # printed, and a point that failed before the report exists falls back to
        # the log, which is the only place that reason can be.
        reason="$(sed -n 's/^sim\.region\.fault\.detail = //p;s/^sim\.fault\.detail = //p' \
            "${stem}.sim.txt" 2>/dev/null | grep -v '^none$' | head -1)"
        [ -n "${reason}" ] || reason="$(head -3 "${stem}.sim.log" | tr '\n' ' ')"
        echo "${entry} ${symbol} replay-failed ${reason}" >> "${CAMPAIGN}"
    fi
done <<EOF
${POINTS}
EOF

echo "points ${TOTAL}, traced ${TRACED}, replayed ${REPLAYED}" | tee -a "${CAMPAIGN}"
[ "${REPLAYED}" -eq "${TOTAL}" ]
