#!/usr/bin/env bash
# The conformance procedure of spec-01 section 7.5 over the traced corpus.
#
# Producer-v4 v2 allocation rows carry metadata that v1 cannot represent. This
# campaign therefore forms the one cross-stage pairing whose decoded static
# table can still be identical:
#
#     null-stage v2 against the shipped stage selection
#
# Capture here is spinloop operand capture, and it is not a setting: a run
# captures operands when the static clause of spec-02 section 7 declared a region
# in the program it traced and that region's release set was found. So this
# script does not choose the pairing, it reads it off the run. Each point is
# traced once and that one run writes three containers, differing only in what
# the writer was told to produce:
#
#     <label>.v1.nvtrc     NVTRC_V2_CONFIG empty, so the tracer writes v1
#     <label>.v2null.nvtrc the Stage 4 selection: block index, three byte-
#                          changing stages null
#     <label>.v2full.nvtrc the shipped all-stages selection
#
# One run and not three, because the procedure compares two encodings and two
# runs are two traces. Where the instruction stream is a property of the run
# rather than of the program those are not the same comparison: the spin loop of
# microbench/rows/spinloop.manifest is such a program -- a waiting warp runs the
# producer's K iterations plus however many more it takes to observe the release
# store -- and three runs of it produce three different streams, which decide
# nothing about an encoding. The encode stage builds the event stream once and
# writes every output from it, so the three containers of a point hold one stream
# by construction and what differs between them is the encoding alone. That is
# also why this campaign no longer re-traces a differing point to ask whether its
# program reproduces itself: the question does not arise, and a difference
# reported here is a difference between encodings.
#
# v2null against v2full is compared for every point. It is the pairing AC-5
# names for a capture-enabled run, and it is a conformance question for every
# run, capture or not: the two differ in stage selection and in nothing else.
#
# The v1 artefact is still written, but it is never paired with producer-v4 v2:
# v1 reserves the allocation-row bytes where v2 carries mapping/page metadata.
# A pair would therefore differ in its decoded static table before operand
# capture was considered. The table states that representational reason; the
# independently drained SpinloopOperand count remains beside it as run data.
#
# Nothing here decides whether a container is good, and nothing is skipped
# quietly. A point that fails to trace leaves its reason in the table and the
# run continues, because which points could not be carried through is the
# result. A run that formed no pair at all exits non-zero: a conformance
# campaign that compared nothing and reported success is the failure the
# procedure exists against.
#
# Usage: microbench/conformance-campaign.sh <build-dir> <output-dir>
#                                           <reader-config> [point]...
#   point   label=program:arguments   a corpus program of spec-02 section 12,
#                                     run from <build-dir>/corpus
#           label=@entry:symbol       a microbench point of spec-07 section 4,
#                                     traced through microbench-run
#
# With no point named it runs both corpora: the Stage 2 list below, which is the
# one trace-size-campaign.sh measures size over, and every Stage 4 point derived
# from the manifests in microbench/rows, so a row added to the acceptance set is
# covered without this script being edited.

set -o nounset
set -o pipefail

if [ "$#" -lt 3 ]; then
    echo "usage: $0 <build-dir> <output-dir> <reader-config> [label=program:args]..." >&2
    echo "       $0 <build-dir> <output-dir> <reader-config> [label=@entry:symbol]..." >&2
    exit 2
fi

BUILD="$1"
OUT="$2"
READER_CONFIG="$3"
shift 3

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}" || exit 1

INJECTION="${BUILD}/nvtrc_trace.so"
CORPUS="${BUILD}/corpus"
COMPARE="${BUILD}/tests/trace/trace_conformance_corpus"
MICROBENCH="${BUILD}/microbench/microbench-run"
LISTING="${BUILD}/microbench/microbench-run.sass"
ROWS="${SCRIPT_DIR}/rows"
SETTINGS="${REPO_ROOT}/config/microbench.txt"
V2_NULL="${REPO_ROOT}/config/trace_v2_writer.txt"
V2_FULL="${REPO_ROOT}/config/trace_v2_stage5.txt"
# The v2 container's independently drained SpinloopOperand count, retained in
# the result table even though it no longer selects a pairing.
SIZE="${BUILD}/tools/nvas-size/nvas-size"

# This corpus-only utility is excluded from the default build; the campaign is
# its only caller and builds it when needed.
cmake --build "${BUILD}" --target trace_conformance_corpus \
    || { echo "error: trace_conformance_corpus did not build" >&2; exit 3; }

for required in "${INJECTION}" "${COMPARE}" "${SIZE}" "${READER_CONFIG}" "${V2_NULL}" \
                "${V2_FULL}"; do
    [ -e "${required}" ] || { echo "error: ${required} is not present" >&2; exit 3; }
done

# NVBit resolves nvdisasm from PATH when it loads and reports its absence on the
# traced process's own output, where it reads as a message from the program.
# Checked once here, for the reason the other two campaigns check it.
command -v nvdisasm >/dev/null 2>&1 \
    || { echo "error: nvdisasm is not on PATH; NVBit resolves it at load time and every" >&2
         echo "point would fail identically. Put the CUDA binaries on PATH." >&2
         exit 3; }

mkdir -p "${OUT}" || exit 3
TABLE="${OUT}/conformance-campaign.txt"

if [ "$#" -eq 0 ]; then
    # Stage 2, spec-02 section 12's corpus. The first ten are the points and the
    # arguments trace-size-campaign.sh measures size over, so the containers this
    # decides conformance for are the containers that figure was taken on.
    # spinloop-r1 is the eleventh and is not in that campaign: it is the only
    # point in either corpus that captures operands, so it is the only point
    # AC-5's capture-on pairing can be discharged on.
    set -- \
        "irregular-r1=irregular:16384 4 1" \
        "irregular-r2=irregular:16384 4 2" \
        "irregular-r4=irregular:16384 4 4" \
        "irregular-r8=irregular:16384 4 8" \
        "gemm-1cta=gemm:--n 1024 --blocks 1 --repeats 1" \
        "gemm-16cta=gemm:--n 256 --blocks 16 --repeats 1" \
        "gemm-32cta=gemm:--n 256 --blocks 32 --repeats 1" \
        "gemm-grid=gemm:--n 256 --repeats 1" \
        "vector_add-r1=vector_add:" \
        "divergent-r1=divergent:" \
        "spinloop-r1=spinloop:"

    # Stage 4, every point of every manifest. Derived rather than written out,
    # for the reason trace-campaign.sh derives it: a row added to the acceptance
    # set of spec-07 section 4 is covered without this script being edited, and
    # a row that is dropped cannot linger in it.
    if [ -e "${MICROBENCH}" ] && [ -e "${LISTING}" ]; then
        while read -r entry symbol; do
            [ -n "${symbol}" ] || continue
            set -- "$@" "${entry}.${symbol}=@${entry}:${symbol}"
        done <<EOF
$(awk '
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
' "${ROWS}"/*.manifest)
EOF
    else
        echo "note: ${MICROBENCH} or its listing is absent, so the Stage 4 points are not in"  \
             "this run" | tee -a "${TABLE}"
    fi
fi

# spec-07 section 3 requires the tracer commit with the figure. The campaign
# runs where the containers can be produced, which is a GPU host the tree was
# synchronised to rather than cloned to, so git there answers nothing; the
# caller states it instead and the record says which of the two it came from.
TRACER_COMMIT="$(git -C "${REPO_ROOT}" rev-parse HEAD 2>/dev/null)"
if [ -n "${TRACER_COMMIT}" ]; then
    TRACER_COMMIT="${TRACER_COMMIT} (read from the repository)"
else
    TRACER_COMMIT="${NVARCHSIM_TRACER_COMMIT:-unknown} (stated by the caller; no repository here)"
fi

{
    echo "# spec-01 section 7.5 over $(hostname), $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "# tracer commit:  ${TRACER_COMMIT}"
    echo "# reader bounds:  ${READER_CONFIG}"
    echo "# null selection: ${V2_NULL}"
    echo "# full selection: ${V2_FULL}"
    echo "#"
    echo "# label operand_events v2null_vs_v2full v1_vs_v2full"
} > "${TABLE}"

# One traced run, writing all three containers of the point -- <stem>.v1.nvtrc,
# <stem>.v2null.nvtrc, <stem>.v2full.nvtrc -- and <stem>.trace.log.
#
# The output an NVTRC_OUT_<n> names is written in v1 unless NVTRC_V2_CONFIG_<n>
# names a stage selection, and the tracer stops looking at the first NVTRC_OUT_<n>
# it does not find. NVTRC_V2_CONFIG is passed empty rather than left out: empty
# and unset both mean v1, and this campaign inherits the caller's environment, so
# stating it is what makes the first container v1 whatever the shell holds.
trace_point() {
    local stem="$1"
    local kind="$2"      # corpus or microbench
    local program="$3"   # a corpus program, or entry:symbol
    local arguments="$4"

    local environment=(CUDA_INJECTION64_PATH="${REPO_ROOT}/${INJECTION}"
                       NVTRC_SPOOL="${stem}.spool"
                       NVTRC_OUT="${stem}.v1.nvtrc" NVTRC_V2_CONFIG=
                       NVTRC_OUT_2="${stem}.v2null.nvtrc" NVTRC_V2_CONFIG_2="${V2_NULL}"
                       NVTRC_OUT_3="${stem}.v2full.nvtrc" NVTRC_V2_CONFIG_3="${V2_FULL}")

    if [ "${kind}" = "microbench" ]; then
        env "${environment[@]}" \
            "${MICROBENCH}" --manifests "${ROWS}" --sass "${LISTING}" --config "${SETTINGS}" \
                            --trace "${program}" --trace-report "${stem}.hw.txt" \
            > "${stem}.trace.log" 2>&1
    else
        # shellcheck disable=SC2086
        env "${environment[@]}" "${CORPUS}/${program}" ${arguments} > "${stem}.trace.log" 2>&1
    fi
    [ -s "${stem}.v1.nvtrc" ] && [ -s "${stem}.v2null.nvtrc" ] && [ -s "${stem}.v2full.nvtrc" ]
}

POINTS=0
PAIRS=0
CONFORMING=0
FAILED_POINTS=0

for point in "$@"; do
    label="${point%%=*}"
    rest="${point#*=}"
    program="${rest%%:*}"
    arguments="${rest#*:}"
    [ -n "${label}" ] && [ -n "${program}" ] \
        || { echo "error: cannot read point '${point}'" >&2; exit 2; }

    kind="corpus"
    if [ "${program#@}" != "${program}" ]; then
        kind="microbench"
        program="${program#@}:${arguments}"
        arguments=""
    fi

    stem="${OUT}/${label}"
    POINTS=$((POINTS + 1))

    if ! trace_point "${stem}" "${kind}" "${program}" "${arguments}"; then
        echo "${label} trace-failed $(grep -m1 -i 'error\|NVSIM-E\|NVTRC-E' \
            "${stem}.trace.log" | tr -d '\n')" >> "${TABLE}"
        FAILED_POINTS=$((FAILED_POINTS + 1))
        continue
    fi

    # The tracer's own output reports the operand records it captured and the
    # ones narrowing dropped. This is the number the v2 container actually holds,
    # counted by the independent nvas-size drain and retained in the table even
    # though producer-v4 allocation metadata already prevents a v1/v2 pair.
    operand_events="$("${SIZE}" --config "${READER_CONFIG}" \
        --reader v2 "${stem}.v2full.nvtrc" 2>/dev/null \
        | sed -n 's/^spinloop_operand_events: //p' | head -1)"
    [ -n "${operand_events}" ] || operand_events="unknown"

    arguments_for_compare=(v2 "${stem}.v2null.nvtrc" v2 "${stem}.v2full.nvtrc")
    # Producer v4 carries allocation mapping/page metadata in the v2 allocation
    # row. v1 reserves those bytes and therefore cannot be another encoding of
    # that static table, even when this point captured no spinloop operands.
    v1_pair="not-formed-v2-allocation-metadata"

    "${COMPARE}" "${READER_CONFIG}" "${arguments_for_compare[@]}" \
        > "${stem}.conformance.txt" 2>&1
    verdicts="$(grep -c ' verdict: conforms$' "${stem}.conformance.txt")"
    formed=$((${#arguments_for_compare[@]} / 4))

    PAIRS=$((PAIRS + formed))
    CONFORMING=$((CONFORMING + verdicts))

    verdict_of() { sed -n "s/^pair $1 verdict: //p" "${stem}.conformance.txt" | head -1; }
    null_full="$(verdict_of 1)"
    [ -n "${null_full}" ] || null_full="no-verdict"
    echo "${label} ${operand_events} ${null_full} ${v1_pair}" >> "${TABLE}"
done

echo "points ${POINTS}, points that could not be traced ${FAILED_POINTS}," \
     "pairs ${PAIRS}, conforming ${CONFORMING}" | tee -a "${TABLE}"

# A campaign that formed no pair is not a pass. Neither is one whose pairs did
# not all conform, and neither is one that could not trace a point: all three
# are results, and the exit status says so rather than the caller having to read
# the table to find out.
[ "${PAIRS}" -gt 0 ] && [ "${CONFORMING}" -eq "${PAIRS}" ] && [ "${FAILED_POINTS}" -eq 0 ]
