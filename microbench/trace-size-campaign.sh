#!/usr/bin/env bash
# The two figures of spec-07 section 7, over the corpus of spec-02 section 12.
#
# Size, per point:
#
#     corpus program under the tracer  ->  <label>.nvtrc
#     counter A, the tracer's own      ->  container bytes and instruction
#                                          records, counted as they are emitted
#     counter B, nvas-size             ->  the file's length from the
#                                          filesystem and the instruction
#                                          records a drain delivered
#
# The two share the format and nothing else, which is what spec-07 section 11
# requires of them: a figure recomputed by an independent counter over the same
# container has to agree, and two counters that shared a count would agree
# vacuously. A point whose counters disagree is written into the table as a
# disagreement and the campaign continues, because which points disagree is the
# result and a script that stopped at the first would report one of them.
#
# Throughput, per point: from the instrumented application starting through the
# reader opening the completed container. Those are two processes here, so the
# end-to-end figure is the sum of the two and both are also reported on their own.
#
# The reader's open includes inversion of the byte-changing stages over the
# whole image. It is reported in its own column rather than folded in. The drain
# that follows is reported separately again and never
# added into the throughput: with the open it is the load and decode cost of
# section 6, which is a property of reading a container and not of writing one.
#
# Nothing here decides whether a figure is good. Per DR-0003 neither figure is a
# gate; what this produces is the figure, the workload, the units and the
# conditions.
#
# Usage: microbench/trace-size-campaign.sh <build-dir> <output-dir> <writer-config>
#                                          <reader-config> [label=program:args]...
#
# With no points named it runs the default list below, which is the irregular
# workload of spec-07 section 4.3 first and GEMM second, plus the repeat sweep
# that separates a container's fixed cost from its marginal cost per record.

set -o nounset
set -o pipefail

if [ "$#" -lt 4 ]; then
    echo "usage: $0 <build-dir> <output-dir> <writer-config> <reader-config> [label=program:args]..." >&2
    exit 2
fi

BUILD="$1"
OUT="$2"
WRITER_CONFIG="$3"
READER_CONFIG="$4"
shift 4

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}" || exit 1

INJECTION="${BUILD}/nvtrc_trace.so"
SIZE="${BUILD}/tools/nvas-size/nvas-size"
CORPUS="${BUILD}/corpus"

for required in "${INJECTION}" "${SIZE}" "${CORPUS}" "${WRITER_CONFIG}" "${READER_CONFIG}"; do
    [ -e "${required}" ] || { echo "error: ${required} is not present" >&2; exit 3; }
done

# NVBit resolves nvdisasm from PATH when it loads and reports its absence on the
# traced process's own output, where it reads as a message from the program.
# Checked once here, for the reason trace-campaign.sh checks it.
command -v nvdisasm >/dev/null 2>&1 \
    || { echo "error: nvdisasm is not on PATH; NVBit resolves it at load time and every" >&2
         echo "point would fail identically. Put the CUDA binaries on PATH." >&2
         exit 3; }

mkdir -p "${OUT}" || exit 3
TABLE="${OUT}/size-campaign.txt"

# The default point list. The irregular workload comes first because spec-07
# section 4.3 requires the figure never be reported for GEMM alone: GEMM's
# instruction mix is regular and its address streams are structured, so it is
# the set the figure looks best on, and a report carrying it alone would be
# reporting the best case as the case.
#
# The repeat sweep is what separates the two parts of a container's size. A
# container holds a header, the static tables of the module and the record
# stream; only the last of those grows with the repeat count, so the difference
# between two points that differ only in repeats divides by the difference in
# records to give the marginal bytes per record, with the fixed part removed.
if [ "$#" -eq 0 ]; then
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
        "divergent-r1=divergent:"
fi

now() { date +%s.%N; }
elapsed() { awk -v a="$1" -v b="$2" 'BEGIN { printf "%.6f", b - a }'; }
ratio() { awk -v a="$1" -v b="$2" 'BEGIN { if (b == 0) printf "undefined"; else printf "%.4f", a / b }'; }

{
    echo "# spec-07 section 7 over $(hostname), $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "# writer selection: ${WRITER_CONFIG}"
    echo "# reader bounds:    ${READER_CONFIG}"
    echo "#"
    echo "# label bytes_A records_A bytes_B records_B agree bytes_per_record \\"
    echo "#   base_seconds app_seconds open_seconds end_to_end_seconds drain_seconds"
} > "${TABLE}"

POINTS=0
AGREED=0

for point in "$@"; do
    label="${point%%=*}"
    rest="${point#*=}"
    program="${rest%%:*}"
    arguments="${rest#*:}"
    [ -n "${label}" ] && [ -n "${program}" ] || { echo "error: cannot read point '${point}'" >&2; exit 2; }

    stem="${OUT}/${label}"
    POINTS=$((POINTS + 1))

    # The same program with nothing injected, first. spec-07 section 7 asks the
    # throughput comparison to be stated in application wall-clock terms as
    # well, and that needs the application's own wall clock: a byte rate says
    # nothing about how much longer a run took, and the two differ by whatever
    # the container costs per instruction.
    base_started="$(now)"
    # shellcheck disable=SC2086
    "${CORPUS}/${program}" ${arguments} > "${stem}.base.log" 2>&1
    base_finished="$(now)"
    base_seconds="$(elapsed "${base_started}" "${base_finished}")"

    # One container per process, which is what the tool enforces. The spool goes
    # beside the container so a run interrupted partway leaves it there rather
    # than in whatever directory the campaign was started from.
    started="$(now)"
    # shellcheck disable=SC2086
    CUDA_INJECTION64_PATH="${REPO_ROOT}/${INJECTION}" \
    NVTRC_OUT="${stem}.nvtrc" \
    NVTRC_SPOOL="${stem}.spool" \
    NVTRC_V2_CONFIG="${WRITER_CONFIG}" \
        "${CORPUS}/${program}" ${arguments} > "${stem}.trace.log" 2>&1
    traced=$?
    finished="$(now)"
    app_seconds="$(elapsed "${started}" "${finished}")"

    if [ "${traced}" -ne 0 ] || [ ! -s "${stem}.nvtrc" ]; then
        echo "${label} trace-failed $(grep -m1 -i 'error\|NVSIM-E\|NVTRC-E' "${stem}.trace.log" \
            | tr -d '\n')" >> "${TABLE}"
        continue
    fi

    # Counter A, read back out of the run's own output. The tracer states the
    # two halves on one line and they are taken from that line together, because
    # a byte count and a record count from different lines of different runs is
    # the mistake this whole campaign is against.
    read -r bytes_a records_a <<EOF
$(sed -n 's/^nvtrc: \([0-9]*\) container bytes over \([0-9]*\) dynamic warp-level instruction records$/\1 \2/p' \
    "${stem}.trace.log" | head -1)
EOF
    if [ -z "${bytes_a:-}" ]; then
        echo "${label} no-counter-a the traced run wrote a container and reported no size line" \
            >> "${TABLE}"
        continue
    fi

    # Counter B. Its open and drain are reported separately by the tool and kept
    # separate here.
    "${SIZE}" --config "${READER_CONFIG}" --reader v2 "${stem}.nvtrc" > "${stem}.size.txt" 2>&1
    if [ "$?" -ne 0 ]; then
        echo "${label} size-failed $(sed -n 's/^detail: //p' "${stem}.size.txt" | head -1)" \
            >> "${TABLE}"
        continue
    fi
    size_field() { sed -n "s/^$1: //p" "${stem}.size.txt" | head -1; }
    bytes_b="$(size_field file_bytes)"
    records_b="$(size_field dynamic_warp_instructions)"
    open_seconds="$(size_field open_seconds | cut -d' ' -f1)"
    drain_seconds="$(size_field drain_seconds | cut -d' ' -f1)"

    if [ "${bytes_a}" = "${bytes_b}" ] && [ "${records_a}" = "${records_b}" ]; then
        agree="yes"
        AGREED=$((AGREED + 1))
    else
        agree="no"
    fi

    end_to_end="$(awk -v a="${app_seconds}" -v b="${open_seconds}" 'BEGIN { printf "%.6f", a + b }')"
    echo "${label} ${bytes_a} ${records_a} ${bytes_b} ${records_b} ${agree}" \
         "$(ratio "${bytes_b}" "${records_b}")" \
         "${base_seconds} ${app_seconds} ${open_seconds} ${end_to_end} ${drain_seconds}" \
         >> "${TABLE}"
done

echo "points ${POINTS}, counters agreed on ${AGREED}" | tee -a "${TABLE}"
[ "${AGREED}" -eq "${POINTS}" ]
