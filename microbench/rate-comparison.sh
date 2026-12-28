#!/usr/bin/env bash
# The simulation-rate comparison of spec-07 section 6, run on one host against
# Accel-Sim.
#
# Section 6 fixes the conditions and this script is what holds them:
#
#   same host            both simulators run here, one after the other, and
#                        nothing else measures while this runs
#   same trace content   both consume the same kernel of the same binary, and
#                        the two instruction counts are printed side by side so
#                        what differs is a number and not a claim
#   single thread        gpgpu-sim's trace-driven core is one thread and nvas-sim
#                        is one thread; neither is asked for more
#   one SM               the gpgpusim.config handed in is a one-cluster,
#                        one-core-per-cluster configuration, and nvas-sim
#                        replays the first CTA it sees onto one SM
#   warm, repeated       the first run of each side is discarded and the rest
#                        are kept; the spread of the kept runs is printed
#   both rates stated    in warp-instructions per second, each with its own
#                        numerator and denominator. Never a ratio: a ratio of two
#                        rates over two instruction mixes reads as a property of
#                        the simulators when it is a property of the workload
#                        too.
#
# Both sides replay the whole kernel. This is what "same trace content" above
# requires and it is not what this script did before: nvas-sim was given
# --region <point>.hw.txt, so it replayed only the interval between the two
# clock reads the microbench row declares, while Accel-Sim replayed the kernel
# from its first instruction. Two simulators consuming two different instruction
# sequences produce two rates that are not comparable, whatever share of one
# sequence the other covers, so the slice is gone and nvas-sim now replays the
# container as it stands. The two counts are still printed side by side and
# still need not be equal: they are produced by two tracers over the same kernel
# and each counts what its own instrumentation saw.
#
# The row report <point>.hw.txt is no longer read here. It remains what
# trace-campaign.sh writes beside the container and what the accuracy campaign
# compares against; it is a hardware measurement and not a replay bound.
#
# Accel-Sim's trace reader dispatches on the -binary version header field and its
# table ends at 86; this corpus is sm_89 and this project's tracer decodes sm_89
# control bits only, so neither side can be moved to the other's architecture.
# What this script does instead is rewrite that one header field from 89 to 86 in
# its own copy of the trace, which leaves the Accel-Sim checkout and the recorded
# trace untouched and is disclosed in the table it writes. The instruction stream
# below the header is unchanged and Accel-Sim reports no unsupported opcode on
# it.
#
# Usage: microbench/rate-comparison.sh <build-dir> <output-dir> <accel-sim-root>
#                                      <gpgpusim-config> <trace-config> <repeats>
#                                      <point>...
#
#   <point>  entry.symbol, as microbench/trace-campaign.sh names its outputs. The
#            container is read from <output-dir>/<point>.nvtrc, so this runs
#            after that campaign and over the containers it wrote.

set -o nounset
set -o pipefail

if [ "$#" -lt 7 ]; then
    echo "usage: $0 <build-dir> <output-dir> <accel-sim-root> <gpgpusim-config>" >&2
    echo "          <trace-config> <repeats> <point>..." >&2
    exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BUILD="$(cd "$1" 2>/dev/null && pwd)" || { echo "error: no build directory at $1" >&2; exit 3; }
mkdir -p "$2" || exit 3
OUT="$(cd "$2" && pwd)"
ACCELSIM="$(cd "$3" 2>/dev/null && pwd)" || { echo "error: no checkout at $3" >&2; exit 3; }
REPEATS="$6"

# gpgpu-sim's shared objects are not on the default search path and accel-sim.out
# is linked against them, so the environment the framework publishes is sourced
# here. It also sets ACCELSIM_ROOT and ACCELSIM_CONFIG, which name the binary
# built from the checkout being compared against.
#
# It is sourced before this script names anything of its own. A sourced script
# runs in this shell, and gpgpu-sim's own setup_environment.sh -- which the
# Accel-Sim one sources in turn -- exports GPGPUSIM_CONFIG and reads the
# positional parameters, so any name this script held would be a name that
# checkout could overwrite. The parameters are therefore cleared for the
# duration, the unset check is lifted for it, and both are restored below.
saved_one_sm_config="$4"
saved_trace_config="$5"
saved_points=("${@:7}")
set --
set +o nounset
cd "${ACCELSIM}" || exit 3
# shellcheck disable=SC1091
. ./gpu-simulator/setup_environment.sh > /dev/null 2>&1
set -o nounset
ACCELSIM_BIN="${ACCELSIM_ROOT:-}/bin/${ACCELSIM_CONFIG:-}/accel-sim.out"
[ -x "${ACCELSIM_BIN}" ] || { echo "error: no accel-sim.out at ${ACCELSIM_BIN}; the checkout at" \
                                   "${ACCELSIM} has not been built" >&2; exit 3; }
ONE_SM_CONFIG="${saved_one_sm_config}"
TRACE_CONFIG="${saved_trace_config}"
set -- "${saved_points[@]}"

cd "${REPO_ROOT}" || exit 1

SIM="${BUILD}/tools/nvas-sim/nvas-sim"
MICROBENCH="${BUILD}/microbench/microbench-run"
LISTING="${BUILD}/microbench/microbench-run.sass"
ROWS="${SCRIPT_DIR}/rows"
SETTINGS="${REPO_ROOT}/config/microbench.txt"
TRACER="${ACCELSIM}/util/tracer_nvbit/tracer_tool/tracer_tool.so"
POST="${ACCELSIM}/util/tracer_nvbit/tracer_tool/traces-processing/post-traces-processing"

for required in "${SIM}" "${MICROBENCH}" "${LISTING}" "${SETTINGS}" "${TRACER}" "${POST}" \
                "${ONE_SM_CONFIG}" "${TRACE_CONFIG}"; do
    [ -e "${required}" ] || { echo "error: ${required} is not present" >&2; exit 3; }
done
[ "${REPEATS}" -ge 2 ] || { echo "error: repeats is ${REPEATS} and the first run is discarded," \
                                 "so fewer than two leaves nothing" >&2; exit 2; }

command -v nvdisasm >/dev/null 2>&1 \
    || { echo "error: nvdisasm is not on PATH; NVBit resolves it at load time" >&2; exit 3; }

# The composition nvas-sim replays under: the one the Stage 4 campaign used,
# plus one file. The rate being measured has to be the rate of the model the
# report describes and not of some other selection of it.
#
# config/run_whole_kernel_atomic.txt is the addition and it is here because the
# slice changed. Every container this corpus produces holds one ATOMG record
# outside the declared region, so the region-sliced replay this script used to
# run never reached it; a whole-kernel replay does, and the section 4 table
# ships no atomic row. That file supplies one, tagged assumed, and its header
# states what the number is worth. It cannot move this measurement -- one record
# in tens of thousands, and the quantity is simulator throughput -- but it is
# composed rather than defaulted so the report can say who supplied it.
CONFIG_ARGS=()
for config in config/target_rtx4090.txt \
              config/memory_structure.txt config/memory_latency.txt config/sm_core.txt \
              config/sm_replay.txt config/tensor_pipe.txt config/run_sm89_stage4.txt \
              config/run_whole_kernel_atomic.txt config/trace_reader.txt; do
    [ -f "${config}" ] || { echo "error: no configuration file at ${config}" >&2; exit 3; }
    CONFIG_ARGS+=(--config "${config}")
done

TABLE="${OUT}/rate-comparison.txt"

now() { date +%s.%N; }
elapsed() { awk -v a="$1" -v b="$2" 'BEGIN { printf "%.6f", b - a }'; }

# Mean and spread of the kept runs, read from standard input, one run per line.
# The spread is the population standard deviation and the two extremes, all three
# printed: section 6 asks for dispersion, and a standard deviation alone hides
# the single slow run that a minimum and a maximum show.
summarise() {
    awk '{ n += 1; s += $1; q += $1 * $1
           if (n == 1 || $1 < lo) lo = $1
           if (n == 1 || $1 > hi) hi = $1 }
         END { if (n == 0) { print "0 0 0 0 0"; exit }
               mean = s / n
               var = q / n - mean * mean
               if (var < 0) var = 0
               printf "%d %.1f %.1f %.1f %.1f", n, mean, sqrt(var), lo, hi }'
}

{
    echo "# spec-07 section 6 over $(hostname), $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "# nvarchsim commit: $(git -C "${REPO_ROOT}" rev-parse HEAD 2>/dev/null || \
                                echo "not a checkout here; pin it from where this tree was built")"
    echo "# accel-sim root:   ${ACCELSIM}"
    echo "# gpgpusim config:  ${ONE_SM_CONFIG}"
    echo "# trace config:     ${TRACE_CONFIG}"
    echo "# repeats:          ${REPEATS}, of which the first is discarded"
    echo "# slice:            whole kernel on both sides; nvas-sim is given no --region"
    echo "# The nvas-sim composition includes config/run_whole_kernel_atomic.txt, which"
    echo "# supplies the one section 4 row a whole-kernel replay of this corpus needs and"
    echo "# the layer file withholds. It is tagged assumed and cannot move this figure."
    echo "# The Accel-Sim side reads a copy of its own trace whose -binary version"
    echo "# header field is rewritten from 89 to 86. Nothing else in the trace is"
    echo "# altered and the Accel-Sim checkout is not altered at all."
    echo "#"
    echo "# point side warp_instructions kept mean_rate stddev min max"
    echo "#   rate is warp-instructions per second"
} > "${TABLE}"

for point in "$@"; do
    stem="${OUT}/${point}"
    if [ ! -s "${stem}.nvtrc" ]; then
        echo "${point} skipped no container at ${stem}.nvtrc" >> "${TABLE}"
        continue
    fi
    entry="${point%%.*}"
    symbol="${point#*.}"

    # This project's side. The container is opened once per run, as a user of the
    # tool would; the open is reported by the tool on its own line, so the load is
    # beside the rate and not inside it.
    ours=""
    ours_rows=0
    ours_open=""
    for run in $(seq 1 "${REPEATS}"); do
        "${SIM}" "${CONFIG_ARGS[@]}" --reader v2 --report "${stem}.rate.txt" \
                 "${stem}.nvtrc" > "${stem}.rate.log" 2>&1
        rows="$(sed -n 's/^delivery.rows_delivered = //p' "${stem}.rate.txt")"
        seconds="$(sed -n 's/^sim.elapsed.run_seconds = //p' "${stem}.rate.txt")"
        open="$(sed -n 's/^sim.elapsed.open_seconds = //p' "${stem}.rate.txt")"
        [ -n "${rows}" ] && [ -n "${seconds}" ] || { rows=0; seconds=1; }
        if [ "${run}" -gt 1 ]; then
            ours="${ours}$(awk -v r="${rows}" -v s="${seconds}" 'BEGIN { printf "%.6f", r / s }')
"
            ours_rows="${rows}"
            ours_open="${ours_open}${open} "
        fi
    done
    echo "${point} nvarchsim ${ours_rows} $(printf '%s' "${ours}" | summarise)" >> "${TABLE}"
    echo "${point} nvarchsim-open-seconds ${ours_open}" >> "${TABLE}"

    # Accel-Sim's side. The trace is taken once and replayed as many times as this
    # project's container is: what is compared is two simulators reading a trace
    # they already have, and tracing inside the loop would put one tracer's cost
    # into one simulator's rate.
    traces="${stem}.as"
    rm -rf "${traces}"
    mkdir -p "${traces}/run" || exit 3
    if ! (cd "${traces}" && LD_PRELOAD="${TRACER}" EXCLUDE_PRED_OFF=0 TOOL_COMPRESS=0 \
            TRACE_FILE_COMPRESS=0 \
            "${MICROBENCH}" --manifests "${ROWS}" --sass "${LISTING}" --config "${SETTINGS}" \
                --trace "${entry}:${symbol}" --trace-report "${traces}/hw.txt" \
                > "${traces}/trace.log" 2>&1); then
        echo "${point} accel-sim trace-failed $(tail -1 "${traces}/trace.log")" >> "${TABLE}"
        continue
    fi

    listing="$(ls "${traces}"/traces/kernelslist_ctx_* 2>/dev/null | head -1)"
    if [ -z "${listing}" ]; then
        echo "${point} accel-sim no-trace the tracer wrote no kernel list" >> "${TABLE}"
        continue
    fi
    # The one header field, in this copy only. sm_89 is what the corpus is built
    # for and what this project's tracer decodes; 86 is the highest Accel-Sim's
    # dispatch admits.
    sed -i 's/^-binary version = 89$/-binary version = 86/' "${traces}"/traces/*.trace
    "${POST}" "${listing}" > "${traces}/post.log" 2>&1
    kernels="${traces}/traces/kernelslist.g"
    [ -s "${kernels}" ] || { echo "${point} accel-sim post-failed $(tail -1 "${traces}/post.log")" \
                                  >> "${TABLE}"; continue; }

    run_dir="${traces}/run"
    cp "${ONE_SM_CONFIG}" "${run_dir}/gpgpusim.config" || exit 3
    for extra in "$(dirname "${ONE_SM_CONFIG}")"/*.icnt; do
        [ -e "${extra}" ] && cp "${extra}" "${run_dir}/"
    done

    theirs=""
    theirs_rows=0
    theirs_reported=""
    for run in $(seq 1 "${REPEATS}"); do
        started="$(now)"
        (cd "${run_dir}" && "${ACCELSIM_BIN}" -trace "${kernels}" -config gpgpusim.config \
            -config "${TRACE_CONFIG}" > "${run_dir}/run.log" 2>&1)
        finished="$(now)"
        seconds="$(elapsed "${started}" "${finished}")"
        rows="$(sed -n 's/^gpgpu_n_tot_w_icount = //p' "${run_dir}/run.log" | tail -1)"
        reported="$(sed -n 's/^gpgpu_simulation_time = //p' "${run_dir}/run.log" | tail -1)"
        [ -n "${rows}" ] || { rows=0; seconds=1; }
        if [ "${run}" -gt 1 ]; then
            theirs="${theirs}$(awk -v r="${rows}" -v s="${seconds}" 'BEGIN { printf "%.6f", r / s }')
"
            theirs_rows="${rows}"
            theirs_reported="${theirs_reported}[${reported}] "
        fi
    done
    echo "${point} accel-sim ${theirs_rows} $(printf '%s' "${theirs}" | summarise)" >> "${TABLE}"
    echo "${point} accel-sim-reported-simulation-time ${theirs_reported}" >> "${TABLE}"

    # What the two counts differ by, per point. Both replay the whole kernel, so
    # what is left is the difference between two instrumentations of it: which
    # instructions each tracer records and how each simulator counts what it
    # replayed. The quotient is printed so that difference is visible as a
    # number rather than assumed to be zero.
    echo "${point} content ${ours_rows} of ${theirs_rows} warp instructions," \
         "$(awk -v a="${ours_rows}" -v b="${theirs_rows}" \
                'BEGIN { if (b == 0) print "undefined"; else printf "%.4f", a / b }')" \
         "of the kernel" >> "${TABLE}"
done

cat "${TABLE}"
