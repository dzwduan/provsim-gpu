#!/usr/bin/env bash

set -o errexit
set -o nounset
set -o pipefail

usage() {
    echo "usage: $0 <output.zip>" >&2
}

if [ "$#" -ne 1 ]; then
    usage
    exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUTPUT="$1"
case "${OUTPUT}" in
    /*) ;;
    *) OUTPUT="$(pwd)/${OUTPUT}" ;;
esac

if [ -e "${OUTPUT}" ]; then
    echo "package-bert-trace-repro: output already exists: ${OUTPUT}" >&2
    exit 2
fi
command -v rsync >/dev/null 2>&1 || {
    echo "package-bert-trace-repro: rsync is not on PATH" >&2
    exit 2
}
command -v zip >/dev/null 2>&1 || {
    echo "package-bert-trace-repro: zip is not on PATH" >&2
    exit 2
}

STAGING="$(mktemp -d)"
trap 'rm -rf "${STAGING}"' EXIT
BUNDLE="${STAGING}/nvarchsim-bert-trace-repro"
mkdir -p "${BUNDLE}"

for path in .gitignore LICENSE CMakeLists.txt cmake config include src tracer tools tests microbench scripts workloads reproduce; do
    rsync -a \
        --exclude-from="${REPO_ROOT}/.gitignore" \
        "${REPO_ROOT}/${path}" "${BUNDLE}/"
done
cp "${REPO_ROOT}/reproduce/bert-trace/README.md" "${BUNDLE}/BERT_TRACE_REPRO.md"

mkdir -p "$(dirname "${OUTPUT}")"
(
    cd "${STAGING}"
    zip -qr "${OUTPUT}" nvarchsim-bert-trace-repro
)
echo "bundle=${OUTPUT}"
