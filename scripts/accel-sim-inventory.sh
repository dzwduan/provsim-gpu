#!/usr/bin/env bash
# Record what the Accel-Sim baseline checkout on the remote GPU host actually is.
#
# DR-0004 settled which directory is the baseline and then said, in as many
# words, that the directory had not been inspected: what its uncommitted changes
# were, whether it had been built, and what sat beside it were all unknown, and a
# baseline whose local state is unknown is not a baseline. This script is that
# inspection. It reads; it changes nothing on either machine.
#
# It is an inventory and not a baseline run. Nothing here builds Accel-Sim, runs
# it, or compares anything against it. The record says what is on disk, which is
# the prerequisite for a comparison and not the comparison itself. DR-0010 states
# what a functional baseline would additionally require.
#
# The hard part is not reading the fields. It is being certain they came from the
# checkout that was asked for. The remote machine can contain the framework,
# its workload-source repository, and linked worktrees at the same time. A path
# that lands on any other tree yields a complete, plausible, wrong record. The
# remote side therefore reports where the path resolved and where the
# repository's common directory is, and the classification below refuses
# anything that is not the requested main working tree.
#
#   exit 2  the arguments are wrong
#   exit 3  environment failure: the host was unreachable, the session dropped,
#           git is not installed, or the checkout could not name its own
#           revision. None of these is a fact about the baseline.
#   exit 4  the named checkout is not on the machine. The recorded path no longer
#           describes the host and must be re-derived, not quietly re-pointed.
#   exit 5  the named path exists but is not the canonical checkout: it is a
#           linked worktree, a directory inside one, or not a checkout at all.
#           This is the failure the script is mainly built to produce.
#
# Usage: scripts/accel-sim-inventory.sh [--ssh-host HOST] --checkout PATH
#                                       [--output FILE]

set -o nounset
set -o pipefail

SSH_HOST="${NVARCHSIM_REMOTE_HOST:-}"
CHECKOUT=""
OUTPUT=""

usage() {
    echo "usage: $0 [--ssh-host HOST] --checkout PATH [--output FILE]" >&2
}

require_value() {
    if [ -z "$2" ]; then
        echo "error: $1 requires a value" >&2
        usage
        exit 2
    fi
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --ssh-host) require_value "$1" "${2:-}"; SSH_HOST="$2"; shift 2 ;;
        --checkout) require_value "$1" "${2:-}"; CHECKOUT="$2"; shift 2 ;;
        --output)   require_value "$1" "${2:-}"; OUTPUT="$2"; shift 2 ;;
        *)
            echo "error: unrecognised argument '$1'" >&2
            usage
            exit 2
            ;;
    esac
done

require_value "--ssh-host or NVARCHSIM_REMOTE_HOST" "${SSH_HOST}"
require_value "--checkout" "${CHECKOUT}"
case "${CHECKOUT}" in
    /*) ;;
    *)
        echo "error: --checkout must be an absolute path, not '${CHECKOUT}'" >&2
        echo "a relative path is resolved against whatever directory the remote shell" >&2
        echo "happens to start in, which is not something this record could report" >&2
        exit 2
        ;;
esac

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}" || exit 1

RECORD="${OUTPUT:-${REPO_ROOT}/output/accel-sim-inventory.txt}"

# The path the built simulator takes inside an Accel-Sim checkout. Its presence
# is part of the inventory: a tree that has never been built is a different
# handoff from one that has.
SIMULATOR_BINARY="gpu-simulator/bin/release/accel-sim.out"

SSH_OPTIONS=(-o BatchMode=yes -o ConnectTimeout=20)

environment_failure() {
    echo "environment failure: $1" >&2
    echo "this says nothing about the state of the baseline checkout, so no inventory" >&2
    echo "record is left behind" >&2
    exit 3
}

# As with the build lane: the record must never outlive the run that produced it,
# because a stale inventory reads exactly like a fresh one.
rm -f "${RECORD}"

command -v ssh >/dev/null 2>&1 || environment_failure "ssh is not on PATH locally"

ssh "${SSH_OPTIONS[@]}" "${SSH_HOST}" true >/dev/null 2>&1 \
    || environment_failure "cannot open an ssh session to ${SSH_HOST}"

# The remote side observes and reports; it never decides. It always exits 0
# itself, so a non-zero status from this ssh call belongs to the transport, and
# every line it emits is prefixed so that shell profile chatter cannot be read as
# an observation.
build_remote_probe() {
    printf 'CHECKOUT=%q\nSIMULATOR_BINARY=%q\n' "${CHECKOUT}" "${SIMULATOR_BINARY}"
    cat <<'PROBE'
set -u
echo "NVARCHSIM-ACCELSIM begin"
finish() { echo "NVARCHSIM-ACCELSIM end"; exit 0; }
report() { echo "NVARCHSIM-ACCELSIM $*"; }

[ -d "${CHECKOUT}" ] || {
    report "fault checkout-absent ${CHECKOUT}"
    finish
}
command -v git >/dev/null 2>&1 || {
    report "fault git-missing git"
    finish
}

# Where the path actually landed, and which repository owns it. The caller
# compares these against what it asked for; reporting them separately is what
# makes "this is a linked worktree" and "this is a subdirectory" different
# answers rather than one shrug.
# Each reading below captures git's exit status on its own line rather than
# folding it into the value with `|| true`. The two are not the same question. A
# git that fails while still writing something to standard output — a warning it
# chose not to send to standard error, a partial answer before it gave up —
# leaves a non-empty variable, and a test for non-emptiness then reads the
# failure as an answer. Every reading here therefore asks whether the command
# succeeded, and only then asks what it said.
if ! TOPLEVEL="$(git -C "${CHECKOUT}" rev-parse --show-toplevel 2>/dev/null)"; then
    report "fault not-a-git-checkout ${CHECKOUT}"
    finish
fi
[ -n "${TOPLEVEL}" ] || {
    report "fault empty-toplevel ${CHECKOUT}"
    finish
}
if ! COMMON_DIR_RAW="$(cd "${CHECKOUT}" && git rev-parse --git-common-dir 2>/dev/null)" ||
   [ -z "${COMMON_DIR_RAW}" ]; then
    report "fault no-common-directory ${CHECKOUT}"
    finish
fi
# Resolving the path git named is a separate operation with its own way of
# failing, so it gets its own status. Nesting it inside the substitution above
# discarded git's status entirely: readlink's became the only one visible.
if ! COMMON_DIR="$(cd "${CHECKOUT}" && readlink -f "${COMMON_DIR_RAW}" 2>/dev/null)" ||
   [ -z "${COMMON_DIR}" ]; then
    report "fault common-directory-unresolvable ${CHECKOUT}"
    finish
fi
report "requested-path ${CHECKOUT}"
report "toplevel ${TOPLEVEL}"
report "common-directory ${COMMON_DIR}"

# A revision is written down only if it looks like one. Success and non-emptiness
# together still admit any string git chose to print, and the record's whole
# purpose is that the field identifies a commit. Both object-name widths git
# uses are accepted; anything else is an unfinished reading.
looks_like_a_revision() {
    case "$1" in
        *[!0-9a-f]*) return 1 ;;
    esac
    [ ${#1} -eq 40 ] || [ ${#1} -eq 64 ]
}

if ! REVISION="$(git -C "${TOPLEVEL}" rev-parse HEAD 2>/dev/null)"; then
    report "fault no-revision ${TOPLEVEL}"
    finish
fi
looks_like_a_revision "${REVISION}" || {
    report "fault unverified-revision ${TOPLEVEL}"
    finish
}
report "revision ${REVISION}"

# git prints the word HEAD, and exits zero, when the checkout is genuinely
# detached. Substituting that word on failure instead made a git that could not
# answer indistinguishable from a checkout that answered "detached".
if ! BRANCH_NAME="$(git -C "${TOPLEVEL}" rev-parse --abbrev-ref HEAD 2>/dev/null)" ||
   [ -z "${BRANCH_NAME}" ]; then
    report "fault branch-unreadable ${TOPLEVEL}"
    finish
fi
report "branch ${BRANCH_NAME}"

# Dirty state is reported as the porcelain lines themselves, not as a count. A
# count cannot distinguish an edited source file from an untracked directory
# holding dozens of unrelated worktrees, and on this checkout that is exactly the
# difference.
#
# The status command's own exit is read rather than discarded. Empty output means
# "nothing is modified" only if the command succeeded; if it failed, empty output
# means nothing at all. Treating the two the same made an unreadable index report
# as a clean checkout, which is the most reassuring sentence this file can
# contain and the one least able to be checked.
if ! PORCELAIN="$(git -C "${TOPLEVEL}" status --porcelain 2>/dev/null)"; then
    report "fault status-unreadable ${TOPLEVEL}"
    finish
fi
if [ -z "${PORCELAIN}" ]; then
    report "dirty-state clean"
else
    report "dirty-state modified"
    printf '%s\n' "${PORCELAIN}" | sed 's/^/NVARCHSIM-ACCELSIM dirty| /'
fi

report "simulator-binary ${SIMULATOR_BINARY}"
if [ -f "${TOPLEVEL}/${SIMULATOR_BINARY}" ]; then
    report "binary-present yes"
else
    report "binary-present no"
fi

# Membership in the sibling enumeration comes from git's own registry. The
# earlier version matched "${CHECKOUT}"-wt-* instead, which enumerates whatever
# happens to be named that way and omits whatever is not. On a shared machine the
# naming convention is somebody else's habit, so a worktree registered under any
# other name would have been absent from a record that claimed to enumerate them,
# and absent in the one way a reader cannot see.
if ! WORKTREE_LIST="$(git -C "${TOPLEVEL}" worktree list --porcelain 2>/dev/null)"; then
    report "fault worktree-list-unreadable ${TOPLEVEL}"
    finish
fi

TOPLEVEL_REAL="$(readlink -f "${TOPLEVEL}" 2>/dev/null || printf '%s' "${TOPLEVEL}")"
PARENT_REAL="$(dirname "${TOPLEVEL_REAL}")"
REGISTERED=""
SIBLING_COUNT=0
NESTED_COUNT=0
OTHER_COUNT=0
REGISTERED_COUNT=0

# Every registered worktree lands in exactly one of three places: beside the
# checkout, inside it, or somewhere else entirely. Counting all three, rather than
# reporting one and dropping the rest, is what makes a silent omission impossible
# to express: the caller adds the three counts and the canonical tree back up and
# requires the total git reported.
while IFS= read -r worktree_path; do
    [ -n "${worktree_path}" ] || continue
    REGISTERED_COUNT=$((REGISTERED_COUNT + 1))
    resolved="$(readlink -f "${worktree_path}" 2>/dev/null || printf '%s' "${worktree_path}")"
    REGISTERED="${REGISTERED}${resolved}
"
    [ "${resolved}" != "${TOPLEVEL_REAL}" ] || continue

    # Worktrees inside the checkout are counted and not listed: they are the
    # working state of unrelated work, they turn over faster than a checked-in
    # record can track, and none of them is a baseline. The count is here because
    # several of them carry their own built simulator, so "a built accel-sim.out
    # exists under this path" is ambiguous without it.
    case "${resolved}" in
        "${TOPLEVEL_REAL}"/*)
            NESTED_COUNT=$((NESTED_COUNT + 1))
            continue
            ;;
    esac
    if [ "$(dirname "${resolved}")" != "${PARENT_REAL}" ]; then
        OTHER_COUNT=$((OTHER_COUNT + 1))
        continue
    fi

    # A sibling that cannot name a revision is not written down as one. The whole
    # point of enumerating siblings is that each is a checkout at some revision
    # that is not the baseline's; an entry carrying a placeholder where that
    # revision belongs states the risk without measuring it, and reads in the
    # record exactly like an entry that was checked.
    if ! sibling_revision="$(git -C "${resolved}" rev-parse HEAD 2>/dev/null)"; then
        report "fault sibling-revision-unreadable ${resolved}"
        finish
    fi
    if ! looks_like_a_revision "${sibling_revision}"; then
        report "fault sibling-revision-unverified ${resolved}"
        finish
    fi
    if ! sibling_branch="$(git -C "${resolved}" rev-parse --abbrev-ref HEAD 2>/dev/null)" ||
       [ -z "${sibling_branch}" ]; then
        report "fault sibling-branch-unreadable ${resolved}"
        finish
    fi
    report "sibling| ${resolved} ${sibling_revision} ${sibling_branch}"
    SIBLING_COUNT=$((SIBLING_COUNT + 1))
done < <(printf '%s\n' "${WORKTREE_LIST}" | sed -n 's/^worktree //p')

report "registered-worktree-count ${REGISTERED_COUNT}"
report "sibling-worktree-count ${SIBLING_COUNT}"
report "nested-worktree-count ${NESTED_COUNT}"
report "other-worktree-count ${OTHER_COUNT}"

# Directories beside the checkout whose names follow the worktree convention but
# which git does not register as worktrees. They are deliberately not part of the
# enumeration above, because a name is not membership — but dropping them
# entirely would discard the observation that a path a reader could mistake for
# the baseline exists at all, which is the confusion this whole script is for.
for candidate in "${CHECKOUT}"-wt-*; do
    [ -e "${candidate}" ] || continue
    candidate_real="$(readlink -f "${candidate}" 2>/dev/null || printf '%s' "${candidate}")"
    printf '%s' "${REGISTERED}" | grep -Fxq "${candidate_real}" && continue
    report "unregistered-lookalike| ${candidate_real}"
done
finish
PROBE
}

echo "==> inventorying ${SSH_HOST}:${CHECKOUT}"
PROBE_OUTPUT="$(build_remote_probe | ssh "${SSH_OPTIONS[@]}" "${SSH_HOST}" bash -s 2>&1)"
PROBE_STATUS=$?

field() { printf '%s\n' "${PROBE_OUTPUT}" | sed -n "s/^NVARCHSIM-ACCELSIM $1 //p" | head -1; }
block() { printf '%s\n' "${PROBE_OUTPUT}" | sed -n "s/^NVARCHSIM-ACCELSIM $1| //p"; }

printf '%s\n' "${PROBE_OUTPUT}" | grep -qx 'NVARCHSIM-ACCELSIM begin' \
    || environment_failure "the remote probe produced no output on ${SSH_HOST}"
printf '%s\n' "${PROBE_OUTPUT}" | grep -qx 'NVARCHSIM-ACCELSIM end' \
    || environment_failure "the remote probe did not run to completion on ${SSH_HOST}; \
the connection was lost partway through"
[ "${PROBE_STATUS}" -eq 0 ] || environment_failure "the remote probe reported a complete result, \
but ssh to ${SSH_HOST} exited ${PROBE_STATUS}; the probe always exits 0 itself, so the session \
failed and its output is not an observation"

REQUESTED_PATH="$(field requested-path)"
TOPLEVEL="$(field toplevel)"
COMMON_DIRECTORY="$(field common-directory)"

# Three ways the path can be something other than the canonical checkout, kept
# apart because they are different mistakes. Carrying no git metadata means the
# path was never a checkout. Landing inside one means the path was too deep.
# Landing on a tree whose repository lives elsewhere means the path was a linked
# worktree — a complete, healthy checkout at a revision that is not the
# baseline's, which is the one that would go unnoticed.
not_the_canonical_checkout() {
    echo "the path is not the canonical Accel-Sim checkout: $1" >&2
    echo "requested:           ${CHECKOUT}" >&2
    echo "resolved to:         ${TOPLEVEL:-nothing was reported}" >&2
    echo "repository owned by: ${COMMON_DIRECTORY:-nothing was reported}" >&2
    echo "DR-0004 names one directory as the baseline and rules out everything" >&2
    echo "around it. The refusal is here rather than in the reader's judgement" >&2
    echo "because a record taken from the wrong tree looks entirely healthy: it" >&2
    echo "has a revision, a branch, a status, and often a built simulator too." >&2
    exit 5
}

FAULT="$(field fault)"
case "${FAULT}" in
    "") ;;
    checkout-absent*)
        echo "the recorded baseline checkout is not on ${SSH_HOST}: ${CHECKOUT}" >&2
        echo "DR-0004 names this path. A path that is no longer there has to be" >&2
        echo "re-derived and the decision record amended, not silently re-pointed" >&2
        echo "at whichever directory happens to be nearby." >&2
        exit 4
        ;;
    not-a-git-checkout*)
        not_the_canonical_checkout "it carries no git metadata, so it is not a checkout at all"
        ;;
    no-common-directory*)
        not_the_canonical_checkout "git would not say which repository owns it"
        ;;
    empty-toplevel*)
        not_the_canonical_checkout "git read it and named no working tree root, which is what a \
bare repository is"
        ;;
    common-directory-unresolvable*)
        environment_failure "git named a repository directory that could not be resolved on \
${SSH_HOST}. The reading was cut short rather than answered"
        ;;
    no-revision*)
        environment_failure "git could not name the checkout's revision on ${SSH_HOST}: \
${FAULT#no-revision }. The revision is what the record identifies the baseline by"
        ;;
    unverified-revision*)
        environment_failure "git answered with something that is not an object name when asked \
for the checkout's revision on ${SSH_HOST}: ${FAULT#unverified-revision }. A field that only \
looks filled in is worse than one that is missing"
        ;;
    branch-unreadable*)
        environment_failure "git could not name the checkout's branch on ${SSH_HOST}: \
${FAULT#branch-unreadable }. A detached checkout answers HEAD and exits zero, so this is a \
failure to read rather than a checkout with no branch"
        ;;
    sibling-revision-unverified*)
        environment_failure "a registered sibling worktree answered with something that is not \
an object name: ${FAULT#sibling-revision-unverified }"
        ;;
    sibling-branch-unreadable*)
        environment_failure "a registered sibling worktree could not name its branch: \
${FAULT#sibling-branch-unreadable }"
        ;;
    status-unreadable*)
        environment_failure "git could not report the checkout's uncommitted changes on \
${SSH_HOST}. An unanswered question about the dirty state is not the answer 'clean'"
        ;;
    worktree-list-unreadable*)
        environment_failure "git could not list the checkout's registered worktrees on \
${SSH_HOST}, so the record could not say what sits beside the baseline"
        ;;
    sibling-revision-unreadable*)
        environment_failure "a registered sibling worktree could not name its revision: \
${FAULT#sibling-revision-unreadable }. A sibling is inventoried for the revision it holds, \
so one without a revision is an unfinished reading rather than a shorter record"
        ;;
    *) environment_failure "the remote probe could not read the checkout: ${FAULT}" ;;
esac

if [ "${TOPLEVEL}" != "${REQUESTED_PATH}" ]; then
    not_the_canonical_checkout "it is a directory inside a checkout, not its root"
fi
if [ "${COMMON_DIRECTORY}" != "${TOPLEVEL}/.git" ]; then
    not_the_canonical_checkout "its repository lives elsewhere, which is what a linked worktree is"
fi

REVISION="$(field revision)"
BRANCH="$(field branch)"
DIRTY_STATE="$(field dirty-state)"
BINARY_PATH="$(field simulator-binary)"
BINARY_PRESENT="$(field binary-present)"
REGISTERED_COUNT="$(field registered-worktree-count)"
SIBLING_COUNT="$(field sibling-worktree-count)"
NESTED_COUNT="$(field nested-worktree-count)"
OTHER_COUNT="$(field other-worktree-count)"

# Every field this record is for. A record missing one of them is not a weaker
# inventory; it is an inventory of something the reader cannot identify, and
# writing it would hand on exactly the unverified confidence DR-0004 refused.
for name in REVISION DIRTY_STATE BINARY_PATH BINARY_PRESENT \
            REGISTERED_COUNT SIBLING_COUNT NESTED_COUNT OTHER_COUNT; do
    eval "value=\${${name}}"
    [ -n "${value}" ] || environment_failure "the remote probe reported no ${name}, so the \
inventory would not describe the checkout it claims to"
done
# The three placements plus the canonical tree itself must account for every
# worktree git registered. This is the check that a narrowing of the enumeration
# cannot pass quietly: dropping a sibling for any reason leaves the sum short,
# whereas a shorter list on its own looks like a machine with fewer worktrees.
if [ "$((SIBLING_COUNT + NESTED_COUNT + OTHER_COUNT + 1))" -ne "${REGISTERED_COUNT}" ]; then
    environment_failure "git registered ${REGISTERED_COUNT} worktrees but the probe accounted \
for ${SIBLING_COUNT} beside the checkout, ${NESTED_COUNT} inside it, and ${OTHER_COUNT} \
elsewhere. A worktree the record cannot place is one it would omit without saying so"
fi
LISTED_SIBLINGS="$(block sibling | grep -c . || true)"
if [ "${LISTED_SIBLINGS}" -ne "${SIBLING_COUNT}" ]; then
    environment_failure "the probe counted ${SIBLING_COUNT} sibling worktrees and listed \
${LISTED_SIBLINGS}; the enumeration and its own count disagree"
fi

mkdir -p "$(dirname "${RECORD}")"
{
    echo "# Recorded by scripts/accel-sim-inventory.sh. Every value is read from the"
    echo "# remote machine; none is assumed. This is an inventory of what is on disk,"
    echo "# not a functional baseline run; see DR-0010 for what a run would add."
    echo "observed-on: ${SSH_HOST}"
    echo "observed-at: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "checkout-path: ${TOPLEVEL}"
    echo "repository-directory: ${COMMON_DIRECTORY}"
    echo "revision: ${REVISION}"
    echo "branch: ${BRANCH}"
    echo "dirty-state: ${DIRTY_STATE}"
    block dirty | sed 's/^/uncommitted: /'
    echo "simulator-binary: ${BINARY_PATH}"
    echo "binary-present: ${BINARY_PRESENT}"
    echo "# sibling: <path> <revision> <branch>, one line per worktree git registers"
    echo "# beside the checkout. Membership is git's answer, not a naming convention,"
    echo "# and every entry names a real revision; there is no placeholder for one"
    echo "# that could not be read, because such a reading fails the whole inventory."
    block sibling | sed 's/^/sibling: /'
    block unregistered-lookalike | sed 's/^/unregistered-lookalike: /'
    echo "registered-worktree-count: ${REGISTERED_COUNT}"
    echo "sibling-worktree-count: ${SIBLING_COUNT}"
    echo "nested-worktree-count: ${NESTED_COUNT}"
    echo "other-worktree-count: ${OTHER_COUNT}"
    echo "# The four counts are the whole of what git registered: the siblings above,"
    echo "# the worktrees inside the checkout, the ones elsewhere on the machine, and"
    echo "# the checkout itself. The nested ones are counted and not listed because"
    echo "# they are the working state of unrelated work and turn over faster than"
    echo "# this file can track, but several contain their own built simulator, so"
    echo "# their number is what makes the binary line above unambiguous."
} > "${RECORD}"

echo "==> ${TOPLEVEL} at ${REVISION} (${DIRTY_STATE})"
echo "==> record at ${RECORD}"
exit 0
