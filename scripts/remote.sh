#!/usr/bin/env bash
# Run commands on a remote host over one multiplexed SSH connection.
#
# Exit codes follow the convention already used by remote-build-and-test.sh, so
# an unreachable machine is never mistaken for a failing command:
#
#   exit 2  usage error: unknown subcommand or missing argument.
#   exit 3  environment failure: the master connection could not be established,
#           or a required local tool is absent. This says nothing about the
#           command that was asked for, because it never ran.
#   exit N  for `exec`, `script` and `bg`: the remote command's own exit status,
#           forwarded verbatim. A remote command exiting 3 is indistinguishable
#           from an environment failure by status alone, which is why every
#           environment failure also prints a line beginning `remote.sh:` to
#           standard error and no successful path prints one.
#
# Subcommands:
#   up [host]                 open the master connection and report the host
#   down [host]               close it
#   status [host]             report whether a master connection is live
#   exec <cmd...>             run a command, stdout and stderr forwarded
#   script <path> [args...]   send a local script to the remote shell's stdin
#   push <local> <remote>     copy to the remote host over the master channel
#   pull <remote> <local>     copy from the remote host over the master channel
#   bg <name> <cmd...>        start a detached remote command, log to
#                             <workdir>/<name>.log, print the log path
#   log <name>                print a detached command's log
#   wait <name> [seconds]     block until a detached command finishes
#
# Set NVARCHSIM_REMOTE_HOST or pass a host to up, down or status.
# NVARCHSIM_REMOTE_WORKDIR defaults to the remote login directory.
#
# Usage: scripts/remote.sh <subcommand> [args...]

set -o nounset
set -o pipefail

HOST="${NVARCHSIM_REMOTE_HOST:-}"
WORKDIR="${NVARCHSIM_REMOTE_WORKDIR:-.}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SOCKET_DIR="$REPO_ROOT/temp/ssh"

# Connection setup budget. The master connect is the only step allowed to be
# slow; every later command must not wait on a connect at all.
CONNECT_TIMEOUT=15
PERSIST=4h

fail_environment() {
    echo "remote.sh: $*" >&2
    exit 3
}

usage() {
    echo "usage: $0 <up|down|status|exec|script|push|pull|bg|log|wait> [args...]"
    echo "Set NVARCHSIM_REMOTE_HOST or supply a host to up, down or status."
    echo "NVARCHSIM_REMOTE_WORKDIR sets the working directory on the remote host."
}

fail_usage() {
    echo "remote.sh: $*" >&2
    usage >&2
    exit 2
}

socket_path() {
    # One socket per host. The path is kept short because a Unix domain socket
    # path is limited to about 104 bytes on macOS, and a repository nested a few
    # directories deep plus a long host name can exceed it.
    printf '%s/%s.sock' "$SOCKET_DIR" "$1"
}

master_is_live() {
    ssh -o ControlPath="$(socket_path "$HOST")" -O check "$HOST" >/dev/null 2>&1
}

ensure_master() {
    mkdir -p "$SOCKET_DIR" || fail_environment "cannot create socket directory $SOCKET_DIR"
    if master_is_live; then
        return 0
    fi
    # -N runs no command, -f backgrounds after authentication. A master that
    # fails to authenticate must not leave a stale socket behind, because a
    # stale socket would make every later command fail with a confusing error
    # about the socket rather than about the connection.
    if ! ssh "${SSH_OPTIONS[@]}" -N -f "$HOST" 2>/dev/null; then
        rm -f "$(socket_path "$HOST")"
        fail_environment "cannot open a connection to '$HOST'"
    fi
    master_is_live || fail_environment "connection to '$HOST' opened but is not usable"
}

# The remote environment every command runs in. CUDA is installed but is not on
# the default PATH on the hosts this project uses, so a command that needs nvcc
# would otherwise have to say so itself and would be silently different
# depending on who invoked it.
remote_prelude() {
    cat <<'PRELUDE'
export PATH=/usr/local/cuda/bin:$PATH
export LC_ALL=C
PRELUDE
}

cmd_up() {
    ensure_master
    echo "host    : $HOST"
    echo "socket  : $(socket_path "$HOST")"
    echo "persist : $PERSIST"
}

cmd_down() {
    if master_is_live; then
        ssh -o ControlPath="$(socket_path "$HOST")" -O exit "$HOST" 2>/dev/null
    fi
    rm -f "$(socket_path "$HOST")"
    echo "closed  : $HOST"
}

cmd_status() {
    if master_is_live; then
        echo "live    : $HOST"
    else
        echo "down    : $HOST"
        exit 1
    fi
}

cmd_exec() {
    [ "$#" -eq 0 ] && fail_usage "exec needs a command"
    ensure_master
    # The prelude and the command go through the remote shell's stdin so that
    # quoting is the local shell's problem exactly once, here, rather than being
    # re-parsed by the remote shell in a way that depends on the caller.
    { remote_prelude; printf 'cd -- %q || exit 1\n' "$WORKDIR"; printf '%s\n' "$*"; } \
        | ssh "${SSH_OPTIONS[@]}" "$HOST" 'bash -s'
}

cmd_script() {
    [ "$#" -eq 0 ] && fail_usage "script needs a local path"
    local path="$1"; shift
    [ -r "$path" ] || fail_environment "cannot read local script '$path'"
    ensure_master
    local args=""
    if [ "$#" -gt 0 ]; then
        printf -v args ' %q' "$@"
    fi
    { remote_prelude; printf 'cd -- %q || exit 1\n' "$WORKDIR"; cat "$path"; } \
        | ssh "${SSH_OPTIONS[@]}" "$HOST" "bash -s --$args"
}

cmd_push() {
    [ "$#" -eq 2 ] || fail_usage "push needs a local and a remote path"
    ensure_master
    # scp reuses the master socket when given the same ControlPath, so a copy
    # costs no additional handshake either.
    scp -q -o ControlMaster=auto -o ControlPath="$(socket_path "$HOST")" \
        -o ConnectTimeout="$CONNECT_TIMEOUT" -o BatchMode=yes \
        -r "$1" "$HOST:$2"
}

cmd_pull() {
    [ "$#" -eq 2 ] || fail_usage "pull needs a remote and a local path"
    ensure_master
    scp -q -o ControlMaster=auto -o ControlPath="$(socket_path "$HOST")" \
        -o ConnectTimeout="$CONNECT_TIMEOUT" -o BatchMode=yes \
        -r "$HOST:$1" "$2"
}

validate_job_name() {
    [[ "$1" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$ ]] || fail_usage "invalid job name"
}

cmd_bg() {
    [ "$#" -lt 2 ] && fail_usage "bg needs a name and a command"
    local name="$1"; shift
    validate_job_name "$name"
    ensure_master
    # setsid detaches the remote process from the SSH channel, so closing the
    # master connection does not kill it. The exit status is written to a
    # sentinel file because a detached process has nowhere to report it.
    { remote_prelude
      printf 'mkdir -p -- %q && cd -- %q || exit 1\n' "$WORKDIR" "$WORKDIR"
      printf 'rm -f %s.done\n' "$name"
      printf 'setsid bash -c %s > %s.log 2>&1 &\n' \
             "$(printf '%q' "( $* ); echo \$? > $name.done")" "$name"
      printf 'echo %q/%s.log\n' "$WORKDIR" "$name"
    } | ssh "${SSH_OPTIONS[@]}" "$HOST" 'bash -s'
}

cmd_log() {
    [ "$#" -eq 1 ] || fail_usage "log needs a name"
    validate_job_name "$1"
    cmd_exec "cat $1.log 2>/dev/null; echo '--- status ---'; cat $1.done 2>/dev/null || echo running"
}

cmd_wait() {
    [ "$#" -ge 1 ] || fail_usage "wait needs a name"
    local name="$1"
    local budget="${2:-600}"
    validate_job_name "$name"
    [[ "$budget" =~ ^[0-9]+$ ]] || fail_usage "seconds must be a nonnegative integer"
    cmd_exec "for i in \$(seq 1 $budget); do [ -f $name.done ] && break; sleep 1; done
              if [ -f $name.done ]; then echo \"status: \$(cat $name.done)\"; else echo 'status: still running'; exit 1; fi"
}

[ "$#" -eq 0 ] && fail_usage "no subcommand"
SUBCOMMAND="$1"; shift

case "$SUBCOMMAND" in
    -h|--help) usage; exit 0 ;;
    up|down|status)
        [ "$#" -le 1 ] || fail_usage "$SUBCOMMAND accepts at most one host"
        [ "$#" -eq 0 ] || HOST="$1"
        ;;
esac
[[ -n "$HOST" && "$HOST" != -* && "$HOST" != */* ]] || fail_usage "a valid SSH host is required"
SSH_OPTIONS=(-o ControlMaster=auto -o ControlPath="$(socket_path "$HOST")"
             -o ControlPersist="$PERSIST" -o ConnectTimeout="$CONNECT_TIMEOUT"
             -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o BatchMode=yes)

command -v ssh >/dev/null 2>&1 || fail_environment "ssh is not installed"

case "$SUBCOMMAND" in
    up)     cmd_up "$@" ;;
    down)   cmd_down "$@" ;;
    status) cmd_status "$@" ;;
    exec)   cmd_exec "$@" ;;
    script) cmd_script "$@" ;;
    push)   cmd_push "$@" ;;
    pull)   cmd_pull "$@" ;;
    bg)     cmd_bg "$@" ;;
    log)    cmd_log "$@" ;;
    wait)   cmd_wait "$@" ;;
    *)      fail_usage "unknown subcommand '$SUBCOMMAND'" ;;
esac
