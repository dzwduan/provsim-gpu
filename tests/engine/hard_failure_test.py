#!/usr/bin/env python3
"""Subject: scheduling into the past stops the run and names itself.

spec-03 section 3 makes an event scheduled before the current cycle a hard
failure, and the frozen seam gives Engine::schedule no return value, so the only
report available is a message and an abort. That makes the check impossible to
run inside the failing process: the assertion has to be made by a parent that
watched the child die.

ctest cannot make it either. A PASS_REGULAR_EXPRESSION is consulted only for a
child that exited; a child killed by a signal is classified as an exception
before the regex is read, so a pass regex on an aborting binary fails whatever it
prints. This driver is the parent, and it asserts both halves -- the signal and
the identifier -- which is stricter than the regex would have been.

The alternative this rejects is clamping a past cycle up to now. That is the
change a reasonable author makes to get rid of a crash, it leaves every other
test in this layer passing, and it silently reorders the run.
"""

import argparse
import signal
import subprocess
import sys

IDENTIFIER = "NVSIM-E-SCHEDULE-IN-PAST"


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--binary", required=True, help="the engine queue test binary")
    arguments = parser.parse_args(argv[1:])

    finished = subprocess.run([arguments.binary, "schedule-in-past"],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    stdout = finished.stdout.decode("utf-8", "replace")
    stderr = finished.stderr.decode("utf-8", "replace")

    failures = []
    if finished.returncode != -signal.SIGABRT:
        failures.append(
            "the binary was expected to die of SIGABRT and instead returned %d; "
            "a status of 1 is the binary reporting that schedule accepted the past "
            "event rather than rejecting it" % finished.returncode)

    if IDENTIFIER not in stderr:
        failures.append("the abort did not name %s on stderr; stderr was: %s" % (
            IDENTIFIER, stderr.strip() or "empty"))
    else:
        # An identifier alone does not say which component or which cycle, and a
        # graph of a hundred components is not searchable from the identifier.
        detail = stderr.split(IDENTIFIER, 1)[1]
        for expected in ("schedules-into-the-past", "9", "10"):
            if expected not in detail:
                failures.append("the diagnostic detail does not carry %r: %s" % (
                    expected, detail.strip()))

    # The message goes to stderr and not to stdout, because stdout is what the
    # cross-run comparison reads byte for byte.
    if IDENTIFIER in stdout:
        failures.append("the diagnostic reached stdout, which the cross-run check compares")

    if failures:
        for failure in failures:
            sys.stderr.write("hard-failure: %s\n" % failure)
        return 1
    sys.stdout.write("hard-failure: ok, the run aborted with %s\n" % IDENTIFIER)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
