#!/usr/bin/env python3
"""Run the sm_120 CUDA/NVBit compatibility smoke test."""

import argparse
import os
import re
import subprocess
import sys


def fail(detail, process=None):
    sys.stderr.write("hardware-sm120: %s\n" % detail)
    if process is not None:
        for output in (getattr(process, "stdout", None), getattr(process, "stderr", None)):
            if isinstance(output, bytes):
                output = output.decode("utf-8", errors="replace")
            if output:
                sys.stderr.write(output)
    return 1


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count-tool", required=True)
    parser.add_argument("--program", required=True)
    parser.add_argument("--scratch", required=True)
    arguments = parser.parse_args(argv[1:])

    for name, path in (("NVBit count tool", arguments.count_tool),
                       ("sm_120 corpus program", arguments.program)):
        if not os.path.isfile(path):
            return fail("%s is absent: %s" % (name, path))

    os.makedirs(arguments.scratch, exist_ok=True)
    count_path = os.path.join(arguments.scratch, "count.txt")
    if os.path.exists(count_path):
        os.remove(count_path)

    environment = os.environ.copy()
    preload = environment.get("LD_PRELOAD", "")
    environment["LD_PRELOAD"] = (arguments.count_tool + (":" + preload if preload else ""))
    environment["NVTRC_COUNT_OUT"] = count_path
    try:
        process = subprocess.run(
            [arguments.program, "4096", "1"],
            env=environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=45,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        return fail("the instrumented kernel exceeded 45 seconds", error)

    if process.returncode != 0:
        return fail("the instrumented corpus exited %d" % process.returncode, process)
    if not os.path.isfile(count_path):
        return fail("NVBit wrote no count file", process)

    with open(count_path, "r", encoding="ascii") as handle:
        count_text = handle.read()
    instruction_match = re.search(r"^instructions ([0-9]+)$", count_text, re.MULTILINE)
    warp_match = re.search(r"^warps ([0-9]+)$", count_text, re.MULTILINE)
    if instruction_match is None or warp_match is None:
        return fail("the count file is malformed: %r" % count_text, process)
    instructions = int(instruction_match.group(1))
    warps = int(warp_match.group(1))
    if instructions <= warps:
        return fail("NVBit counted %d instructions over %d warps" % (instructions, warps), process)
    if warps != 128:
        return fail("the 4096-thread launch started %d warps rather than 128" % warps, process)

    checksum_match = re.search(r"checksum ([0-9]+(?:\.[0-9]+)?)", process.stdout)
    if checksum_match is None:
        return fail("the corpus printed no checksum", process)
    expected = float(2 * sum(index % 97 for index in range(4096)))
    observed = float(checksum_match.group(1))
    if observed != expected:
        return fail("checksum %.1f does not equal %.1f" % (observed, expected), process)

    sys.stdout.write("hardware-sm120: %d instructions, %d warps, checksum %.1f\n" %
                     (instructions, warps, observed))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
