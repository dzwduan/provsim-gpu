#!/usr/bin/env python3
"""Subject: the CUDA guard is visible.

A guard that silently skips and a guard that silently fails leave the same tree,
so the guard writes its verdict and its reason and this reads them back. A yes
verdict must name an executable compiler and both configured CUDA directories.
"""

import argparse
import os
import sys


def read_verdict(path):
    fields = {}
    repeated = {}
    with open(path, "r") as handle:
        for line in handle.read().splitlines():
            text = line.split("#", 1)[0].strip()
            if not text or ":" not in text:
                continue
            key, value = text.split(":", 1)
            key, value = key.strip(), value.strip()
            repeated.setdefault(key, []).append(value)
            fields[key] = value
    return fields, repeated


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--verdict", required=True, help="the build tree's cuda-guard.txt")
    arguments = parser.parse_args(argv[1:])

    failures = []

    def expect(condition, detail):
        if not condition:
            failures.append(detail)

    if not os.path.isfile(arguments.verdict):
        sys.stderr.write("cuda-guard: %s was not written; the guard did not run\n"
                         % arguments.verdict)
        return 1

    fields, repeated = read_verdict(arguments.verdict)
    available = fields.get("cuda-available", "")
    expect(available in ("yes", "no"),
           "cuda-available is %r, which is neither yes nor no" % available)
    expect(bool(fields.get("reason")),
           "the verdict states no reason, so a skip and a failure read alike")

    if available == "no":
        expect(fields.get("nvcc-path") == "-", "a no verdict names an nvcc path")
        expect(not repeated.get("guarded-directory"),
               "the guard reported no toolkit and a directory was configured anyway")
        sys.stdout.write("cuda-guard: no toolkit on this host; %s\n" % fields.get("reason", ""))
    elif available == "yes":
        nvcc = fields.get("nvcc-path", "")
        expect(os.path.isfile(nvcc) and os.access(nvcc, os.X_OK),
               "the recorded nvcc is not executable: %s" % (nvcc or "missing"))
        directories = repeated.get("guarded-directory", [])
        for name in ("tracer", "microbench"):
            expect(name in directories,
                   "%s was not configured, so the CUDA language was never enabled for it" % name)
        sys.stdout.write("cuda-guard: %s at %s\n" % (fields.get("nvcc-release", ""), nvcc))

    if failures:
        for failure in failures:
            sys.stderr.write("cuda-guard: %s\n" % failure)
        return 1
    sys.stdout.write("cuda-guard: ok\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
