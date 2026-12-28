#!/usr/bin/env python3
"""Host-only checks for the translation PMU traffic-control report."""

import argparse
import importlib.util
from pathlib import Path
import sys
import tempfile


def load_subject(path):
    specification = importlib.util.spec_from_file_location("tlb_pmu_report", path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def expect(condition, detail):
    if not condition:
        raise AssertionError(detail)


def write_case(root, subject, points, path_name, dram=0):
    cycles = 300.0 + (10.0 if path_name == "sparse" and points > 16 else 0.0)
    (root / ("direct-%s-%d.txt" % (path_name, points))).write_text(
        "# schema=3 seed=24301 compute_capability=89 sm_count=128\n"
        "minimum_mapping_bytes=2097152 recommended_mapping_bytes=2097152\n"
        "single_points=%d path=%s cycles=%.3f\n" %
        (points, path_name, cycles), encoding="utf-8")
    fields = ["ID", "Process ID", "Kernel Name", "Device", "CC"] + \
        list(subject.METRICS)
    loads = points * 40
    values = ["0", "1", "chase", "NVIDIA GeForce RTX 4090", "8.9",
              str(dram), "1000", str(loads), "0", str(loads),
              str(loads * 3), str(loads * 3), "0", str(loads + 2), "3"]
    import csv
    import io
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n", quoting=csv.QUOTE_ALL)
    writer.writerow(fields)
    writer.writerow([""] * len(fields))
    writer.writerow(values)
    (root / ("pmu-%s-%d.csv" % (path_name, points))).write_text(
        "==WARNING== test fixture\n" + output.getvalue(), encoding="utf-8")


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", type=Path, required=True)
    arguments = parser.parse_args(argv[1:])
    subject = load_subject(arguments.subject)
    with tempfile.TemporaryDirectory() as directory_name:
        root = Path(directory_name)
        for points in subject.POINTS:
            for path_name in subject.PATHS:
                write_case(root, subject, points, path_name)
        report = subject.analyze(root)
        expect(report["traffic_control"]["eligible"],
               "valid all-L2-hit controls were rejected")
        expect([round(pair["delta_cycles"], 3) for pair in report["pairs"]] ==
               [0.0, 10.0, 10.0],
               "direct timing pairs were not retained")
        write_case(root, subject, 17, "sparse", dram=32)
        rejected = subject.analyze(root)
        expect(not rejected["traffic_control"]["eligible"] and
               rejected["traffic_control"]["blockers"] ==
               ["sparse-17 reads 32 DRAM bytes"],
               "DRAM traffic did not invalidate the causal control")
    sys.stdout.write("tlb-pmu-report: direct and PMU controls pass\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
