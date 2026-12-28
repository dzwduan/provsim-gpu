#!/usr/bin/env python3
"""Build a causal traffic-control report for the VMM translation probe."""

import argparse
import csv
import io
import json
from pathlib import Path
import re
import sys


POINTS = (16, 17, 128)
PATHS = ("dense", "sparse")
METRICS = (
    "dram__bytes_read.sum",
    "gpu__time_duration.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum",
    "lts__t_sectors_op_read.sum",
    "lts__t_sectors_op_read_lookup_hit.sum",
    "lts__t_sectors_op_read_lookup_miss.sum",
    "smsp__sass_thread_inst_executed_op_memory_pred_on.sum",
    "profiler__replayer_passes",
)


class ReportError(RuntimeError):
    pass


def integer(value, field):
    try:
        return int(value.replace(",", ""), 10)
    except (AttributeError, ValueError) as problem:
        raise ReportError("metric %s is not an integer: %r" % (field, value)) from problem


def parse_direct(path):
    text = path.read_text(encoding="utf-8")
    metadata = re.search(
        r"^# schema=(\d+) seed=(\d+) compute_capability=(\d+) sm_count=(\d+)$",
        text, re.MULTILINE)
    result = re.search(
        r"^single_points=(\d+) path=(dense|sparse) cycles=([0-9]+(?:\.[0-9]+)?)$",
        text, re.MULTILINE)
    if metadata is None or result is None:
        raise ReportError("direct output is incomplete: %s" % path)
    return {"schema": int(metadata.group(1)), "seed": int(metadata.group(2)),
            "compute_capability": int(metadata.group(3)),
            "sm_count": int(metadata.group(4)), "points": int(result.group(1)),
            "path": result.group(2), "cycles": float(result.group(3))}


def parse_ncu(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    first = next((index for index, line in enumerate(lines)
                  if line.startswith('"ID","Process ID"')), None)
    if first is None:
        raise ReportError("NCU CSV has no raw header: %s" % path)
    rows = list(csv.DictReader(io.StringIO("\n".join(lines[first:]))))
    data = [row for row in rows if row.get("Kernel Name")]
    if len(data) != 1:
        raise ReportError("NCU CSV has %d kernel rows, expected one: %s" %
                          (len(data), path))
    row = data[0]
    missing = [field for field in METRICS if not row.get(field)]
    if missing:
        raise ReportError("NCU CSV omits metrics: %s" % ", ".join(missing))
    metrics = {field: integer(row[field], field) for field in METRICS}
    device = row.get("device__attribute_display_name") or row.get("Device", "")
    return {"device": device, "cc": row.get("CC", ""),
            "kernel": row.get("Kernel Name", ""), "metrics": metrics}


def analyze(directory):
    cases = []
    identities = set()
    for points in POINTS:
        for path_name in PATHS:
            direct = parse_direct(directory / ("direct-%s-%d.txt" %
                                                (path_name, points)))
            if direct["points"] != points or direct["path"] != path_name:
                raise ReportError("direct filename and payload disagree")
            pmu = parse_ncu(directory / ("pmu-%s-%d.csv" %
                                         (path_name, points)))
            identities.add((direct["compute_capability"], direct["sm_count"],
                            pmu["device"], pmu["cc"]))
            cases.append({"points": points, "path": path_name,
                          "cycles": direct["cycles"], "pmu": pmu})
    if len(identities) != 1:
        raise ReportError("direct and PMU cases do not name one target")

    blockers = []
    for case in cases:
        metrics = case["pmu"]["metrics"]
        loads = metrics["l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"]
        l1_hits = metrics[
            "l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum"]
        l1_misses = metrics[
            "l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum"]
        l2_reads = metrics["lts__t_sectors_op_read.sum"]
        l2_hits = metrics["lts__t_sectors_op_read_lookup_hit.sum"]
        l2_misses = metrics["lts__t_sectors_op_read_lookup_miss.sum"]
        dram = metrics["dram__bytes_read.sum"]
        label = "%s-%d" % (case["path"], case["points"])
        if l1_hits != 0 or l1_misses != loads:
            blockers.append("%s is not an all-L1-miss control" % label)
        if l2_misses != 0 or l2_hits != l2_reads:
            blockers.append("%s is not an all-L2-hit control" % label)
        if dram != 0:
            blockers.append("%s reads %d DRAM bytes" % (label, dram))

    pairs = []
    for points in POINTS:
        dense = next(case for case in cases
                     if case["points"] == points and case["path"] == "dense")
        sparse = next(case for case in cases
                      if case["points"] == points and case["path"] == "sparse")
        dense_inst = dense["pmu"]["metrics"][
            "smsp__sass_thread_inst_executed_op_memory_pred_on.sum"]
        sparse_inst = sparse["pmu"]["metrics"][
            "smsp__sass_thread_inst_executed_op_memory_pred_on.sum"]
        if dense_inst != sparse_inst:
            blockers.append("%d-point pair executes different memory instruction counts" %
                            points)
        pairs.append({"points": points, "dense_cycles": dense["cycles"],
                      "sparse_cycles": sparse["cycles"],
                      "delta_cycles": sparse["cycles"] - dense["cycles"],
                      "memory_instructions": dense_inst})

    identity = next(iter(identities))
    return {"schema_version": 1,
            "target": {"compute_capability": identity[0],
                       "sm_count": identity[1], "device": identity[2],
                       "pmu_cc": identity[3]},
            "cases": cases, "pairs": pairs,
            "traffic_control": {"eligible": not blockers,
                                "blockers": blockers,
                                "scope": "identical LDG/L1/L2/DRAM path; NCU counts may aggregate replay passes"},
            "evidence_scope": {"use": "cache and DRAM traffic causality only",
                               "parameter_transfer": False,
                               "reason": "the PMU device is not the A800 target"},
            "analyzer_change": {"applied": False,
                                "reason": "the report never edits simulator configuration"}}


def write_json(path, value):
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")


def write_markdown(path, report):
    control = report["traffic_control"]
    lines = ["# Translation PMU traffic control", "",
             "Target: `%s`, CC `%s`, `%s` SMs." %
             (report["target"]["device"], report["target"]["pmu_cc"],
              report["target"]["sm_count"]), "",
             "Traffic control: `%s`." %
             ("eligible" if control["eligible"] else "ineligible"), "",
             "Evidence use: `cache and DRAM traffic causality only`; target parameter transfer: `no`.", "",
             "| Points | Dense cycles | Sparse cycles | Delta | Memory instructions |",
             "|---:|---:|---:|---:|---:|"]
    for pair in report["pairs"]:
        lines.append("| %d | %.3f | %.3f | %.3f | %d |" %
                     (pair["points"], pair["dense_cycles"],
                      pair["sparse_cycles"], pair["delta_cycles"],
                      pair["memory_instructions"]))
    lines.extend(["", "Every eligible case has zero L1 hits, zero L2 misses, and zero DRAM"
                  " read bytes. Direct clock samples are collected outside NCU because kernel"
                  " replay perturbs clock64; PMU rows are used only as traffic controls.", "",
                  "The report does not change simulator timing."])
    if control["blockers"]:
        lines.extend(["", "## Blockers", ""] +
                     ["- %s" % blocker for blocker in control["blockers"]])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args(argv[1:])
    try:
        report = analyze(arguments.input)
        arguments.output.mkdir(parents=True, exist_ok=True)
        write_json(arguments.output / "pmu-analysis.json", report)
        write_markdown(arguments.output / "pmu-analysis.md", report)
        print(json.dumps(report["traffic_control"], sort_keys=True))
        return 0 if report["traffic_control"]["eligible"] else 1
    except (OSError, ReportError, json.JSONDecodeError) as problem:
        sys.stderr.write("tlb-pmu-report: %s\n" % problem)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
