#!/usr/bin/env python3
"""Summarize trace size and reader throughput from one or more fresh runs."""

import argparse
import json
from pathlib import Path
import re
import sys


def read_report(path):
    values = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.startswith("#") or " = " not in raw:
            continue
        key, value = raw.split(" = ", 1)
        values[key] = value
    return values


def integer(values, key, default=0):
    try:
        return int(values.get(key, default), 0)
    except (TypeError, ValueError):
        return default


def floating(values, key, default=0.0):
    try:
        return float(values.get(key, default))
    except (TypeError, ValueError):
        return default


def parse_assignment(values, name):
    key, separator, value = values.partition("=")
    if not separator or not key or not value:
        raise ValueError("%s must be NAME=VALUE" % name)
    return key, value


def parse_trace_log(path):
    text = path.read_text(encoding="utf-8")
    stored = re.search(r"nvtrc: (\d+) container bytes", text)
    records = re.search(r"nvtrc: (\d+) spool bytes over (\d+) dynamic", text)
    return {
        "stored_bytes": int(stored.group(1)) if stored else None,
        "dynamic_records": int(records.group(2)) if records else None,
    }


def parse_reader_report(path):
    text = path.read_text(encoding="utf-8")
    instructions = re.search(r"^dynamic_warp_instructions:\s+(\d+)$", text,
                             re.MULTILINE)
    drain = re.search(r"^drain_seconds:\s+([0-9.]+)\s", text, re.MULTILINE)
    if instructions is None or drain is None:
        raise ValueError("reader report omits dynamic_warp_instructions or drain_seconds")
    return int(instructions.group(1)), float(drain.group(1))


def build_entry(name, report_path, trace_wall, native_wall, trace_rss, sim_rss,
                trace_log, reader_drain_seconds, reader_report):
    values = read_report(report_path)
    stored = integer(values, "trace.stored_bytes")
    rows = integer(values, "gpu.rows_loaded") or integer(values, "delivery.rows_delivered")
    log_values = parse_trace_log(trace_log) if trace_log else {}
    if log_values.get("stored_bytes") is not None:
        stored = log_values["stored_bytes"]
    reader_rows = rows
    if reader_report is not None:
        reader_rows, reader_drain_seconds = parse_reader_report(reader_report)
    result = {
        "workload": name,
        "target": {
            "sku": values.get("sim.target.sku", ""),
            "trace_arch": values.get("sim.target.trace_arch", ""),
            "timing_model": values.get("sim.target.timing_model", ""),
            "fidelity_tier": values.get("sim.target.fidelity_tier", ""),
        },
        "stored_bytes": stored,
        "dynamic_warp_instructions": rows,
        "bytes_per_dynamic_warp_instruction": (stored / rows if rows else None),
        "reader_rows_per_second": (reader_rows / reader_drain_seconds
                                    if reader_drain_seconds and reader_rows else None),
        "simulator_rows_per_second": (floating(values, "sim.rate.warp_instructions_per_second")
                                      if "sim.rate.warp_instructions_per_second" in values
                                      else None),
        "reader_random_warp_seek_seconds": None,
        "trace_wall_seconds": trace_wall,
        "native_wall_seconds": native_wall,
        "tracing_slowdown": (trace_wall / native_wall
                              if trace_wall is not None and native_wall else None),
        "trace_peak_rss_kib": trace_rss,
        "simulator_peak_rss_kib": sim_rss,
        "simulator_decode_peak_bytes": max(
            integer(values, "sim.memory.trace_decode_peak_bytes"),
            integer(values, "trace.peak_canonical_bytes_materialized"),
            integer(values, "trace.peak_compact_decoded_bytes")),
        "events_peak_count": integer(values, "sim.memory.events_peak_count"),
    }
    return result


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulation", action="append", required=True,
                        metavar="NAME=REPORT")
    parser.add_argument("--trace-wall", action="append", default=[], metavar="NAME=SECONDS")
    parser.add_argument("--native-wall", action="append", default=[], metavar="NAME=SECONDS")
    parser.add_argument("--trace-rss", action="append", default=[], metavar="NAME=KIB")
    parser.add_argument("--sim-rss", action="append", default=[], metavar="NAME=KIB")
    parser.add_argument("--trace-log", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--reader-drain-seconds", action="append", default=[],
                        metavar="NAME=SECONDS")
    parser.add_argument("--reader-report", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args(argv[1:])

    def mapping(items, label, convert):
        result = {}
        for item in items:
            name, value = parse_assignment(item, label)
            result[name] = convert(value)
        return result

    trace_walls = mapping(args.trace_wall, "--trace-wall", float)
    native_walls = mapping(args.native_wall, "--native-wall", float)
    trace_rss = mapping(args.trace_rss, "--trace-rss", int)
    sim_rss = mapping(args.sim_rss, "--sim-rss", int)
    trace_logs = mapping(args.trace_log, "--trace-log", Path)
    reader_drain = mapping(args.reader_drain_seconds, "--reader-drain-seconds", float)
    reader_reports = mapping(args.reader_report, "--reader-report", Path)
    entries = []
    for item in args.simulation:
        name, report = parse_assignment(item, "--simulation")
        report_path = Path(report)
        if not report_path.is_file():
            parser.error("simulation report is absent: %s" % report_path)
        entries.append(build_entry(name, report_path, trace_walls.get(name),
                                   native_walls.get(name), trace_rss.get(name),
                                   sim_rss.get(name),
                                   trace_logs.get(name), reader_drain.get(name),
                                   reader_reports.get(name)))
    result = {"schema_version": 1, "entries": entries,
              "random_seek_measurement": "unavailable_without_seek_campaign"}
    args.json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    lines = ["# Trace throughput report", "",
             "Random warp seek: `unavailable_without_seek_campaign`.", "",
             "| Workload | Target | Stored bytes | Dynamic warp instructions | Bytes/instruction | Reader rows/s | Simulator rows/s | Trace slowdown | Trace RSS KiB | Sim RSS KiB | Decode peak | Events peak |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for entry in entries:
        def number(value):
            return "" if value is None else ("%.3f" % value if isinstance(value, float) else str(value))
        lines.append("| {} | {} / {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            entry["workload"], entry["target"]["sku"], entry["target"]["trace_arch"],
            number(entry["stored_bytes"]), number(entry["dynamic_warp_instructions"]),
            number(entry["bytes_per_dynamic_warp_instruction"]),
            number(entry["reader_rows_per_second"]), number(entry["simulator_rows_per_second"]),
            number(entry["tracing_slowdown"]),
            number(entry["trace_peak_rss_kib"]), number(entry["simulator_peak_rss_kib"]),
            number(entry["simulator_decode_peak_bytes"]), number(entry["events_peak_count"])))
    args.markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv))
    except ValueError as problem:
        print("trace-throughput-report: %s" % problem, file=sys.stderr)
        sys.exit(2)
