#!/usr/bin/env python3
"""Validate trace throughput report fields and unavailable seek semantics."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main(argv):
    subject = Path(argv[1])
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        report = root / "sim.txt"
        log = root / "trace.log"
        output = root / "report.json"
        markdown = root / "report.md"
        reader = root / "reader.txt"
        report.write_text("\n".join([
            "sim.target.sku = a800",
            "sim.target.trace_arch = sm_80",
            "sim.target.timing_model = a800_sm80_functional_v1",
            "sim.target.fidelity_tier = bringup",
            "gpu.rows_loaded = 100",
            "sim.rate.warp_instructions_per_second = 2500.0",
            "sim.memory.trace_decode_peak_bytes = 4096",
            "sim.memory.events_peak_count = 7",
            "trace.stored_bytes = 1000",
            "",
        ]), encoding="utf-8")
        log.write_text("nvtrc: 1200 container bytes\n"
                       "nvtrc: 300 spool bytes over 100 dynamic warp-level instruction records\n",
                       encoding="utf-8")
        reader.write_text("dynamic_warp_instructions: 100\n"
                          "drain_seconds: 0.05 (delivery)\n", encoding="utf-8")
        result = subprocess.run([
            sys.executable, str(subject), "--simulation", "one=" + str(report),
            "--trace-wall", "one=4", "--native-wall", "one=2", "--trace-rss", "one=99",
            "--sim-rss", "one=88",
            "--reader-report", "one=" + str(reader),
            "--trace-log", "one=" + str(log), "--json", str(output),
            "--markdown", str(markdown)], check=False)
        if result.returncode != 0:
            return result.returncode
        data = json.loads(output.read_text(encoding="utf-8"))
        entry = data["entries"][0]
        if entry["stored_bytes"] != 1200 or entry["dynamic_warp_instructions"] != 100:
            return 1
        if entry["tracing_slowdown"] != 2.0 or entry["reader_rows_per_second"] != 2000.0 or \
                entry["simulator_rows_per_second"] != 2500.0 or \
                entry["reader_random_warp_seek_seconds"] is not None:
            return 1
        if "Bytes/instruction" not in markdown.read_text(encoding="utf-8"):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
